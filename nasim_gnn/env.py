"""Convert NASim observations into a persistent graph, without inspecting hidden state."""

from dataclasses import dataclass

import nasim
import numpy as np

from nasim_gnn.scenario import load_scenario


@dataclass
class GraphState:
    x: np.ndarray
    edges: np.ndarray
    mask: np.ndarray
    event_nodes: np.ndarray | None = None
    elapsed: np.ndarray | None = None
    previous_action: int = -1
    time: int = 0
    action_targets: np.ndarray | None = None
    action_types: np.ndarray | None = None


class BeliefGraph:
    """Memory for NASim's *delta* observations and observation-derived action pruning.

    Only public schema/action metadata is read at construction. Updates receive
    observations and the previous action, never NASim state or action-result info.
    Known flags distinguish an unobserved feature group from an observed all-zero group.
    """

    def __init__(self, env, feature_mode="address", filter_actions=True):
        if feature_mode not in ("address", "portable"):
            raise ValueError("feature_mode must be address or portable")
        self.feature_mode = feature_mode
        # The ablation switch changes only the mask. Memory, features, and
        # edges are identical, so an unfiltered agent sees the same graph.
        self.filter_actions = bool(filter_actions)
        schema = env.scenario
        self.shape = env.observation_space.shape
        self.n_hosts, self.raw_dim = self.shape[0] - 1, self.shape[1]
        self.n_subnets, self.max_hosts = schema.address_space_bounds
        self.base = self.n_subnets + self.max_hosts
        self.feature_base = 0 if feature_mode == "portable" else self.base
        self.os_names = list(schema.os)
        self.service_names = list(schema.services)
        self.process_names = list(schema.processes)
        start = self.base + 6
        self.os_slice = slice(start, start + len(self.os_names))
        start = self.os_slice.stop
        self.service_slice = slice(start, start + len(self.service_names))
        start = self.service_slice.stop
        self.process_slice = slice(start, start + len(self.process_names))
        self.actions = list(env.action_space.actions)
        self.targets = np.array([schema.host_num_map[a.target] for a in self.actions])
        names = list(dict.fromkeys(a.name for a in self.actions))
        self.type_names = names
        self.types = np.array([names.index(a.name) for a in self.actions])
        self.n_types = len(names)
        self.fully_obs = env.fully_obs
        self.node_dim = self.raw_dim + 5 + self.n_types + 4
        if feature_mode == "portable":
            self.node_dim -= self.base
        self.reset(np.zeros(self.shape, dtype=np.float32))

    def reset(self, obs):
        self.memory = np.zeros((self.n_hosts, self.raw_dim), dtype=np.float32)
        # service, OS, process, subnet-scan, value known
        self.known = np.zeros((self.n_hosts, 5), dtype=np.float32)
        self.attempts = np.zeros((self.n_hosts, self.n_types), dtype=np.float32)
        self.scan_links = np.zeros((self.n_hosts, self.n_hosts), dtype=np.float32)
        self.clock = -1
        self.last_event = np.zeros(self.n_hosts, dtype=np.float32)
        return self.update(obs)

    def update(self, obs, action_id=None):
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != self.shape:
            raise ValueError(f"Expected observation {self.shape}, got {obs.shape}")
        rows = obs[:-1]
        self.clock += 1
        # The event stream uses only returned observations and the previous action.
        # The target receives an event even when an attempt fails stochastically.
        event_nodes = rows[:, self.base + 2] > 0
        if action_id is not None:
            event_nodes[self.targets[action_id]] = True
        elapsed = self.clock - self.last_event
        self.last_event[event_nodes] = self.clock
        if self.fully_obs:
            self.memory[:] = rows
            self.known[:, [0, 1, 2, 4]] = 1
        else:
            # Addresses, compromised, reachable, discovered and access are monotone.
            end = self.base + 3
            self.memory[:, :end] = np.maximum(self.memory[:, :end], rows[:, :end])
            self.memory[:, self.base + 5] = np.maximum(
                self.memory[:, self.base + 5], rows[:, self.base + 5]
            )
            seen_value = rows[:, self.base + 4] != 0
            self.memory[seen_value, self.base + 4] = rows[seen_value, self.base + 4]

        if action_id is not None:
            action = self.actions[action_id]
            host = self.targets[action_id]
            self.attempts[host, self.types[action_id]] += 1
            if bool(obs[-1, 0]):
                if action.is_exploit() or action.is_service_scan():
                    self.memory[host, self.service_slice] = rows[host, self.service_slice]
                    self.known[host, 0] = 1
                if action.is_exploit() or action.is_os_scan():
                    self.memory[host, self.os_slice] = rows[host, self.os_slice]
                    self.known[host, 1] = 1
                if action.is_process_scan():
                    self.memory[host, self.process_slice] = rows[host, self.process_slice]
                    self.known[host, 2] = 1
                if action.is_exploit():
                    # Assignment preserves negative host values, unlike maximum accumulation.
                    self.memory[host, self.base + 3] = rows[host, self.base + 3]
                    self.known[host, 4] = 1
                if action.is_subnet_scan():
                    self.known[host, 3] = 1
                    # In partial mode these are the hosts returned by this scan.
                    # Full mode exposes all rows, so do not infer scan links there.
                    if not self.fully_obs:
                        seen = rows[:, self.base + 2] > 0
                        self.scan_links[host, seen] = 1
                        self.scan_links[seen, host] = 1

        x = self.memory.copy()
        x[:, self.base + 3:self.base + 5] /= 100.0
        x[:, self.base + 5] /= 2.0
        attempts = np.minimum(np.log1p(self.attempts) / 5.0, 1.0)
        aux = np.broadcast_to(obs[-1, :4], (self.n_hosts, 4))
        x = np.concatenate((x, self.known, attempts, aux), axis=1)
        if self.feature_mode == "portable":
            # Addresses still define observed relations and action destinations,
            # but are not numerical features of a transferable policy.
            x = x[:, self.base:].copy()
        # Relations describe observed subnet membership and scan co-discovery.
        # They do not assert that an exploit can cross a firewall.
        subnet = self.memory[:, :self.n_subnets]
        same_subnet = (subnet @ subnet.T > 0).astype(np.float32)
        edges = np.stack((same_subnet, self.scan_links.copy()))
        diagonal = np.arange(self.n_hosts)
        edges[:, diagonal, diagonal] = 0
        return GraphState(x, edges, self.action_mask(), event_nodes, elapsed,
                          -1 if action_id is None else int(action_id), self.clock,
                          self.targets if self.feature_mode == "portable" else None,
                          self.types if self.feature_mode == "portable" else None)

    def action_mask(self):
        """Prune known precondition failures and actions with no new information.

        Unknown configurations remain eligible. Failed stochastic actions remain
        eligible for retry. Reachability is not used because its observation can
        become stale after a pivot. No firewall or hidden target configuration is read.
        """
        valid = np.zeros(len(self.actions), dtype=bool)
        if not self.filter_actions:
            valid[:] = True
            return valid
        for i, action in enumerate(self.actions):
            h = self.targets[i]
            row = self.memory[h]
            if not row[self.base + 2]:
                continue
            access = row[self.base + 5]
            if not action.is_remote() and access < int(action.req_access):
                continue
            if action.is_service_scan() and self.known[h, 0]:
                continue
            if action.is_os_scan() and self.known[h, 1]:
                continue
            if action.is_process_scan() and self.known[h, 2]:
                continue
            if action.is_subnet_scan() and self.known[h, 3]:
                continue
            if action.is_exploit() or action.is_privilege_escalation():
                if access >= int(action.access):
                    continue
                if action.os is not None and self.known[h, 1]:
                    if not row[self.os_slice][self.os_names.index(action.os)]:
                        continue
            if action.is_exploit() and self.known[h, 0]:
                if not row[self.service_slice][self.service_names.index(action.service)]:
                    continue
            if action.is_privilege_escalation() and action.process is not None:
                if self.known[h, 2]:
                    if not row[self.process_slice][self.process_names.index(action.process)]:
                        continue
            valid[i] = True
        if not valid.any():
            # NASim has no explicit no-op in its flat action space. Keep a legal
            # fallback for exhausted/terminal beliefs without reading hidden state.
            valid[:] = True
        return valid


class GraphEnv:
    def __init__(self, scenario="tiny", fully_obs=False, max_steps=200, scenario_file="",
                 feature_mode="address", filter_actions=True):
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.scenario_sha256 = None
        options = dict(fully_obs=fully_obs, flat_actions=True, flat_obs=False)
        if scenario_file:
            definition, self.scenario_sha256 = load_scenario(scenario_file, scenario)
            self.env = nasim.NASimEnv(definition, **options)
        else:
            from nasim.scenarios.benchmark.generated import AVAIL_GEN_BENCHMARKS

            if scenario in AVAIL_GEN_BENCHMARKS:
                raise ValueError("Generated benchmarks require --scenario-file; see python -m scripts.freeze_scenario --help")
            self.env = nasim.make_benchmark(scenario, **options)
        self.belief = BeliefGraph(self.env, feature_mode, filter_actions)
        # NASim 0.12 has process-global HostVector schema offsets. Keep a copy
        # so alternating environments cannot interpret vectors with wrong offsets.
        from nasim.envs.host_vector import HostVector
        self._host_schema = {key: value for key, value in vars(HostVector).items()
                             if key in ("address_space_bounds", "num_os", "num_services",
                                        "num_processes", "state_size", "os_idx_map",
                                        "service_idx_map", "process_idx_map")
                             or key.endswith("_idx")}
        self.max_steps = max_steps
        self.steps = 0

    def reset(self, seed):
        # NASim 0.12.0 draws exploit randomness from legacy numpy.random, not
        # Gymnasium's env.np_random. Seeding reset alone is insufficient.
        self._activate_schema()
        np.random.seed(seed)
        obs, _ = self.env.reset(seed=seed)
        self.steps = 0
        return self.belief.reset(obs)

    def step(self, action):
        self._activate_schema()
        obs, reward, terminated, truncated, _ = self.env.step(int(action))
        self.steps += 1
        state = self.belief.update(obs, int(action))
        truncated = bool(truncated or self.steps >= self.max_steps)
        return state, float(reward), bool(terminated), truncated

    def close(self):
        self.env.close()

    def _activate_schema(self):
        from nasim.envs.host_vector import HostVector
        for key, value in self._host_schema.items():
            setattr(HostVector, key, value)
