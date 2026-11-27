"""Frozen network splits and episode-level domain randomization, using NASim only.

Scenario construction may inspect configurations to certify solvability. The
policy interface receives only GraphEnv observations and public action schemas.
"""

import copy
import hashlib
import json
from pathlib import Path
import random
from functools import wraps

import nasim
import numpy as np
from nasim.scenarios import Scenario
from nasim.scenarios.host import Host

from nasim_gnn.env import GraphEnv
from nasim_gnn.scenario import encode, snapshot_sha256


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def public_schema(belief):
    actions = []
    for name in belief.type_names:
        action = next(a for a in belief.actions if a.name == name)
        # Probability varies in the held-out stochasticity condition. Its value
        # is not an input to any agent. Everything defining action meaning stays fixed.
        actions.append({key: value for key, value in vars(action).items()
                        if key not in ("target", "prob")})
    return {"os": belief.os_names, "services": belief.service_names,
            "processes": belief.process_names, "actions": actions,
            "node_dim": belief.node_dim, "feature_mode": belief.feature_mode}


def generate_network(seed, hosts, family, probability_scale=1.0):
    """A connected subnet graph with two hidden sensitive hosts and valid pivots.

    All connected subnet pairs permit the common services. This first generator
    varies topology, host properties and target placement, not firewall selectivity.
    """
    if hosts < 6 or family not in ("tree", "dense", "chain", "bottleneck"):
        raise ValueError("Use at least six hosts and a supported topology family")
    rng = random.Random(seed)
    count = min(hosts - 2, max(4, round(hosts / rng.uniform(2.5, 4.0))))
    sizes = [1] * count
    for _ in range(hosts - count):
        sizes[rng.randrange(count)] += 1
    topology = np.eye(count + 1, dtype=int)
    topology[0, 1] = topology[1, 0] = 1
    for node in range(2, count + 1):
        parent = node - 1 if family == "chain" else rng.randrange(1, node)
        if family == "bottleneck":
            parent = node - 1 if node <= count // 2 + 1 else count // 2 + 1
        topology[node, parent] = topology[parent, node] = 1
    if family == "dense":
        for i in range(1, count + 1):
            for j in range(i + 1, count + 1):
                if rng.random() < .6:
                    topology[i, j] = topology[j, i] = 1
    # Reuse the small benchmark's action vocabulary across the suite.
    data = copy.deepcopy(nasim.make_benchmark_scenario("small").scenario_dict)
    data["subnets"] = [1, *sizes]
    data["topology"] = topology.tolist()
    data["firewall"] = {(i, j): list(data["services"])
                        for i in range(count + 1) for j in range(count + 1)
                        if i != j and topology[i, j]}
    data["step_limit"] = 10_000
    for action in data["exploits"].values():
        action["prob"] *= probability_scale
    addresses = [(subnet, host) for subnet, size in enumerate(sizes, 1) for host in range(size)]
    candidates = [address for address in addresses if address[0] != 1]
    goals = rng.sample(candidates, 2)
    data["sensitive_hosts"] = dict.fromkeys(goals, 100)
    data["host"] = {}
    for address in addresses:
        linux = rng.random() < .5
        os_name = "linux" if linux else "windows"
        service = "ssh" if linux else "ftp"
        process = "tomcat" if linux else "daclsvc"
        data["host"][address] = Host(
            address, {name: name == os_name for name in data["os"]},
            {name: name == service or (name == "http" and rng.random() < .25)
             for name in data["services"]},
            {name: name == process for name in data["processes"]}, {},
            value=100 if address in goals else 0, discovery_value=0,
        )
    scenario = Scenario(data, name="paper-suite", generated=True)
    distances, queue = {0: 0}, [0]
    for node in queue:
        for neighbor in np.flatnonzero(topology[node]):
            neighbor = int(neighbor)
            if neighbor not in distances:
                distances[neighbor] = distances[node] + 1
                queue.append(neighbor)
    metadata = {"generation_seed": seed, "hosts": hosts, "family": family,
                "subnets": count, "probability_scale": probability_scale,
                "max_target_subnet_depth": max(distances[a[0]] for a in goals)}
    return scenario, metadata


def structural_fingerprint(scenario):
    """Conservative relabel-invariant rejection key for this generator.

    Colored subnet WL refinement includes all host configuration/goal multisets.
    Isomorphic instances have the same key; collisions may reject additional
    non-isomorphic instances. It is not a general graph-isomorphism certificate.
    This generator has no host-level firewall rules or other host-level edges.
    """
    data = scenario.scenario_dict
    colors = []
    for subnet in range(len(data["subnets"])):
        labels = []
        for address, host in scenario.hosts.items():
            if address[0] == subnet:
                labels.append(digest({key: value for key, value in vars(host).items()
                                      if key not in ("address", "firewall")}))
        colors.append(digest([subnet == 0, sorted(labels)]))
    for _ in colors:
        colors = [digest([colors[i], sorted(colors[j] for j, edge in enumerate(row)
                                           if edge and i != j)])
                  for i, row in enumerate(data["topology"])]
    return digest(sorted(colors))


def certify_witness(scenario):
    """Execute a construction witness with stochastic actions set to probability 1.

    The original probabilities are positive; this establishes a possible solution,
    not guaranteed completion within an evaluation cap or an optimal attack path.
    No agent uses the witness. Validation failures abort generation, never select
    networks according to a learned policy's performance.
    """
    data = copy.deepcopy(scenario.scenario_dict)
    for group in ("exploits", "privilege_escalation"):
        for action in data[group].values():
            if not 0 < action["prob"] <= 1:
                raise ValueError("Witness requires positive valid probabilities")
            action["prob"] = 1.0
    env = nasim.NASimEnv(Scenario(data, name="witness", generated=True),
                         fully_obs=False, flat_actions=True, flat_obs=False)
    rng_state = np.random.get_state()
    records = []
    try:
        np.random.seed(0)
        env.reset(seed=0)
        actions = {(a.target, a.name): i for i, a in enumerate(env.action_space.actions)}
        topology = data["topology"]
        queue, visited = [1], {1}
        for subnet in queue:
            for neighbor, edge in enumerate(topology[subnet]):
                if edge and neighbor and neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        plan = []
        for subnet in queue:
            address = (subnet, 0)
            linux = data["host"][address].os["linux"]
            plan += [(address, "e_ssh" if linux else "e_ftp"),
                     (address, "pe_tomcat" if linux else "pe_daclsvc"),
                     (address, "subnet_scan")]
        for address in data["sensitive_hosts"]:
            if address[1] == 0:
                continue
            linux = data["host"][address].os["linux"]
            plan += [(address, "e_ssh" if linux else "e_ftp"),
                     (address, "pe_tomcat" if linux else "pe_daclsvc")]
        for address, name in plan:
            obs, _, terminated, _, _ = env.step(actions[address, name])
            if not obs[-1, 0]:
                raise ValueError(f"Construction witness failed: {address}, {name}")
            records.append([list(address), name])
            if terminated:
                return records
        raise ValueError("Construction witness did not reach both goals")
    finally:
        env.close()
        np.random.set_state(rng_state)


def create_suite(directory, train_count=200, validation_count=40, dev_count=12, test_count=100):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    splits = {"train": train_count, "validation": validation_count,
              **{f"dev_{condition}": dev_count for condition in ("iid", "size", "topology", "probability")},
              **{f"test_{condition}": test_count for condition in ("iid", "size", "topology", "probability")}}
    manifest = {"format_version": 1, "scenario": "paper-suite", "generator_version": 1,
                "final_test_status": "reserved; no policy evaluations during development",
                "feature_mode": "portable", "splits": {}}
    fingerprints, seed = set(), 310_000
    for split, count in splits.items():
        entries = []
        while len(entries) < count:
            seed += 1
            rng = random.Random(seed)
            hosts = 40 if split.endswith("size") else rng.randint(10, 30)
            families = ("chain", "bottleneck") if split.endswith("topology") else ("tree", "dense")
            family = families[len(entries) % 2]
            scale = .5 if split.endswith("probability") else 1.0
            scenario, meta = generate_network(seed, hosts, family, scale)
            fingerprint = structural_fingerprint(scenario)
            if fingerprint in fingerprints:
                continue
            fingerprints.add(fingerprint)
            witness = certify_witness(scenario)
            payload = {"format_version": 1, "benchmark": "paper-suite", "generated": True,
                       "generation_seed": seed, "scenario_dict": encode(scenario.scenario_dict)}
            relative = f"networks/{split}-{len(entries):03}.json"
            path = directory / relative
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", newline="\n")
            entries.append({**meta, "id": f"{split}-{len(entries):03}", "file": relative,
                            "sha256": snapshot_sha256(path.read_bytes()),
                            "structural_fingerprint": fingerprint, "witness": witness,
                            "witness_steps": len(witness)})
        manifest["splits"][split] = entries
    first = directory / manifest["splits"]["train"][0]["file"]
    env = GraphEnv("paper-suite", scenario_file=str(first), feature_mode="portable")
    manifest["public_schema"] = public_schema(env.belief)
    env.close()
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", newline="\n")
    return path


class NetworkSuite:
    def __init__(self, path):
        self.path = Path(path)
        contents = self.path.read_bytes()
        self.sha256 = snapshot_sha256(contents)
        self.data = json.loads(contents)
        if self.data["format_version"] != 1:
            raise ValueError("Unsupported network suite")
        entries = [row for split in self.data["splits"].values() for row in split]
        for key in ("id", "generation_seed", "sha256", "structural_fingerprint"):
            if len({row[key] for row in entries}) != len(entries):
                raise ValueError(f"Network split overlap: {key}")

    def environment(self, entry, fully_obs=False, max_steps=300, filter_actions=True):
        path = self.path.parent / entry["file"]
        if snapshot_sha256(path.read_bytes()) != entry["sha256"]:
            raise ValueError("Network snapshot SHA256 mismatch")
        env = GraphEnv(self.data["scenario"], fully_obs, max_steps, str(path), "portable", filter_actions)
        if public_schema(env.belief) != self.data["public_schema"]:
            env.close()
            raise ValueError("Network feature/action vocabulary does not match the suite")
        return env


class SuiteTrainingEnv:
    def __init__(self, config):
        self.suite = NetworkSuite(config.suite_file)
        self.config = config
        self.entries = self.suite.data["splits"]["train"]
        if not self.entries:
            raise ValueError("Empty training split")
        self.current_entry = self.entries[0]
        self.env = self.suite.environment(self.current_entry, config.fully_obs, config.max_steps,
                                          config.filter_actions)
        self.belief = self.env.belief
        self.scenario_sha256 = self.suite.sha256

    def reset(self, seed):
        self.env.close()
        # Stateless sampling makes episode/network assignments reproducible.
        self.current_entry = self.entries[int(np.random.default_rng(seed).integers(len(self.entries)))]
        self.env = self.suite.environment(self.current_entry, self.config.fully_obs,
                                          self.config.max_steps, self.config.filter_actions)
        self.belief = self.env.belief
        return self.env.reset(seed)

    def step(self, action):
        return self.env.step(action)

    def close(self):
        self.env.close()


def observation_heuristic(schema):
    """Fixed priorities using the same portable belief and filter as learned agents.

    Portable rows drop the address block, so the host value is column 3 and the
    attempt counters follow the raw block plus five known flags.
    """
    from nasim_gnn.controls import observation_heuristic as shared

    names = [action["name"] for action in schema["actions"]]
    raw = 6 + len(schema["os"]) + len(schema["services"]) + len(schema["processes"])
    return shared(names, value_index=3, attempts_index=raw + 5)


def training_environment(config):
    if config.suite_file:
        return SuiteTrainingEnv(config)
    return GraphEnv(config.scenario, config.fully_obs, config.max_steps,
                    config.scenario_file, config.feature_mode, config.filter_actions)


def preserve_rng(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        state = np.random.get_state()
        try:
            return function(*args, **kwargs)
        finally:
            np.random.set_state(state)
    return wrapped


@preserve_rng
def evaluate_suite(policy, suite_file, split, episodes=2, max_steps=300,
                   seed_start=1_500_000_000, fully_obs=False, allow_final_test=False,
                   filter_actions=True):
    from nasim_gnn.experiment import evaluate
    if split.startswith("test_") and not allow_final_test:
        raise ValueError("Final test splits are reserved; explicitly release them only after freezing the protocol")
    suite = NetworkSuite(suite_file)
    if policy == "heuristic":
        policy = observation_heuristic(suite.data["public_schema"])
    networks, records = [], []
    for i, entry in enumerate(suite.data["splits"][split]):
        # Check both content hash and vocabulary before giving observations to the policy.
        check = suite.environment(entry, fully_obs, max_steps, filter_actions)
        check.close()
        result = evaluate(policy, suite.data["scenario"], fully_obs, max_steps, episodes,
                          seed_start + i * 10_000, scenario_file=str(suite.path.parent / entry["file"]),
                          expected_scenario_sha256=entry["sha256"], feature_mode="portable",
                          filter_actions=filter_actions)
        networks.append({"network_id": entry["id"], **{key: result[key] for key in
                         ("success_rate", "mean_return", "mean_length", "successes", "episodes")}})
        records.extend({"network_id": entry["id"], **row} for row in result["records"])
    if not records:
        raise ValueError("Empty evaluation split")
    return {"suite_sha256": suite.sha256, "split": split, "networks": networks,
            "episodes": len(records), "successes": sum(r["goal_reached"] for r in records),
            "success_rate": float(np.mean([r["goal_reached"] for r in records])),
            "mean_return": float(np.mean([r["return"] for r in records])),
            "mean_length": float(np.mean([r["length"] for r in records])), "records": records}


def validation_metrics(policy, config, env):
    from nasim_gnn.experiment import compact, evaluate
    if config.suite_file:
        result = evaluate_suite(policy, config.suite_file, "validation", config.eval_episodes,
                                config.max_steps, fully_obs=config.fully_obs,
                                filter_actions=config.filter_actions)
        if result["suite_sha256"] != env.scenario_sha256:
            raise ValueError("Suite changed during training")
        return compact(result)
    return compact(evaluate(policy, config.scenario, config.fully_obs, config.max_steps,
                            config.eval_episodes, seed_start=1_000_000_000 + config.seed * 10_000,
                            scenario_file=config.scenario_file,
                            expected_scenario_sha256=env.scenario_sha256,
                            feature_mode=config.feature_mode,
                            filter_actions=config.filter_actions))
