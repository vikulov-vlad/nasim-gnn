"""Uniform replay, Double DQN, target network, and portable inference checkpoints."""

from dataclasses import asdict, dataclass
import copy
import random

import numpy as np
import torch
from torch.nn import functional as F

from nasim_gnn.model import GraphQNetwork, q_batch


@dataclass
class Config:
    scenario: str = "tiny"
    scenario_file: str = ""
    suite_file: str = ""
    feature_mode: str = "address"
    seed: int = 0
    fully_obs: bool = False
    filter_actions: bool = True
    steps: int = 30_000
    max_steps: int = 200
    hidden: int = 64
    layers: int = 2
    backbone: str = "mean"
    algorithm: str = "dqn"
    attention_heads: int = 4
    lr: float = 0.001
    gamma: float = 0.99
    reward_scale: float = 0.01
    batch_size: int = 64
    replay_size: int = 50_000
    warmup: int = 500
    train_every: int = 4
    target_every: int = 250
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_fraction: float = 0.6
    eval_every: int = 5_000
    eval_episodes: int = 30
    device: str = "cpu"
    threads: int = 1
    ppo_lr: float = 0.0003
    rollout_steps: int = 256
    ppo_epochs: int = 4
    sequence_length: int = 16
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    time_dim: int = 16

    def __post_init__(self):
        for key in ("steps", "max_steps", "hidden", "batch_size", "replay_size", "train_every",
                    "target_every", "eval_every", "eval_episodes", "threads"):
            if getattr(self, key) < 1:
                raise ValueError(f"{key} must be positive")
        if self.layers < 0 or self.warmup < 0:
            raise ValueError("layers and warmup must be nonnegative")
        if self.feature_mode not in ("address", "portable"):
            raise ValueError("feature_mode must be address or portable")
        if self.suite_file and (self.feature_mode != "portable" or self.scenario_file):
            raise ValueError("A suite requires portable features and no individual scenario_file")
        if self.backbone not in ("mean", "gatv2", "nbfnet", "tgn", "gru", "tgn-no-memory"):
            raise ValueError("Unknown backbone")
        if self.algorithm not in ("dqn", "ppo"):
            raise ValueError("algorithm must be dqn or ppo")
        if self.backbone in ("tgn", "gru", "tgn-no-memory") and self.algorithm != "ppo":
            raise ValueError("Temporal baselines require PPO")
        if self.backbone == "nbfnet" and self.algorithm != "dqn":
            raise ValueError("NBFNet currently requires DQN")
        if self.backbone in ("nbfnet", "tgn") and self.layers < 1:
            raise ValueError("NBFNet and TGN require at least one graph layer")
        if self.attention_heads < 1:
            raise ValueError("attention_heads must be positive")
        if self.backbone in ("gatv2", "tgn", "tgn-no-memory") and self.hidden % self.attention_heads:
            raise ValueError("Attention hidden must be divisible by attention_heads")
        if self.replay_size < self.batch_size:
            raise ValueError("replay_size must be at least batch_size")
        if self.warmup > self.replay_size:
            raise ValueError("warmup cannot exceed replay_size")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("epsilon must satisfy 0 <= end <= start <= 1")
        if not 0 < self.epsilon_fraction <= 1 or not 0 <= self.gamma <= 1:
            raise ValueError("Invalid epsilon_fraction or gamma")
        if self.lr <= 0 or self.reward_scale <= 0:
            raise ValueError("lr and reward_scale must be positive")
        if self.algorithm == "ppo":
            for key in ("rollout_steps", "ppo_epochs", "sequence_length", "time_dim"):
                if getattr(self, key) < 1:
                    raise ValueError(f"{key} must be positive")
            if self.batch_size < self.sequence_length or self.batch_size % self.sequence_length:
                raise ValueError("PPO batch_size must be a multiple of sequence_length")
            if not 0 <= self.gae_lambda <= 1 or not 0 < self.clip_ratio < 1:
                raise ValueError("Invalid GAE lambda or PPO clip ratio")
            if min(self.ppo_lr, self.max_grad_norm, self.target_kl) <= 0:
                raise ValueError("PPO learning rate, gradient limit, and KL limit must be positive")
            if min(self.entropy_coef, self.value_coef) < 0:
                raise ValueError("PPO loss coefficients must be nonnegative")


def seed_everything(seed, threads=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)


def bootstrap_target(rewards, terminated, next_q, gamma):
    # Time-limit truncations bootstrap; only actual goals terminate the MDP.
    return rewards + gamma * (~terminated).float() * next_q


class DQNAgent:
    def __init__(self, belief, config, scenario_sha256=None):
        self.config = config
        self.scenario_sha256 = scenario_sha256
        self.model_args = dict(
            node_dim=belief.node_dim, n_types=belief.n_types,
            targets=belief.targets.tolist(), types=belief.types.tolist(),
            discovered_idx=belief.feature_base + 2, hidden=config.hidden, layers=config.layers,
            backbone=config.backbone, attention_heads=config.attention_heads,
        )
        self.online = GraphQNetwork(**self.model_args).to(config.device)
        self.target = copy.deepcopy(self.online).eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.lr)
        self.replay = ReplayBuffer(config.replay_size)
        self.rng = np.random.default_rng(config.seed)
        self.sample_rng = random.Random(config.seed)
        self.updates = 0

    @torch.no_grad()
    def act(self, state, epsilon=0.0):
        if epsilon > 0 and self.rng.random() < epsilon:
            return int(self.rng.choice(np.flatnonzero(state.mask)))
        inputs = q_batch([state], self.config.device)
        mask = inputs[2]
        q = self.online(*inputs)
        return int(q.masked_fill(~mask, -torch.inf).argmax(1).item())

    def learn(self):
        c = self.config
        if len(self.replay) < max(c.warmup, c.batch_size):
            return None
        batch = self.sample_rng.sample(self.replay.items, c.batch_size)
        states, actions, rewards, next_states, terminated = zip(*batch)
        inputs = q_batch(states, c.device)
        next_inputs = q_batch(next_states, c.device)
        nm = next_inputs[2]
        actions = torch.as_tensor(actions, device=c.device, dtype=torch.long)
        rewards = torch.as_tensor(rewards, device=c.device, dtype=torch.float32) * c.reward_scale
        terminated = torch.as_tensor(terminated, device=c.device, dtype=torch.bool)
        q = self.online(*inputs).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            best = self.online(*next_inputs).masked_fill(~nm, -torch.inf).argmax(1)
            nq = self.target(*next_inputs).gather(1, best[:, None]).squeeze(1)
            target = bootstrap_target(rewards, terminated, nq, c.gamma)
        loss = F.smooth_l1_loss(q, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), 10)
        self.optimizer.step()
        self.updates += 1
        if self.updates % c.target_every == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self, path, step, validation):
        torch.save({
            "format_version": 1,
            "config": asdict(self.config),
            "model_args": self.model_args,
            "model": self.online.state_dict(),
            "step": step,
            "validation": validation,
            "scenario_sha256": self.scenario_sha256,
        }, path)


class ReplayBuffer:
    """A list-backed ring supports uniform random sampling on Python 3.10+."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.items = []
        self.position = 0

    def append(self, transition):
        if len(self.items) < self.capacity:
            self.items.append(transition)
        else:
            self.items[self.position] = transition
        self.position = (self.position + 1) % self.capacity

    def __len__(self):
        return len(self.items)


def load_policy(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["format_version"] == 2 and checkpoint.get("model_kind") in ("tgn_actor_critic", "control_actor_critic"):
        from nasim_gnn.temporal import TGNActorCritic, TGNPolicy
        from nasim_gnn.controls import ControlActorCritic

        cls = TGNActorCritic if checkpoint["model_kind"] == "tgn_actor_critic" else ControlActorCritic
        model = cls(**checkpoint["model_args"]).to(device).eval()
        model.load_state_dict(checkpoint["model"])
        return TGNPolicy(model, device), checkpoint
    if checkpoint["format_version"] != 1:
        raise ValueError("Unsupported checkpoint format")
    model = GraphQNetwork(**checkpoint["model_args"]).to(device).eval()
    model.load_state_dict(checkpoint["model"])

    @torch.no_grad()
    def policy(state):
        inputs = q_batch([state], device)
        return int(model(*inputs).masked_fill(~inputs[2], -torch.inf).argmax(1).item())

    return policy, checkpoint
