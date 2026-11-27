"""Masked recurrent PPO with GAE, chronological sequence batches, and TGN memory.

PPO: https://arxiv.org/abs/1707.06347. Updates use fresh rollouts only, with
truncated backpropagation through time. Stored behavior-memory states initialize
each sequence; padding has zero loss weight. Episode boundaries reset memory and
stop GAE recursion. Time limits bootstrap from the final pre-reset observation.
"""

from dataclasses import asdict
import json
from pathlib import Path
import platform
import time

import nasim
import numpy as np
import torch
from torch.distributions import Categorical

from nasim_gnn.agent import seed_everything
from nasim_gnn.env import GraphEnv
from nasim_gnn.temporal import TGNActorCritic, TGNPolicy, temporal_batch, temporal_forward
from nasim_gnn.tracking import TensorBoardLogger


def generalized_advantage(rewards, values, next_values, terminated, done, gamma, lam):
    """The two masks distinguish MDP termination from reset/time-limit boundaries."""
    advantage = torch.zeros_like(rewards)
    carry = torch.zeros((), device=rewards.device)
    for i in reversed(range(len(rewards))):
        delta = rewards[i] + gamma * (~terminated[i]).float() * next_values[i] - values[i]
        carry = delta + gamma * lam * (~done[i]).float() * carry
        advantage[i] = carry
    return advantage, advantage + values


def clipped_objective(log_prob, old_log_prob, advantage, clip_ratio):
    ratio = (log_prob - old_log_prob).exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantage)


class PPOAgent:
    def __init__(self, belief, config, scenario_sha256=None):
        self.config = config
        self.scenario_sha256 = scenario_sha256
        self.model_args = dict(
            node_dim=belief.node_dim, n_types=belief.n_types,
            targets=belief.targets.tolist(), types=belief.types.tolist(),
            discovered_idx=belief.feature_base + 2, hidden=config.hidden, layers=config.layers,
            attention_heads=config.attention_heads, time_dim=config.time_dim,
        )
        if config.backbone in ("mean", "gatv2"):
            from nasim_gnn.controls import ControlActorCritic
            self.model_args["backbone"] = config.backbone
            model = ControlActorCritic(**self.model_args)
            self.model_kind = "control_actor_critic"
        else:
            if config.backbone != "tgn":
                self.model_args["variant"] = config.backbone
            model = TGNActorCritic(**self.model_args)
            self.model_kind = "tgn_actor_critic"
        self.online = model.to(config.device)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.ppo_lr, eps=1e-5)
        self.rng = np.random.default_rng(config.seed)
        self.rollout = []
        self.updates = 0
        self.reset()

    def reset(self):
        self.memory = None
        self.history = []

    @torch.no_grad()
    def act(self, state):
        if self.memory is None:
            self.memory = self.online.initial_memory(1, state.x.shape[0])
        before = self.memory.clone()
        logits, value, self.memory = temporal_forward(self.online, temporal_batch([state], self.config.device), self.memory)
        distribution = Categorical(logits=logits)
        action = distribution.sample()
        self.history.append(state)
        return int(action.item()), float(distribution.log_prob(action).item()), float(value.item()), before

    @torch.no_grad()
    def peek_value(self, state):
        # Do not commit this update: the next act() will consume this event once.
        _, value, _ = temporal_forward(self.online, temporal_batch([state], self.config.device), self.memory)
        return float(value.item())

    @torch.no_grad()
    def refresh_memory(self):
        # A rollout update changes weights midway through a live episode. Rebuild
        # its memory under the new weights before collecting further experience.
        if self.history:
            self.memory = self.online.initial_memory(1, self.history[0].x.shape[0])
            for state in self.history:
                _, _, self.memory = temporal_forward(self.online, temporal_batch([state], self.config.device), self.memory)

    def learn(self):
        c = self.config
        if not self.rollout:
            return None
        data = self.rollout
        tensor = lambda name, dtype=torch.float32: torch.tensor(
            [row[name] for row in data], device=c.device, dtype=dtype
        )
        rewards = tensor("reward") * c.reward_scale
        old_values, next_values = tensor("value"), tensor("next_value")
        done, terminated = tensor("done", torch.bool), tensor("terminated", torch.bool)
        advantages, returns = generalized_advantage(
            rewards, old_values, next_values, terminated, done, c.gamma, c.gae_lambda
        )
        advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp(min=1e-8)
        old_logs, actions = tensor("log_prob"), tensor("action", torch.long)
        inputs = temporal_batch([row["state"] for row in data], c.device)
        # Sequences are contiguous, but may cross episode boundaries. A reset mask
        # is applied before the next observation, including inside each sequence.
        starts = list(range(0, len(data), c.sequence_length))
        per_batch = c.batch_size // c.sequence_length
        metrics = []
        early_stop = False
        for _ in range(c.ppo_epochs):
            self.rng.shuffle(starts)
            for offset in range(0, len(starts), per_batch):
                selected = starts[offset:offset + per_batch]
                nodes = inputs[0].shape[1]
                memory = torch.cat([torch.nn.functional.pad(data[i]["memory"],
                                    (0, 0, 0, nodes - data[i]["memory"].shape[1]))
                                    for i in selected], 0).to(c.device)
                base = torch.tensor(selected, device=c.device)
                log_probs, values, entropies, indices, valid_rows = [], [], [], [], []
                for t in range(c.sequence_length):
                    raw_index = base + t
                    valid = raw_index < len(data)
                    index = raw_index.clamp(max=len(data) - 1)
                    if t:
                        reset = done[(index - 1).clamp(min=0)] | ~valid
                        memory = memory * (~reset)[:, None, None]
                    logits, value, memory = temporal_forward(self.online, tuple(item[index] for item in inputs), memory)
                    distribution = Categorical(logits=logits)
                    log_probs.append(distribution.log_prob(actions[index]))
                    entropies.append(distribution.entropy())
                    values.append(value)
                    indices.append(index)
                    valid_rows.append(valid)
                valid = torch.stack(valid_rows)
                index = torch.stack(indices)[valid]
                log_prob = torch.stack(log_probs)[valid]
                value = torch.stack(values)[valid]
                entropy = torch.stack(entropies)[valid].mean()
                log_ratio = log_prob - old_logs[index]
                approx_kl = ((log_ratio.exp() - 1) - log_ratio).mean()
                if approx_kl.detach().item() > c.target_kl:
                    early_stop = True
                    break
                policy_loss = clipped_objective(log_prob, old_logs[index], advantages[index], c.clip_ratio).mean()
                clipped_value = old_values[index] + (value - old_values[index]).clamp(-c.clip_ratio, c.clip_ratio)
                value_loss = 0.5 * torch.maximum((value - returns[index]).square(),
                                                (clipped_value - returns[index]).square()).mean()
                loss = policy_loss + c.value_coef * value_loss - c.entropy_coef * entropy
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite PPO loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.online.parameters(), c.max_grad_norm)
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError("Nonfinite PPO gradient")
                self.optimizer.step()
                self.updates += 1
                metrics.append([loss.item(), policy_loss.item(), value_loss.item(),
                                entropy.item(), approx_kl.item()])
            if early_stop:
                break
        self.rollout = []
        self.refresh_memory()
        names = ("loss", "policy_loss", "value_loss", "entropy", "approx_kl")
        result = dict(zip(names, np.mean(metrics, axis=0).tolist())) if metrics else dict.fromkeys(names, 0.0)
        return {**result, "optimizer_updates": len(metrics), "kl_early_stop": early_stop}

    def save(self, path, step, validation):
        torch.save({"format_version": 2, "model_kind": self.model_kind,
                    "config": asdict(self.config), "model_args": self.model_args,
                    "model": self.online.state_dict(), "step": step, "validation": validation,
                    "scenario_sha256": self.scenario_sha256}, path)


def train_ppo(config, output, tensorboard=False):
    from nasim_gnn.experiment import compact, evaluate, write_json
    from nasim_gnn.suite import training_environment, validation_metrics

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Run directory must be empty: {output}")
    seed_everything(config.seed, config.threads)
    env = training_environment(config)
    agent = PPOAgent(env.belief, config, env.scenario_sha256)
    board = TensorBoardLogger(output, config, tensorboard)
    write_json(output / "config.json", asdict(config))
    write_json(output / "runtime.json", {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": str(torch.__version__), "numpy": str(np.__version__), "nasim": str(nasim.__version__),
        "backbone": config.backbone, "algorithm": config.algorithm,
        "trainable_parameters": sum(p.numel() for p in agent.online.parameters()),
        "scenario_sha256": env.scenario_sha256,
    })
    start = time.monotonic()
    best_score = (-1, -float("inf"))
    episode, total, length = 0, 0.0, 0
    state = env.reset(config.seed * 1_000_000)
    last_loss, validation = None, None
    with (output / "episodes.jsonl").open("w") as episode_log, \
         (output / "validation.jsonl").open("w") as validation_log, \
         (output / "optimization.jsonl").open("w") as optimization_log:
        try:
            for step in range(1, config.steps + 1):
                action, log_prob, value, memory = agent.act(state)
                next_state, reward, terminated, truncated = env.step(action)
                next_value = 0.0 if terminated else agent.peek_value(next_state)
                agent.rollout.append({"state": state, "action": action, "log_prob": log_prob,
                                      "value": value, "memory": memory, "reward": reward,
                                      "next_value": next_value, "terminated": terminated,
                                      "done": terminated or truncated})
                total += reward
                length += 1
                state = next_state
                if terminated or truncated:
                    row = {"step": step, "episode": episode, "return": total, "length": length,
                           "success": terminated, "loss": last_loss,
                           **({"network_id": env.current_entry["id"]} if config.suite_file else {})}
                    episode_log.write(json.dumps(row) + "\n")
                    episode_log.flush()
                    board.scalars("train", step, row)
                    episode += 1
                    state = env.reset(config.seed * 1_000_000 + episode)
                    agent.reset()
                    total, length = 0.0, 0
                validation_due = step % config.eval_every == 0 or step == config.steps
                if len(agent.rollout) >= config.rollout_steps or validation_due:
                    metrics = agent.learn()
                    last_loss = metrics["loss"]
                    optimization_log.write(json.dumps({"step": step, **metrics}) + "\n")
                    optimization_log.flush()
                    board.scalars("optimization", step, metrics)
                if validation_due:
                    # Validation gets separate memory; the live training episode is preserved.
                    validation = validation_metrics(TGNPolicy(agent.online, config.device), config, env)
                    score = (validation["success_rate"], validation["mean_return"])
                    if score > best_score:
                        best_score = score
                        agent.save(output / "best.pt", step, validation)
                    log = {"step": step, "loss": last_loss,
                           "elapsed_seconds": time.monotonic() - start, **validation}
                    validation_log.write(json.dumps(log) + "\n")
                    validation_log.flush()
                    board.scalars("validation", step, log)
                    print(f"{config.scenario} {config.backbone}+ppo step={step:>7} "
                          f"success={validation['success_rate']:.0%} return={validation['mean_return']:.2f} "
                          f"length={validation['mean_length']:.1f} elapsed={log['elapsed_seconds']:.0f}s", flush=True)
            agent.save(output / "last.pt", config.steps, validation)
        finally:
            env.close()
            board.close()
    summary = {"completed_steps": config.steps, "completed_episodes": episode,
               "elapsed_seconds": time.monotonic() - start, "optimizer_updates": agent.updates,
               "best_validation_success_rate": best_score[0], "best_validation_return": best_score[1]}
    write_json(output / "training_summary.json", summary)
    return summary
