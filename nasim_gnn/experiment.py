"""Training and held-out evaluation; all reported rewards are unscaled NASim rewards."""

from dataclasses import asdict
import json
from pathlib import Path
import platform
import time

import nasim
import numpy as np
import torch

from nasim_gnn.agent import DQNAgent, load_policy, seed_everything
from nasim_gnn.env import GraphEnv
from nasim_gnn.stats import wilson_interval
from nasim_gnn.tracking import TensorBoardLogger


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


CONTROL_POLICIES = ("random", "masked-random", "heuristic")


def evaluate(policy, scenario, fully_obs=False, max_steps=200, episodes=100,
             seed_start=2_000_000_000, trace=False, scenario_file="", expected_scenario_sha256=None,
             feature_mode="address", filter_actions=True):
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if isinstance(policy, str) and policy not in CONTROL_POLICIES:
        raise ValueError(f"Unknown control policy: {policy}")
    # Validation must not change the training environment's stochastic stream.
    rng_state = np.random.get_state()
    env = None
    records = []
    try:
        env = GraphEnv(scenario, fully_obs, max_steps, scenario_file, feature_mode, filter_actions)
        if expected_scenario_sha256 is not None and env.scenario_sha256 != expected_scenario_sha256:
            raise ValueError("Scenario snapshot changed since training (SHA256 mismatch)")
        if policy == "heuristic":
            from nasim_gnn.controls import heuristic_policy

            # Built from public schema offsets only; it receives GraphState objects.
            policy = heuristic_policy(env.belief)
        for episode in range(episodes):
            seed = seed_start + episode
            state = env.reset(seed)
            if hasattr(policy, "reset"):
                policy.reset()
            policy_rng = np.random.default_rng(seed)
            total = 0.0
            steps = []
            for length in range(1, max_steps + 1):
                if policy == "random":
                    action = int(policy_rng.integers(len(state.mask)))
                elif policy == "masked-random":
                    action = int(policy_rng.choice(np.flatnonzero(state.mask)))
                else:
                    action = int(policy(state))
                state, reward, terminated, truncated = env.step(action)
                total += reward
                if trace and episode == 0:
                    steps.append({"step": length, "action_id": action,
                                  "action": str(env.belief.actions[action]), "reward": reward,
                                  "success": bool(state.x[0, -4])})
                if terminated or truncated:
                    break
            record = {"seed": seed, "return": total, "length": length,
                      "goal_reached": terminated}
            if steps:
                record["trace"] = steps
            records.append(record)
    finally:
        if env is not None:
            env.close()
        np.random.set_state(rng_state)
    successes = sum(r["goal_reached"] for r in records)
    p = successes / episodes
    return {
        "scenario": scenario, "fully_obs": fully_obs, "max_steps": max_steps,
        "filter_actions": filter_actions, "scenario_sha256": env.scenario_sha256,
        "episodes": episodes, "seed_start": seed_start,
        "successes": successes, "success_rate": p,
        # Wilson interval is informative even when all evaluation episodes succeed.
        "success_rate_wilson95": wilson_interval(successes, episodes),
        "mean_return": float(np.mean([r["return"] for r in records])),
        "std_return": float(np.std([r["return"] for r in records])),
        "mean_length": float(np.mean([r["length"] for r in records])),
        "records": records,
    }


def compact(metrics):
    return {key: value for key, value in metrics.items() if key != "records"}


def train(config, output, tensorboard=False):
    """tensorboard is a logging choice, not part of Config, so it never alters config.json."""
    from nasim_gnn.suite import training_environment, validation_metrics
    if config.algorithm == "ppo":
        from nasim_gnn.ppo import train_ppo

        return train_ppo(config, output, tensorboard)
    output = Path(output)
    # Avoid accidentally replacing an expensive run or mixing its logs.
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Run directory must be empty: {output}")
    seed_everything(config.seed, config.threads)
    env = training_environment(config)
    agent = DQNAgent(env.belief, config, scenario_sha256=env.scenario_sha256)
    board = TensorBoardLogger(output, config, tensorboard)
    write_json(output / "config.json", asdict(config))
    write_json(output / "runtime.json", {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": str(torch.__version__), "numpy": str(np.__version__),
        "nasim": str(nasim.__version__),
        "backbone": config.backbone,
        "trainable_parameters": sum(p.numel() for p in agent.online.parameters()),
        "scenario_sha256": env.scenario_sha256,
    })
    start = time.monotonic()
    best_score = (-1, -float("inf"))
    episode = 0
    state = env.reset(config.seed * 1_000_000 + episode)
    total = 0.0
    length = 0
    last_loss = None
    validation = None
    with (output / "episodes.jsonl").open("w") as episode_log, \
         (output / "validation.jsonl").open("w") as validation_log:
        try:
            for step in range(1, config.steps + 1):
                fraction = min(1.0, step / (config.steps * config.epsilon_fraction))
                epsilon = config.epsilon_start + fraction * (config.epsilon_end - config.epsilon_start)
                action = agent.act(state, epsilon)
                next_state, reward, terminated, truncated = env.step(action)
                agent.replay.append((state, action, reward, next_state, terminated))
                if step % config.train_every == 0:
                    last_loss = agent.learn()
                total += reward
                length += 1
                state = next_state
                if terminated or truncated:
                    row = {"step": step, "episode": episode, "return": total, "length": length,
                           "success": terminated, "epsilon": epsilon, "loss": last_loss,
                           **({"network_id": env.current_entry["id"]} if config.suite_file else {})}
                    episode_log.write(json.dumps(row) + "\n")
                    episode_log.flush()
                    board.scalars("train", step, row)
                    episode += 1
                    state = env.reset(config.seed * 1_000_000 + episode)
                    total, length = 0.0, 0
                if step % config.eval_every == 0 or step == config.steps:
                    validation = validation_metrics(agent.act, config, env)
                    score = (validation["success_rate"], validation["mean_return"])
                    if score > best_score:
                        best_score = score
                        agent.save(output / "best.pt", step, validation)
                    log = {"step": step, "epsilon": epsilon, "loss": last_loss,
                           "elapsed_seconds": time.monotonic() - start, **validation}
                    validation_log.write(json.dumps(log) + "\n")
                    validation_log.flush()
                    board.scalars("validation", step, log)
                    print(f"{config.scenario} step={step:>7} "
                          f"success={validation['success_rate']:.0%} "
                          f"return={validation['mean_return']:.2f} "
                          f"length={validation['mean_length']:.1f} "
                          f"elapsed={log['elapsed_seconds']:.0f}s", flush=True)
            agent.save(output / "last.pt", config.steps, validation)
        finally:
            env.close()
            board.close()
    summary = {"completed_steps": config.steps, "completed_episodes": episode,
               "elapsed_seconds": time.monotonic() - start,
               "best_validation_success_rate": best_score[0],
               "best_validation_return": best_score[1]}
    write_json(output / "training_summary.json", summary)
    return summary


def benchmark(checkpoint_path, output, episodes=100, seed_start=2_000_000_000, device="cpu"):
    policy, checkpoint = load_policy(checkpoint_path, device)
    c = checkpoint["config"]
    if c.get("suite_file"):
        raise ValueError("Use scripts/evaluate_suite.py for a suite checkpoint")
    results = {}
    for name, candidate in (("gnn", policy), ("masked-random", "masked-random"), ("random", "random")):
        result = evaluate(candidate, c["scenario"], c["fully_obs"], c["max_steps"],
                          episodes, seed_start, trace=True, scenario_file=c.get("scenario_file", ""),
                          expected_scenario_sha256=checkpoint.get("scenario_sha256"),
                          feature_mode=c.get("feature_mode", "address"),
                          filter_actions=c.get("filter_actions", True))
        results[name] = result
        print(f"{name:14} success={result['success_rate']:.0%} "
              f"return={result['mean_return']:.2f} length={result['mean_length']:.2f}", flush=True)
    report = {"checkpoint": str(Path(checkpoint_path).resolve()),
              "checkpoint_step": checkpoint["step"], "training_seed": c["seed"],
              "backbone": c.get("backbone", "mean"),
              "results": results}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return report
