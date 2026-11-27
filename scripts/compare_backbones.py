"""Compare completed mean/GATv2 runs with matching budgets and fresh evaluation seeds."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter

import numpy as np
import torch

from nasim_gnn.agent import Config, load_policy, seed_everything
from nasim_gnn.env import GraphEnv
from nasim_gnn.experiment import compact, evaluate, write_json
from nasim_gnn.model import GraphQNetwork, as_batch


def config_signature(config):
    return {key: value for key, value in asdict(Config(**config)).items()
            if key not in ("seed", "backbone", "attention_heads")}


def learning_metrics(log):
    passed = [r["success_rate"] >= 0.95 for r in log]
    first = next((r["step"] for r, good in zip(log, passed) if good), None)
    sustained = next((r["step"] for i, r in enumerate(log) if all(passed[i:])), None)
    return {"first_validation_95_step": first,
            "sustained_validation_95_step": sustained,
            "mean_validation_success": mean(r["success_rate"] for r in log),
            "last_validation_success": log[-1]["success_rate"]}


@torch.no_grad()
def forward_timing(model, inputs):
    for _ in range(20):
        model(*inputs)
    timings = []
    for _ in range(5):
        start = perf_counter()
        for _ in range(200):
            model(*inputs)
        timings.append((perf_counter() - start) / 200 * 1e6)
    return {"median_us": median(timings), "repeats_us": timings}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mean-runs", nargs="+", type=Path, required=True)
    parser.add_argument("--gatv2-runs", nargs="+", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=2_300_000_000)
    parser.add_argument("--random-baselines", action="store_true",
                        help="Evaluate random policies on the same final seeds and network")
    parser.add_argument("--output", type=Path, default=Path("runs/gatv2-comparison.json"))
    args = parser.parse_args()
    seed_everything(0, threads=1)
    configs = []
    runs = [(kind, path) for kind in ("mean", "gatv2") for path in getattr(args, f"{kind}_runs")]
    for kind, path in runs:
        config = json.loads((path / "config.json").read_text())
        if config.get("backbone", "mean") != kind:
            raise ValueError(f"Wrong backbone in {path}")
        configs.append(config)
    signature = config_signature(configs[0])
    if any(config_signature(c) != signature for c in configs):
        raise ValueError("Training/evaluation settings must match except backbone, heads, and seed")
    seed_sets = [{c["seed"] for (kind, _), c in zip(runs, configs) if kind == name}
                 for name in ("mean", "gatv2")]
    if seed_sets[0] != seed_sets[1] or len(runs) != 2 * len(seed_sets[0]):
        raise ValueError("Provide exactly one run per backbone for each matching training seed")
    heads = {c.get("attention_heads", 4) for (kind, _), c in zip(runs, configs) if kind == "gatv2"}
    if len(heads) != 1:
        raise ValueError("Use a single attention head configuration")
    runtimes = [json.loads((path / "runtime.json").read_text()) for _, path in runs]
    for key in ("python", "torch", "numpy", "nasim"):
        if len({r[key] for r in runtimes}) != 1:
            raise ValueError(f"Runtime versions differ: {key}")
    if len({r.get("scenario_sha256") for r in runtimes}) != 1:
        raise ValueError("Training runs used different scenario snapshots")
    # A shared observation-derived graph with edges, collected independently of either policy.
    # The same input is used for both forward timings, on one CPU thread after training.
    env = GraphEnv(signature["scenario"], signature["fully_obs"], signature["max_steps"],
                   signature["scenario_file"])
    network = {"hosts": env.belief.n_hosts, "actions": len(env.belief.actions),
               "node_features": env.belief.node_dim, "scenario_sha256": env.scenario_sha256}
    try:
        state = env.reset(900_000_000)
        common_state = state
        rng = np.random.default_rng(0)
        for _ in range(200):
            action = int(rng.choice(np.flatnonzero(state.mask)))
            state, _, terminal, truncated = env.step(action)
            if state.edges.sum() > common_state.edges.sum():
                common_state = state
            if terminal or truncated:
                break
    finally:
        env.close()
    inputs = as_batch([common_state])
    rows = []
    for (kind, path), config, runtime in zip(runs, configs, runtimes):
        completed = json.loads((path / "training_summary.json").read_text())
        if completed["completed_steps"] != signature["steps"]:
            raise ValueError(f"Incomplete training run: {path}")
        policy, checkpoint = load_policy(path / "best.pt")
        if asdict(Config(**checkpoint["config"])) != asdict(Config(**config)):
            raise ValueError(f"Checkpoint and run configurations differ: {path}")
        if runtime.get("scenario_sha256") != checkpoint.get("scenario_sha256"):
            raise ValueError("Checkpoint and training scenario fingerprints differ")
        log = [json.loads(line) for line in (path / "validation.jsonl").read_text().splitlines()]
        chosen = max(log, key=lambda r: (r["success_rate"], r["mean_return"]))
        if chosen["step"] != checkpoint["step"]:
            raise ValueError(f"Checkpoint does not match validation selection: {path}")
        result = evaluate(policy, signature["scenario"], signature["fully_obs"],
                          signature["max_steps"], args.episodes, args.seed_start, trace=True,
                          scenario_file=signature["scenario_file"],
                          expected_scenario_sha256=checkpoint.get("scenario_sha256"))
        write_json(path / "comparison-evaluation.json", result)
        model = GraphQNetwork(**checkpoint["model_args"]).eval()
        model.load_state_dict(checkpoint["model"])
        row = {"backbone": kind, "seed": config["seed"], "run": str(path),
               "checkpoint_step": checkpoint["step"], "evaluation": compact(result),
               "parameters": sum(p.numel() for p in model.parameters()),
               "training_seconds": completed["elapsed_seconds"],
               "forward_timing": forward_timing(model, inputs),
               "learning": learning_metrics(log)}
        rows.append(row)
        print(f"{kind} seed={config['seed']} success={result['success_rate']:.0%} "
              f"return={result['mean_return']:.2f} actions={result['mean_length']:.2f}", flush=True)
    aggregates = []
    for kind in ("mean", "gatv2"):
        group = [r for r in rows if r["backbone"] == kind]
        returns = [r["evaluation"]["mean_return"] for r in group]
        aggregates.append({"backbone": kind, "training_seeds": len(group),
                           "success_rate": mean(r["evaluation"]["success_rate"] for r in group),
                           "mean_return": mean(returns),
                           "sd_seed_mean_return": stdev(returns) if len(returns) > 1 else 0.0,
                           "mean_length": mean(r["evaluation"]["mean_length"] for r in group),
                           "parameters": group[0]["parameters"],
                           "mean_training_seconds": mean(r["training_seconds"] for r in group),
                           "median_forward_us": median(r["forward_timing"]["median_us"] for r in group),
                           "mean_validation_success": mean(r["learning"]["mean_validation_success"]
                                                           for r in group)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    baselines = {}
    if args.random_baselines:
        for name in ("masked-random", "random"):
            result = evaluate(name, signature["scenario"], signature["fully_obs"],
                              signature["max_steps"], args.episodes, args.seed_start, trace=True,
                              scenario_file=signature["scenario_file"],
                              expected_scenario_sha256=network["scenario_sha256"])
            baselines[name] = compact(result)
            write_json(args.output.with_name(f"{args.output.stem}-{name}.json"), result)
            print(f"{name} success={result['success_rate']:.0%} "
                  f"return={result['mean_return']:.2f} actions={result['mean_length']:.2f}", flush=True)
    data = {"protocol": signature, "network": network, "evaluation_episodes_per_seed": args.episodes,
            "evaluation_seed_start": args.seed_start, "rows": rows, "summary": aggregates,
            "random_baselines": baselines}
    write_json(args.output.with_suffix(".json"), data)


if __name__ == "__main__":
    main()
