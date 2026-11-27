"""Audit development records and report uncertainty across seeds and networks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from nasim_gnn.agent import seed_everything
from nasim_gnn.experiment import write_json
from nasim_gnn.suite import NetworkSuite, evaluate_suite


SPLITS = ("dev_iid", "dev_size", "dev_topology", "dev_probability")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_records(result, network_ids, episodes):
    records = result["records"]
    expected = {(network, 1_600_000_000 + i * 10_000 + repeat)
                for i, network in enumerate(network_ids) for repeat in range(episodes)}
    actual = {(row["network_id"], row["seed"]) for row in records}
    if actual != expected or len(records) != len(expected):
        raise ValueError("Evaluation records are incomplete or unmatched")
    means = [np.mean([row[key] for row in records]) for key in ("goal_reached", "length", "return")]
    if not np.allclose(means, [result[key] for key in ("success_rate", "mean_length", "mean_return")]):
        raise ValueError("Stored evaluation aggregates disagree with episodes")
    return np.array([[np.mean([row[key] for row in records if row["network_id"] == network])
                      for key in ("goal_reached", "length", "return")]
                     for network in network_ids])


def intervals(array, rng, iterations=4000):
    """Crossed seed/network resampling; episodes first averaged within a cell."""
    seeds, networks, _ = array.shape
    estimates = np.empty((iterations, 3))
    for i in range(iterations):
        rows = rng.integers(seeds, size=seeds)
        columns = rng.integers(networks, size=networks)
        estimates[i] = array[rows][:, columns].mean((0, 1))
    return np.quantile(estimates, [.025, .975], axis=0).T.tolist()


def differences(array, reference, rng, iterations=4000):
    """Pair test networks, independently resample each method's training seeds."""
    estimates = np.empty((iterations, 3))
    for i in range(iterations):
        columns = rng.integers(array.shape[1], size=array.shape[1])
        a = array[rng.integers(len(array), size=len(array))][:, columns]
        b = reference[rng.integers(len(reference), size=len(reference))][:, columns]
        estimates[i] = a.mean((0, 1)) - b.mean((0, 1))
    return {"mean": (array.mean((0, 1)) - reference.mean((0, 1))).tolist(),
            "ci95": np.quantile(estimates, [.025, .975], axis=0).T.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("runs/paper-development/manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/paper-development/summary.json"))
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    seed_everything(0)
    study = json.loads(args.study.read_text())
    suite = NetworkSuite(study["suite"])
    budgets = {entry["config"]["steps"] for entry in study["entries"]}
    if len(budgets) != 1:
        raise ValueError("Development training budgets do not match")
    budget = next(iter(budgets))
    if suite.sha256 != study["suite_sha256"]:
        raise ValueError("Suite manifest changed")
    for path, expected in study["source_sha256"].items():
        if sha(path) != expected:
            raise ValueError(f"Study source changed: {path}")
    controls = {}
    for name in ("random", "masked-random", "heuristic"):
        controls[name] = {}
        for split in SPLITS:
            path = args.study.parent / "controls" / f"{name}-{split}.json"
            if path.exists():
                result = json.loads(path.read_text())
            else:
                result = evaluate_suite(name, study["suite"], split, 3, max_steps=300,
                                        seed_start=1_600_000_000)
                path.parent.mkdir(exist_ok=True)
                write_json(path, result)
            controls[name][split] = result
            if result["suite_sha256"] != suite.sha256:
                raise ValueError("Control suite provenance mismatch")
            print(name, split, f"success={result['success_rate']:.1%}", flush=True)
    if args.controls_only:
        return
    methods = list(dict.fromkeys(entry["method"] for entry in study["entries"]))
    expected_seeds = [entry["seed"] for entry in study["entries"] if entry["method"] == methods[0]]
    arrays, rows, runtimes = {}, [], []
    for method in methods:
        entries = [entry for entry in study["entries"] if entry["method"] == method]
        by_split = {split: [] for split in SPLITS}
        seeds, steps, parameters, training_seconds, curves = [], [], [], [], []
        episode_details = {split: [] for split in SPLITS}
        for entry in entries:
            run = Path(entry["run"])
            summary = json.loads((run / "training_summary.json").read_text())
            if summary["completed_steps"] != entry["config"]["steps"]:
                raise ValueError("Incomplete training budget")
            if json.loads((run / "config.json").read_text()) != entry["config"]:
                raise ValueError("Configuration mismatch")
            checkpoint = torch.load(run / "best.pt", weights_only=True, map_location="cpu")
            last = torch.load(run / "last.pt", weights_only=True, map_location="cpu")
            validation = [json.loads(line) for line in (run / "validation.jsonl").read_text().splitlines()]
            chosen = max(validation, key=lambda row: (row["success_rate"], row["mean_return"]))
            expected_schedule = list(range(10_000, entry["config"]["steps"], 10_000)) + [entry["config"]["steps"]]
            if [row["step"] for row in validation] != expected_schedule:
                raise ValueError("Unexpected validation schedule")
            if checkpoint["step"] != chosen["step"] or last["step"] != summary["completed_steps"]:
                raise ValueError("Checkpoint selection or completion mismatch")
            if (checkpoint["config"] != entry["config"] or checkpoint["scenario_sha256"] != suite.sha256
                    or last["config"] != entry["config"] or last["scenario_sha256"] != suite.sha256):
                raise ValueError("Checkpoint provenance mismatch")
            for metric in ("success_rate", "mean_return", "mean_length"):
                if checkpoint["validation"][metric] != chosen[metric]:
                    raise ValueError("Selected checkpoint validation mismatch")
            runtime = json.loads((run / "runtime.json").read_text())
            runtimes.append({key: runtime[key] for key in ("python", "torch", "numpy", "nasim", "platform")})
            seeds.append(entry["seed"])
            steps.append(checkpoint["step"])
            parameters.append(runtime["trainable_parameters"])
            training_seconds.append(summary["elapsed_seconds"])
            curves.append([row["success_rate"] for row in validation])
            for split in SPLITS:
                result = json.loads((run / f"{split}.json").read_text())
                if result["checkpoint_sha256"] != sha(run / "best.pt") or result["suite_sha256"] != suite.sha256:
                    raise ValueError("Evaluation provenance mismatch")
                ids = [entry["id"] for entry in suite.data["splits"][split]]
                by_split[split].append(checked_records(result, ids, 3))
                episode_details[split].extend(result["records"])
        if seeds != list(dict.fromkeys(seeds)):
            raise ValueError("Repeated training seed")
        if seeds != expected_seeds:
            raise ValueError("Methods do not have matching training seeds")
        arrays[method] = {split: np.stack(data) for split, data in by_split.items()}
        rows.append({"method": method, "label": entries[0]["label"], "seeds": seeds,
                     "selected_steps": steps, "parameters": parameters,
                     "training_seconds": training_seconds,
                     "validation_success": {"steps": expected_schedule,
                                            "per_seed": curves,
                                            "mean": np.mean(curves, axis=0).tolist()},
                     "success_conditional_actions": {
                         split: (float(np.mean([r["length"] for r in records if r["goal_reached"]]))
                                 if any(r["goal_reached"] for r in records) else None)
                         for split, records in episode_details.items()},
                     "success_by_action_budget": {
                         split: {str(budget): float(np.mean([r["goal_reached"] and r["length"] <= budget
                                                            for r in records]))
                                 for budget in (50, 100, 150, 200, 300)}
                         for split, records in episode_details.items()},
                     "conditions": {}})
    if any(runtime != runtimes[0] for runtime in runtimes):
        raise ValueError("Runtime versions do not match")
    rng = np.random.default_rng(20260913)
    for row in rows:
        for split in SPLITS:
            array = arrays[row["method"]][split]
            row["conditions"][split] = {"mean": array.mean((0, 1)).tolist(),
                                        "ci95": intervals(array, rng),
                                        "per_seed": array.mean(1).tolist(),
                                        "difference_vs_mean_dqn": (differences(array, arrays["mean-dqn"][split], rng)
                                            if row["method"] != "mean-dqn" else
                                            {"mean": [0., 0., 0.], "ci95": [[0., 0.]] * 3})}
    contrasts = []
    for method, reference, question in (
        ("mean-dqn", "set-dqn", "Mean message passing with DQN fixed"),
        ("gatv2-dqn", "set-dqn", "GATv2 message passing with DQN fixed"),
        ("gatv2-ppo", "set-ppo", "GATv2 message passing with PPO fixed"),
        ("gatv2-dqn", "gatv2-ppo", "DQN versus PPO with static GATv2 fixed"),
        ("tgn-ppo", "tgn-no-memory-ppo", "Persistent learned memory in the TGN adaptation"),
        ("tgn-ppo", "gru-ppo", "Graph components in the temporal adaptation"),
    ):
        contrasts.append({"method": method, "reference": reference, "question": question,
                          "conditions": {split: differences(arrays[method][split], arrays[reference][split], rng)
                                         for split in SPLITS}})
    control_rows = []
    for name, results in controls.items():
        row = {"method": name, "conditions": {}}
        for split, result in results.items():
            ids = [entry["id"] for entry in suite.data["splits"][split]]
            array = checked_records(result, ids, 3)[None]
            row["conditions"][split] = {"mean": array.mean((0, 1)).tolist(), "ci95": intervals(array, rng)}
        control_rows.append(row)
    report = {"status": "development results; final test networks not evaluated",
              "study_manifest": str(args.study), "study_sha256": sha(args.study),
              "analysis_source_sha256": sha(__file__),
              "suite_sha256": suite.sha256, "runtime": runtimes[0],
              "metric_order": ["success_rate", "mean_length", "mean_return"],
              "uncertainty": "95% percentile bootstrap, 4000 replicates; independently resampled training-seed and network axes; three episodes averaged per cell; paired network differences, independent method seed resampling",
              "budget": budget, "methods": rows, "controls": control_rows, "contrasts": contrasts}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output.with_suffix(".json"), report)


if __name__ == "__main__":
    main()
