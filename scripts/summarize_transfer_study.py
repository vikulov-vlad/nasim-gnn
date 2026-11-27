"""Audit the transfer study of amendment 4 and report test-split results with seed/network uncertainty.

Reuses the record checks and the crossed seed/network bootstrap of the
development summary. The reserved test splits are the primary result; the
development splits are reported beside them for continuity with the pilot.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from nasim_gnn.agent import seed_everything
from nasim_gnn.experiment import write_json
from nasim_gnn.scenario import snapshot_sha256
from nasim_gnn.suite import NetworkSuite, evaluate_suite
from scripts.summarize_paper_development import checked_records, differences, intervals

CONDITIONS = {"iid": "Unseen 10–30 hosts", "size": "Unseen 40 hosts",
              "topology": "Chain/bottleneck shift", "probability": "Half exploit probability"}
CONTRASTS = (
    ("mean-dqn", "set-dqn", "Mean message passing with DQN fixed"),
    ("gatv2-dqn", "set-dqn", "GATv2 message passing with DQN fixed"),
    ("nbfnet-dqn", "set-dqn", "NBFNet path representations with DQN fixed"),
    ("nbfnet-dqn", "mean-dqn", "NBFNet versus mean message passing with DQN fixed"),
    ("gatv2-ppo", "set-ppo", "GATv2 message passing with PPO fixed"),
    ("tgn-ppo", "set-ppo", "TGN adaptation versus host-set MLP with PPO fixed"),
    ("tgn-ppo", "gatv2-ppo", "TGN memory and time encoding versus static GATv2 with PPO fixed"),
    ("tgn-ppo", "tgn-no-memory-ppo", "Persistent learned memory in the TGN adaptation"),
    ("tgn-ppo", "gru-ppo", "Graph components in the temporal adaptation"),
    ("gatv2-dqn", "gatv2-ppo", "DQN versus PPO with static GATv2 fixed"),
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_controls(study, suite, splits, episodes, directory):
    controls = {}
    for name in ("random", "masked-random", "heuristic"):
        controls[name] = {}
        for split in splits:
            path = directory / f"{name}-{split}.json"
            if path.exists():
                result = json.loads(path.read_text())
            elif study.get("final_test_released"):
                raise FileNotFoundError(f"Missing archived control evaluation: {path}")
            else:
                result = evaluate_suite(name, study["suite"], split, episodes[split], max_steps=300,
                                        seed_start=1_600_000_000, allow_final_test=split.startswith("test_"))
                path.parent.mkdir(exist_ok=True)
                write_json(path, result)
            if result["suite_sha256"] != suite.sha256:
                raise ValueError("Control suite provenance mismatch")
            controls[name][split] = result
            print(name, split, f"success={result['success_rate']:.1%} actions={result['mean_length']:.1f}", flush=True)
    return controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("runs/paper-transfer/manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/paper-transfer/summary.json"))
    args = parser.parse_args()
    seed_everything(0)
    study = json.loads(args.study.read_text())
    suite = NetworkSuite(study["suite"])
    if suite.sha256 != study["suite_sha256"]:
        raise ValueError("Suite manifest changed")
    for path, expected in study["source_sha256"].items():
        if snapshot_sha256(Path(path.replace("\\", "/")).read_bytes()) != expected:
            raise ValueError(f"Study source changed: {path}")
    budgets = {entry["config"]["steps"] for entry in study["entries"]}
    if len(budgets) != 1:
        raise ValueError("Training budgets do not match")
    budget = next(iter(budgets))
    dev_splits = tuple(f"dev_{c}" for c in CONDITIONS)
    test_splits = tuple(f"test_{c}" for c in CONDITIONS) if study.get("final_test_released") else ()
    splits = dev_splits + test_splits
    episodes = {**{s: study["dev_episodes_per_network"] for s in dev_splits},
                **{s: study["test_episodes_per_network"] for s in test_splits}}
    controls = load_controls(study, suite, splits, episodes, args.study.parent / "controls")

    methods = list(dict.fromkeys(entry["method"] for entry in study["entries"]))
    expected_seeds = [entry["seed"] for entry in study["entries"] if entry["method"] == methods[0]]
    expected_schedule = list(range(10_000, budget, 10_000)) + [budget]
    arrays, rows, runtimes = {}, [], []
    for method in methods:
        entries = [entry for entry in study["entries"] if entry["method"] == method]
        by_split = {split: [] for split in splits}
        seeds, steps, parameters, training_seconds, curves = [], [], [], [], []
        episode_details = {split: [] for split in splits}
        for entry in entries:
            run = Path(entry["run"].replace("\\", "/"))
            summary = json.loads((run / "training_summary.json").read_text())
            if summary["completed_steps"] != entry["config"]["steps"]:
                raise ValueError("Incomplete training budget")
            if json.loads((run / "config.json").read_text()) != entry["config"]:
                raise ValueError("Configuration mismatch")
            checkpoint = torch.load(run / "best.pt", weights_only=True, map_location="cpu")
            last = torch.load(run / "last.pt", weights_only=True, map_location="cpu")
            validation = [json.loads(line) for line in (run / "validation.jsonl").read_text().splitlines()]
            chosen = max(validation, key=lambda row: (row["success_rate"], row["mean_return"]))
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
            for split in splits:
                result = json.loads((run / f"{split}.json").read_text())
                if result["checkpoint_sha256"] != sha(run / "best.pt") or result["suite_sha256"] != suite.sha256:
                    raise ValueError("Evaluation provenance mismatch")
                ids = [network["id"] for network in suite.data["splits"][split]]
                by_split[split].append(checked_records(result, ids, episodes[split]))
                episode_details[split].extend(result["records"])
        if seeds != list(dict.fromkeys(seeds)) or seeds != expected_seeds:
            raise ValueError("Methods do not have matching, unique training seeds")
        arrays[method] = {split: np.stack(data) for split, data in by_split.items()}
        rows.append({"method": method, "label": entries[0]["label"], "seeds": seeds,
                     "selected_steps": steps, "parameters": parameters, "training_seconds": training_seconds,
                     "validation_success": {"steps": expected_schedule, "per_seed": curves,
                                            "mean": np.mean(curves, axis=0).tolist()},
                     "success_conditional_actions": {
                         split: (float(np.mean([r["length"] for r in records if r["goal_reached"]]))
                                 if any(r["goal_reached"] for r in records) else None)
                         for split, records in episode_details.items()},
                     "conditions": {}})
    if any(runtime != runtimes[0] for runtime in runtimes):
        raise ValueError("Runtime versions do not match")
    rng = np.random.default_rng(20260914)
    for row in rows:
        for split in splits:
            array = arrays[row["method"]][split]
            row["conditions"][split] = {"mean": array.mean((0, 1)).tolist(), "ci95": intervals(array, rng),
                                        "per_seed": array.mean(1).tolist()}
    contrasts = []
    for method, reference, question in CONTRASTS:
        if method in arrays and reference in arrays:
            contrasts.append({"method": method, "reference": reference, "question": question,
                              "conditions": {split: differences(arrays[method][split], arrays[reference][split], rng)
                                             for split in splits}})
    control_rows = []
    for name, results in controls.items():
        row = {"method": name, "conditions": {}}
        for split, result in results.items():
            ids = [network["id"] for network in suite.data["splits"][split]]
            array = checked_records(result, ids, episodes[split])[None]
            row["conditions"][split] = {"mean": array.mean((0, 1)).tolist(), "ci95": intervals(array, rng)}
        control_rows.append(row)
    heuristic = next(r for r in control_rows if r["method"] == "heuristic")
    for row in rows:
        row["fewer_actions_than_heuristic"] = {
            split: bool(row["conditions"][split]["mean"][1] < heuristic["conditions"][split]["mean"][1])
            for split in splits}

    report = {"status": ("final transfer study; reserved test networks evaluated once" if test_splits
                         else "transfer study; reserved test networks not evaluated"),
              "study_manifest": str(args.study), "study_sha256": sha(args.study),
              "analysis_source_sha256": sha(__file__), "suite_sha256": suite.sha256, "runtime": runtimes[0],
              "budget": budget, "episodes_per_network": episodes,
              "metric_order": ["success_rate", "mean_length", "mean_return"],
              "uncertainty": "95% percentile bootstrap, 4000 replicates; independently resampled training-seed and "
                             "network axes; episodes averaged per cell; paired network differences, independent "
                             "method seed resampling",
              "methods": rows, "controls": control_rows, "contrasts": contrasts}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output.with_suffix(".json"), report)


if __name__ == "__main__":
    main()
