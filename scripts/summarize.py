"""Summarize saved final evaluations without rerunning or selecting checkpoints."""

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/benchmark-summary.json"))
    args = parser.parse_args()
    rows = []
    for path in args.reports:
        report = json.loads(path.read_text())
        if report.get("backbone", "mean") != "mean":
            raise ValueError("Use scripts/compare_backbones.py for GATv2 reports; this summary covers mean aggregation")
        for policy, result in report["results"].items():
            rows.append({"training_seed": report["training_seed"],
                         "checkpoint_step": report["checkpoint_step"],
                         "policy": policy, "source": str(path),
                         **{k: v for k, v in result.items() if k != "records"}})
    summaries = []
    for scenario in sorted({r["scenario"] for r in rows}, reverse=True):
        for policy in ("gnn", "masked-random", "random"):
            group = [r for r in rows if r["scenario"] == scenario and r["policy"] == policy]
            summaries.append({
                "scenario": scenario, "policy": policy,
                "training_replicates": len(group),
                "success_rate": mean(r["success_rate"] for r in group),
                "mean_return": mean(r["mean_return"] for r in group),
                "mean_length": mean(r["mean_length"] for r in group),
                "std_of_seed_mean_return": pstdev(r["mean_return"] for r in group),
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(
        json.dumps({"summary": summaries, "runs": rows}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
