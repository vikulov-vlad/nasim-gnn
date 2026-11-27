"""Run the fixed-network comparison and its secondary conditions."""

import argparse
from pathlib import Path
import subprocess
import sys
import time


def stage(name, command, log_dir):
    print(f"[{time.strftime('%H:%M:%S')}] START {name}: {' '.join(command)}", flush=True)
    start = time.monotonic()
    with (log_dir / f"{name}.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    minutes = (time.monotonic() - start) / 60
    if result.returncode:
        raise SystemExit(f"[{time.strftime('%H:%M:%S')}] FAILED {name} after {minutes:.1f} min; see {log_dir / name}.log")
    print(f"[{time.strftime('%H:%M:%S')}] DONE {name} in {minutes:.1f} min", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--device-for", nargs="*", default=[], metavar="METHOD=DEVICE")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--skip-budget-study", action="store_true")
    parser.add_argument("--skip-compare", action="store_true")
    parser.add_argument("--tensorboard", action="store_true",
                        help="write TensorBoard events under each new training run")
    args = parser.parse_args()
    log_dir = Path("runs/paper-stage-logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    python = [sys.executable, "-m"]
    overrides = ["--device-for", *args.device_for] if args.device_for else []
    if args.tensorboard:
        overrides.append("--tensorboard")
    stage("nine-agent-runs", [*python, "scripts.run_agent_comparison", "--jobs", str(args.jobs), *overrides], log_dir)
    if not args.skip_ablation:
        stage("filter-ablation-runs", [*python, "scripts.run_agent_comparison", "--condition", "unfiltered",
                                       "--scenarios", "medium", "--methods", "set-dqn", "nbfnet", "tgn",
                                       "--seeds", "0", "1", "2", "--manifest", "runs/filter-ablation-manifest.json",
                                       "--jobs", str(min(args.jobs, 9)), *overrides], log_dir)
    if not args.skip_budget_study:
        stage("huge-gen-budget-runs", [*python, "scripts.run_agent_comparison", "--condition", "budget-400k",
                                       "--scenarios", "huge-gen", "--manifest", "runs/budget-400k-manifest.json",
                                       "--jobs", str(args.jobs), *overrides], log_dir)
    if not args.skip_compare:
        stage("compare-agents", [*python, "scripts.compare_agents"], log_dir)
    print("All stages complete.", flush=True)


if __name__ == "__main__":
    main()
