"""Train and evaluate graph agents on individual NASim benchmarks."""

import argparse
from pathlib import Path
import subprocess
import sys


PRESETS = {
    "tiny": (30_000, 5_000, 200),
    "small": (60_000, 5_000, 200),
    "medium": (120_000, 10_000, 200),
    "large-gen": (120_000, 10_000, 500),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/reproduce"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--scenarios", nargs="+", choices=PRESETS, default=["tiny", "small"])
    parser.add_argument("--seed-start", type=int, default=2_100_000_000)
    parser.add_argument("--backbone", choices=["mean", "gatv2", "nbfnet", "tgn"], default="mean")
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--scenario-file", default="")
    args = parser.parse_args()
    if args.scenario_file and len(args.scenarios) != 1:
        parser.error("Use one scenario at a time with --scenario-file")
    for scenario in args.scenarios:
        steps, eval_every, max_steps = PRESETS[scenario]
        for seed in args.seeds:
            run = args.output / f"{scenario}-seed{seed}"
            subprocess.run([
                sys.executable, "-m", "nasim_gnn", "train", "--scenario", scenario,
                "--steps", str(steps), "--seed", str(seed), "--output", str(run),
                "--eval-every", str(eval_every),
                "--backbone", args.backbone, "--attention-heads", str(args.attention_heads),
                "--algorithm", "ppo" if args.backbone == "tgn" else "dqn",
                "--max-steps", str(max_steps), "--scenario-file", args.scenario_file,
            ], check=True)
            subprocess.run([
                sys.executable, "-m", "nasim_gnn", "benchmark", str(run / "best.pt"),
                "--episodes", str(args.episodes), "--seed-start", str(args.seed_start),
                "--output", str(run / "benchmark.json"),
            ], check=True)


if __name__ == "__main__":
    main()
