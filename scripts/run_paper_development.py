"""Run the declared development pilot; never evaluate the reserved final splits."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from nasim_gnn.agent import Config
from nasim_gnn.suite import NetworkSuite
from nasim_gnn.experiment import write_json


METHODS = {
    "mean-dqn": ("Mean GNN + DQN", "mean", "dqn", 2),
    "gatv2-dqn": ("GATv2 + DQN", "gatv2", "dqn", 2),
    "nbfnet-dqn": ("NBFNet + DQN", "nbfnet", "dqn", 2),
    "tgn-ppo": ("TGN + PPO", "tgn", "ppo", 2),
    "set-dqn": ("Host-set MLP + DQN", "mean", "dqn", 0),
    "set-ppo": ("Host-set MLP + PPO", "mean", "ppo", 0),
    "gatv2-ppo": ("GATv2 + PPO", "gatv2", "ppo", 2),
    "gru-ppo": ("Per-host GRU + PPO", "gru", "ppo", 0),
    "tgn-no-memory-ppo": ("TGN without persistent memory + PPO", "tgn-no-memory", "ppo", 2),
}


def source_hashes():
    paths = sorted(Path("nasim_gnn").glob("*.py")) + [Path(__file__), Path("scripts/evaluate_suite.py")]
    return {str(path.relative_to(Path.cwd()) if path.is_absolute() else path):
            hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def run_one(entry, expected_sources):
    if source_hashes() != expected_sources:
        raise ValueError("Experiment source changed after the manifest was declared")
    path = Path(entry["run"])
    config = Config(**entry["config"])
    log_path = path.parent / "stdout" / f"{path.name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not (path / "training_summary.json").exists():
            raise ValueError(f"Incomplete run cannot resume from inference checkpoints: {path}")
        if json.loads((path / "config.json").read_text()) != asdict(config):
            raise ValueError("Completed configuration mismatch")
    else:
        command = [sys.executable, "-m", "nasim_gnn", "train", "--output", str(path)]
        for key, value in asdict(config).items():
            option = "--" + key.replace("_", "-")
            if isinstance(value, bool):
                if value:
                    command.append(option)
            else:
                command.extend([option, str(value)])
        print(f"START {path.name}", flush=True)
        with log_path.open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    for split in ("dev_iid", "dev_size", "dev_topology", "dev_probability"):
        output = path / f"{split}.json"
        if output.exists():
            continue
        command = [sys.executable, "-m", "scripts.evaluate_suite", str(path / "best.pt"),
                   "--split", split, "--episodes", "3", "--output", str(output)]
        with log_path.open("a") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    if source_hashes() != expected_sources:
        raise ValueError("Experiment source changed during a run")
    print(f"DONE {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="scenarios/paper-v1/manifest.json")
    parser.add_argument("--output", type=Path, default=Path("runs/paper-development"))
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive jobs and unique seeds")
    suite = NetworkSuite(args.suite)
    sources = source_hashes()
    entries = []
    for name, (label, backbone, algorithm, layers) in METHODS.items():
        for seed in args.seeds:
            config = Config(scenario="paper-suite", suite_file=args.suite, feature_mode="portable",
                            backbone=backbone, algorithm=algorithm, layers=layers,
                            seed=seed, steps=args.steps, max_steps=300,
                            eval_every=10_000, eval_episodes=1, replay_size=30_000)
            entries.append({"method": name, "label": label, "seed": seed,
                            "run": str(args.output / f"{name}-seed{seed}"), "config": asdict(config)})
    manifest = {"format_version": 1, "purpose": "development budget pilot; no final test results",
                "suite": args.suite, "suite_sha256": suite.sha256, "source_sha256": sources,
                "selection": "maximum validation success then mean return; earliest tie",
                "dev_episodes_per_network": 3, "entries": entries}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Existing study manifest differs; use a separate output directory")
    else:
        write_json(manifest_path, manifest)
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(run_one, entry, sources) for entry in entries]
        for future in as_completed(futures):
            future.result()
    print("Development study completed; reserved test splits were not evaluated.", flush=True)


if __name__ == "__main__":
    main()
