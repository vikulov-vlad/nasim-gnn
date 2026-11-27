"""Train on the benchmark suite and evaluate held-out networks."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

from nasim_gnn.agent import Config
from nasim_gnn.suite import NetworkSuite
from nasim_gnn.experiment import write_json
from scripts.run_paper_development import METHODS

DEV_SPLITS = ("dev_iid", "dev_size", "dev_topology", "dev_probability")
TEST_SPLITS = ("test_iid", "test_size", "test_topology", "test_probability")
EPISODES = {"dev": 3, "test": 2}  # stochastic episodes per network


def source_hashes():
    paths = sorted(Path("nasim_gnn").glob("*.py")) + [Path(__file__), Path("scripts/evaluate_suite.py")]
    return {str(path.relative_to(Path.cwd()) if path.is_absolute() else path):
            hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def evaluate(path, split, episodes, log_path, final_test):
    output = path / f"{split}.json"
    if output.exists():
        return
    command = [sys.executable, "-m", "scripts.evaluate_suite", str(path / "best.pt"),
               "--split", split, "--episodes", str(episodes), "--output", str(output)]
    if final_test:
        command.append("--allow-final-test")
    with log_path.open("a") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


def run_one(entry, expected_sources, final_test):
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
    for split in DEV_SPLITS:
        evaluate(path, split, EPISODES["dev"], log_path, False)
    if final_test:
        for split in TEST_SPLITS:
            evaluate(path, split, EPISODES["test"], log_path, True)
    if source_hashes() != expected_sources:
        raise ValueError("Experiment source changed during a run")
    print(f"DONE {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="scenarios/paper-v1/manifest.json")
    parser.add_argument("--output", type=Path, default=Path("runs/paper-transfer"))
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--final-test", action="store_true",
                        help="evaluate the reserved test splits once per checkpoint")
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive jobs and unique seeds")
    suite = NetworkSuite(args.suite)
    sources = source_hashes()
    entries = []
    for name in args.methods:
        label, backbone, algorithm, layers = METHODS[name]
        for seed in args.seeds:
            config = Config(scenario="paper-suite", suite_file=args.suite, feature_mode="portable",
                            backbone=backbone, algorithm=algorithm, layers=layers,
                            seed=seed, steps=args.steps, max_steps=300,
                            eval_every=10_000, eval_episodes=1)
            entries.append({"method": name, "label": label, "seed": seed,
                            "run": str(args.output / f"{name}-seed{seed}"), "config": asdict(config)})
    manifest = {"format_version": 1, "purpose": "transfer study",
                "suite": args.suite, "suite_sha256": suite.sha256,
                "source_sha256": sources,
                "selection": "maximum validation success then mean return; earliest tie",
                "dev_episodes_per_network": EPISODES["dev"], "test_episodes_per_network": EPISODES["test"],
                "final_test_released": args.final_test, "entries": entries,
                "execution": {"jobs": args.jobs, "platform": platform.platform()}}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        comparable = {k: v for k, v in manifest.items() if k not in ("execution", "final_test_released")}
        if {k: v for k, v in existing.items() if k not in ("execution", "final_test_released")} != comparable:
            raise ValueError("Existing study manifest differs; use a separate output directory")
        if args.final_test and not existing.get("final_test_released"):
            existing["final_test_released"] = True
            write_json(manifest_path, existing)
    else:
        write_json(manifest_path, manifest)
    failures = []
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {executor.submit(run_one, entry, sources, args.final_test): entry["run"] for entry in entries}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as error:
                failures.append(futures[future])
                print(f"FAILED {futures[future]}: {error}", flush=True)
    if failures:
        raise SystemExit(f"Failed runs: {failures}; inspect {args.output / 'stdout'}")
    print("Transfer study complete" + ("; reserved test splits evaluated." if args.final_test
                                       else "; reserved test splits not evaluated."), flush=True)


if __name__ == "__main__":
    main()
