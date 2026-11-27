"""Train the fixed-network comparison, with one simulator process per run."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path
import platform
import subprocess
import sys

from nasim_gnn.agent import Config
from nasim_gnn.experiment import write_json


SCENARIOS = {"small": (60_000, 5_000, 200, 2_500_000_000),
             "medium": (120_000, 10_000, 200, 2_600_000_000),
             "large-gen": (120_000, 10_000, 500, 2_700_000_000),
             "huge-gen": (200_000, 10_000, 1_000, 2_800_000_000)}
# Generated networks are frozen once; the file's SHA256 is recorded in every run and checked at evaluation.
SCENARIO_FILES = {"large-gen": "scenarios/large-gen-seed0.json", "huge-gen": "scenarios/huge-gen-seed0.json"}
METHODS = {"mean": "Mean GNN + DQN", "gatv2": "GATv2 + DQN",
           "nbfnet": "NBFNet + DQN", "tgn": "TGN + PPO",
           "set-dqn": "Host-set MLP + DQN", "set-ppo": "Host-set MLP + PPO",
           "gru-ppo": "Per-host GRU + PPO", "gatv2-ppo": "GATv2 + PPO"}
CONTROLS = {"heuristic": "Observation heuristic", "masked-random": "Masked random",
            "random": "Random"}
BACKBONES = {"set-dqn": "mean", "set-ppo": "mean", "gru-ppo": "gru", "gatv2-ppo": "gatv2"}
HOST_SET_METHODS = ("set-dqn", "set-ppo", "gru-ppo")
# Conditions change one switch each; "filtered" is the main protocol. Environment conditions
# also change the controls; a training-budget condition leaves the controls identical.
CONDITIONS = {"filtered": {}, "unfiltered": {"filter_actions": False}, "fully-obs": {"fully_obs": True},
              "budget-400k": {"steps": 400_000}}
TRAINING_ONLY_CONDITIONS = ("budget-400k",)
PROTOCOL_SEEDS = [0, 1, 2, 3, 4]
# Speed settings: they choose where the same computation runs, not what it computes.
EXECUTION_FIELDS = ("device", "threads")


def run_path(root, scenario, method, seed, condition="filtered"):
    if method == "mean" and scenario in ("small", "medium"):
        name = f"{scenario}-seed{seed}"  # historical directories of the first comparison
    else:
        suffix = "tgn-ppo" if method == "tgn" else method
        name = f"{scenario}-{suffix}-seed{seed}"
    if condition != "filtered":
        name += f"-{condition}"
    return root / name


def experiment_config(scenario, method, seed, condition="filtered", device="cpu"):
    steps, eval_every, max_steps, _ = SCENARIOS[scenario]
    algorithm = "ppo" if method == "tgn" or method.endswith("-ppo") else "dqn"
    settings = dict(scenario=scenario, seed=seed, steps=steps, eval_every=eval_every,
                    max_steps=max_steps, backbone=BACKBONES.get(method, method), algorithm=algorithm,
                    layers=0 if method in HOST_SET_METHODS else 2,
                    scenario_file=SCENARIO_FILES.get(scenario, ""), device=device)
    settings.update(CONDITIONS[condition])
    return Config(**settings)


def protocol_fields(config):
    return {key: value for key, value in asdict(config).items() if key not in EXECUTION_FIELDS}


def run_one(config, path, log_dir, tensorboard=False):
    if path.exists() and any(path.iterdir()):
        saved = Config(**json.loads((path / "config.json").read_text()))
        summary = path / "training_summary.json"
        if protocol_fields(saved) != protocol_fields(config):
            raise ValueError(f"Refusing to reuse mismatched configuration: {path}")
        if not summary.exists() or json.loads(summary.read_text())["completed_steps"] != config.steps:
            raise ValueError(f"Incomplete run cannot resume from inference checkpoints: {path}")
        if not (path / "best.pt").exists() or not (path / "last.pt").exists():
            raise ValueError(f"Missing completed-run checkpoints: {path}")
        print(f"REUSE {path}", flush=True)
        return
    command = [sys.executable, "-m", "nasim_gnn", "train", "--output", str(path)]
    for key, value in asdict(config).items():
        option = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            command.append(option if value else "--no-" + key.replace("_", "-"))
        else:
            command.extend([option, str(value)])
    if tensorboard:
        command.append("--tensorboard")
    print(f"START {path}", flush=True)
    with (log_dir / f"{path.name}.log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f"DONE {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--seeds", nargs="+", type=int, default=PROTOCOL_SEEDS)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--condition", choices=CONDITIONS, default="filtered")
    parser.add_argument("--device", default="cpu",
                        help="torch device for new runs; existing runs are reused regardless")
    parser.add_argument("--device-for", nargs="*", default=[], metavar="METHOD=DEVICE",
                        help="per-method device overrides, for example gatv2=cuda")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--manifest", type=Path, default=Path("runs/nine-agent-manifest.json"))
    parser.add_argument("--tensorboard", action="store_true",
                        help="write TensorBoard events under each new run directory")
    args = parser.parse_args()
    if args.jobs < 1 or len(args.seeds) != len(set(args.seeds)):
        parser.error("Use positive jobs and unique training seeds")
    for scenario in args.scenarios:
        snapshot = SCENARIO_FILES.get(scenario)
        if snapshot and not Path(snapshot).is_file():
            parser.error(f"Missing {snapshot}. Generate it with PYTHONHASHSEED=0 python -m "
                         f"scripts.freeze_scenario {scenario} --seed 0 --output {snapshot}")
    devices = dict.fromkeys(METHODS, args.device)
    for item in args.device_for:
        method, _, device = item.partition("=")
        if method not in METHODS or not device:
            parser.error(f"--device-for expects METHOD=DEVICE with a known method: {item}")
        devices[method] = device
    log_dir = args.runs_root / "comparison-logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    jobs, entries = [], []
    for scenario in args.scenarios:
        for method in args.methods:
            for seed in args.seeds:
                path = run_path(args.runs_root, scenario, method, seed, args.condition)
                config = experiment_config(scenario, method, seed, args.condition, devices[method])
                jobs.append((config, path))
                entries.append({"scenario": scenario, "method": method, "seed": seed,
                                "condition": args.condition, "run": str(path),
                                "evaluation_seed_start": SCENARIOS[scenario][3]})
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.manifest, {"condition": args.condition,
                              "scenarios": args.scenarios, "methods": args.methods,
                              "training_seeds": args.seeds, "runs": entries,
                              "evaluation_episodes_per_checkpoint": 100,
                              "execution": {"devices": devices, "jobs": args.jobs,
                                            "platform": platform.platform()}})
    failures = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(run_one, config, path, log_dir, args.tensorboard): path
                   for config, path in jobs}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as error:
                failures.append(str(futures[future]))
                print(f"FAILED {futures[future]}: {error}", flush=True)
    if failures:
        raise SystemExit(f"Failed runs: {failures}; inspect {log_dir}")
    print(f"All requested runs complete. Manifest: {args.manifest}", flush=True)


if __name__ == "__main__":
    main()
