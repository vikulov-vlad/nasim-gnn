"""Evaluate a portable checkpoint on matched frozen networks, without learning."""

import argparse
import hashlib
from pathlib import Path

from nasim_gnn.agent import load_policy, seed_everything
from nasim_gnn.experiment import write_json
from nasim_gnn.suite import evaluate_suite


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-final-test", action="store_true")
    args = parser.parse_args()
    seed_everything(0)
    policy, checkpoint = load_policy(args.checkpoint)
    config = checkpoint["config"]
    if config.get("feature_mode") != "portable" or not config.get("suite_file"):
        raise ValueError("A portable suite checkpoint is required")
    if args.output.exists():
        raise ValueError("Refusing to replace an existing evaluation")
    result = evaluate_suite(policy, config["suite_file"], args.split, args.episodes,
                            config["max_steps"], seed_start=1_600_000_000,
                            fully_obs=config["fully_obs"], allow_final_test=args.allow_final_test)
    if result["suite_sha256"] != checkpoint["scenario_sha256"]:
        raise ValueError("Checkpoint and suite do not match")
    result.update(checkpoint=str(args.checkpoint), checkpoint_step=checkpoint["step"],
                  checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  training_seed=config["seed"], backbone=config["backbone"],
                  algorithm=config["algorithm"], layers=config["layers"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print({key: result[key] for key in ("split", "success_rate", "mean_length", "mean_return")})
