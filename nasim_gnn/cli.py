import argparse
from dataclasses import fields
from pathlib import Path

from nasim_gnn.agent import Config, load_policy, seed_everything
from nasim_gnn.experiment import benchmark, compact, evaluate, train, write_json


def main():
    parser = argparse.ArgumentParser(description="Train/evaluate NASim graph DQN or temporal PPO")
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train", help="Train a fresh agent and select by validation")
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--tensorboard", action="store_true",
                          help="also write TensorBoard events to OUTPUT/tensorboard "
                               "(needs the optional tensorboard package)")
    for field in fields(Config):
        name = "--" + field.name.replace("_", "-")
        if isinstance(field.default, bool):
            training.add_argument(name, action=argparse.BooleanOptionalAction, default=field.default)
        else:
            training.add_argument(name, type=type(field.default), default=field.default)
    for command in ("evaluate", "benchmark"):
        evaluation = sub.add_parser(command)
        evaluation.add_argument("checkpoint", type=Path)
        evaluation.add_argument("--episodes", type=int, default=100)
        evaluation.add_argument("--seed-start", type=int, default=2_000_000_000)
        evaluation.add_argument("--device", default="cpu")
        evaluation.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "train":
        output, tensorboard = args.pop("output"), args.pop("tensorboard")
        train(Config(**args), output, tensorboard=tensorboard)
    else:
        seed_everything(0)
        checkpoint_path = args.pop("checkpoint")
        if command == "benchmark":
            benchmark(checkpoint_path, **args)
        else:
            policy, checkpoint = load_policy(checkpoint_path, args["device"])
            c = checkpoint["config"]
            if c.get("suite_file"):
                raise ValueError("Use python -m scripts.evaluate_suite for a suite checkpoint")
            result = evaluate(policy, c["scenario"], c["fully_obs"], c["max_steps"],
                              args["episodes"], args["seed_start"], trace=True,
                              scenario_file=c.get("scenario_file", ""),
                              expected_scenario_sha256=checkpoint.get("scenario_sha256"),
                              feature_mode=c.get("feature_mode", "address"),
                              filter_actions=c.get("filter_actions", True))
            args["output"].parent.mkdir(parents=True, exist_ok=True)
            write_json(args["output"], result)
            print(compact(result))


if __name__ == "__main__":
    main()
