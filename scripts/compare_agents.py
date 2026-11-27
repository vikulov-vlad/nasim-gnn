"""Audit and evaluate the nine-method fixed-network NASim comparison and its filter ablation."""

import argparse
from dataclasses import asdict
import hashlib
import html
import json
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter

import nasim
import numpy as np
import platform
import torch

from nasim_gnn.agent import Config, load_policy, seed_everything
from nasim_gnn.controls import ControlActorCritic
from nasim_gnn.env import GraphEnv
from nasim_gnn.experiment import compact, evaluate, write_json
from nasim_gnn.model import GraphQNetwork, as_batch
from nasim_gnn.stats import bootstrap_iqm, wilson_interval
from nasim_gnn.temporal import TGNActorCritic, temporal_batch
from scripts.run_agent_comparison import (CONDITIONS, CONTROLS, METHODS, PROTOCOL_SEEDS,
                                          SCENARIOS, TRAINING_ONLY_CONDITIONS, experiment_config,
                                          protocol_fields)

RUNTIME_KEYS = ("python", "torch", "numpy", "nasim")
BOOTSTRAP = {"iterations": 10_000, "seed": 0}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def public_version(version):
    # Local build tags (2.12.1+cu130, 2.12.1+cpu) name a build variant, not a release.
    return str(version).split("+")[0]


def current_runtime():
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": str(np.__version__), "nasim": str(nasim.__version__),
            "platform": platform.platform()}


def verify_run(entry):
    path = Path(entry["run"])
    c = Config(**json.loads((path / "config.json").read_text()))
    expected = experiment_config(entry["scenario"], entry["method"], entry["seed"],
                                 entry.get("condition", "filtered"))
    if protocol_fields(c) != protocol_fields(expected):
        raise ValueError(f"Run does not match the prespecified experiment: {path}")
    runtime = json.loads((path / "runtime.json").read_text())
    summary = json.loads((path / "training_summary.json").read_text())
    if summary["completed_steps"] != c.steps:
        raise ValueError(f"Training budget is incomplete: {path}")
    policy, checkpoint = load_policy(path / "best.pt")
    last = torch.load(path / "last.pt", weights_only=True, map_location="cpu")
    if last["step"] != c.steps:
        raise ValueError(f"Final checkpoint does not complete the training budget: {path}")
    for saved in (checkpoint, last):
        if asdict(Config(**saved["config"])) != asdict(c):
            raise ValueError(f"Checkpoint configuration differs from run: {path}")
        if saved.get("scenario_sha256") != runtime.get("scenario_sha256"):
            raise ValueError(f"Checkpoint and runtime scenario fingerprints differ: {path}")
    log = [json.loads(line) for line in (path / "validation.jsonl").read_text().splitlines()]
    scheduled = list(range(c.eval_every, c.steps + 1, c.eval_every))
    if not scheduled or scheduled[-1] != c.steps:
        scheduled.append(c.steps)
    if [row["step"] for row in log] != scheduled:
        raise ValueError(f"Validation schedule differs: {path}")
    for row in log:
        if (row["seed_start"] != 1_000_000_000 + c.seed * 10_000 or
                row["episodes"] != c.eval_episodes or row["max_steps"] != c.max_steps or
                row.get("scenario_sha256") != runtime.get("scenario_sha256")):
            raise ValueError(f"Validation protocol differs: {path}")
    chosen = max(log, key=lambda r: (r["success_rate"], r["mean_return"]))
    if chosen["step"] != checkpoint["step"]:
        raise ValueError(f"Checkpoint was not selected by validation only: {path}")
    for key in ("success_rate", "mean_return", "mean_length", "episodes", "seed_start"):
        if checkpoint["validation"][key] != chosen[key]:
            raise ValueError(f"Saved validation metrics differ from logs: {path}")
    return c, policy, checkpoint, runtime, summary, log


@torch.no_grad()
def time_forward(checkpoint, states):
    kind = checkpoint.get("model_kind")
    if kind in ("tgn_actor_critic", "control_actor_critic"):
        cls = TGNActorCritic if kind == "tgn_actor_critic" else ControlActorCritic
        model = cls(**checkpoint["model_args"]).eval()
        model.load_state_dict(checkpoint["model"])
        memory = model.initial_memory(1, states[0].x.shape[0])
        for state in states[:-1]:
            _, _, memory = model(*temporal_batch([state]), memory)
        inputs = (*temporal_batch([states[-1]]), memory)
    else:
        model = GraphQNetwork(**checkpoint["model_args"]).eval()
        model.load_state_dict(checkpoint["model"])
        inputs = as_batch([states[-1]])
    for _ in range(20):
        model(*inputs)
    repeats = []
    for _ in range(5):
        start = perf_counter()
        for _ in range(200):
            model(*inputs)
        repeats.append((perf_counter() - start) / 200 * 1e6)
    return {"median_us": median(repeats), "repeats_us": repeats}, sum(p.numel() for p in model.parameters())


def learning(log):
    passed = [row["success_rate"] >= .95 for row in log]
    return {
        "first_validation_95_step": next((r["step"] for r, good in zip(log, passed) if good), None),
        "sustained_validation_95_step": next((r["step"] for i, r in enumerate(log) if all(passed[i:])), None),
        "mean_validation_success": mean(r["success_rate"] for r in log),
        "last_validation_success": log[-1]["success_rate"],
    }


def aggregate(rows):
    groups = []
    for scenario in SCENARIOS:
        for method in METHODS:
            selected = sorted((r for r in rows if r["scenario"] == scenario and r["method"] == method),
                              key=lambda r: r["seed"])
            if not selected:
                continue
            returns = [r["evaluation"]["mean_return"] for r in selected]
            lengths = [r["evaluation"]["mean_length"] for r in selected]
            success = [r["evaluation"]["success_rate"] for r in selected]
            successful_actions = sum(r["successful_action_sum"] for r in selected)
            successes = sum(r["evaluation"]["successes"] for r in selected)
            episodes = sum(r["evaluation"]["episodes"] for r in selected)
            groups.append({"scenario": scenario, "method": method,
                           "training_seeds": [r["seed"] for r in selected],
                           "successes": successes, "episodes": episodes,
                           "success_rate": mean(success),
                           "success_rate_wilson95": wilson_interval(successes, episodes),
                           "min_seed_success": min(success),
                           "sd_seed_success": stdev(success) if len(success) > 1 else 0.,
                           "mean_return": mean(returns),
                           "sd_seed_mean_return": stdev(returns) if len(returns) > 1 else 0.,
                           "iqm_return": bootstrap_iqm(returns, BOOTSTRAP["iterations"], BOOTSTRAP["seed"]),
                           "mean_actions": mean(lengths),
                           "iqm_actions": bootstrap_iqm(lengths, BOOTSTRAP["iterations"], BOOTSTRAP["seed"]),
                           "successful_mean_actions": successful_actions / successes if successes else None,
                           "parameters": selected[0]["parameters"],
                           "mean_training_seconds": mean(r["training_seconds"] for r in selected),
                           "median_forward_us": median(r["forward_timing"]["median_us"] for r in selected),
                           "mean_validation_success": mean(r["learning"]["mean_validation_success"] for r in selected)})
    return groups


COLORS = {"mean": "#3858b8", "gatv2": "#985ac4", "nbfnet": "#ce731c", "tgn": "#007c79",
          "set-dqn": "#7a7a7a", "set-ppo": "#b5b5b5", "gru-ppo": "#c23b6c", "gatv2-ppo": "#5aa02c"}


CHART_ROWS = (("DQN methods", ("mean", "gatv2", "nbfnet", "set-dqn")),
              ("PPO methods", ("tgn", "gatv2-ppo", "gru-ppo", "set-ppo")))


def write_chart(path, rows, methods):
    # Standalone, exportable vector chart using only the standard library.
    # One row per learner so DQN oscillation and PPO stability are legible.
    methods = [m for m in methods if m in COLORS]
    panel_w, panel_h, row_h, top0 = 325, 150, 235, 95
    height = top0 + row_h * len(CHART_ROWS) + 10
    width = 30 + 400 * len(SCENARIOS)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             f'<rect width="{width}" height="{height}" fill="#fafbfc"/>',
             '<g font-family="Arial, sans-serif" fill="#243447">',
             '<text x="32" y="32" font-size="22" font-weight="bold">Validation success through the training budget</text>',
             '<text x="32" y="55" font-size="13">Mean of training seeds (line) and seed range (band) · 30 greedy episodes per check · fixed networks</text>']
    for row_index, (label, row_methods) in enumerate(CHART_ROWS):
        row_methods = [m for m in row_methods if m in methods]
        top = top0 + row_index * row_h
        for column, scenario in enumerate(SCENARIOS):
            left = 65 + column * 400
            if row_index == 0:
                parts.append(f'<text x="{left}" y="{top - 12}" font-size="18" font-weight="bold">{html.escape(scenario)}</text>')
            for fraction in (0, .25, .5, .75, 1):
                y = top + panel_h * (1 - fraction)
                parts.append(f'<path d="M {left} {y} h {panel_w}" stroke="#dce2e8"/>')
                parts.append(f'<text x="{left - 8}" y="{y + 4}" font-size="11" text-anchor="end">{fraction:.0%}</text>')
            budget = SCENARIOS[scenario][0]
            for fraction in (0, .25, .5, .75, 1):
                x = left + panel_w * fraction
                parts.append(f'<text x="{x}" y="{top + panel_h + 16}" font-size="11" text-anchor="middle">{budget * fraction / 1000:g}k</text>')
            if row_index == len(CHART_ROWS) - 1:
                parts.append(f'<text x="{left + panel_w / 2}" y="{top + panel_h + 34}" font-size="12" text-anchor="middle">Environment steps</text>')
            for method in row_methods:
                logs = [r["validation_curve"] for r in rows if r["scenario"] == scenario and r["method"] == method]
                if not logs:
                    continue
                color = COLORS[method]
                xs = [left + panel_w * check["step"] / budget for check in logs[0]]
                rates = [[log[i]["success_rate"] for log in logs] for i in range(len(logs[0]))]
                upper = [f"{x:.2f},{top + panel_h * (1 - max(r)):.2f}" for x, r in zip(xs, rates)]
                lower = [f"{x:.2f},{top + panel_h * (1 - min(r)):.2f}" for x, r in zip(xs, rates)]
                parts.append(f'<polygon points="{" ".join(upper + lower[::-1])}" fill="{color}" fill-opacity="0.10"/>')
                points = [f"{x:.2f},{top + panel_h * (1 - mean(r)):.2f}" for x, r in zip(xs, rates)]
                parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2.4"/>')
        parts.append(f'<text x="32" y="{top + panel_h + 58}" font-size="13" font-weight="bold">{label}:</text>')
        for index, method in enumerate(row_methods):
            x, y = 140 + index * 270, top + panel_h + 54
            parts.append(f'<path d="M {x} {y} h 24" stroke="{COLORS[method]}" stroke-width="3"/>')
            parts.append(f'<text x="{x + 31}" y="{y + 4}" font-size="13">{html.escape(METHODS[method])}</text>')
    parts.append('</g></svg>')
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def check_manifest(manifest, partial):
    entries = manifest["runs"]
    if manifest.get("condition", "filtered") != "filtered":
        raise ValueError("The main comparison manifest must use the filtered condition")
    expected = {(s, m, seed) for s in manifest["scenarios"] for m in manifest["methods"]
                for seed in manifest["training_seeds"]}
    actual = [(e["scenario"], e["method"], e["seed"]) for e in entries]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError("Manifest must hold exactly one run per declared scenario/method/seed")
    if not partial and (list(manifest["scenarios"]) != list(SCENARIOS) or
                        list(manifest["methods"]) != list(METHODS) or
                        list(manifest["training_seeds"]) != PROTOCOL_SEEDS):
        raise ValueError("The prespecified comparison needs every scenario, method, and seed 0-4; "
                         "pass --partial for a subset")
    if manifest["evaluation_episodes_per_checkpoint"] != 100:
        raise ValueError("Prespecified final evaluation requires 100 episodes per checkpoint")
    for entry in entries:
        if entry["evaluation_seed_start"] != SCENARIOS[entry["scenario"]][3]:
            raise ValueError("Final evaluation seed lists differ from the protocol")


def audit(entries, runtime):
    # Audit every run before any final-test results are produced.
    for entry in entries:
        _, _, _, recorded, _, _ = verify_run(entry)
        if any(public_version(recorded[key]) != public_version(runtime[key]) for key in RUNTIME_KEYS):
            raise ValueError(f"Training and evaluation core runtime versions differ: {entry['run']}")


def evaluate_entry(entry, evaluations, common_states):
    scenario = entry["scenario"]
    c, policy, checkpoint, runtime, completed, log = verify_run(entry)
    result = evaluate(policy, scenario, c.fully_obs, c.max_steps, 100, SCENARIOS[scenario][3], trace=True,
                      scenario_file=c.scenario_file, expected_scenario_sha256=checkpoint.get("scenario_sha256"),
                      filter_actions=c.filter_actions)
    suffix = "" if entry.get("condition", "filtered") == "filtered" else f"-{entry['condition']}"
    evaluation_file = evaluations / f"{scenario}-{entry['method']}-seed{entry['seed']}{suffix}.json"
    write_json(evaluation_file, result)
    timing, parameters = time_forward(checkpoint, common_states)
    successful = [r for r in result["records"] if r["goal_reached"]]
    row = {**entry, "checkpoint_step": checkpoint["step"], "evaluation": compact(result),
           "evaluation_file": str(evaluation_file), "checkpoint_sha256": sha256(Path(entry["run"]) / "best.pt"),
           "config": asdict(c), "runtime": runtime, "parameters": parameters,
           "training_seconds": completed["elapsed_seconds"], "forward_timing": timing,
           "successful_action_sum": sum(r["length"] for r in successful),
           "learning": learning(log), "validation_curve": log}
    print(f"{scenario} {METHODS[entry['method']]} [{entry.get('condition', 'filtered')}] seed={entry['seed']} "
          f"goals={result['successes']}/100 return={result['mean_return']:.2f} "
          f"actions={result['mean_length']:.2f}", flush=True)
    return row


def evaluate_controls(scenario, config, evaluations, expected_sha256, condition="filtered"):
    rows = []
    suffix = "" if condition == "filtered" else f"-{condition}"
    for name in CONTROLS:
        result = evaluate(name, scenario, config.fully_obs, config.max_steps, 100, SCENARIOS[scenario][3],
                          trace=True, scenario_file=config.scenario_file,
                          expected_scenario_sha256=expected_sha256, filter_actions=config.filter_actions)
        evaluation_file = evaluations / f"{scenario}-{name}{suffix}.json"
        write_json(evaluation_file, result)
        rows.append({"scenario": scenario, "policy": name, "condition": condition,
                     "evaluation": compact(result), "evaluation_file": str(evaluation_file)})
        print(f"{scenario} {CONTROLS[name]} [{condition}] goals={result['successes']}/100 "
              f"return={result['mean_return']:.2f} actions={result['mean_length']:.2f}", flush=True)
    return rows


def common_history(env):
    # A common, nonterminal history up to the most connected graph for forward timing.
    states = [env.reset(900_000_000)]
    rng = np.random.default_rng(0)
    for _ in range(100):
        action = int(rng.choice(np.flatnonzero(states[-1].mask)))
        state, _, terminal, truncated = env.step(action)
        if terminal or truncated:
            break
        states.append(state)
    best_index = max(range(len(states)), key=lambda i: states[i].edges.sum())
    return states[:best_index + 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("runs/nine-agent-manifest.json"))
    parser.add_argument("--ablation-manifest", type=Path, nargs="*",
                        default=[Path("runs/filter-ablation-manifest.json"), Path("runs/budget-400k-manifest.json")],
                        help="optional secondary manifests, one non-filtered condition each; missing files are skipped")
    parser.add_argument("--output", type=Path, default=Path("runs/nine-agent-comparison.json"))
    parser.add_argument("--evaluations", type=Path, default=Path("runs/nine-agent-evaluations"))
    parser.add_argument("--partial", action="store_true",
                        help="accept a manifest covering a subset of the protocol (pipeline checks only)")
    parser.add_argument("--report-only", action="store_true",
                        help="regenerate the learning chart from the existing JSON")
    args = parser.parse_args()
    if args.report_only:
        data = json.loads(args.output.with_suffix(".json").read_text(encoding="utf-8"))
        write_chart(args.output.with_name(args.output.stem + "-learning.svg"), data["rows"],
                    data["manifest"]["methods"])
        print(f"Learning chart regenerated from {args.output.with_suffix('.json')}", flush=True)
        return
    manifest = json.loads(args.manifest.read_text())
    check_manifest(manifest, args.partial)
    ablations = []
    secondary_conditions = set(CONDITIONS) - {"filtered"}
    for path in args.ablation_manifest:
        if not path.exists():
            print(f"No secondary manifest at {path}; its section is omitted.", flush=True)
            continue
        ablation = json.loads(path.read_text())
        if ablation.get("condition") not in secondary_conditions:
            raise ValueError(f"Secondary manifests must use one of {sorted(secondary_conditions)}: {path}")
        ablations.append(ablation)
    if len({a["condition"] for a in ablations}) != len(ablations):
        raise ValueError("Each secondary condition may appear in one manifest only")
    seed_everything(0, threads=1)
    runtime = current_runtime()
    audit(manifest["runs"], runtime)
    for ablation in ablations:
        audit(ablation["runs"], runtime)
    args.evaluations.mkdir(parents=True, exist_ok=True)
    rows, controls, networks, histories = [], [], {}, {}
    for scenario in manifest["scenarios"]:
        config = experiment_config(scenario, "mean", 0)
        env = GraphEnv(scenario, config.fully_obs, config.max_steps, config.scenario_file)
        networks[scenario] = {"hosts": env.belief.n_hosts, "actions": len(env.belief.actions),
                              "features": env.belief.node_dim, "scenario_sha256": env.scenario_sha256}
        try:
            histories[scenario] = common_history(env)
        finally:
            env.close()
        for entry in (e for e in manifest["runs"] if e["scenario"] == scenario):
            rows.append(evaluate_entry(entry, args.evaluations, histories[scenario]))
        controls += evaluate_controls(scenario, config, args.evaluations, networks[scenario]["scenario_sha256"])
    ablation_data = []
    for ablation in ablations:
        ablation_rows, ablation_controls = [], []
        for scenario in ablation["scenarios"]:
            if scenario not in histories:
                raise ValueError("Secondary-condition scenarios must be part of the main comparison")
            for entry in (e for e in ablation["runs"] if e["scenario"] == scenario):
                ablation_rows.append(evaluate_entry(entry, args.evaluations, histories[scenario]))
            if ablation["condition"] not in TRAINING_ONLY_CONDITIONS:
                config = experiment_config(scenario, "mean", 0, ablation["condition"])
                ablation_controls += evaluate_controls(scenario, config, args.evaluations,
                                                       networks[scenario]["scenario_sha256"], ablation["condition"])
        reference = [r for r in rows if any(r["scenario"] == a["scenario"] and r["method"] == a["method"]
                                            and r["seed"] == a["seed"] for a in ablation["runs"])]
        ablation_data.append({"condition": ablation["condition"], "training_seeds": ablation["training_seeds"],
                              "summary": aggregate(ablation_rows), "rows": ablation_rows,
                              "controls": ablation_controls, "reference_rows": reference})
    data = {"episodes_per_checkpoint": 100, "manifest": {k: v for k, v in manifest.items() if k != "runs"},
            "networks": networks, "statistics": {"success": "pooled episodes, Wilson 95%",
                                                 "iqm": "interquartile mean over training-seed means",
                                                 "bootstrap": BOOTSTRAP},
            "summary": aggregate(rows), "rows": rows, "controls": controls,
            # "ablation" keeps the filter ablation where earlier readers expect it; "ablations" lists every condition.
            "ablation": next((a for a in ablation_data if a["condition"] not in TRAINING_ONLY_CONDITIONS), None),
            "ablations": ablation_data,
            "evaluation_runtime": runtime,
            "source_sha256": {str(p): sha256(p) for p in sorted(Path("nasim_gnn").glob("*.py"))}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output.with_suffix(".json"), data)
    write_chart(args.output.with_name(args.output.stem + "-learning.svg"), rows, manifest["methods"])
    print(f"Comparison saved to {args.output.with_suffix('.json')}", flush=True)


if __name__ == "__main__":
    main()
