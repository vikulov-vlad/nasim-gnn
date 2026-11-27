"""The fixed-network comparison rejects incomplete or misselected experiments."""

from dataclasses import asdict
import json
from pathlib import Path

import pytest
import torch

from nasim_gnn.agent import Config, DQNAgent, seed_everything
from nasim_gnn.env import GraphEnv
from nasim_gnn.experiment import write_json
from scripts.compare_agents import aggregate, check_manifest, public_version, verify_run
from scripts.run_agent_comparison import (CONDITIONS, METHODS, PROTOCOL_SEEDS, SCENARIO_FILES, SCENARIOS,
                                          experiment_config, protocol_fields, run_path)


@pytest.fixture
def audit_fixture(tmp_path):
    # Synthetic bookkeeping only: no performance claim is made for this fixture.
    seed_everything(0)
    config = experiment_config("small", "mean", 0)
    env = GraphEnv("small")
    try:
        agent = DQNAgent(env.belief, config)
        write_json(tmp_path / "config.json", asdict(config))
        write_json(tmp_path / "runtime.json", {"scenario_sha256": None})
        write_json(tmp_path / "training_summary.json", {"completed_steps": config.steps})
        rows = [{"step": step, "seed_start": 1_000_000_000, "episodes": 30,
                 "max_steps": 200, "success_rate": 0., "mean_return": float(step),
                 "mean_length": 200.} for step in range(5000, 60001, 5000)]
        # Missing null SHA256 fields are accepted for legacy static-scenario logs.
        (tmp_path / "validation.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        agent.save(tmp_path / "best.pt", 60_000, rows[-1])
        agent.save(tmp_path / "last.pt", 60_000, rows[-1])
        return {"run": str(tmp_path), "scenario": "small", "method": "mean", "seed": 0}
    finally:
        env.close()


def test_audit_accepts_legacy_null_snapshot_fields(audit_fixture):
    config, _, checkpoint, _, _, _ = verify_run(audit_fixture)
    assert config.steps == checkpoint["step"] == 60_000


def test_audit_accepts_a_different_execution_device(audit_fixture):
    root = Path(audit_fixture["run"])
    config = json.loads((root / "config.json").read_text())
    config["device"], config["threads"] = "cuda", 4
    write_json(root / "config.json", config)
    for name in ("best.pt", "last.pt"):
        checkpoint = torch.load(root / name, weights_only=True)
        checkpoint["config"] = config
        torch.save(checkpoint, root / name)
    assert verify_run(audit_fixture)[0].device == "cuda"


@pytest.mark.parametrize("violation", ["budget", "last_step", "selection", "schedule", "config", "condition"])
def test_audit_rejects_incomparable_runs(audit_fixture, violation):
    root = Path(audit_fixture["run"])
    if violation == "budget":
        write_json(root / "training_summary.json", {"completed_steps": 59_999})
    elif violation in ("last_step", "selection"):
        path = root / ("last.pt" if violation == "last_step" else "best.pt")
        checkpoint = torch.load(path, weights_only=True)
        checkpoint["step"] = 55_000
        torch.save(checkpoint, path)
    elif violation == "schedule":
        path = root / "validation.jsonl"
        path.write_text("\n".join(path.read_text().splitlines()[1:]) + "\n")
    elif violation == "condition":
        audit_fixture["condition"] = "unfiltered"
    else:
        path = root / "config.json"
        config = json.loads(path.read_text())
        config["reward_scale"] = .1
        write_json(path, config)
    with pytest.raises(ValueError):
        verify_run(audit_fixture)


def test_method_keys_map_to_architectures_conditions_and_paths():
    expected = {"mean": ("mean", 2, "dqn"), "gatv2": ("gatv2", 2, "dqn"), "nbfnet": ("nbfnet", 2, "dqn"),
                "tgn": ("tgn", 2, "ppo"), "set-dqn": ("mean", 0, "dqn"), "set-ppo": ("mean", 0, "ppo"),
                "gru-ppo": ("gru", 0, "ppo"), "gatv2-ppo": ("gatv2", 2, "ppo")}
    assert list(METHODS) == list(expected)
    for method, (backbone, layers, algorithm) in expected.items():
        for scenario, (steps, eval_every, cap, _) in SCENARIOS.items():
            c = experiment_config(scenario, method, 3)
            assert (c.backbone, c.layers, c.algorithm) == (backbone, layers, algorithm)
            assert (c.steps, c.eval_every, c.max_steps, c.seed) == (steps, eval_every, cap, 3)
            assert c.filter_actions and not c.fully_obs and c.hidden == 64 and c.attention_heads == 4
            assert c.scenario_file == SCENARIO_FILES.get(scenario, "")
    root = Path("runs")
    assert run_path(root, "medium", "mean", 1) == root / "medium-seed1"
    assert run_path(root, "large-gen", "mean", 1) == root / "large-gen-mean-seed1"
    assert run_path(root, "huge-gen", "mean", 0) == root / "huge-gen-mean-seed0"
    assert SCENARIOS["huge-gen"] == (200_000, 10_000, 1_000, 2_800_000_000)
    assert run_path(root, "small", "tgn", 0) == root / "small-tgn-ppo-seed0"
    assert run_path(root, "medium", "set-ppo", 4) == root / "medium-set-ppo-seed4"
    assert run_path(root, "medium", "nbfnet", 0, "unfiltered") == root / "medium-nbfnet-seed0-unfiltered"
    assert not experiment_config("medium", "tgn", 0, "unfiltered").filter_actions
    assert experiment_config("medium", "set-dqn", 0, "fully-obs").fully_obs
    assert set(CONDITIONS) == {"filtered", "unfiltered", "fully-obs", "budget-400k"}
    doubled = experiment_config("huge-gen", "tgn", 2, "budget-400k")
    assert (doubled.steps, doubled.eval_every, doubled.max_steps) == (400_000, 10_000, 1_000)
    assert doubled.filter_actions and not doubled.fully_obs
    assert run_path(root, "huge-gen", "tgn", 2, "budget-400k") == root / "huge-gen-tgn-ppo-seed2-budget-400k"
    # Execution settings never enter the protocol comparison.
    assert protocol_fields(experiment_config("small", "mean", 0, device="cuda")) == \
        protocol_fields(experiment_config("small", "mean", 0))
    assert asdict(experiment_config("small", "mean", 0, device="cuda")) != asdict(experiment_config("small", "mean", 0))


def manifest_for(scenarios, methods, seeds, condition="filtered"):
    runs = [{"scenario": s, "method": m, "seed": seed, "condition": condition,
             "run": str(run_path(Path("runs"), s, m, seed, condition)),
             "evaluation_seed_start": SCENARIOS[s][3]}
            for s in scenarios for m in methods for seed in seeds]
    return {"condition": condition, "scenarios": scenarios, "methods": methods, "training_seeds": seeds,
            "runs": runs, "evaluation_episodes_per_checkpoint": 100}


def test_manifest_checks_require_the_full_protocol_unless_partial():
    full = manifest_for(list(SCENARIOS), list(METHODS), PROTOCOL_SEEDS)
    check_manifest(full, partial=False)
    subset = manifest_for(["medium"], ["set-dqn", "tgn"], [0, 1])
    with pytest.raises(ValueError, match="partial"):
        check_manifest(subset, partial=False)
    check_manifest(subset, partial=True)
    subset["runs"].pop()
    with pytest.raises(ValueError, match="exactly one run"):
        check_manifest(subset, partial=True)
    with pytest.raises(ValueError, match="filtered"):
        check_manifest(manifest_for(["medium"], ["tgn"], [0], "unfiltered"), partial=True)
    wrong = manifest_for(["medium"], ["tgn"], [0])
    wrong["evaluation_episodes_per_checkpoint"] = 50
    with pytest.raises(ValueError, match="100 episodes"):
        check_manifest(wrong, partial=True)


def test_public_version_ignores_build_tags():
    assert public_version("2.12.1+cu130") == public_version("2.12.1") == "2.12.1"
    assert public_version("2.12.1+cpu") != public_version("2.12.0")


def test_aggregate_keeps_failures_in_action_mean_and_reports_conditional_actions():
    rows = []
    for seed, (successes, steps, reward) in enumerate([(100, 10, 180), (0, 200, -100), (50, 105, 40)]):
        rows.append({"scenario": "small", "method": "nbfnet", "seed": seed,
                     "evaluation": {"mean_return": reward, "successes": successes,
                                    "episodes": 100, "success_rate": successes / 100, "mean_length": steps},
                     "successful_action_sum": successes * 10, "parameters": 100,
                     "training_seconds": 20., "forward_timing": {"median_us": 10},
                     "learning": {"mean_validation_success": .5}})
    result = aggregate(rows)[0]
    assert result["successes"] == 150 and result["episodes"] == 300
    assert result["mean_actions"] == 105
    assert result["successful_mean_actions"] == 10
    assert result["sd_seed_mean_return"] == 140
    assert result["min_seed_success"] == 0.0
    assert result["iqm_return"]["iqm"] == 40.0 and result["iqm_return"]["n"] == 3
    assert result["iqm_actions"]["ci95"][0] <= result["iqm_actions"]["iqm"] <= result["iqm_actions"]["ci95"][1]
    assert result["success_rate_wilson95"][0] < .5 < result["success_rate_wilson95"][1]


def test_saved_report_aggregates_recompute_from_rows():
    path = Path("runs/nine-agent-comparison.json")
    if not path.exists():
        pytest.skip(f"{path} has not been generated yet")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["statistics"]["bootstrap"] == {"iterations": 10_000, "seed": 0}
    assert aggregate(data["rows"]) == data["summary"]
    if data.get("ablation"):
        assert aggregate(data["ablation"]["rows"]) == data["ablation"]["summary"]
    for row in data["rows"] + [c for c in data["controls"]]:
        ev = row["evaluation"]
        assert ev["episodes"] == data["episodes_per_checkpoint"] == 100
        assert ev["seed_start"] == SCENARIOS[row["scenario"]][3]
        assert ev["success_rate"] == ev["successes"] / ev["episodes"]
    for group in data["summary"]:
        expected = [r["evaluation"]["mean_return"] for r in data["rows"]
                    if r["scenario"] == group["scenario"] and r["method"] == group["method"]]
        assert group["iqm_return"]["n"] == len(expected) == len(group["training_seeds"])
