import json
from dataclasses import asdict

import pytest

from nasim_gnn.agent import Config
from nasim_gnn.experiment import train
from nasim_gnn.tracking import TensorBoardLogger

tensorboard = pytest.importorskip("tensorboard")
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402


def read_scalars(run):
    files = list((run / "tensorboard").glob("events.out.tfevents.*"))
    assert len(files) == 1
    accumulator = EventAccumulator(str(files[0]), size_guidance={"scalars": 0, "tensors": 0}).Reload()
    return {tag: [(event.step, event.value) for event in accumulator.Scalars(tag)]
            for tag in accumulator.Tags()["scalars"]}


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_disabled_logger_writes_nothing(tmp_path):
    board = TensorBoardLogger(tmp_path, Config(), enabled=False)
    board.scalars("train", 1, {"return": 1.0})
    board.close()
    assert not (tmp_path / "tensorboard").exists()


def test_dqn_events_mirror_the_jsonl_logs(tmp_path):
    config = Config(steps=40, max_steps=20, eval_episodes=2, eval_every=20, warmup=8, batch_size=8)
    run = tmp_path / "dqn"
    train(config, run, tensorboard=True)
    scalars = read_scalars(run)
    # config.json is untouched by the logging choice, so completed-run checks still match.
    assert json.loads((run / "config.json").read_text()) == asdict(config)
    validation = jsonl(run / "validation.jsonl")
    assert scalars["validation/success_rate"] == [(row["step"], pytest.approx(row["success_rate"]))
                                                  for row in validation]
    assert scalars["validation/epsilon"] == [(row["step"], pytest.approx(row["epsilon"]))
                                             for row in validation]
    episodes = jsonl(run / "episodes.jsonl")
    assert scalars["train/return"] == [(row["step"], pytest.approx(row["return"])) for row in episodes]
    assert scalars["train/success"] == [(row["step"], float(row["success"])) for row in episodes]
    # Rows logged before the first optimizer step carry loss=None and are skipped, not zeroed.
    assert len(scalars["train/loss"]) == sum(row["loss"] is not None for row in episodes)
    assert "validation/max_steps" not in scalars and "validation/scenario_sha256" not in scalars


def test_ppo_events_include_optimization_metrics(tmp_path):
    config = Config(backbone="tgn", algorithm="ppo", steps=13, max_steps=3, hidden=8,
                    eval_every=7, eval_episodes=2, sequence_length=2, rollout_steps=4, ppo_epochs=1)
    run = tmp_path / "ppo"
    train(config, run, tensorboard=True)
    scalars = read_scalars(run)
    updates = jsonl(run / "optimization.jsonl")
    for key in ("loss", "policy_loss", "value_loss", "entropy", "approx_kl", "kl_early_stop"):
        assert scalars[f"optimization/{key}"] == [(row["step"], pytest.approx(float(row[key])))
                                                  for row in updates]
    assert [step for step, _ in scalars["validation/mean_return"]] == [7, 13]


def test_backfill_matches_live_logging(tmp_path, monkeypatch):
    from scripts.export_tensorboard import export_run, main

    config = Config(backbone="tgn", algorithm="ppo", steps=13, max_steps=3, hidden=8,
                    eval_every=7, eval_episodes=2, sequence_length=2, rollout_steps=4, ppo_epochs=1)
    live, old = tmp_path / "live", tmp_path / "runs" / "old"
    train(config, live, tensorboard=True)
    train(config, old, tensorboard=False)
    assert not (old / "tensorboard").exists()
    assert export_run(old) == "done" and export_run(old) == "skip"
    exported, expected = read_scalars(old), read_scalars(live)
    assert exported.keys() == expected.keys() and len(exported) == 19
    # Two separate trainings only differ in wall-clock time.
    assert {k: v for k, v in exported.items() if k != "validation/elapsed_seconds"} == \
        {k: v for k, v in expected.items() if k != "validation/elapsed_seconds"}
    # The CLI walks a root directory and leaves already-exported runs alone.
    monkeypatch.setattr("sys.argv", ["export_tensorboard", str(tmp_path / "runs")])
    main()
    assert len(list((old / "tensorboard").glob("events.out.tfevents.*"))) == 1
