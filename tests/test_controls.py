"""Observation heuristic in address mode, the action-filter switch, and interval statistics."""

import inspect
import json
from dataclasses import replace

import numpy as np
import pytest

from nasim_gnn.agent import Config, load_policy
from nasim_gnn.controls import heuristic_policy
from nasim_gnn.env import BeliefGraph, GraphEnv
from nasim_gnn.experiment import evaluate, train
from nasim_gnn.stats import bootstrap_iqm, iqm, wilson_interval
from nasim_gnn.suite import observation_heuristic, public_schema


def test_heuristic_selects_masked_actions_from_state_alone():
    env = GraphEnv("medium")
    try:
        policy = heuristic_policy(env.belief)
        # The closure holds schema offsets and arrays only, never the simulator.
        for value in inspect.getclosurevars(policy).nonlocals.values():
            assert not hasattr(value, "scenario") and not hasattr(value, "network")
        for seed in range(3):
            state = env.reset(seed)
            for _ in range(200):
                action = policy(state)
                assert state.mask[action]
                copy = replace(state, x=state.x.copy(), mask=state.mask.copy())
                assert policy(copy) == action
                state, _, terminated, truncated = env.step(action)
                if terminated or truncated:
                    break
            assert terminated  # The heuristic solves medium within the cap.
    finally:
        env.close()


def test_heuristic_matches_portable_version_on_the_same_network():
    address = GraphEnv("small", feature_mode="address")
    portable = GraphEnv("small", feature_mode="portable")
    try:
        first = heuristic_policy(address.belief)
        second = observation_heuristic(public_schema(portable.belief))
        for seed in range(3):
            a, b = address.reset(seed), portable.reset(seed)
            for step in range(200):
                action = first(a)
                assert second(b) == action
                # NASim draws exploit outcomes from the global stream; give both copies the same draw.
                np.random.seed(seed * 1000 + step)
                a, ra, ta, ua = address.step(action)
                np.random.seed(seed * 1000 + step)
                b, rb, tb, ub = portable.step(action)
                assert (ra, ta, ua) == (rb, tb, ub)
                if ta or ua:
                    break
            assert ta
    finally:
        address.close()
        portable.close()


def test_evaluate_accepts_heuristic_and_rejects_unknown_controls():
    result = evaluate("heuristic", "tiny", episodes=2, max_steps=50, trace=True)
    assert result["episodes"] == 2 and result["filter_actions"] is True
    assert all(step["action"] for step in result["records"][0]["trace"])
    with pytest.raises(ValueError, match="control policy"):
        evaluate("greedy", "tiny", episodes=1)


def test_filter_switch_changes_only_the_mask():
    filtered, unfiltered = GraphEnv("tiny"), GraphEnv("tiny", filter_actions=False)
    try:
        a, b = filtered.reset(0), unfiltered.reset(0)
        assert b.mask.all() and not a.mask.all()
        np.testing.assert_array_equal(a.x, b.x)
        np.testing.assert_array_equal(a.edges, b.edges)
        for _ in range(20):
            action = int(np.flatnonzero(a.mask)[0])
            a, ra, *_ = filtered.step(action)
            b, rb, *_ = unfiltered.step(action)
            assert ra == rb and b.mask.all()
            np.testing.assert_array_equal(a.x, b.x)
            np.testing.assert_array_equal(a.edges, b.edges)
        assert not unfiltered.belief.filter_actions and isinstance(unfiltered.belief, BeliefGraph)
    finally:
        filtered.close()
        unfiltered.close()


def test_unfiltered_training_round_trips_through_checkpoint_and_evaluation(tmp_path):
    config = Config(filter_actions=False, steps=13, max_steps=3, hidden=8, batch_size=4, warmup=4,
                    eval_every=7, eval_episodes=2)
    train(config, tmp_path / "run")
    saved = json.loads((tmp_path / "run" / "config.json").read_text())
    assert saved["filter_actions"] is False
    policy, checkpoint = load_policy(tmp_path / "run" / "best.pt")
    assert checkpoint["config"]["filter_actions"] is False
    assert checkpoint["validation"]["filter_actions"] is False
    result = evaluate(policy, "tiny", episodes=1, max_steps=3, filter_actions=False)
    assert result["filter_actions"] is False


def test_cli_parses_boolean_switches(monkeypatch, tmp_path):
    from nasim_gnn import cli

    captured = {}
    monkeypatch.setattr(cli, "train", lambda config, output, tensorboard=False:
                        captured.update(config=config, output=output, tensorboard=tensorboard))
    monkeypatch.setattr("sys.argv", ["nasim-gnn", "train", "--output", str(tmp_path), "--no-filter-actions"])
    cli.main()
    assert captured["config"].filter_actions is False and captured["config"].fully_obs is False
    assert captured["tensorboard"] is False
    monkeypatch.setattr("sys.argv", ["nasim-gnn", "train", "--output", str(tmp_path), "--fully-obs",
                                     "--filter-actions", "--tensorboard"])
    cli.main()
    assert captured["config"].filter_actions is True and captured["config"].fully_obs is True
    # The logging switch never reaches Config, so saved config.json files stay comparable.
    assert captured["tensorboard"] is True and not hasattr(captured["config"], "tensorboard")


def test_interval_statistics():
    assert wilson_interval(100, 100) == pytest.approx([0.9630, 1.0], abs=5e-4)
    assert wilson_interval(0, 100)[0] == 0.0
    assert iqm([1, 100, 2, 3, -100]) == 2.0  # five seeds: mean of the middle three
    assert iqm([1, 2, 3]) == 2.0  # fewer than four: plain mean
    constant = bootstrap_iqm([5., 5., 5., 5., 5.], iterations=50)
    assert constant["iqm"] == 5.0 and constant["ci95"] == [5.0, 5.0] and constant["n"] == 5
    spread = bootstrap_iqm([0., 10., 20., 30., 40.], iterations=2000, seed=1)
    assert spread["ci95"][0] <= spread["iqm"] <= spread["ci95"][1]
    assert bootstrap_iqm([1., 2.], iterations=10) == bootstrap_iqm([1., 2.], iterations=10)
    with pytest.raises(ValueError):
        wilson_interval(3, 2)
