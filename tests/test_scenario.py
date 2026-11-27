import hashlib

import nasim
import numpy as np
import pytest

from nasim_gnn.env import GraphEnv
from nasim_gnn.experiment import evaluate
from nasim_gnn.scenario import freeze_scenario, load_scenario


def test_frozen_generated_network_preserves_schema_state_and_transitions(tmp_path):
    path = tmp_path / "large.json"
    digest = freeze_scenario("large-gen", 0, path)
    source = nasim.make_benchmark("large-gen", seed=0, fully_obs=False,
                                 flat_actions=True, flat_obs=False)
    frozen = GraphEnv("large-gen", scenario_file=str(path))
    try:
        assert frozen.scenario_sha256 == digest
        assert frozen.belief.n_hosts == 23 and len(frozen.belief.actions) == 322
        np.testing.assert_array_equal(source.current_state.tensor, frozen.env.current_state.tensor)
        assert source.scenario.firewall == frozen.env.scenario.firewall
        assert [str(a) for a in source.action_space.actions] == [str(a) for a in frozen.belief.actions]
        rng = np.random.default_rng(9)
        for step in range(80):
            action = int(rng.integers(322))
            np.random.seed(step)
            expected, reward, terminal, truncated, _ = source.step(action)
            np.random.seed(step)
            _, actual_reward, actual_terminal, actual_truncated = frozen.step(action)
            np.testing.assert_array_equal(expected, frozen.env.last_obs.numpy())
            assert (reward, terminal, truncated) == (actual_reward, actual_terminal, actual_truncated)
    finally:
        source.close()
        frozen.close()
    with pytest.raises(FileExistsError):
        freeze_scenario("large-gen", 0, path)
    with pytest.raises(ValueError, match="benchmark"):
        load_scenario(path, "medium")


def test_snapshot_evaluation_checks_hash_and_restores_rng(tmp_path):
    path = tmp_path / "large.json"
    digest = freeze_scenario("large-gen", 0, path)
    result = evaluate("masked-random", "large-gen", max_steps=5, episodes=2,
                      scenario_file=str(path), expected_scenario_sha256=digest)
    assert result["scenario_sha256"] == digest
    np.random.seed(100)
    expected = np.random.get_state()
    with pytest.raises(ValueError, match="SHA256"):
        evaluate("masked-random", "large-gen", episodes=1, scenario_file=str(path),
                 expected_scenario_sha256="wrong digest")
    actual = np.random.get_state()
    np.testing.assert_array_equal(actual[1], expected[1])
    assert actual[2:] == expected[2:]


def test_generated_benchmarks_require_a_fixed_network():
    with pytest.raises(ValueError, match="scenario-file"):
        GraphEnv("large-gen")


def test_snapshot_fingerprints_ignore_line_ending_conversion(tmp_path):
    from nasim_gnn.scenario import load_scenario, snapshot_sha256

    path = tmp_path / "large-gen.json"
    freeze_scenario("large-gen", 0, path)
    original = path.read_bytes()
    assert b"\r\n" not in original
    expected = hashlib.sha256(original).hexdigest()
    assert snapshot_sha256(original) == expected
    crlf = tmp_path / "large-gen-crlf.json"
    crlf.write_bytes(original.replace(b"\n", b"\r\n"))
    _, digest = load_scenario(crlf, "large-gen")
    assert digest == expected
