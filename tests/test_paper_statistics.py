import numpy as np
import pytest

from scripts.summarize_paper_development import checked_records, differences, intervals


def test_constant_data_has_exact_interval_and_paired_network_offset():
    data = np.ones((5, 12, 3)) * [1., 50., 100.]
    np.testing.assert_array_equal(intervals(data, np.random.default_rng(0), 100),
                                  [[1., 1.], [50., 50.], [100., 100.]])
    # Huge network variation cancels because the same columns are sampled.
    network_values = np.arange(12)[None, :, None] * 1000
    baseline = data + network_values
    candidate = baseline + [0., -10., 20.]
    result = differences(candidate, baseline, np.random.default_rng(0), 100)
    np.testing.assert_array_equal(result["mean"], [0., -10., 20.])
    np.testing.assert_array_equal(result["ci95"], [[0., 0.], [-10., -10.], [20., 20.]])


def test_record_audit_rejects_duplicates_and_wrong_aggregates():
    result = {"success_rate": .5, "mean_length": 151., "mean_return": -50.,
              "records": [{"network_id": "a", "seed": 1_600_000_000,
                           "goal_reached": True, "length": 2, "return": 200},
                          {"network_id": "a", "seed": 1_600_000_001,
                           "goal_reached": False, "length": 300, "return": -300}]}
    np.testing.assert_array_equal(checked_records(result, ["a"], 2), [[.5, 151., -50.]])
    result["mean_length"] = 2
    with pytest.raises(ValueError, match="aggregates"):
        checked_records(result, ["a"], 2)
    result["records"][1] = result["records"][0]
    with pytest.raises(ValueError, match="unmatched"):
        checked_records(result, ["a"], 2)
