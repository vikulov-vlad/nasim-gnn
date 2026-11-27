import pytest

from scripts.compare_backbones import config_signature, learning_metrics


def test_first_success_is_distinct_from_sustained_success():
    log = [{"step": step, "success_rate": success}
           for step, success in [(10, 1.0), (20, 0.0), (30, 0.95), (40, 1.0)]]
    result = learning_metrics(log)
    assert result["first_validation_95_step"] == 10
    assert result["sustained_validation_95_step"] == 30
    assert result["mean_validation_success"] == pytest.approx(0.7375)


def test_last_checkpoint_failure_prevents_sustained_success_claim():
    result = learning_metrics([{"step": 10, "success_rate": 1.0},
                               {"step": 20, "success_rate": 0.5}])
    assert result["sustained_validation_95_step"] is None


def test_comparison_matches_budgets_but_allows_architecture_and_seed_changes():
    baseline = config_signature({"scenario": "medium", "steps": 120000, "seed": 0})
    gatv2 = config_signature({"scenario": "medium", "steps": 120000, "seed": 2,
                             "backbone": "gatv2", "attention_heads": 4})
    assert baseline == gatv2
    changed_budget = config_signature({"scenario": "medium", "steps": 200000})
    changed_lr = config_signature({"scenario": "medium", "steps": 120000, "lr": 0.0003})
    assert baseline != changed_budget and baseline != changed_lr
