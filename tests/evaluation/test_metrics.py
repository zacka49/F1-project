import numpy as np
import pytest


def test_regression_and_probability_metrics_match_known_values() -> None:
    from f1_strategy.evaluation.metrics import evaluate_predictions

    report = evaluate_predictions(
        pace_true=np.array([1.0, 2.0]),
        pace_mean=np.array([1.5, 1.5]),
        pit_true=np.array([0, 1]),
        pit_probability=np.array([0.25, 0.75]),
    )

    assert report.pace_mae == pytest.approx(0.5)
    assert report.pace_rmse == pytest.approx(0.5)
    assert report.pit_brier == pytest.approx(0.0625)
    assert report.pit_log_loss > 0

