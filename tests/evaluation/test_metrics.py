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


def test_classification_metrics_and_calibration_are_interpretable() -> None:
    from f1_strategy.evaluation.metrics import (
        calibration_bins,
        classification_metrics,
        expected_calibration_error,
    )

    truth = np.array([0, 0, 1, 1])
    probability = np.array([0.1, 0.7, 0.6, 0.9])
    report = classification_metrics(pit_true=truth, pit_probability=probability, threshold=0.5)

    assert report["confusion_matrix"] == [[1, 1], [0, 2]]
    assert report["precision"] == pytest.approx(2 / 3)
    assert report["recall"] == pytest.approx(1.0)
    bins = calibration_bins(pit_true=truth, pit_probability=probability, bins=2)
    assert sum(int(row["count"]) for row in bins) == len(truth)
    assert expected_calibration_error(bins, len(truth)) >= 0
