"""Finite-safe regression, classification, and calibration metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass(frozen=True)
class EvaluationReport:
    pace_mae: float
    pace_rmse: float
    pit_brier: float
    pit_log_loss: float


def _validated_classification_inputs(
    pit_true: np.ndarray, pit_probability: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(pit_true, dtype=int)
    probability = np.asarray(pit_probability, dtype=float)
    if truth.shape != probability.shape:
        raise ValueError("pit labels and probabilities must share a shape")
    if truth.ndim != 1 or not np.isin(truth, [0, 1]).all():
        raise ValueError("pit labels must be a one-dimensional binary array")
    if not np.isfinite(probability).all():
        raise ValueError("pit probabilities must be finite")
    return truth, np.clip(probability, 0.0, 1.0)


def evaluate_predictions(
    *,
    pace_true: np.ndarray,
    pace_mean: np.ndarray,
    pit_true: np.ndarray,
    pit_probability: np.ndarray,
) -> EvaluationReport:
    arrays = [
        np.asarray(value, dtype=float)
        for value in (pace_true, pace_mean, pit_true, pit_probability)
    ]
    if len({array.shape for array in arrays}) != 1:
        raise ValueError("all prediction arrays must share a shape")
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("metric inputs must be finite")
    pace_error = arrays[1] - arrays[0]
    probability = np.clip(arrays[3], 1e-7, 1 - 1e-7)
    log_loss = -np.mean(arrays[2] * np.log(probability) + (1 - arrays[2]) * np.log(1 - probability))
    return EvaluationReport(
        pace_mae=float(np.mean(np.abs(pace_error))),
        pace_rmse=float(np.sqrt(np.mean(pace_error**2))),
        pit_brier=float(np.mean((arrays[3] - arrays[2]) ** 2)),
        pit_log_loss=float(log_loss),
    )


def classification_metrics(
    *, pit_true: np.ndarray, pit_probability: np.ndarray, threshold: float = 0.5
) -> dict[str, Any]:
    """Return thresholded discrimination metrics for pit events."""

    if not 0 < threshold < 1:
        raise ValueError("threshold must be between zero and one")
    truth, probability = _validated_classification_inputs(pit_true, pit_probability)
    predicted = probability >= threshold
    true_positive = int(np.sum((truth == 1) & predicted))
    false_positive = int(np.sum((truth == 0) & predicted))
    true_negative = int(np.sum((truth == 0) & ~predicted))
    false_negative = int(np.sum((truth == 1) & ~predicted))
    precision = (
        true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    )
    specificity = (
        true_negative / (true_negative + false_positive) if true_negative + false_positive else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    metrics: dict[str, Any] = {
        "threshold": float(threshold),
        "confusion_matrix": [[true_negative, false_positive], [false_negative, true_positive]],
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "balanced_accuracy": float((recall + specificity) / 2),
        "event_rate": float(truth.mean()),
    }
    if np.unique(truth).size == 2:
        metrics["roc_auc"] = float(roc_auc_score(truth, probability))
        metrics["pr_auc"] = float(average_precision_score(truth, probability))
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
    return metrics


def calibration_bins(
    *, pit_true: np.ndarray, pit_probability: np.ndarray, bins: int = 10
) -> list[dict[str, float | int]]:
    """Calculate reliability bins without silently discarding empty bins."""

    if bins < 2:
        raise ValueError("at least two calibration bins are required")
    truth, probability = _validated_classification_inputs(pit_true, pit_probability)
    bucket = np.minimum((probability * bins).astype(int), bins - 1)
    result: list[dict[str, float | int]] = []
    for index in range(bins):
        selected = bucket == index
        if not selected.any():
            continue
        result.append(
            {
                "lower": index / bins,
                "upper": (index + 1) / bins,
                "count": int(selected.sum()),
                "mean_probability": float(probability[selected].mean()),
                "event_rate": float(truth[selected].mean()),
            }
        )
    return result


def expected_calibration_error(bins: list[dict[str, float | int]], total: int) -> float:
    """Return expected calibration error from :func:`calibration_bins`."""

    if total <= 0:
        raise ValueError("total must be positive")
    return float(
        sum(
            int(row["count"])
            / total
            * abs(float(row["mean_probability"]) - float(row["event_rate"]))
            for row in bins
        )
    )
