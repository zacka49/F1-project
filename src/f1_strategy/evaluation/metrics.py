"""Finite-safe regression and probability metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EvaluationReport:
    pace_mae: float
    pace_rmse: float
    pit_brier: float
    pit_log_loss: float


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
