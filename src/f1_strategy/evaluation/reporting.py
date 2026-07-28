"""Portable prediction-level evaluation artifacts for the model dashboard."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from f1_strategy.evaluation.metrics import (
    calibration_bins,
    classification_metrics,
    evaluate_predictions,
    expected_calibration_error,
)
from f1_strategy.models.training import BatchPrediction

PREDICTION_COLUMNS = (
    "model_name",
    "framework",
    "split",
    "race_id",
    "season",
    "circuit",
    "driver",
    "decision_lap",
    "compound",
    "tyre_age",
    "track_status",
    "pace_actual",
    "pace_prediction",
    "pace_uncertainty",
    "pit_actual",
    "pit_probability",
)


def prediction_frame(
    *,
    metadata: pd.DataFrame,
    model_name: str,
    framework: str,
    split: str,
    prediction: BatchPrediction,
) -> pd.DataFrame:
    """Attach a model's outputs to the corresponding decision-point metadata."""

    required = {
        "race_id",
        "season",
        "circuit",
        "driver",
        "decision_lap",
        "compound",
        "tyre_age",
        "track_status",
        "pace_actual",
        "pit_actual",
    }
    if missing := required - set(metadata.columns):
        raise ValueError(f"metadata is missing required columns: {sorted(missing)}")
    count = len(metadata)
    arrays = (prediction.pace_mean, prediction.pace_std, prediction.pit_probability)
    if any(np.asarray(values).shape != (count,) for values in arrays):
        raise ValueError("prediction arrays must match metadata row count")
    frame = metadata.loc[:, sorted(required)].copy()
    frame.insert(0, "split", split)
    frame.insert(0, "framework", framework)
    frame.insert(0, "model_name", model_name)
    frame["pace_prediction"] = np.asarray(prediction.pace_mean, dtype=float)
    frame["pace_uncertainty"] = np.asarray(prediction.pace_std, dtype=float)
    frame["pit_probability"] = np.asarray(prediction.pit_probability, dtype=float)
    return (
        frame.loc[:, PREDICTION_COLUMNS]
        .sort_values(["driver", "decision_lap"])
        .reset_index(drop=True)
    )


def summarize_predictions(frame: pd.DataFrame, threshold: float = 0.5) -> dict[str, Any]:
    """Summarise one model/split prediction table for API and dashboard use."""

    if frame.empty:
        raise ValueError("cannot summarise an empty prediction frame")
    report = evaluate_predictions(
        pace_true=frame["pace_actual"].to_numpy(float),
        pace_mean=frame["pace_prediction"].to_numpy(float),
        pit_true=frame["pit_actual"].to_numpy(float),
        pit_probability=frame["pit_probability"].to_numpy(float),
    )
    residual = frame["pace_prediction"] - frame["pace_actual"]
    coverage = (residual.abs() <= frame["pace_uncertainty"].clip(lower=0.0)).mean()
    bins = calibration_bins(
        pit_true=frame["pit_actual"].to_numpy(int),
        pit_probability=frame["pit_probability"].to_numpy(float),
    )
    classification = classification_metrics(
        pit_true=frame["pit_actual"].to_numpy(int),
        pit_probability=frame["pit_probability"].to_numpy(float),
        threshold=threshold,
    )
    return {
        "row_count": int(len(frame)),
        "pace_mae": float(report.pace_mae),
        "pace_rmse": float(report.pace_rmse),
        "pace_bias": float(residual.mean()),
        "pace_median_absolute_error": float(residual.abs().median()),
        "pace_interval_coverage": float(coverage),
        "pace_mean_interval_width": float((2 * frame["pace_uncertainty"]).mean()),
        "pit_brier": float(report.pit_brier),
        "pit_log_loss": float(report.pit_log_loss),
        **classification,
        "expected_calibration_error": expected_calibration_error(bins, len(frame)),
        "calibration": bins,
    }


def slice_summaries(frame: pd.DataFrame, threshold: float = 0.5) -> list[dict[str, Any]]:
    """Build transparent categorical slices for the dashboard comparison table."""

    rows: list[dict[str, Any]] = []
    for dimension in ("driver", "compound", "track_status"):
        for value, group in frame.groupby(dimension, dropna=False, sort=True):
            if len(group) < 2:
                continue
            rows.append(
                {
                    "dimension": dimension,
                    "value": str(value),
                    **summarize_predictions(group, threshold),
                }
            )
    return rows
