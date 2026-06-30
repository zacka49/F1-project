"""F1 feature bundles and honest synthetic-demo evidence helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from f1_strategy.data.demo import generate_demo_laps
from f1_strategy.evaluation.metrics import evaluate_predictions
from f1_strategy.features.builder import build_lap_features
from f1_strategy.features.sequences import build_sequences
from f1_strategy.models.training import BatchPrediction


@dataclass(frozen=True)
class TrainingArrays:
    sequence: np.ndarray
    mask: np.ndarray
    pace: np.ndarray
    pit: np.ndarray
    feature_count: int
    sequence_length: int


def demo_training_arrays(seed: int = 7, sequence_length: int = 8) -> TrainingArrays:
    """Convert the packaged fictional race to standardised model arrays."""

    featured = build_lap_features(generate_demo_laps(seed=seed))
    bundle = build_sequences(featured, sequence_length=sequence_length)
    samples = [sample for sample in bundle.samples if np.isfinite(sample.pace_target)]
    sequence = np.stack([sample.sequence for sample in samples]).astype(np.float32)
    mask = np.stack([sample.mask for sample in samples]).astype(bool)
    pace = np.asarray([sample.pace_target for sample in samples], dtype=np.float32)
    pit = np.asarray([sample.pit_target for sample in samples], dtype=np.float32)
    observed = sequence[mask]
    means = observed.mean(axis=0)
    scales = observed.std(axis=0)
    scales[scales < 1e-6] = 1.0
    sequence = ((sequence - means) / scales).astype(np.float32)
    sequence[~mask] = 0.0
    return TrainingArrays(sequence, mask, pace, pit, sequence.shape[-1], sequence_length)


def comparison_row(
    *,
    model_name: str,
    framework: str,
    pace: np.ndarray,
    pit: np.ndarray,
    prediction: BatchPrediction,
    artifact_bytes: int,
    latency_ms: float,
) -> dict[str, Any]:
    report = evaluate_predictions(
        pace_true=pace,
        pace_mean=prediction.pace_mean,
        pit_true=pit,
        pit_probability=prediction.pit_probability,
    )
    return {
        "model_name": model_name,
        "framework": framework,
        "evaluation_scope": "synthetic_demo_training_smoke",
        "pace_mae": round(report.pace_mae, 8),
        "pace_rmse": round(report.pace_rmse, 8),
        "pit_brier": round(report.pit_brier, 8),
        "pit_log_loss": round(report.pit_log_loss, 8),
        "mean_predicted_uncertainty": round(float(prediction.pace_std.mean()), 8),
        "artifact_bytes": int(artifact_bytes),
        "latency_ms": round(float(latency_ms), 4),
        "warning": "Training-set smoke evidence on fictional data; not a generalisation claim.",
    }


def artifact_size(directory: Path) -> int:
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())
