"""F1 feature bundles and honest synthetic-demo evidence helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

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

    def subset(self, indices: np.ndarray) -> TrainingArrays:
        return TrainingArrays(
            self.sequence[indices],
            self.mask[indices],
            self.pace[indices],
            self.pit[indices],
            self.feature_count,
            self.sequence_length,
        )


def _demo_samples(seed: int, sequence_length: int):
    featured = build_lap_features(generate_demo_laps(seed=seed))
    bundle = build_sequences(featured, sequence_length=sequence_length)
    samples = [sample for sample in bundle.samples if np.isfinite(sample.pace_target)]
    return featured, samples


def demo_training_arrays(seed: int = 7, sequence_length: int = 8) -> TrainingArrays:
    """Convert the packaged F1 Teaching Dataset to standardised model arrays."""

    _, samples = _demo_samples(seed, sequence_length)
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


def demo_evaluation_metadata(seed: int = 7, sequence_length: int = 8) -> pd.DataFrame:
    """Return dashboard dimensions aligned exactly to :func:`demo_training_arrays`."""

    featured, samples = _demo_samples(seed, sequence_length)
    index = featured.set_index(["race_id", "driver", "lap_number"])
    rows: list[dict[str, Any]] = []
    for sample in samples:
        row = index.loc[(sample.race_id, sample.driver, sample.decision_lap)]
        rows.append(
            {
                "race_id": sample.race_id,
                "season": int(row["season"]),
                "circuit": str(row["circuit"]),
                "driver": sample.driver,
                "decision_lap": sample.decision_lap,
                "compound": str(row["compound"]),
                "tyre_age": int(row["tyre_age"]),
                "track_status": str(row["track_status"]),
                "pace_actual": float(sample.pace_target),
                "pit_actual": int(sample.pit_target),
            }
        )
    return pd.DataFrame(rows)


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
        "evaluation_scope": "synthetic_teaching_training_smoke",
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
