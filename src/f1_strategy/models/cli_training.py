"""Shared command implementation for the three framework trainers."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from f1_strategy.models.training import BatchPrediction
from f1_strategy.models.training_data import (
    TrainingArrays,
    artifact_size,
    comparison_row,
    demo_training_arrays,
)


def _build_framework(framework: str, arrays: TrainingArrays) -> tuple[Any, str]:
    if framework == "keras":
        from f1_strategy.models.keras_model import KerasLstmPredictor

        return (
            KerasLstmPredictor.build(
                sequence_length=arrays.sequence_length, feature_count=arrays.feature_count
            ),
            "Keras 3 (TensorFlow backend)",
        )
    if framework == "pytorch":
        from f1_strategy.models.pytorch_model import TorchTransformerPredictor

        return (
            TorchTransformerPredictor.build(
                sequence_length=arrays.sequence_length, feature_count=arrays.feature_count
            ),
            "native PyTorch",
        )
    if framework == "tensorflow":
        from f1_strategy.models.tensorflow_model import TensorFlowTcnPredictor

        return (
            TensorFlowTcnPredictor.build(
                sequence_length=arrays.sequence_length, feature_count=arrays.feature_count
            ),
            "native TensorFlow",
        )
    raise ValueError(f"unsupported framework: {framework}")


def train_and_predict_framework(
    framework: str,
    *,
    output_dir: Path,
    training_arrays: TrainingArrays,
    evaluation_arrays: TrainingArrays,
    epochs: int = 2,
    batch_size: int = 64,
) -> tuple[dict[str, Any], BatchPrediction]:
    """Fit one adapter and return comparable evidence on a named evaluation set."""

    predictor, framework_label = _build_framework(framework, training_arrays)
    predictor.fit(
        training_arrays.sequence,
        training_arrays.mask,
        training_arrays.pace,
        training_arrays.pit,
        epochs=epochs,
        batch_size=batch_size,
    )
    model_dir = output_dir / predictor.model_name
    predictor.save(model_dir)
    started = time.perf_counter()
    prediction = predictor.predict_batch(evaluation_arrays.sequence, evaluation_arrays.mask)
    latency_ms = (time.perf_counter() - started) * 1000 / len(evaluation_arrays.sequence)
    return (
        comparison_row(
            model_name=predictor.model_name,
            framework=framework_label,
            pace=evaluation_arrays.pace,
            pit=evaluation_arrays.pit,
            prediction=prediction,
            artifact_bytes=artifact_size(model_dir),
            latency_ms=latency_ms,
        ),
        prediction,
    )


def train_framework(
    framework: str, *, output_dir: Path, epochs: int = 2, batch_size: int = 64
) -> dict[str, Any]:
    arrays = demo_training_arrays()
    row, _ = train_and_predict_framework(
        framework,
        output_dir=output_dir,
        training_arrays=arrays,
        evaluation_arrays=arrays,
        epochs=epochs,
        batch_size=batch_size,
    )
    return row
