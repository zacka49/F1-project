"""Shared command implementation for the three framework trainers."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from f1_strategy.models.training_data import (
    artifact_size,
    comparison_row,
    demo_training_arrays,
)


def train_framework(
    framework: str, *, output_dir: Path, epochs: int = 2, batch_size: int = 16
) -> dict[str, Any]:
    arrays = demo_training_arrays()
    if framework == "keras":
        from f1_strategy.models.keras_model import KerasLstmPredictor

        predictor = KerasLstmPredictor.build(
            sequence_length=arrays.sequence_length, feature_count=arrays.feature_count
        )
        framework_label = "Keras 3 (TensorFlow backend)"
    elif framework == "pytorch":
        from f1_strategy.models.pytorch_model import TorchTransformerPredictor

        predictor = TorchTransformerPredictor.build(
            sequence_length=arrays.sequence_length, feature_count=arrays.feature_count
        )
        framework_label = "native PyTorch"
    elif framework == "tensorflow":
        from f1_strategy.models.tensorflow_model import TensorFlowTcnPredictor

        predictor = TensorFlowTcnPredictor.build(
            sequence_length=arrays.sequence_length, feature_count=arrays.feature_count
        )
        framework_label = "native TensorFlow"
    else:
        raise ValueError(f"unsupported framework: {framework}")

    predictor.fit(
        arrays.sequence,
        arrays.mask,
        arrays.pace,
        arrays.pit,
        epochs=epochs,
        batch_size=batch_size,
    )
    model_dir = output_dir / predictor.model_name
    predictor.save(model_dir)
    started = time.perf_counter()
    prediction = predictor.predict_batch(arrays.sequence, arrays.mask)
    latency_ms = (time.perf_counter() - started) * 1000 / len(arrays.sequence)
    return comparison_row(
        model_name=predictor.model_name,
        framework=framework_label,
        pace=arrays.pace,
        pit=arrays.pit,
        prediction=prediction,
        artifact_bytes=artifact_size(model_dir),
        latency_ms=latency_ms,
    )
