"""Keras Functional API multi-task LSTM baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import keras
import numpy as np

from f1_strategy.models.training import BatchPrediction


def _gaussian_nll(y_true: Any, y_pred: Any) -> Any:
    mean = y_pred[:, 0]
    log_variance = keras.ops.clip(y_pred[:, 1], -8.0, 6.0)
    target = keras.ops.cast(keras.ops.reshape(y_true, (-1,)), "float32")
    return keras.ops.mean(
        0.5 * (log_variance + keras.ops.square(target - mean) * keras.ops.exp(-log_variance))
    )


class KerasLstmPredictor:
    model_name = "keras-lstm"
    model_version = "1.0.0"

    def __init__(self, model: Any, *, sequence_length: int, feature_count: int) -> None:
        self.model = model
        self.sequence_length = sequence_length
        self.feature_count = feature_count

    @classmethod
    def build(
        cls, *, sequence_length: int, feature_count: int, seed: int = 7
    ) -> KerasLstmPredictor:
        keras.utils.set_random_seed(seed)
        sequence = keras.Input((sequence_length, feature_count), name="sequence")
        mask = keras.Input((sequence_length,), name="mask")
        expanded_mask = keras.layers.Reshape((sequence_length, 1))(mask)
        masked = keras.layers.Multiply()([sequence, expanded_mask])
        encoded = keras.layers.Masking(mask_value=0.0)(masked)
        encoded = keras.layers.LSTM(24, name="lap_encoder")(encoded)
        encoded = keras.layers.Dense(24, activation="relu")(encoded)
        pace = keras.layers.Dense(2, name="pace")(encoded)
        pit = keras.layers.Dense(1, activation="sigmoid", name="pit")(encoded)
        model = keras.Model(
            inputs={"sequence": sequence, "mask": mask}, outputs={"pace": pace, "pit": pit}
        )
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.003),
            loss={"pace": _gaussian_nll, "pit": "binary_crossentropy"},
            loss_weights={"pace": 1.0, "pit": 0.3},
        )
        return cls(model, sequence_length=sequence_length, feature_count=feature_count)

    def fit(
        self,
        sequence: np.ndarray,
        mask: np.ndarray,
        pace: np.ndarray,
        pit: np.ndarray,
        *,
        epochs: int,
        batch_size: int,
    ) -> dict[str, np.ndarray]:
        history = self.model.fit(
            {"sequence": sequence, "mask": mask.astype(np.float32)},
            {"pace": pace, "pit": pit},
            epochs=epochs,
            batch_size=batch_size,
            verbose=0,
        )
        return {key: np.asarray(value, dtype=float) for key, value in history.history.items()}

    def predict_batch(self, sequence: np.ndarray, mask: np.ndarray) -> BatchPrediction:
        output = self.model.predict(
            {"sequence": sequence, "mask": mask.astype(np.float32)}, verbose=0
        )
        pace = np.asarray(output["pace"])
        return BatchPrediction(
            pace_mean=pace[:, 0],
            pace_std=np.exp(0.5 * np.clip(pace[:, 1], -8, 6)),
            pit_probability=np.asarray(output["pit"])[:, 0],
        )

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save(directory / "model.keras")
        (directory / "metadata.json").write_text(
            json.dumps(
                {
                    "model_name": self.model_name,
                    "model_version": self.model_version,
                    "sequence_length": self.sequence_length,
                    "feature_count": self.feature_count,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> KerasLstmPredictor:
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        model = keras.models.load_model(directory / "model.keras", compile=False)
        return cls(
            model,
            sequence_length=int(metadata["sequence_length"]),
            feature_count=int(metadata["feature_count"]),
        )
