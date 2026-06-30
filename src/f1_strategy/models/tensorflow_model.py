"""Native TensorFlow causal temporal CNN with GradientTape training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from f1_strategy.models.training import BatchPrediction


class _TensorFlowTcn(tf.Module):
    def __init__(self, feature_count: int, hidden_size: int = 16, seed: int = 7) -> None:
        super().__init__(name="tensorflow_tcn")
        generator = tf.random.Generator.from_seed(seed)
        self.filter1 = tf.Variable(
            generator.normal((3, feature_count, hidden_size), stddev=0.08), name="filter1"
        )
        self.bias1 = tf.Variable(tf.zeros((hidden_size,)), name="bias1")
        self.filter2 = tf.Variable(
            generator.normal((3, hidden_size, hidden_size), stddev=0.08), name="filter2"
        )
        self.bias2 = tf.Variable(tf.zeros((hidden_size,)), name="bias2")
        self.head_weight = tf.Variable(
            generator.normal((hidden_size, 3), stddev=0.08), name="head_weight"
        )
        self.head_bias = tf.Variable(tf.zeros((3,)), name="head_bias")

    @tf.function
    def __call__(
        self, sequence: tf.Tensor, mask: tf.Tensor
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        mask_float = tf.cast(mask, tf.float32)
        values = tf.cast(sequence, tf.float32) * mask_float[..., None]
        first = tf.nn.conv1d(
            tf.pad(values, [[0, 0], [2, 0], [0, 0]]), self.filter1, stride=1, padding="VALID"
        )
        first = tf.nn.relu(first + self.bias1)
        second = tf.nn.conv1d(
            tf.pad(first, [[0, 0], [4, 0], [0, 0]]),
            self.filter2,
            stride=1,
            padding="VALID",
            dilations=2,
        )
        second = tf.nn.relu(second + self.bias2) * mask_float[..., None]
        raw = tf.matmul(second[:, -1, :], self.head_weight) + self.head_bias
        return raw[:, 0], tf.exp(tf.clip_by_value(raw[:, 1], -4.0, 3.0)), tf.sigmoid(raw[:, 2])

    @tf.function(
        input_signature=[
            tf.TensorSpec([None, None, None], tf.float32, name="sequence"),
            tf.TensorSpec([None, None], tf.bool, name="mask"),
        ]
    )
    def serve(self, sequence: tf.Tensor, mask: tf.Tensor) -> dict[str, tf.Tensor]:
        mean, std, probability = self(sequence, mask)
        return {"pace_mean": mean, "pace_std": std, "pit_probability": probability}


class TensorFlowTcnPredictor:
    model_name = "tensorflow-tcn"
    model_version = "1.0.0"

    def __init__(
        self, network: _TensorFlowTcn, *, sequence_length: int, feature_count: int
    ) -> None:
        self.network = network
        self.sequence_length = sequence_length
        self.feature_count = feature_count

    @classmethod
    def build(
        cls, *, sequence_length: int, feature_count: int, seed: int = 7
    ) -> TensorFlowTcnPredictor:
        tf.random.set_seed(seed)
        return cls(
            _TensorFlowTcn(feature_count, seed=seed),
            sequence_length=sequence_length,
            feature_count=feature_count,
        )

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
        dataset = (
            tf.data.Dataset.from_tensor_slices((sequence, mask, pace, pit))
            .shuffle(len(sequence), seed=7, reshuffle_each_iteration=True)
            .batch(batch_size)
        )
        optimizer = tf.optimizers.Adam(0.003)
        losses: list[float] = []
        for _ in range(epochs):
            epoch_losses: list[float] = []
            for batch_sequence, batch_mask, batch_pace, batch_pit in dataset:
                with tf.GradientTape() as tape:
                    mean, std, probability = self.network(batch_sequence, batch_mask)
                    pace_loss = tf.reduce_mean(
                        tf.math.log(std)
                        + 0.5 * tf.square((tf.cast(batch_pace, tf.float32) - mean) / std)
                    )
                    pit_loss = tf.reduce_mean(
                        tf.keras.losses.binary_crossentropy(
                            tf.cast(batch_pit, tf.float32), probability
                        )
                    )
                    loss = pace_loss + 0.3 * pit_loss
                gradients = tape.gradient(loss, self.network.trainable_variables)
                optimizer.apply_gradients(
                    zip(gradients, self.network.trainable_variables, strict=True)
                )
                epoch_losses.append(float(loss))
            losses.append(float(np.mean(epoch_losses)))
        return {"loss": np.asarray(losses, dtype=float)}

    def predict_batch(self, sequence: np.ndarray, mask: np.ndarray) -> BatchPrediction:
        mean, std, probability = self.network(
            tf.convert_to_tensor(sequence, tf.float32), tf.convert_to_tensor(mask, tf.bool)
        )
        return BatchPrediction(mean.numpy(), std.numpy(), probability.numpy())

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = tf.train.Checkpoint(network=self.network)
        checkpoint.write(str(directory / "checkpoint"))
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
    def load(cls, directory: Path) -> TensorFlowTcnPredictor:
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        predictor = cls.build(
            sequence_length=int(metadata["sequence_length"]),
            feature_count=int(metadata["feature_count"]),
        )
        tf.train.Checkpoint(network=predictor.network).restore(
            str(directory / "checkpoint")
        ).expect_partial()
        return predictor

    def export(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        tf.saved_model.save(
            self.network,
            str(directory),
            signatures={"serving_default": self.network.serve.get_concrete_function()},
        )
        return directory
