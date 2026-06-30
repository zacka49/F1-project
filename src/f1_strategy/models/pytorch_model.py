"""Native PyTorch temporal Transformer and explicit training loop."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as functional
from torch.utils.data import DataLoader, TensorDataset

from f1_strategy.models.training import BatchPrediction


class _TemporalTransformer(nn.Module):
    def __init__(self, sequence_length: int, feature_count: int, hidden_size: int = 16) -> None:
        super().__init__()
        self.projection = nn.Linear(feature_count, hidden_size)
        self.position = nn.Embedding(sequence_length, hidden_size)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=2,
            dim_feedforward=32,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.head = nn.Linear(hidden_size, 3)

    def forward(self, sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        sequence = sequence * mask.unsqueeze(-1).to(sequence.dtype)
        positions = torch.arange(sequence.shape[1], device=sequence.device)
        encoded = self.projection(sequence) + self.position(positions).unsqueeze(0)
        encoded = self.encoder(encoded, src_key_padding_mask=~mask)
        return self.head(encoded[:, -1, :])


class TorchTransformerPredictor:
    model_name = "pytorch-transformer"
    model_version = "1.0.0"

    def __init__(
        self, network: _TemporalTransformer, *, sequence_length: int, feature_count: int
    ) -> None:
        self.network = network
        self.sequence_length = sequence_length
        self.feature_count = feature_count

    @classmethod
    def build(
        cls, *, sequence_length: int, feature_count: int, seed: int = 7
    ) -> TorchTransformerPredictor:
        torch.manual_seed(seed)
        return cls(
            _TemporalTransformer(sequence_length, feature_count),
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
        dataset = TensorDataset(
            torch.from_numpy(sequence),
            torch.from_numpy(mask),
            torch.from_numpy(pace),
            torch.from_numpy(pit),
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=0.003)
        losses: list[float] = []
        self.network.train()
        for _ in range(epochs):
            epoch_loss = 0.0
            for batch_sequence, batch_mask, batch_pace, batch_pit in loader:
                optimizer.zero_grad()
                raw = self.network(batch_sequence.float(), batch_mask.bool())
                log_std = raw[:, 1].clamp(-4, 3)
                pace_loss = (log_std + 0.5 * ((batch_pace - raw[:, 0]) / log_std.exp()) ** 2).mean()
                pit_loss = functional.binary_cross_entropy_with_logits(raw[:, 2], batch_pit.float())
                loss = pace_loss + 0.3 * pit_loss
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
                optimizer.step()
                epoch_loss += float(loss.detach()) * len(batch_sequence)
            losses.append(epoch_loss / len(dataset))
        return {"loss": np.asarray(losses, dtype=float)}

    def predict_batch(self, sequence: np.ndarray, mask: np.ndarray) -> BatchPrediction:
        self.network.eval()
        with torch.no_grad():
            raw = self.network(torch.from_numpy(sequence).float(), torch.from_numpy(mask).bool())
            return BatchPrediction(
                pace_mean=raw[:, 0].numpy(),
                pace_std=raw[:, 1].clamp(-4, 3).exp().numpy(),
                pit_probability=raw[:, 2].sigmoid().numpy(),
            )

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.network.state_dict(), directory / "model.pt")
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
    def load(cls, directory: Path) -> TorchTransformerPredictor:
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        predictor = cls.build(
            sequence_length=int(metadata["sequence_length"]),
            feature_count=int(metadata["feature_count"]),
        )
        predictor.network.load_state_dict(
            torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
        )
        return predictor
