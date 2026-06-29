"""Shared prediction types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Prediction:
    pace_mean_seconds: float
    pace_std_seconds: float
    pit_probability: float
    model_name: str
    model_version: str


class StatePredictor(Protocol):
    model_name: str

    def predict_state(self, state: object) -> Prediction: ...

