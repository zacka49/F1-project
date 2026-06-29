"""Deterministic model used by the offline customer demo."""

from __future__ import annotations

import math

from f1_strategy.models.base import Prediction
from f1_strategy.scenarios.schemas import RaceState


class DemoPredictor:
    """Transparent pace/degradation heuristic behind the packaged demo."""

    model_name = "demo-heuristic"
    model_version = "1.0.0"

    def predict_state(self, state: RaceState) -> Prediction:
        degradation = {
            "SOFT": 0.085,
            "MEDIUM": 0.055,
            "HARD": 0.035,
            "INTERMEDIATE": 0.065,
            "WET": 0.05,
        }.get(state.compound.upper(), 0.06)
        pace = state.pace_baseline_seconds + degradation * state.tyre_age
        pit_probability = 1.0 / (1.0 + math.exp(-(state.tyre_age - 14.0) / 3.0))
        return Prediction(
            pace_mean_seconds=float(pace),
            pace_std_seconds=float(0.3 + state.tyre_age * 0.015),
            pit_probability=float(pit_probability),
            model_name=self.model_name,
            model_version=self.model_version,
        )

