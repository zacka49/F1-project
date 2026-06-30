"""Shared batch prediction contract for all deep-learning adapters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BatchPrediction:
    pace_mean: np.ndarray
    pace_std: np.ndarray
    pit_probability: np.ndarray
