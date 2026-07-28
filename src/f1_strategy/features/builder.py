"""Lap features and supervised targets."""

from __future__ import annotations

import numpy as np
import pandas as pd

from f1_strategy.data.schemas import validate_lap_frame

COMPOUND_CODES = {"UNKNOWN": 0, "SOFT": 1, "MEDIUM": 2, "HARD": 3, "INTERMEDIATE": 4, "WET": 5}
TRACK_STATUS_CODES = {"UNKNOWN": 0, "GREEN": 1, "VSC": 2, "SC": 3, "RED": 4}

MODEL_FEATURE_COLUMNS = [
    "lap_fraction",
    "position",
    "grid_position",
    "stint",
    "tyre_age",
    "compound_code",
    "pace_delta_seconds",
    "pace_rolling_median_3",
    "pace_rolling_std_3",
    "gap_ahead_seconds",
    "gap_behind_seconds",
    "air_temp_c",
    "track_temp_c",
    "humidity_pct",
    "rainfall_float",
    "track_status_code",
]


def _feature_group(group: pd.DataFrame) -> pd.DataFrame:
    group = group.sort_values("lap_number").copy()
    valid_pace = group["lap_time_seconds"].where(
        group["valid_lap"]
        & ~group["pit_in"]
        & ~group["pit_out"]
        & group["track_status"].eq("GREEN")
    )
    past_reference = valid_pace.expanding(min_periods=1).median().shift(1)
    group["reference_pace_seconds"] = past_reference.fillna(group["lap_time_seconds"])
    group["pace_delta_seconds"] = group["lap_time_seconds"] - group["reference_pace_seconds"]
    history = group["pace_delta_seconds"].shift(1)
    group["pace_rolling_median_3"] = history.rolling(3, min_periods=1).median().fillna(0.0)
    group["pace_rolling_std_3"] = history.rolling(3, min_periods=2).std().fillna(0.0)
    next_clean_lap = (
        group["valid_lap"].shift(-1).eq(True)
        & group["pit_in"].shift(-1).eq(False)
        & group["pit_out"].shift(-1).eq(False)
        & group["track_status"].shift(-1).eq("GREEN")
    )
    group["next_lap_pace_delta_seconds"] = (
        group["pace_delta_seconds"].shift(-1).where(next_clean_lap)
    )
    future_pit = pd.concat([group["pit_in"].shift(-offset) for offset in range(1, 4)], axis=1)
    group["pit_within_3_laps"] = future_pit.eq(True).any(axis=1)
    return group


def build_lap_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build features using only information available by each decision lap."""

    validate_lap_frame(frame)
    groups = [
        _feature_group(group)
        for _, group in frame.groupby(["race_id", "driver"], group_keys=False, sort=False)
    ]
    result = pd.concat(groups, ignore_index=True)
    result["lap_fraction"] = result["lap_number"] / result["total_laps"]
    result["compound_code"] = result["compound"].map(COMPOUND_CODES).fillna(0).astype(float)
    result["track_status_code"] = (
        result["track_status"].map(TRACK_STATUS_CODES).fillna(0).astype(float)
    )
    result["rainfall_float"] = result["rainfall"].astype(float)
    result[["gap_ahead_seconds", "gap_behind_seconds"]] = (
        result[["gap_ahead_seconds", "gap_behind_seconds"]]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )
    return result.sort_values(["race_id", "driver", "lap_number"]).reset_index(drop=True)
