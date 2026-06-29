"""Canonical lap-level schema validation."""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_LAP_COLUMNS = (
    "race_id",
    "season",
    "round",
    "circuit",
    "total_laps",
    "driver",
    "team",
    "grid_position",
    "position",
    "lap_number",
    "stint",
    "compound",
    "tyre_age",
    "lap_time_seconds",
    "gap_ahead_seconds",
    "gap_behind_seconds",
    "air_temp_c",
    "track_temp_c",
    "humidity_pct",
    "rainfall",
    "track_status",
    "pit_in",
    "pit_out",
    "valid_lap",
    "data_source",
)


class LapSchemaError(ValueError):
    """Raised when lap data violates the canonical contract."""


def validate_lap_frame(frame: pd.DataFrame) -> None:
    """Validate columns and invariants required by downstream features."""

    missing = sorted(set(REQUIRED_LAP_COLUMNS) - set(frame.columns))
    if missing:
        raise LapSchemaError(f"missing required columns: {missing}")
    if frame.empty:
        raise LapSchemaError("lap frame is empty")
    if frame.duplicated(["race_id", "driver", "lap_number"]).any():
        raise LapSchemaError("duplicate race/driver/lap rows")
    if (frame["lap_number"] <= 0).any():
        raise LapSchemaError("lap_number must be positive")
    if (frame["tyre_age"] < 0).any():
        raise LapSchemaError("tyre_age cannot be negative")
    required_numeric = [
        "season",
        "round",
        "total_laps",
        "position",
        "lap_number",
        "stint",
        "tyre_age",
        "lap_time_seconds",
    ]
    if not np.isfinite(frame[required_numeric].to_numpy(dtype=float)).all():
        raise LapSchemaError("required numeric fields must be finite")
    if frame[["race_id", "driver", "compound", "data_source"]].isna().any().any():
        raise LapSchemaError("required identifiers cannot be missing")

