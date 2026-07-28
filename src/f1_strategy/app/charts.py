"""Chart-ready data transforms kept independent of Streamlit."""

from __future__ import annotations

import pandas as pd


def scenario_chart_frame(response: dict[str, object]) -> pd.DataFrame:
    scenarios = pd.DataFrame(response["scenarios"])
    scenarios = scenarios.sort_values("rank").reset_index(drop=True)
    scenarios = scenarios.rename(columns={"expected_total_seconds": "expected_seconds"})
    scenarios["lower_seconds"] = scenarios["expected_seconds"] - scenarios["uncertainty_seconds"]
    scenarios["upper_seconds"] = scenarios["expected_seconds"] + scenarios["uncertainty_seconds"]
    if "risk_adjusted_total_seconds" not in scenarios:
        scenarios["risk_adjusted_total_seconds"] = scenarios["expected_seconds"]
    if "downside_total_seconds" not in scenarios:
        scenarios["downside_total_seconds"] = scenarios["upper_seconds"]
    if "expected_positions_lost" not in scenarios:
        scenarios["expected_positions_lost"] = 0.0
    scenarios["strategy"] = "Pit lap " + scenarios["pit_lap"].astype(str)
    return scenarios


def evaluation_chart_frame(predictions: list[dict[str, object]]) -> pd.DataFrame:
    """Normalise API prediction rows for interactive evaluation diagnostics."""

    frame = pd.DataFrame(predictions).copy()
    required = {
        "model_name",
        "driver",
        "compound",
        "track_status",
        "decision_lap",
        "pace_actual",
        "pace_prediction",
        "pace_uncertainty",
        "pit_actual",
        "pit_probability",
    }
    if missing := required - set(frame.columns):
        raise ValueError(f"evaluation predictions missing columns: {sorted(missing)}")
    for column in (
        "decision_lap",
        "pace_actual",
        "pace_prediction",
        "pace_uncertainty",
        "pit_actual",
        "pit_probability",
    ):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame["pace_residual"] = frame["pace_prediction"] - frame["pace_actual"]
    frame["absolute_error"] = frame["pace_residual"].abs()
    return frame.sort_values(["model_name", "driver", "decision_lap"]).reset_index(drop=True)
