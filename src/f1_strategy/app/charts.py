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
