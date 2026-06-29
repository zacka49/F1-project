"""Chart-ready data transforms kept independent of Streamlit."""

from __future__ import annotations

import pandas as pd


def scenario_chart_frame(response: dict[str, object]) -> pd.DataFrame:
    scenarios = pd.DataFrame(response["scenarios"])
    scenarios = scenarios.sort_values("rank").reset_index(drop=True)
    scenarios = scenarios.rename(columns={"expected_total_seconds": "expected_seconds"})
    scenarios["lower_seconds"] = scenarios["expected_seconds"] - scenarios["uncertainty_seconds"]
    scenarios["upper_seconds"] = scenarios["expected_seconds"] + scenarios["uncertainty_seconds"]
    scenarios["strategy"] = "Pit lap " + scenarios["pit_lap"].astype(str)
    return scenarios
