"""Demo repository and API dependencies."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from f1_strategy.data.demo import generate_demo_laps
from f1_strategy.data.schemas import validate_lap_frame
from f1_strategy.scenarios.schemas import RaceState


class LapRepository:
    def __init__(self, frame: pd.DataFrame) -> None:
        validate_lap_frame(frame)
        self.frame = frame.copy()

    @classmethod
    def demo(cls) -> LapRepository:
        project_root = Path(__file__).resolve().parents[3]
        path = project_root / "data" / "demo" / "race_laps.csv"
        frame = pd.read_csv(path) if path.exists() else generate_demo_laps(seed=7)
        for column in ("rainfall", "pit_in", "pit_out", "valid_lap"):
            frame[column] = (
                frame[column].astype(str).str.lower().map({"true": True, "false": False})
            )
        return cls(frame)

    def races(self) -> list[dict[str, object]]:
        rows = self.frame[["race_id", "season", "round", "circuit", "total_laps"]].drop_duplicates()
        return json.loads(rows.to_json(orient="records"))

    def drivers(self, race_id: str) -> list[dict[str, object]]:
        rows = self.frame.loc[
            self.frame["race_id"].eq(race_id), ["driver", "team"]
        ].drop_duplicates()
        if rows.empty:
            raise KeyError(f"unknown race: {race_id}")
        return json.loads(rows.to_json(orient="records"))

    def laps(self, race_id: str, driver: str) -> list[dict[str, object]]:
        rows = self.frame.loc[
            self.frame["race_id"].eq(race_id) & self.frame["driver"].eq(driver)
        ].sort_values("lap_number")
        if rows.empty:
            raise KeyError(f"unknown race/driver: {race_id}/{driver}")
        return json.loads(rows.to_json(orient="records"))

    def state(self, race_id: str, driver: str, decision_lap: int) -> RaceState:
        rows = self.frame.loc[
            self.frame["race_id"].eq(race_id)
            & self.frame["driver"].eq(driver)
            & self.frame["lap_number"].le(decision_lap)
        ].sort_values("lap_number")
        if rows.empty or int(rows.iloc[-1]["lap_number"]) != decision_lap:
            raise KeyError(f"unknown decision state: {race_id}/{driver}/lap {decision_lap}")
        row = rows.iloc[-1]
        clean = rows.loc[rows["valid_lap"] & ~rows["pit_in"] & ~rows["pit_out"]]
        baseline = (
            float(clean["lap_time_seconds"].median())
            if not clean.empty
            else float(row["lap_time_seconds"])
        )
        return RaceState(
            lap_number=decision_lap,
            compound=str(row["compound"]),
            tyre_age=int(row["tyre_age"]),
            position=int(row["position"]),
            pace_baseline_seconds=baseline,
        )

    def strategy_outcome(self, race_id: str, driver: str, decision_lap: int) -> dict[str, object]:
        rows = self.frame.loc[
            self.frame["race_id"].eq(race_id) & self.frame["driver"].eq(driver)
        ].sort_values("lap_number")
        if rows.empty or not rows["lap_number"].eq(decision_lap).any():
            raise KeyError(f"unknown decision state: {race_id}/{driver}/lap {decision_lap}")
        future = rows.loc[rows["lap_number"].gt(decision_lap)]
        pit_rows = future.loc[future["pit_in"]]
        next_pit_lap = int(pit_rows.iloc[0]["lap_number"]) if not pit_rows.empty else None
        compound_after_pit = None
        if next_pit_lap is not None:
            after = future.loc[future["lap_number"].gt(next_pit_lap)]
            if not after.empty:
                compound_after_pit = str(after.iloc[0]["compound"])
        return {
            "decision_lap": decision_lap,
            "actual_next_pit_lap": next_pit_lap,
            "actual_next_compound": compound_after_pit,
            "finishing_position": int(rows.iloc[-1]["position"]),
            "is_complete": int(rows.iloc[-1]["lap_number"]) >= int(rows.iloc[-1]["total_laps"]),
        }
