"""FastF1 session adapter isolated from feature logic."""

from __future__ import annotations

from typing import Any

import pandas as pd

from f1_strategy.data.schemas import validate_lap_frame

TRACK_STATUS = {"1": "GREEN", "2": "YELLOW", "4": "SC", "5": "RED", "6": "VSC", "7": "VSC"}


class FastF1Adapter:
    """Map a loaded FastF1 race session to canonical lap rows."""

    def session_to_laps(
        self,
        session: Any,
        *,
        season: int,
        round_number: int,
        circuit: str,
        total_laps: int,
    ) -> pd.DataFrame:
        laps = pd.DataFrame(session.laps).copy()
        laps = laps.loc[laps["LapTime"].notna() & laps["Driver"].notna()].copy()
        weather = pd.DataFrame(getattr(session, "weather_data", pd.DataFrame()))
        results = pd.DataFrame(getattr(session, "results", pd.DataFrame()))
        grid_map: dict[str, float] = {}
        if {"Abbreviation", "GridPosition"}.issubset(results.columns):
            grid_map = dict(
                zip(
                    results["Abbreviation"].astype(str),
                    results["GridPosition"].astype(float),
                    strict=True,
                )
            )

        def weather_value(column: str, default: float) -> float:
            if column not in weather or weather[column].dropna().empty:
                return default
            return float(weather[column].dropna().median())

        race_id = f"{season}-{round_number:02d}-{_slug(circuit)}"
        frame = pd.DataFrame(
            {
                "race_id": race_id,
                "season": season,
                "round": round_number,
                "circuit": circuit,
                "total_laps": total_laps,
                "driver": laps["Driver"].astype(str),
                "team": laps.get("Team", pd.Series("Unknown", index=laps.index))
                .fillna("Unknown")
                .astype(str),
                "grid_position": laps["Driver"].astype(str).map(grid_map).fillna(0).astype(int),
                "position": pd.to_numeric(laps["Position"], errors="coerce").fillna(0).astype(int),
                "lap_number": pd.to_numeric(laps["LapNumber"], errors="coerce").astype(int),
                "stint": pd.to_numeric(laps["Stint"], errors="coerce").fillna(1).astype(int),
                "compound": laps["Compound"].fillna("UNKNOWN").astype(str).str.upper(),
                "tyre_age": (pd.to_numeric(laps["TyreLife"], errors="coerce").fillna(1) - 1)
                .clip(lower=0)
                .astype(int),
                "lap_time_seconds": laps["LapTime"].dt.total_seconds().astype(float),
                "gap_ahead_seconds": 0.0,
                "gap_behind_seconds": 0.0,
                "air_temp_c": weather_value("AirTemp", 20.0),
                "track_temp_c": weather_value("TrackTemp", 30.0),
                "humidity_pct": weather_value("Humidity", 50.0),
                "rainfall": bool(
                    weather.get("Rainfall", pd.Series([False])).fillna(False).astype(bool).any()
                ),
                "track_status": laps["TrackStatus"].astype(str).map(TRACK_STATUS).fillna("UNKNOWN"),
                "pit_in": laps["PitInTime"].notna(),
                "pit_out": laps["PitOutTime"].notna(),
                "valid_lap": laps.get("IsAccurate", pd.Series(True, index=laps.index))
                .fillna(False)
                .astype(bool),
                "data_source": "fastf1",
            }
        ).reset_index(drop=True)
        validate_lap_frame(frame)
        return frame


def _slug(value: str) -> str:
    return "-".join(
        "".join(character.lower() if character.isalnum() else " " for character in value).split()
    )


def load_fastf1_race(
    *, season: int, round_number: int, cache_dir: str | None = None
) -> tuple[Any, str, int]:
    """Load one race lazily so importing the core never requires FastF1."""

    try:
        import fastf1
    except ImportError as exc:
        raise RuntimeError("Install the data extra with: pip install -e '.[data]'") from exc
    if cache_dir:
        fastf1.Cache.enable_cache(cache_dir)
    session = fastf1.get_session(season, round_number, "R")
    session.load(telemetry=False, messages=False)
    circuit = str(session.event.get("EventName", f"Round {round_number}"))
    total_laps = int(pd.to_numeric(session.laps["LapNumber"], errors="coerce").max())
    return session, circuit, total_laps


def available_fastf1_races(
    seasons: list[int], *, cache_dir: str | None = None
) -> list[tuple[int, int]]:
    """Return scheduled championship rounds, excluding testing events."""

    try:
        import fastf1
    except ImportError as exc:
        raise RuntimeError("Install the data extra with: pip install -e '.[data]'") from exc
    if cache_dir:
        fastf1.Cache.enable_cache(cache_dir)
    races: list[tuple[int, int]] = []
    for season in sorted(set(seasons)):
        schedule = fastf1.get_event_schedule(season, include_testing=False)
        rounds = pd.to_numeric(schedule["RoundNumber"], errors="coerce").dropna().astype(int)
        races.extend((season, round_number) for round_number in rounds if round_number > 0)
    return races
