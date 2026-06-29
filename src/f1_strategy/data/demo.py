"""Deterministic synthetic-but-realistic demo race."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from f1_strategy.data.schemas import validate_lap_frame


@dataclass(frozen=True)
class DemoBundleMetadata:
    row_count: int
    race_id: str
    seed: int
    csv_sha256: str


def generate_demo_laps(seed: int = 7) -> pd.DataFrame:
    """Create a compact fictional race with credible stint dynamics."""

    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    schedules = {
        "NOVA": ((1, 20, "MEDIUM"), (21, 43, "HARD"), (44, 58, "SOFT")),
        "APEX": ((1, 17, "SOFT"), (18, 40, "HARD"), (41, 58, "MEDIUM")),
    }
    base_pace = {"NOVA": 90.1, "APEX": 90.35}
    degradation = {"SOFT": 0.085, "MEDIUM": 0.055, "HARD": 0.035}
    for driver_index, (driver, stints) in enumerate(schedules.items(), start=1):
        stint_by_lap = {
            lap: (stint_number, start, end, compound)
            for stint_number, (start, end, compound) in enumerate(stints, start=1)
            for lap in range(start, end + 1)
        }
        for lap in range(1, 59):
            stint, start, end, compound = stint_by_lap[lap]
            tyre_age = lap - start
            pit_in = lap == end and lap < 58
            pit_out = lap == start and lap > 1
            track_status = "VSC" if lap in {32, 33} else "GREEN"
            lap_time = (
                base_pace[driver]
                + degradation[compound] * tyre_age
                + 0.18 * np.sin(lap / 6)
                + rng.normal(0, 0.12)
            )
            if pit_in:
                lap_time += 17.0
            if pit_out:
                lap_time += 4.5
            if track_status == "VSC":
                lap_time += 7.0
            rows.append(
                {
                    "race_id": "demo-2025-nova-gp",
                    "season": 2025,
                    "round": 1,
                    "circuit": "Nova International Circuit",
                    "total_laps": 58,
                    "driver": driver,
                    "team": "Orion Racing" if driver == "NOVA" else "Vertex Motorsport",
                    "grid_position": driver_index,
                    "position": driver_index if lap < 45 else 3 - driver_index,
                    "lap_number": lap,
                    "stint": stint,
                    "compound": compound,
                    "tyre_age": tyre_age,
                    "lap_time_seconds": round(float(lap_time), 4),
                    "gap_ahead_seconds": 0.0 if driver_index == 1 else round(2.5 + lap * 0.03, 3),
                    "gap_behind_seconds": round(2.5 + lap * 0.03, 3) if driver_index == 1 else 0.0,
                    "air_temp_c": round(25.0 + 0.7 * np.sin(lap / 12), 3),
                    "track_temp_c": round(39.0 - lap * 0.04, 3),
                    "humidity_pct": round(48.0 + lap * 0.08, 3),
                    "rainfall": False,
                    "track_status": track_status,
                    "pit_in": pit_in,
                    "pit_out": pit_out,
                    "valid_lap": True,
                    "data_source": "demo",
                }
            )
    frame = pd.DataFrame(rows).sort_values(["driver", "lap_number"]).reset_index(drop=True)
    validate_lap_frame(frame)
    return frame


def write_demo_bundle(directory: Path, seed: int = 7) -> DemoBundleMetadata:
    """Write reproducible demo CSV and provenance metadata."""

    directory.mkdir(parents=True, exist_ok=True)
    frame = generate_demo_laps(seed)
    csv_text = frame.to_csv(index=False, lineterminator="\n")
    digest = hashlib.sha256(csv_text.encode("utf-8")).hexdigest()
    metadata = DemoBundleMetadata(len(frame), str(frame["race_id"].iloc[0]), seed, digest)
    (directory / "race_laps.csv").write_text(csv_text, encoding="utf-8", newline="")
    (directory / "metadata.json").write_text(
        json.dumps(asdict(metadata), indent=2) + "\n", encoding="utf-8"
    )
    return metadata

