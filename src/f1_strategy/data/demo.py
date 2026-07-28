"""Deterministic F1 teaching dataset for library and model visualisation."""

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
    """Create a clean multi-race F1 dataset with learnable tyre-age patterns.

    This is intentionally fictional. Four compact races give each library repeated,
    low-noise examples of compound degradation and a visible pit-window signal.
    """

    rng = np.random.default_rng(seed)
    races = (
        ("teaching-2025-azure-gp", 1, "Azure Park"),
        ("teaching-2025-ember-gp", 2, "Ember Ring"),
        ("teaching-2025-solis-gp", 3, "Solis Circuit"),
        ("teaching-2025-vertex-gp", 4, "Vertex Raceway"),
    )
    drivers = (
        ("NOVA", "Orion Racing", 89.70, 20),
        ("APEX", "Vertex Motorsport", 89.90, 21),
        ("COMET", "Helios GP", 90.10, 22),
        ("PULSE", "Aurora Racing", 90.30, 23),
    )
    rows: list[dict[str, object]] = []
    total_laps = 42
    for race_index, (race_id, round_number, circuit) in enumerate(races):
        circuit_offset = 0.18 * race_index
        for grid_position, (driver, team, base_pace, pit_lap) in enumerate(drivers, start=1):
            pit_lap += race_index % 2
            for lap in range(1, total_laps + 1):
                first_stint = lap <= pit_lap
                compound = "MEDIUM" if first_stint else "HARD"
                stint = 1 if first_stint else 2
                stint_start = 1 if first_stint else pit_lap + 1
                tyre_age = lap - stint_start
                pit_in = lap == pit_lap
                pit_out = lap == pit_lap + 1
                degradation = 0.060 if compound == "MEDIUM" else 0.030
                lap_time = base_pace + circuit_offset + degradation * tyre_age
                lap_time += 0.015 * np.sin(lap / 4 + grid_position) + rng.normal(0, 0.008)
                if pit_in:
                    lap_time += 18.0
                elif pit_out:
                    lap_time += 3.0
                rows.append(
                    {
                        "race_id": race_id,
                        "season": 2025,
                        "round": round_number,
                        "circuit": circuit,
                        "total_laps": total_laps,
                        "driver": driver,
                        "team": team,
                        "grid_position": grid_position,
                        "position": grid_position,
                        "lap_number": lap,
                        "stint": stint,
                        "compound": compound,
                        "tyre_age": tyre_age,
                        "lap_time_seconds": round(float(lap_time), 4),
                        "gap_ahead_seconds": round((grid_position - 1) * 1.8 + lap * 0.02, 3),
                        "gap_behind_seconds": round((4 - grid_position) * 1.8 + lap * 0.02, 3),
                        "air_temp_c": round(24.0 + race_index * 0.8 + lap * 0.01, 3),
                        "track_temp_c": round(36.0 + race_index * 1.1 - lap * 0.03, 3),
                        "humidity_pct": round(45.0 + race_index * 2.0, 3),
                        "rainfall": False,
                        "track_status": "GREEN",
                        "pit_in": pit_in,
                        "pit_out": pit_out,
                        "valid_lap": True,
                        "data_source": "teaching_demo",
                    }
                )
    frame = (
        pd.DataFrame(rows).sort_values(["race_id", "driver", "lap_number"]).reset_index(drop=True)
    )
    validate_lap_frame(frame)
    return frame


def write_demo_bundle(directory: Path, seed: int = 7) -> DemoBundleMetadata:
    """Write reproducible CSV and provenance metadata for the F1 teaching dataset."""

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
