"""Canonical-to-feature dataset preparation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from f1_strategy.data.schemas import validate_lap_frame
from f1_strategy.features.builder import build_lap_features


@dataclass(frozen=True)
class PreparationOutput:
    feature_path: Path
    quality_path: Path
    row_count: int
    target_rows: int


def prepare_lap_data(frame: pd.DataFrame, *, output_dir: Path) -> PreparationOutput:
    validate_lap_frame(frame)
    output_dir.mkdir(parents=True, exist_ok=True)
    featured = build_lap_features(frame)
    feature_path = output_dir / "lap_features.parquet"
    quality_path = output_dir / "quality_report.json"
    featured.to_parquet(feature_path, index=False)
    output = PreparationOutput(
        feature_path=feature_path,
        quality_path=quality_path,
        row_count=len(featured),
        target_rows=int(featured["next_lap_pace_delta_seconds"].notna().sum()),
    )
    report = {
        **{
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(output).items()
        },
        "invalid_laps": int((~frame["valid_lap"]).sum()),
        "pit_in_laps": int(frame["pit_in"].sum()),
        "pit_out_laps": int(frame["pit_out"].sum()),
        "data_sources": sorted(frame["data_source"].unique().tolist()),
    }
    quality_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return output
