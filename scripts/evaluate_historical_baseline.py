"""Evaluate a real canonical dataset with race-isolated chronological splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from f1_strategy.features.builder import build_lap_features
from f1_strategy.features.splits import chronological_race_split
from f1_strategy.models.baselines import evaluate_chronological_baseline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--train-end", type=int, default=2023)
    parser.add_argument("--validation-year", type=int, default=2024)
    parser.add_argument("--test-year", type=int, default=2025)
    parser.add_argument("--report", type=Path, default=Path("artifacts/historical-baseline.json"))
    args = parser.parse_args()
    featured = build_lap_features(pd.read_parquet(args.dataset))
    manifest = chronological_race_split(
        featured,
        train_end=args.train_end,
        validation_year=args.validation_year,
        test_year=args.test_year,
    )
    reports = evaluate_chronological_baseline(featured, manifest)
    payload = {
        "split_manifest_hash": manifest.manifest_hash,
        "reports": {name: report.to_dict() for name, report in reports.items()},
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote chronological baseline report to {args.report}")


if __name__ == "__main__":
    main()
