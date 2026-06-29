"""Prepare canonical lap files for modelling."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from f1_strategy.data.processing import prepare_lap_data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    frame = pd.concat([pd.read_parquet(path) for path in args.inputs], ignore_index=True)
    result = prepare_lap_data(frame, output_dir=args.output)
    print(f"Prepared {result.row_count} rows at {result.feature_path}")


if __name__ == "__main__":
    main()
