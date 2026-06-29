"""Fetch and cache one FastF1 race as canonical Parquet."""

from __future__ import annotations

import argparse
from pathlib import Path

from f1_strategy.data.fastf1_adapter import FastF1Adapter, load_fastf1_race
from f1_strategy.data.storage import ParquetStore


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--round", dest="round_number", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    parser.add_argument("--cache", type=Path, default=Path("data/fastf1_cache"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    session, circuit, total_laps = load_fastf1_race(
        season=args.season, round_number=args.round_number, cache_dir=str(args.cache)
    )
    frame = FastF1Adapter().session_to_laps(
        session,
        season=args.season,
        round_number=args.round_number,
        circuit=circuit,
        total_laps=total_laps,
    )
    key = str(frame["race_id"].iloc[0])
    path = ParquetStore(args.output).write_atomic(
        key, frame, metadata={"source": "fastf1", "season": args.season, "round": args.round_number}
    )
    print(f"Wrote {len(frame)} laps to {path}")


if __name__ == "__main__":
    main()

