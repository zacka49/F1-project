"""Collect complete FastF1 seasons into a versioned canonical dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from f1_strategy.data.catalog import MultiRaceCollector, RaceSpec
from f1_strategy.data.fastf1_adapter import (
    FastF1Adapter,
    available_fastf1_races,
    load_fastf1_race,
)
from f1_strategy.data.storage import ParquetStore


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", nargs="+", type=int, required=True)
    parser.add_argument(
        "--max-round",
        type=int,
        help="Optional per-season cap for smoke runs; defaults to every scheduled round.",
    )
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    parser.add_argument("--cache", type=Path, default=Path("data/fastf1_cache"))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)

    def fetch(spec: RaceSpec):
        session, circuit, total_laps = load_fastf1_race(
            season=spec.season,
            round_number=spec.round_number,
            cache_dir=str(args.cache),
        )
        return FastF1Adapter().session_to_laps(
            session,
            season=spec.season,
            round_number=spec.round_number,
            circuit=circuit,
            total_laps=total_laps,
        )

    scheduled = available_fastf1_races(args.seasons, cache_dir=str(args.cache))
    specs = [
        RaceSpec(season, round_number)
        for season, round_number in scheduled
        if args.max_round is None or round_number <= args.max_round
    ]
    frame, manifest = MultiRaceCollector(ParquetStore(args.output), fetch).collect(
        specs, dataset_version=args.version, refresh=args.refresh
    )
    print(
        f"Collected {len(manifest.race_keys)} races and {len(frame)} laps "
        f"as dataset {manifest.dataset_version} ({manifest.content_sha256[:12]})"
    )


if __name__ == "__main__":
    main()
