"""Cache one free historical OpenF1 session bundle."""

from __future__ import annotations

import argparse
from pathlib import Path

from f1_strategy.data.openf1_client import OpenF1Client


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session-key", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/openf1_cache"))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    bundle = OpenF1Client(cache_dir=args.output).historical_bundle(
        args.session_key, refresh=args.refresh
    )
    counts = ", ".join(f"{name}={len(rows)}" for name, rows in bundle.endpoints.items())
    print(f"Cached OpenF1 session {bundle.session_key}: {counts}")
    for warning in bundle.warnings:
        print(f"WARNING: {warning}")


if __name__ == "__main__":
    main()
