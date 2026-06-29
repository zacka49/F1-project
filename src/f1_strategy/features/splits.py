"""Chronological race-level partitioning."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SplitManifest:
    train_races: tuple[str, ...]
    validation_races: tuple[str, ...]
    test_races: tuple[str, ...]
    manifest_hash: str


def chronological_race_split(
    frame: pd.DataFrame, *, train_end: int, validation_year: int, test_year: int
) -> SplitManifest:
    """Partition complete race IDs by season and prove isolation."""

    race_year = frame[["race_id", "season"]].drop_duplicates()
    if race_year["race_id"].duplicated().any():
        raise ValueError("a race_id maps to multiple seasons")
    train = tuple(sorted(race_year.loc[race_year["season"] <= train_end, "race_id"].astype(str)))
    validation = tuple(
        sorted(race_year.loc[race_year["season"] == validation_year, "race_id"].astype(str))
    )
    test = tuple(sorted(race_year.loc[race_year["season"] == test_year, "race_id"].astype(str)))
    sets = (set(train), set(validation), set(test))
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise ValueError("race IDs cross chronological partitions")
    if not train or not validation or not test:
        raise ValueError("train, validation, and test partitions must all contain races")
    payload = {"train": train, "validation": validation, "test": test}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return SplitManifest(train, validation, test, digest)

