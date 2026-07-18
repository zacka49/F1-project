"""Versioned multi-race dataset catalog and collection orchestration."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from f1_strategy.data.schemas import validate_lap_frame
from f1_strategy.data.storage import ParquetStore


@dataclass(frozen=True, order=True)
class RaceSpec:
    """A stable identifier for one race session to collect."""

    season: int
    round_number: int

    @property
    def key(self) -> str:
        return f"{self.season}-{self.round_number:02d}"


@dataclass(frozen=True)
class DatasetManifest:
    """Reproducibility record for a materialised canonical dataset."""

    dataset_version: str
    generated_at: str
    race_keys: tuple[str, ...]
    row_count: int
    content_sha256: str
    source: str

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")


RaceFetcher = Callable[[RaceSpec], pd.DataFrame]


class MultiRaceCollector:
    """Collect canonical races with per-race caching and a combined manifest."""

    def __init__(
        self, store: ParquetStore, fetcher: RaceFetcher, *, source: str = "fastf1"
    ) -> None:
        self.store = store
        self.fetcher = fetcher
        self.source = source

    def collect(
        self,
        specs: list[RaceSpec],
        *,
        dataset_version: str,
        refresh: bool = False,
    ) -> tuple[pd.DataFrame, DatasetManifest]:
        if not specs:
            raise ValueError("at least one race must be requested")
        if not dataset_version.strip():
            raise ValueError("dataset_version cannot be empty")
        frames: list[pd.DataFrame] = []
        keys: list[str] = []
        requested_specs = sorted(set(specs))
        requested_keys = tuple(f"{self.source}-{spec.key}" for spec in requested_specs)
        for spec in requested_specs:
            cache_key = f"{self.source}-{spec.key}"
            if self.store.exists(cache_key) and not refresh:
                frame = self.store.read(cache_key)
            else:
                try:
                    frame = self.fetcher(spec)
                except Exception as exc:
                    self._write_progress(
                        dataset_version,
                        requested_keys=requested_keys,
                        completed_keys=tuple(keys),
                        status="interrupted",
                        failed_key=cache_key,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    raise
                validate_lap_frame(frame)
                self.store.write_atomic(
                    cache_key,
                    frame,
                    metadata={
                        "source": self.source,
                        "season": spec.season,
                        "round": spec.round_number,
                    },
                )
            validate_lap_frame(frame)
            frames.append(frame)
            keys.append(cache_key)
            self._write_progress(
                dataset_version,
                requested_keys=requested_keys,
                completed_keys=tuple(keys),
                status="collecting",
            )

        combined = pd.concat(frames, ignore_index=True).sort_values(
            ["season", "round", "driver", "lap_number"]
        ).reset_index(drop=True)
        validate_lap_frame(combined)
        stable_csv = combined.to_csv(index=False, lineterminator="\n")
        digest = hashlib.sha256(stable_csv.encode("utf-8")).hexdigest()
        manifest = DatasetManifest(
            dataset_version=dataset_version,
            generated_at=datetime.now(UTC).isoformat(),
            race_keys=tuple(keys),
            row_count=len(combined),
            content_sha256=digest,
            source=self.source,
        )
        self.store.write_atomic(
            f"dataset-{dataset_version}", combined, metadata=asdict(manifest)
        )
        manifest.write(self.store.root / f"dataset-{dataset_version}.manifest.json")
        self._write_progress(
            dataset_version,
            requested_keys=requested_keys,
            completed_keys=tuple(keys),
            status="complete",
        )
        return combined, manifest

    def _write_progress(
        self,
        dataset_version: str,
        *,
        requested_keys: tuple[str, ...],
        completed_keys: tuple[str, ...],
        status: str,
        failed_key: str | None = None,
        error: str | None = None,
    ) -> None:
        payload = {
            "dataset_version": dataset_version,
            "updated_at": datetime.now(UTC).isoformat(),
            "status": status,
            "requested_count": len(requested_keys),
            "completed_count": len(completed_keys),
            "requested_keys": requested_keys,
            "completed_keys": completed_keys,
            "failed_key": failed_key,
            "error": error,
        }
        path = self.store.root / f"dataset-{dataset_version}.progress.json"
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
