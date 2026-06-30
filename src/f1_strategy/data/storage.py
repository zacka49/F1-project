"""Atomic local Parquet storage with sidecar provenance."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, cast

import pandas as pd


class ParquetStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        if not key or any(character in key for character in '\\/:*?"<>|'):
            raise ValueError("cache key must be a safe filename")
        return self.root / f"{key}.parquet"

    def write_atomic(
        self, key: str, frame: pd.DataFrame, *, metadata: dict[str, Any] | None = None
    ) -> Path:
        destination = self._path(key)
        token = uuid.uuid4().hex
        temp_data = self.root / f".{key}.{token}.parquet.tmp"
        temp_meta = self.root / f".{key}.{token}.json.tmp"
        try:
            frame.to_parquet(temp_data, index=False)
            temp_meta.write_text(json.dumps(metadata or {}, indent=2) + "\n", encoding="utf-8")
            os.replace(temp_data, destination)
            os.replace(temp_meta, destination.with_suffix(".json"))
        finally:
            temp_data.unlink(missing_ok=True)
            temp_meta.unlink(missing_ok=True)
        return destination

    def read(self, key: str) -> pd.DataFrame:
        return pd.read_parquet(self._path(key))

    def read_metadata(self, key: str) -> dict[str, Any]:
        payload = json.loads(self._path(key).with_suffix(".json").read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("metadata sidecar must contain a JSON object")
        return cast(dict[str, Any], payload)

    def exists(self, key: str) -> bool:
        return self._path(key).exists()
