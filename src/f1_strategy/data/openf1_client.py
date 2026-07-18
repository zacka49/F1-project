"""Small historical OpenF1 client used as an optional secondary data source."""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

HISTORICAL_ENDPOINTS = (
    "laps",
    "stints",
    "pit",
    "intervals",
    "race_control",
    "weather",
)


class OpenF1Error(RuntimeError):
    """Raised when OpenF1 cannot provide a valid historical response."""


@dataclass(frozen=True)
class OpenF1Bundle:
    session_key: int
    endpoints: dict[str, list[dict[str, Any]]]
    warnings: tuple[str, ...] = ()


class OpenF1Client:
    """Fetch free historical OpenF1 JSON with optional filesystem caching."""

    def __init__(
        self,
        *,
        base_url: str = "https://api.openf1.org/v1",
        cache_dir: Path | None = None,
        http_client: httpx.Client | None = None,
        timeout: float = 30.0,
        max_retries: int = 4,
        request_interval_seconds: float = 0.75,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_dir = cache_dir
        self._client = http_client or httpx.Client(base_url=self.base_url, timeout=timeout)
        self.max_retries = max_retries
        self.request_interval_seconds = request_interval_seconds
        self._sleep = sleeper
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch(
        self,
        endpoint: str,
        *,
        session_key: int,
        refresh: bool = False,
        allow_missing: bool = False,
    ) -> list[dict[str, Any]]:
        if endpoint not in HISTORICAL_ENDPOINTS:
            raise ValueError(f"unsupported OpenF1 endpoint: {endpoint}")
        if session_key <= 0:
            raise ValueError("session_key must be positive; live aliases are not historical data")
        cache_path = (
            self.cache_dir / f"openf1-{session_key}-{endpoint}.json"
            if self.cache_dir is not None
            else None
        )
        if cache_path is not None and cache_path.exists() and not refresh:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            return _validate_rows(payload, endpoint)
        try:
            response = self._get_with_backoff(endpoint, session_key)
            if response.status_code == 404 and allow_missing:
                return []
            response.raise_for_status()
            rows = _validate_rows(response.json(), endpoint)
        except (httpx.HTTPError, ValueError, json.JSONDecodeError) as exc:
            raise OpenF1Error(f"OpenF1 {endpoint} request failed: {exc}") from exc
        if cache_path is not None:
            temp = cache_path.with_name(f".{cache_path.name}.{uuid.uuid4().hex}.tmp")
            try:
                temp.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
                os.replace(temp, cache_path)
            finally:
                temp.unlink(missing_ok=True)
        return rows

    def historical_bundle(self, session_key: int, *, refresh: bool = False) -> OpenF1Bundle:
        endpoints: dict[str, list[dict[str, Any]]] = {}
        warnings: list[str] = []
        for index, endpoint in enumerate(HISTORICAL_ENDPOINTS):
            endpoints[endpoint] = self.fetch(
                endpoint,
                session_key=session_key,
                refresh=refresh,
                allow_missing=True,
            )
            if not endpoints[endpoint]:
                warnings.append(
                    f"OpenF1 endpoint '{endpoint}' returned no data for session {session_key}."
                )
            if index < len(HISTORICAL_ENDPOINTS) - 1 and self.request_interval_seconds:
                self._sleep(self.request_interval_seconds)
        return OpenF1Bundle(
            session_key=session_key, endpoints=endpoints, warnings=tuple(warnings)
        )

    def _get_with_backoff(self, endpoint: str, session_key: int) -> httpx.Response:
        for attempt in range(self.max_retries + 1):
            response = self._client.get(f"/{endpoint}", params={"session_key": session_key})
            if response.status_code == 404:
                return response
            if response.status_code != 429 or attempt == self.max_retries:
                response.raise_for_status()
                return response
            retry_after = response.headers.get("Retry-After")
            try:
                delay = float(retry_after) if retry_after is not None else 2**attempt
            except ValueError:
                delay = float(2**attempt)
            self._sleep(max(0.5, min(delay, 30.0)))
        raise AssertionError("unreachable")


def _validate_rows(payload: Any, endpoint: str) -> list[dict[str, Any]]:
    if not isinstance(payload, list) or any(not isinstance(row, dict) for row in payload):
        raise OpenF1Error(f"OpenF1 {endpoint} response must be a list of objects")
    return payload
