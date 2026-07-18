from __future__ import annotations

import httpx
import pytest


def test_openf1_historical_client_validates_and_caches(tmp_path) -> None:
    from f1_strategy.data.openf1_client import OpenF1Client

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert request.url.params["session_key"] == "9158"
        return httpx.Response(200, json=[{"lap_number": 1}])

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://api.openf1.org/v1"
    )
    client = OpenF1Client(cache_dir=tmp_path, http_client=http_client)

    assert client.fetch("laps", session_key=9158) == [{"lap_number": 1}]
    assert client.fetch("laps", session_key=9158) == [{"lap_number": 1}]
    assert calls == 1

    with pytest.raises(ValueError, match="historical"):
        client.fetch("laps", session_key=0)


def test_openf1_retries_rate_limits() -> None:
    from f1_strategy.data.openf1_client import OpenF1Client

    calls = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "0.5"})
        return httpx.Response(200, json=[{"lap_number": 1}])

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://api.openf1.org/v1"
    )
    client = OpenF1Client(http_client=http_client, sleeper=sleeps.append)

    assert client.fetch("laps", session_key=9158) == [{"lap_number": 1}]
    assert calls == 2
    assert sleeps == [0.5]


def test_openf1_bundle_records_optional_missing_endpoint() -> None:
    from f1_strategy.data.openf1_client import HISTORICAL_ENDPOINTS, OpenF1Client

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/intervals"):
            return httpx.Response(404)
        return httpx.Response(200, json=[{"value": 1}])

    http_client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://api.openf1.org/v1"
    )
    client = OpenF1Client(
        http_client=http_client,
        request_interval_seconds=0,
        sleeper=lambda _: None,
    )

    bundle = client.historical_bundle(9158)

    assert set(bundle.endpoints) == set(HISTORICAL_ENDPOINTS)
    assert bundle.endpoints["intervals"] == []
    assert any("intervals" in warning for warning in bundle.warnings)
