"""Small resilient client for the strategy API."""

from __future__ import annotations

from typing import Any

import httpx


class BackendUnavailable(RuntimeError):
    """Raised when the web application cannot reach the API."""


class ApiResponseError(RuntimeError):
    """Raised when the API rejects a customer request."""


class StrategyApiClient:
    def __init__(
        self, base_url: str, *, http_client: httpx.Client | None = None, timeout: float = 10.0
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = http_client or httpx.Client(base_url=self.base_url, timeout=timeout)

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._client.request(method, path, **kwargs)
            response.raise_for_status()
        except httpx.RequestError as exc:
            raise BackendUnavailable(
                f"Cannot reach the strategy API at {self.base_url}. Start the API and retry."
            ) from exc
        except httpx.HTTPStatusError as exc:
            try:
                detail = exc.response.json().get("detail", exc.response.text)
            except ValueError:
                detail = exc.response.text
            raise ApiResponseError(f"API request failed: {detail}") from exc
        return response.json()

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def models(self) -> list[dict[str, Any]]:
        return self._request("GET", "/models")

    def model_evidence(self) -> dict[str, Any]:
        return self._request("GET", "/models/evidence")

    def historical_model_evidence(self) -> dict[str, Any]:
        return self._request("GET", "/models/historical-evidence")

    def model_evaluation(self) -> dict[str, Any]:
        return self._request("GET", "/models/evaluation")

    def governance_status(self) -> dict[str, Any]:
        return self._request("GET", "/governance/status")

    def governance_model_registry(self) -> dict[str, Any]:
        return self._request("GET", "/governance/model-registry")

    def races(self) -> list[dict[str, Any]]:
        return self._request("GET", "/races")

    def drivers(self, race_id: str) -> list[dict[str, Any]]:
        return self._request("GET", f"/races/{race_id}/drivers")

    def laps(self, race_id: str, driver: str) -> list[dict[str, Any]]:
        return self._request("GET", f"/races/{race_id}/drivers/{driver}/laps")

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/predict", json=payload)

    def compare_scenarios(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/scenarios/compare", json=payload)

    def strategy_outcome(self, race_id: str, driver: str, decision_lap: int) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/races/{race_id}/drivers/{driver}/strategy-outcome",
            params={"decision_lap": decision_lap},
        )
