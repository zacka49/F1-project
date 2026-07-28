"""FastAPI application factory and demo service."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException

from f1_strategy import __version__
from f1_strategy.api.dependencies import LapRepository
from f1_strategy.api.schemas import PredictionRequest, ScenarioApiRequest
from f1_strategy.models.registry import ModelRegistry, ModelUnavailableError
from f1_strategy.scenarios.engine import compare_scenarios
from f1_strategy.scenarios.schemas import ScenarioRequest


def create_app(
    repository: LapRepository | None = None, registry: ModelRegistry | None = None
) -> FastAPI:
    repo = repository or LapRepository.demo()
    models = registry or ModelRegistry.with_demo()
    app = FastAPI(title="F1 Race Strategy Intelligence API", version=__version__)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "mode": "demo", "version": __version__}

    @app.get("/models")
    def list_models() -> list[dict[str, object]]:
        return [asdict(entry) for entry in models.entries()]

    @app.get("/models/evidence")
    def model_evidence() -> dict[str, object]:
        report_path = (
            Path(__file__).resolve().parents[3] / "data" / "demo" / "framework_comparison.json"
        )
        if not report_path.exists():
            raise HTTPException(
                status_code=503,
                detail="Framework evidence has not been generated. Run scripts/evaluate_models.py.",
            )
        return json.loads(report_path.read_text(encoding="utf-8"))

    @app.get("/models/evaluation")
    def model_evaluation() -> dict[str, object]:
        report_path = (
            Path(__file__).resolve().parents[3] / "data" / "demo" / "model_evaluation.json"
        )
        if not report_path.exists():
            raise HTTPException(
                status_code=503,
                detail="Dashboard evidence has not been generated. Run scripts/evaluate_models.py.",
            )
        return json.loads(report_path.read_text(encoding="utf-8"))

    @app.get("/models/historical-evidence")
    def historical_model_evidence() -> dict[str, object]:
        report_path = (
            Path(__file__).resolve().parents[3] / "data" / "demo" / "historical_baseline.json"
        )
        if not report_path.exists():
            raise HTTPException(status_code=503, detail="Historical evidence is unavailable.")
        return json.loads(report_path.read_text(encoding="utf-8"))

    @app.get("/governance/status")
    def governance_status() -> dict[str, object]:
        path = Path(__file__).resolve().parents[3] / "data" / "demo" / "governance_snapshot.json"
        if not path.exists():
            raise HTTPException(status_code=503, detail="Governance snapshot is unavailable.")
        return json.loads(path.read_text(encoding="utf-8"))

    @app.get("/governance/model-registry")
    def governance_model_registry() -> dict[str, object]:
        path = Path(__file__).resolve().parents[3] / "data" / "demo" / "model_registry.json"
        if not path.exists():
            raise HTTPException(status_code=503, detail="Model registry snapshot is unavailable.")
        return json.loads(path.read_text(encoding="utf-8"))

    @app.get("/races")
    def list_races() -> list[dict[str, object]]:
        return repo.races()

    @app.get("/races/{race_id}/drivers")
    def list_drivers(race_id: str) -> list[dict[str, object]]:
        try:
            return repo.drivers(race_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/races/{race_id}/drivers/{driver}/laps")
    def list_laps(race_id: str, driver: str) -> list[dict[str, object]]:
        try:
            return repo.laps(race_id, driver)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/predict")
    def predict(request: PredictionRequest) -> dict[str, object]:
        try:
            model = models.get(request.model_name)
            state = repo.state(request.race_id, request.driver, request.decision_lap)
        except ModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return asdict(model.predict_state(state))

    @app.post("/scenarios/compare")
    def scenarios(request: ScenarioApiRequest) -> dict[str, object]:
        try:
            model = models.get(request.model_name)
            state = repo.state(request.race_id, request.driver, request.decision_lap)
            comparison = compare_scenarios(
                state=state,
                request=ScenarioRequest(
                    candidate_pit_laps=tuple(request.candidate_pit_laps),
                    next_compound=request.next_compound,
                    pit_loss_seconds=request.pit_loss_seconds,
                    horizon=request.horizon,
                    cold_tyre_penalty_seconds=request.cold_tyre_penalty_seconds,
                    traffic_loss_seconds=request.traffic_loss_seconds,
                    safety_car_probability=request.safety_car_probability,
                    safety_car_pit_loss_discount_seconds=(
                        request.safety_car_pit_loss_discount_seconds
                    ),
                    risk_aversion=request.risk_aversion,
                ),
                predictor=model,
            )
        except ModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return asdict(comparison)

    @app.get("/races/{race_id}/drivers/{driver}/strategy-outcome")
    def strategy_outcome(race_id: str, driver: str, decision_lap: int) -> dict[str, object]:
        try:
            return repo.strategy_outcome(race_id, driver, decision_lap)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


app = create_app()
