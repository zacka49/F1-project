"""Validated HTTP request schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    race_id: str
    driver: str
    decision_lap: int = Field(ge=1)
    model_name: str = "demo-heuristic"


class ScenarioApiRequest(PredictionRequest):
    candidate_pit_laps: list[int] = Field(min_length=1, max_length=10)
    next_compound: str
    pit_loss_seconds: float = Field(ge=5, le=60)
    horizon: int = Field(ge=1, le=10)
    cold_tyre_penalty_seconds: float = Field(default=0.8, ge=0, le=5)
    traffic_loss_seconds: float = Field(default=0, ge=0, le=20)
    safety_car_probability: float = Field(default=0, ge=0, le=1)
    safety_car_pit_loss_discount_seconds: float = Field(default=8, ge=0, le=60)
    risk_aversion: float = Field(default=0.25, ge=0, le=3)
