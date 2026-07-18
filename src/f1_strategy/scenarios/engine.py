"""Pure, explicit pit-window scenario arithmetic."""

from __future__ import annotations

import math
from dataclasses import replace

from f1_strategy.models.base import StatePredictor
from f1_strategy.scenarios.schemas import (
    RaceState,
    ScenarioComparison,
    ScenarioRequest,
    ScenarioResult,
    ScenarioStep,
)


def compare_scenarios(
    *, state: RaceState, request: ScenarioRequest, predictor: StatePredictor
) -> ScenarioComparison:
    """Roll each candidate strategy forward over the requested short horizon."""

    unranked: list[ScenarioResult] = []
    for pit_lap in request.candidate_pit_laps:
        if not state.lap_number <= pit_lap < state.lap_number + request.horizon:
            raise ValueError("candidate pit laps must fall inside the scenario horizon")
        working = state
        steps: list[ScenarioStep] = []
        cumulative = 0.0
        variance = 0.0
        expected_pit_loss = request.pit_loss_seconds - (
            request.safety_car_probability * request.safety_car_pit_loss_discount_seconds
        )
        for offset in range(request.horizon):
            simulated_lap = state.lap_number + offset
            pitting = simulated_lap == pit_lap
            if pitting:
                working = replace(working, compound=request.next_compound.upper(), tyre_age=0)
            prediction = predictor.predict_state(working)
            lap_seconds = prediction.pace_mean_seconds
            if pitting:
                lap_seconds += (
                    expected_pit_loss
                    + request.cold_tyre_penalty_seconds
                    + request.traffic_loss_seconds
                )
                variance += (
                    request.safety_car_probability
                    * (1 - request.safety_car_probability)
                    * request.safety_car_pit_loss_discount_seconds**2
                )
            cumulative += lap_seconds
            variance += prediction.pace_std_seconds**2
            steps.append(
                ScenarioStep(
                    lap_number=simulated_lap + 1,
                    compound=working.compound,
                    tyre_age=working.tyre_age,
                    expected_seconds=lap_seconds,
                    uncertainty_seconds=prediction.pace_std_seconds,
                    pit_probability=prediction.pit_probability,
                )
            )
            working = replace(
                working, lap_number=working.lap_number + 1, tyre_age=working.tyre_age + 1
            )
        uncertainty = math.sqrt(variance)
        unranked.append(
            ScenarioResult(
                pit_lap=pit_lap,
                rank=0,
                expected_total_seconds=cumulative,
                uncertainty_seconds=uncertainty,
                pit_loss_seconds=request.pit_loss_seconds,
                expected_pit_loss_seconds=expected_pit_loss,
                risk_adjusted_total_seconds=cumulative + request.risk_aversion * uncertainty,
                downside_total_seconds=cumulative + 1.645 * uncertainty,
                expected_positions_lost=0.0,
                steps=tuple(steps),
            )
        )
    best_total = min(item.expected_total_seconds for item in unranked)
    with_position_risk = [
        replace(
            item,
            expected_positions_lost=max(0.0, (item.expected_total_seconds - best_total) / 20.0),
        )
        for item in unranked
    ]
    ordered = sorted(
        with_position_risk,
        key=lambda item: (item.risk_adjusted_total_seconds, item.pit_lap),
    )
    ranked = tuple(replace(item, rank=index) for index, item in enumerate(ordered, start=1))
    return ScenarioComparison(
        model_name=predictor.model_name,
        scenarios=ranked,
        assumptions={
            "pit_loss_seconds": request.pit_loss_seconds,
            "cold_tyre_penalty_seconds": request.cold_tyre_penalty_seconds,
            "horizon": request.horizon,
            "next_compound": request.next_compound.upper(),
            "traffic_loss_seconds": request.traffic_loss_seconds,
            "safety_car_probability": request.safety_car_probability,
            "safety_car_pit_loss_discount_seconds": (
                request.safety_car_pit_loss_discount_seconds
            ),
            "risk_aversion": request.risk_aversion,
        },
        warnings=(
            "Safety-car probability and traffic loss are user-supplied scenario assumptions, "
            "not forecasts.",
            "Expected positions lost is a coarse time-loss proxy; rival reactions are not yet "
            "simulated car by car.",
        ),
    )
