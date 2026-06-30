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
        for offset in range(request.horizon):
            simulated_lap = state.lap_number + offset
            pitting = simulated_lap == pit_lap
            if pitting:
                working = replace(working, compound=request.next_compound.upper(), tyre_age=0)
            prediction = predictor.predict_state(working)
            lap_seconds = prediction.pace_mean_seconds
            if pitting:
                lap_seconds += request.pit_loss_seconds + request.cold_tyre_penalty_seconds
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
        unranked.append(
            ScenarioResult(
                pit_lap=pit_lap,
                rank=0,
                expected_total_seconds=cumulative,
                uncertainty_seconds=math.sqrt(variance),
                pit_loss_seconds=request.pit_loss_seconds,
                steps=tuple(steps),
            )
        )
    ordered = sorted(unranked, key=lambda item: (item.expected_total_seconds, item.pit_lap))
    ranked = tuple(replace(item, rank=index) for index, item in enumerate(ordered, start=1))
    return ScenarioComparison(
        model_name=predictor.model_name,
        scenarios=ranked,
        assumptions={
            "pit_loss_seconds": request.pit_loss_seconds,
            "cold_tyre_penalty_seconds": request.cold_tyre_penalty_seconds,
            "horizon": request.horizon,
            "next_compound": request.next_compound.upper(),
        },
        warnings=(
            "Historical decision-support estimate; safety cars and rival reactions "
            "are not forecast.",
        ),
    )
