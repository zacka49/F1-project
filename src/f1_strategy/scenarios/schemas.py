"""Scenario input and output value objects."""

from __future__ import annotations

from dataclasses import dataclass, field

COMPOUNDS = {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"}


@dataclass(frozen=True)
class RaceState:
    lap_number: int
    compound: str
    tyre_age: int
    position: int = 1
    pace_baseline_seconds: float = 90.0


@dataclass(frozen=True)
class ScenarioRequest:
    candidate_pit_laps: tuple[int, ...]
    next_compound: str
    pit_loss_seconds: float
    horizon: int
    cold_tyre_penalty_seconds: float = 0.8

    def __post_init__(self) -> None:
        if not 1 <= self.horizon <= 10:
            raise ValueError("horizon must be between 1 and 10")
        if not 5 <= self.pit_loss_seconds <= 60:
            raise ValueError("pit_loss_seconds must be between 5 and 60")
        if self.next_compound.upper() not in COMPOUNDS:
            raise ValueError(f"unsupported compound: {self.next_compound}")
        if not self.candidate_pit_laps:
            raise ValueError("candidate_pit_laps cannot be empty")


@dataclass(frozen=True)
class ScenarioStep:
    lap_number: int
    compound: str
    tyre_age: int
    expected_seconds: float
    uncertainty_seconds: float
    pit_probability: float


@dataclass(frozen=True)
class ScenarioResult:
    pit_lap: int
    rank: int
    expected_total_seconds: float
    uncertainty_seconds: float
    pit_loss_seconds: float
    steps: tuple[ScenarioStep, ...]


@dataclass(frozen=True)
class ScenarioComparison:
    model_name: str
    scenarios: tuple[ScenarioResult, ...]
    assumptions: dict[str, float | int | str]
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def by_pit_lap(self, pit_lap: int) -> ScenarioResult:
        for scenario in self.scenarios:
            if scenario.pit_lap == pit_lap:
                return scenario
        raise KeyError(f"pit lap not found: {pit_lap}")

