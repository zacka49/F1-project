import math

import pytest


def test_demo_predictor_returns_finite_shared_outputs() -> None:
    from f1_strategy.models.demo import DemoPredictor
    from f1_strategy.scenarios.schemas import RaceState

    prediction = DemoPredictor().predict_state(
        RaceState(lap_number=20, compound="MEDIUM", tyre_age=14, pace_baseline_seconds=90.0)
    )

    assert math.isfinite(prediction.pace_mean_seconds)
    assert prediction.pace_std_seconds > 0
    assert 0 <= prediction.pit_probability <= 1
    assert prediction.model_name == "demo-heuristic"


def test_registry_does_not_silently_fallback_for_unknown_model() -> None:
    from f1_strategy.models.registry import ModelRegistry, ModelUnavailableError

    registry = ModelRegistry.with_demo()
    with pytest.raises(ModelUnavailableError, match="unknown"):
        registry.get("unknown")

