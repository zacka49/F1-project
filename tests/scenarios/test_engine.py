import pytest


class StubPredictor:
    model_name = "stub"

    def predict_state(self, state):
        from f1_strategy.models.base import Prediction

        return Prediction(
            pace_mean_seconds=90.0 + state.tyre_age * 0.1,
            pace_std_seconds=0.4,
            pit_probability=min(0.95, state.tyre_age / 20),
            model_name=self.model_name,
            model_version="test",
        )


def test_pit_now_adds_loss_and_resets_tyre_age() -> None:
    from f1_strategy.scenarios.engine import compare_scenarios
    from f1_strategy.scenarios.schemas import RaceState, ScenarioRequest

    result = compare_scenarios(
        state=RaceState(lap_number=20, compound="MEDIUM", tyre_age=14),
        request=ScenarioRequest(
            candidate_pit_laps=(20, 22),
            next_compound="HARD",
            pit_loss_seconds=21.0,
            horizon=3,
        ),
        predictor=StubPredictor(),
    )

    pit_now = result.by_pit_lap(20)
    assert pit_now.steps[0].tyre_age == 0
    assert pit_now.pit_loss_seconds == pytest.approx(21.0)
    assert result.scenarios[0].rank == 1


def test_request_rejects_out_of_range_pit_loss() -> None:
    from f1_strategy.scenarios.schemas import ScenarioRequest

    with pytest.raises(ValueError, match="pit_loss"):
        ScenarioRequest(
            candidate_pit_laps=(20,),
            next_compound="HARD",
            pit_loss_seconds=100.0,
            horizon=3,
        )
