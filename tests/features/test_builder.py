import pandas as pd
import pytest


def test_next_lap_target_uses_immediate_next_valid_racing_lap() -> None:
    from f1_strategy.data.demo import generate_demo_laps
    from f1_strategy.features.builder import build_lap_features

    featured = build_lap_features(generate_demo_laps(seed=7))
    driver = featured["driver"].iloc[0]
    current = featured.query("driver == @driver and lap_number == 10").iloc[0]
    following = featured.query("driver == @driver and lap_number == 11").iloc[0]

    assert current["next_lap_pace_delta_seconds"] == pytest.approx(
        following["pace_delta_seconds"]
    )


def test_future_lap_mutation_does_not_change_current_features() -> None:
    from f1_strategy.data.demo import generate_demo_laps
    from f1_strategy.features.builder import MODEL_FEATURE_COLUMNS, build_lap_features

    laps = generate_demo_laps(seed=7)
    baseline = build_lap_features(laps)
    changed = laps.copy()
    changed.loc[changed["lap_number"] > 20, "lap_time_seconds"] += 99
    rebuilt = build_lap_features(changed)

    pd.testing.assert_frame_equal(
        baseline.loc[baseline["lap_number"] <= 20, MODEL_FEATURE_COLUMNS].reset_index(drop=True),
        rebuilt.loc[rebuilt["lap_number"] <= 20, MODEL_FEATURE_COLUMNS].reset_index(drop=True),
    )


def test_pit_target_looks_forward_three_laps() -> None:
    from f1_strategy.data.demo import generate_demo_laps
    from f1_strategy.features.builder import build_lap_features

    featured = build_lap_features(generate_demo_laps(seed=7))
    driver = featured["driver"].iloc[0]
    pit_lap = int(featured.query("driver == @driver and pit_in")["lap_number"].iloc[0])

    assert featured.query("driver == @driver and lap_number == @pit_lap - 3")[
        "pit_within_3_laps"
    ].iloc[0]
    assert not featured.query("driver == @driver and lap_number == @pit_lap - 4")[
        "pit_within_3_laps"
    ].iloc[0]

