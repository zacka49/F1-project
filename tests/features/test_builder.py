import pandas as pd
import pytest


def test_next_lap_target_uses_immediate_next_valid_racing_lap() -> None:
    from f1_strategy.data.demo import generate_demo_laps
    from f1_strategy.features.builder import build_lap_features

    featured = build_lap_features(generate_demo_laps(seed=7))
    driver = featured["driver"].iloc[0]
    driver_rows = featured.loc[featured["driver"].eq(driver)]
    current = driver_rows.loc[driver_rows["lap_number"].eq(10)].iloc[0]
    following = driver_rows.loc[driver_rows["lap_number"].eq(11)].iloc[0]

    assert current["next_lap_pace_delta_seconds"] == pytest.approx(following["pace_delta_seconds"])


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
    driver_rows = featured.loc[featured["driver"].eq(driver)]
    pit_lap = int(driver_rows.loc[driver_rows["pit_in"], "lap_number"].iloc[0])

    three_before = driver_rows.loc[driver_rows["lap_number"].eq(pit_lap - 3)].iloc[0]
    four_before = driver_rows.loc[driver_rows["lap_number"].eq(pit_lap - 4)].iloc[0]
    assert three_before["pit_within_3_laps"]
    assert not four_before["pit_within_3_laps"]
