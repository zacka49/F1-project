from __future__ import annotations


def test_chronological_baseline_uses_isolated_races() -> None:
    import pandas as pd

    from f1_strategy.data.demo import generate_demo_laps
    from f1_strategy.features.builder import build_lap_features
    from f1_strategy.features.splits import chronological_race_split
    from f1_strategy.models.baselines import evaluate_chronological_baseline

    frames = []
    for year in (2023, 2024, 2025):
        frame = generate_demo_laps(seed=year).query("round == 1").copy()
        frame["race_id"] = f"demo-{year}"
        frame["season"] = year
        frames.append(frame)
    featured = build_lap_features(pd.concat(frames, ignore_index=True))
    manifest = chronological_race_split(
        featured, train_end=2023, validation_year=2024, test_year=2025
    )

    reports = evaluate_chronological_baseline(featured, manifest)

    assert reports["validation"].race_count == 1
    assert reports["test"].race_count == 1
    assert reports["test"].model.pace_mae >= 0
    assert reports["test"].row_count > 0
