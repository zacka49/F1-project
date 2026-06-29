import pandas as pd


def _multi_year_frame() -> pd.DataFrame:
    from f1_strategy.data.demo import generate_demo_laps

    frames = []
    for year in (2022, 2023, 2024, 2025):
        frame = generate_demo_laps(seed=year).copy()
        frame["season"] = year
        frame["race_id"] = f"demo-{year}"
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_race_ids_never_cross_partitions() -> None:
    from f1_strategy.features.splits import chronological_race_split

    manifest = chronological_race_split(
        _multi_year_frame(), train_end=2023, validation_year=2024, test_year=2025
    )

    assert set(manifest.train_races).isdisjoint(manifest.validation_races)
    assert set(manifest.train_races).isdisjoint(manifest.test_races)
    assert set(manifest.validation_races).isdisjoint(manifest.test_races)
    assert set(manifest.test_races) == {"demo-2025"}


def test_preprocessor_maps_unseen_compound_to_unknown() -> None:
    from f1_strategy.features.preprocessing import FeaturePreprocessor

    train = pd.DataFrame({"tyre_age": [0.0, 10.0], "compound": ["SOFT", "HARD"]})
    preprocessor = FeaturePreprocessor.fit(
        train, numeric_columns=("tyre_age",), categorical_columns=("compound",)
    )
    transformed = preprocessor.transform(
        pd.DataFrame({"tyre_age": [5.0], "compound": ["WET"]})
    )

    assert transformed["compound_code"].iloc[0] == 0
    assert transformed["tyre_age_scaled"].iloc[0] == 0.0

