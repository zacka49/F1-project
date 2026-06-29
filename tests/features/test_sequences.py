import numpy as np


def test_sequence_ends_at_decision_lap_without_future_rows() -> None:
    from f1_strategy.data.demo import generate_demo_laps
    from f1_strategy.features.builder import build_lap_features
    from f1_strategy.features.sequences import SEQUENCE_FEATURES, build_sequences

    featured = build_lap_features(generate_demo_laps(seed=7))
    race_id = featured["race_id"].iloc[0]
    driver = featured["driver"].iloc[0]
    bundle = build_sequences(featured, sequence_length=8)
    sample = bundle.sample_for(race_id, driver, 12)

    assert sample.lap_numbers[-1] == 12
    assert sample.mask.sum() == 8
    assert sample.sequence.shape == (8, len(SEQUENCE_FEATURES))
    assert np.isfinite(sample.sequence).all()


def test_early_sequence_is_left_padded_and_masked() -> None:
    from f1_strategy.data.demo import generate_demo_laps
    from f1_strategy.features.builder import build_lap_features
    from f1_strategy.features.sequences import build_sequences

    featured = build_lap_features(generate_demo_laps(seed=7))
    sample = build_sequences(featured, sequence_length=8).sample_for(
        featured["race_id"].iloc[0], featured["driver"].iloc[0], 3
    )

    assert sample.mask.tolist() == [False, False, False, False, False, True, True, True]

