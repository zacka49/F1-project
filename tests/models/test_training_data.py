import numpy as np


def test_demo_training_arrays_are_finite_masked_and_target_aligned() -> None:
    from f1_strategy.models.training_data import demo_training_arrays

    arrays = demo_training_arrays(seed=7, sequence_length=8)

    assert arrays.sequence.shape[1:] == (8, arrays.feature_count)
    assert arrays.mask.shape == arrays.sequence.shape[:2]
    assert len(arrays.pace) == len(arrays.pit) == len(arrays.sequence)
    assert np.isfinite(arrays.sequence).all()
    assert np.isfinite(arrays.pace).all()
    assert ((arrays.pit == 0) | (arrays.pit == 1)).all()
    assert (arrays.sequence[~arrays.mask] == 0).all()


def test_framework_comparison_row_records_scope_and_metrics() -> None:
    from f1_strategy.models.training import BatchPrediction
    from f1_strategy.models.training_data import comparison_row

    row = comparison_row(
        model_name="example",
        framework="test",
        pace=np.array([0.0, 1.0]),
        pit=np.array([0.0, 1.0]),
        prediction=BatchPrediction(
            pace_mean=np.array([0.1, 0.9]),
            pace_std=np.array([0.2, 0.2]),
            pit_probability=np.array([0.1, 0.9]),
        ),
        artifact_bytes=123,
        latency_ms=1.5,
    )

    assert row["evaluation_scope"] == "synthetic_teaching_training_smoke"
    assert row["pace_mae"] == 0.1
    assert row["artifact_bytes"] == 123
