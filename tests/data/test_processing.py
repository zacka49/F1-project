from pathlib import Path


def test_prepare_demo_writes_canonical_features_and_quality_report(tmp_path: Path) -> None:
    from f1_strategy.data.demo import generate_demo_laps
    from f1_strategy.data.processing import prepare_lap_data

    output = prepare_lap_data(generate_demo_laps(seed=7), output_dir=tmp_path)

    assert output.feature_path.exists()
    assert output.quality_path.exists()
    assert output.row_count == 672
    assert output.target_rows > 0
