from pathlib import Path


def test_teaching_demo_contains_multiple_races_drivers_and_stints() -> None:
    from f1_strategy.data.demo import generate_demo_laps
    from f1_strategy.data.schemas import REQUIRED_LAP_COLUMNS, validate_lap_frame

    frame = generate_demo_laps(seed=7)
    validate_lap_frame(frame)

    assert set(REQUIRED_LAP_COLUMNS).issubset(frame.columns)
    assert frame["driver"].nunique() == 4
    assert frame.groupby("driver")["stint"].nunique().min() >= 2
    assert frame["data_source"].eq("teaching_demo").all()
    assert frame["race_id"].nunique() == 4


def test_demo_bundle_is_reproducible(tmp_path: Path) -> None:
    from f1_strategy.data.demo import write_demo_bundle

    first = write_demo_bundle(tmp_path / "first", seed=7)
    second = write_demo_bundle(tmp_path / "second", seed=7)

    assert first.csv_sha256 == second.csv_sha256
    assert first.row_count == second.row_count
