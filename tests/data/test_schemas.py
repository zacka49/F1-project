import pandas as pd
import pytest


def test_schema_rejects_duplicate_driver_lap() -> None:
    from f1_strategy.data.demo import generate_demo_laps
    from f1_strategy.data.schemas import LapSchemaError, validate_lap_frame

    frame = generate_demo_laps(seed=7)
    duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)

    with pytest.raises(LapSchemaError, match="duplicate"):
        validate_lap_frame(duplicate)

