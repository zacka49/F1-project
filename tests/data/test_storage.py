from pathlib import Path

import pandas as pd


def test_parquet_store_round_trips_and_keeps_metadata(tmp_path: Path) -> None:
    from f1_strategy.data.storage import ParquetStore

    store = ParquetStore(tmp_path)
    frame = pd.DataFrame({"race_id": ["example"], "lap": [1]})
    path = store.write_atomic("example", frame, metadata={"source": "test"})

    pd.testing.assert_frame_equal(store.read("example"), frame)
    assert store.read_metadata("example")["source"] == "test"
    assert path.name == "example.parquet"

