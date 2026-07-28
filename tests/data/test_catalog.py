from __future__ import annotations


def test_multi_race_collector_caches_and_hashes_dataset(tmp_path) -> None:
    from f1_strategy.data.catalog import MultiRaceCollector, RaceSpec
    from f1_strategy.data.demo import generate_demo_laps
    from f1_strategy.data.storage import ParquetStore

    calls: list[RaceSpec] = []

    def fetch(spec: RaceSpec):
        calls.append(spec)
        frame = generate_demo_laps().query("round == 1").copy()
        frame["race_id"] = f"{spec.season}-{spec.round_number:02d}-test"
        frame["season"] = spec.season
        frame["round"] = spec.round_number
        return frame

    collector = MultiRaceCollector(ParquetStore(tmp_path), fetch)
    specs = [RaceSpec(2023, 2), RaceSpec(2023, 1)]
    first, first_manifest = collector.collect(specs, dataset_version="v1")
    second, second_manifest = collector.collect(specs, dataset_version="v1")

    assert len(calls) == 2
    assert first_manifest.content_sha256 == second_manifest.content_sha256
    assert first_manifest.race_keys == ("fastf1-2023-01", "fastf1-2023-02")
    assert len(first) == len(second) == 2 * len(generate_demo_laps().query("round == 1"))
    assert (tmp_path / "dataset-v1.manifest.json").exists()
    progress = __import__("json").loads(
        (tmp_path / "dataset-v1.progress.json").read_text(encoding="utf-8")
    )
    assert progress["status"] == "complete"
    assert progress["completed_count"] == 2


def test_multi_race_collector_records_interrupted_progress(tmp_path) -> None:
    import json

    import pytest

    from f1_strategy.data.catalog import MultiRaceCollector, RaceSpec
    from f1_strategy.data.demo import generate_demo_laps
    from f1_strategy.data.storage import ParquetStore

    def fetch(spec: RaceSpec):
        if spec.round_number == 2:
            raise RuntimeError("provider rate limit")
        frame = generate_demo_laps().query("round == 1").copy()
        frame["race_id"] = f"{spec.season}-{spec.round_number:02d}-test"
        frame["season"] = spec.season
        frame["round"] = spec.round_number
        return frame

    collector = MultiRaceCollector(ParquetStore(tmp_path), fetch)
    with pytest.raises(RuntimeError, match="rate limit"):
        collector.collect([RaceSpec(2023, 1), RaceSpec(2023, 2)], dataset_version="v2")

    progress = json.loads((tmp_path / "dataset-v2.progress.json").read_text(encoding="utf-8"))
    assert progress["status"] == "interrupted"
    assert progress["completed_count"] == 1
    assert progress["failed_key"] == "fastf1-2023-02"
