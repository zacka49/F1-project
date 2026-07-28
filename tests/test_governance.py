from pathlib import Path


def test_governance_snapshot_tracks_dataset_and_blocks_synthetic_promotion() -> None:
    import json

    from f1_strategy.governance import governance_snapshot, model_registry_snapshot

    root = Path(__file__).resolve().parents[1]
    evidence = json.loads(
        (root / "data" / "demo" / "model_evaluation.json").read_text(encoding="utf-8")
    )
    snapshot = governance_snapshot(
        dataset_path=root / "data" / "demo" / "race_laps.csv",
        evidence=evidence,
        project_version="test",
    )

    assert snapshot["dataset"]["row_count"] == 672
    assert snapshot["promotion"]["status"] == "research_only"
    assert snapshot["dataset"]["content_sha256"]
    assert len(model_registry_snapshot(evidence)["models"]) == 3
