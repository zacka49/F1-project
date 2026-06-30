from pathlib import Path

import pytest


def test_load_demo_config_resolves_paths_from_project_root(tmp_path: Path) -> None:
    from f1_strategy.config import ProjectConfig, load_config

    config_file = tmp_path / "demo.yaml"
    config_file.write_text(
        "mode: demo\nrandom_seed: 17\ndata_dir: data\nartifact_dir: artifacts\n",
        encoding="utf-8",
    )

    config = load_config(config_file, project_root=tmp_path)

    assert config == ProjectConfig(
        mode="demo",
        random_seed=17,
        data_dir=tmp_path / "data",
        artifact_dir=tmp_path / "artifacts",
        sequence_length=8,
        forecast_horizon=3,
    )


def test_config_rejects_non_positive_sequence_length(tmp_path: Path) -> None:
    from f1_strategy.config import load_config

    config_file = tmp_path / "invalid.yaml"
    config_file.write_text(
        "mode: demo\nrandom_seed: 7\ndata_dir: data\nartifact_dir: artifacts\nsequence_length: 0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="sequence_length"):
        load_config(config_file, project_root=tmp_path)
