"""Typed project configuration loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import yaml


@dataclass(frozen=True)
class ProjectConfig:
    """Runtime settings shared by scripts, API, and app."""

    mode: Literal["demo", "research"]
    random_seed: int
    data_dir: Path
    artifact_dir: Path
    sequence_length: int = 8
    forecast_horizon: int = 3

    def __post_init__(self) -> None:
        if self.sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        if self.forecast_horizon <= 0:
            raise ValueError("forecast_horizon must be positive")


def load_config(path: Path, *, project_root: Path | None = None) -> ProjectConfig:
    """Load YAML settings and resolve project-relative directories."""

    root = (project_root or path.parent).resolve()
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    mode = payload.get("mode", "demo")
    if mode not in {"demo", "research"}:
        raise ValueError("mode must be 'demo' or 'research'")

    def resolved(key: str, default: str) -> Path:
        value = Path(payload.get(key, default))
        return value if value.is_absolute() else root / value

    return ProjectConfig(
        mode=cast(Literal["demo", "research"], mode),
        random_seed=int(payload.get("random_seed", 7)),
        data_dir=resolved("data_dir", "data"),
        artifact_dir=resolved("artifact_dir", "artifacts"),
        sequence_length=int(payload.get("sequence_length", 8)),
        forecast_horizon=int(payload.get("forecast_horizon", 3)),
    )
