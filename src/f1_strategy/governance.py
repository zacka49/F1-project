"""Reproducibility, promotion, and deployment-readiness controls."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_provenance(path: Path) -> dict[str, Any]:
    frame = pd.read_csv(path)
    return {
        "dataset_id": path.stem,
        "source": str(frame["data_source"].iloc[0]),
        "content_sha256": file_sha256(path),
        "row_count": int(len(frame)),
        "race_count": int(frame["race_id"].nunique()),
        "driver_count": int(frame["driver"].nunique()),
        "seasons": sorted(int(value) for value in frame["season"].unique()),
    }


def promotion_decision(evidence: dict[str, Any]) -> dict[str, Any]:
    scope = str(evidence.get("evaluation_scope", "unknown"))
    is_real_holdout = scope.startswith("chronological_real")
    reasons: list[str] = []
    if not is_real_holdout:
        reasons.append(
            "Evidence is synthetic teaching data, not real chronological race validation."
        )
    if not evidence.get("models"):
        reasons.append("No evaluated model rows are available.")
    return {
        "eligible": not reasons,
        "status": "approved" if not reasons else "research_only",
        "reasons": reasons,
        "required_gates": [
            "immutable dataset snapshot",
            "race-isolated validation and untouched test evidence",
            "approved model card and reviewer",
            "deployment monitoring configuration",
        ],
    }


def governance_snapshot(
    *, dataset_path: Path, evidence: dict[str, Any], project_version: str
) -> dict[str, Any]:
    decision = promotion_decision(evidence)
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "project_version": project_version,
        "dataset": dataset_provenance(dataset_path),
        "experiment": {
            "evaluation_scope": evidence.get("evaluation_scope"),
            "generated_at": evidence.get("generated_at"),
            "model_count": len(evidence.get("models", [])),
            "code_revision": os.getenv("GITHUB_SHA", "local-uncommitted"),
        },
        "promotion": decision,
        "operational_readiness": {
            "ci": "configured",
            "containerisation": "configured",
            "dataset_lineage": "available",
            "experiment_tracking": "local_artifact",
            "model_registry": "research_only",
            "production_monitoring": "not_configured",
        },
    }


def write_experiment_record(
    *, output_dir: Path, snapshot: dict[str, Any], evidence: dict[str, Any]
) -> Path:
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "run.json").write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    (run_dir / "metrics.json").write_text(
        json.dumps(evidence["models"], indent=2) + "\n", encoding="utf-8"
    )
    return run_dir


def model_registry_snapshot(evidence: dict[str, Any]) -> dict[str, Any]:
    decision = promotion_decision(evidence)
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "models": [
            {
                "model_name": row["model_name"],
                "framework": row["framework"],
                "version": "teaching-1",
                "stage": decision["status"],
                "promotion_reasons": decision["reasons"],
            }
            for row in evidence.get("models", [])
        ],
    }
