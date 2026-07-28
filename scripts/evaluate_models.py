"""Train framework adapters and write smoke plus prediction-level dashboard evidence."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from f1_strategy import __version__
from f1_strategy.evaluation.reporting import (
    prediction_frame,
    slice_summaries,
    summarize_predictions,
)
from f1_strategy.governance import (
    governance_snapshot,
    model_registry_snapshot,
    write_experiment_record,
)
from f1_strategy.models.cli_training import train_and_predict_framework, train_framework
from f1_strategy.models.training_data import demo_evaluation_metadata, demo_training_arrays


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/demo"))
    parser.add_argument("--report", type=Path, default=Path("data/demo/framework_comparison.json"))
    parser.add_argument(
        "--dashboard-report", type=Path, default=Path("data/demo/model_evaluation.json")
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument(
        "--evaluation-dir",
        type=Path,
        default=Path("artifacts/evaluations/synthetic-teaching-race-holdout"),
    )
    args = parser.parse_args()

    smoke_rows = [
        train_framework(name, output_dir=args.artifacts, epochs=args.epochs)
        for name in ("keras", "pytorch", "tensorflow")
    ]
    smoke_report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "evaluation_scope": "synthetic_teaching_training_smoke",
        "architectures_differ": True,
        "models": smoke_rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(smoke_report, indent=2) + "\n", encoding="utf-8")

    arrays = demo_training_arrays()
    metadata = demo_evaluation_metadata()
    held_out_race = metadata["race_id"].drop_duplicates().iloc[-1]
    train_indices = np.flatnonzero(metadata["race_id"].ne(held_out_race).to_numpy())
    test_indices = np.flatnonzero(metadata["race_id"].eq(held_out_race).to_numpy())
    training_arrays = arrays.subset(train_indices)
    test_arrays = arrays.subset(test_indices)
    test_metadata = metadata.iloc[test_indices].reset_index(drop=True)
    prediction_rows = []
    model_rows = []
    slices = []
    for name in ("keras", "pytorch", "tensorflow"):
        row, prediction = train_and_predict_framework(
            name,
            output_dir=args.artifacts / "teaching_race_holdout",
            training_arrays=training_arrays,
            evaluation_arrays=test_arrays,
            epochs=args.epochs,
        )
        frame = prediction_frame(
            metadata=test_metadata,
            model_name=row["model_name"],
            framework=row["framework"],
            split="synthetic_teaching_race_holdout",
            prediction=prediction,
        )
        summary = summarize_predictions(frame)
        model_rows.append(
            {
                "model_name": row["model_name"],
                "framework": row["framework"],
                "artifact_bytes": row["artifact_bytes"],
                "latency_ms": row["latency_ms"],
                **summary,
            }
        )
        prediction_rows.extend(frame.to_dict(orient="records"))
        slices.extend(
            {"model_name": row["model_name"], "framework": row["framework"], **item}
            for item in slice_summaries(frame)
        )
    dashboard_report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "evaluation_scope": "synthetic_teaching_race_holdout",
        "warning": (
            "Clean fictional F1 teaching races with one held-out race. This visualises the "
            "library workflows; it is not a real-world generalisation result."
        ),
        "threshold": 0.5,
        "models": model_rows,
        "predictions": prediction_rows,
        "slices": slices,
    }
    args.dashboard_report.parent.mkdir(parents=True, exist_ok=True)
    args.dashboard_report.write_text(
        json.dumps(dashboard_report, indent=2) + "\n", encoding="utf-8"
    )
    args.evaluation_dir.mkdir(parents=True, exist_ok=True)
    (args.evaluation_dir / "manifest.json").write_text(
        json.dumps(
            {
                "generated_at": dashboard_report["generated_at"],
                "evaluation_scope": dashboard_report["evaluation_scope"],
                "threshold": dashboard_report["threshold"],
                "warning": dashboard_report["warning"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.evaluation_dir / "summary_metrics.json").write_text(
        json.dumps(model_rows, indent=2) + "\n", encoding="utf-8"
    )
    pd.DataFrame(prediction_rows).to_parquet(
        args.evaluation_dir / "predictions.parquet", index=False
    )
    (args.evaluation_dir / "slice_metrics.json").write_text(
        json.dumps(slices, indent=2) + "\n", encoding="utf-8"
    )
    snapshot = governance_snapshot(
        dataset_path=Path("data/demo/race_laps.csv"),
        evidence=dashboard_report,
        project_version=__version__,
    )
    governance_path = args.dashboard_report.parent / "governance_snapshot.json"
    governance_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    registry_path = args.dashboard_report.parent / "model_registry.json"
    registry_path.write_text(
        json.dumps(model_registry_snapshot(dashboard_report), indent=2) + "\n", encoding="utf-8"
    )
    experiment_dir = write_experiment_record(
        output_dir=args.artifacts.parent / "experiments",
        snapshot=snapshot,
        evidence=dashboard_report,
    )
    print(f"Wrote experiment record to {experiment_dir}")
    print(f"Wrote smoke evidence to {args.report}")
    print(f"Wrote dashboard evidence to {args.dashboard_report}")


if __name__ == "__main__":
    main()
