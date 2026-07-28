"""Build committed governance snapshots from the packaged teaching evidence."""

from __future__ import annotations

import json
from pathlib import Path

from f1_strategy import __version__
from f1_strategy.governance import (
    governance_snapshot,
    model_registry_snapshot,
    write_experiment_record,
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "demo"
    evidence = json.loads((data_dir / "model_evaluation.json").read_text(encoding="utf-8"))
    snapshot = governance_snapshot(
        dataset_path=data_dir / "race_laps.csv", evidence=evidence, project_version=__version__
    )
    (data_dir / "governance_snapshot.json").write_text(
        json.dumps(snapshot, indent=2) + "\n", encoding="utf-8"
    )
    registry = model_registry_snapshot(evidence)
    (data_dir / "model_registry.json").write_text(
        json.dumps(registry, indent=2) + "\n", encoding="utf-8"
    )
    run_dir = write_experiment_record(
        output_dir=root / "artifacts" / "experiments", snapshot=snapshot, evidence=evidence
    )
    print(f"Wrote governance snapshot, registry, and experiment record to {run_dir}")


if __name__ == "__main__":
    main()
