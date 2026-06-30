"""Train all adapters on the packaged smoke dataset and write comparable evidence."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from f1_strategy.models.cli_training import train_framework


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/demo"))
    parser.add_argument("--report", type=Path, default=Path("data/demo/framework_comparison.json"))
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    rows = [
        train_framework(name, output_dir=args.artifacts, epochs=args.epochs)
        for name in ("keras", "pytorch", "tensorflow")
    ]
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "evaluation_scope": "synthetic_demo_training_smoke",
        "architectures_differ": True,
        "models": rows,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote comparison report to {args.report}")


if __name__ == "__main__":
    main()
