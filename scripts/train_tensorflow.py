from __future__ import annotations

import argparse
import json
from pathlib import Path

from f1_strategy.models.cli_training import train_framework


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/demo"))
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    print(
        json.dumps(
            train_framework("tensorflow", output_dir=args.output, epochs=args.epochs), indent=2
        )
    )


if __name__ == "__main__":
    main()
