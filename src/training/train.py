"""Training CLI entry point.

Intended usage (not yet functional):
    python -m src.training.train --config configs/train/baseline.yaml
    python -m src.training.train --config configs/train/longtail_lossreweight.yaml
"""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a detector on the long-tailed drone dataset.")
    parser.add_argument("--config", type=Path, required=True, help="Path to a configs/train/*.yaml file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError(f"Training pipeline not implemented yet (config={args.config}).")


if __name__ == "__main__":
    main()
