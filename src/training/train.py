"""Training CLI entry point.

Usage:
    python -m src.training.train --config configs/train/baseline.yaml
    python -m src.training.train --config configs/train/longtail_lossreweight.yaml
"""

import argparse
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a detector on the long-tailed drone dataset.")
    parser.add_argument("--config", type=Path, required=True, help="Path to a configs/train/*.yaml file.")
    return parser.parse_args()


def load_train_config(train_config_path: Path) -> dict:
    """Load a configs/train/*.yaml, resolving its data/model fields to absolute paths."""
    config = yaml.safe_load(train_config_path.read_text())
    base = train_config_path.parent
    config["data"] = (base / config["data"]).resolve()
    config["model"] = (base / config["model"]).resolve()
    return config


def resolve_dataset_root(dataset_config_path: Path) -> Path:
    """Read configs/data/dataset.yaml and resolve its `path:` field to an absolute directory."""
    dataset_config = yaml.safe_load(dataset_config_path.read_text())
    return (dataset_config_path.parent / dataset_config["path"]).resolve()


def load_model_config(model_config_path: Path) -> dict:
    """Load a configs/models/*.yaml file."""
    return yaml.safe_load(model_config_path.read_text())


def resolve_weights(model_config: dict) -> str:
    """Return the Ultralytics weights identifier to pass to YOLO(...), based on model_config['pretrained']."""
    if model_config["pretrained"]:
        return model_config["weights_pretrained"]
    return model_config["weights_scratch"]


def main() -> None:
    args = parse_args()
    config = load_train_config(args.config)
    raise NotImplementedError(f"Trainer wiring not implemented yet (config={args.config}).")


if __name__ == "__main__":
    main()
