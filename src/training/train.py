"""Training CLI entry point.

Usage:
    python -m src.training.train --config configs/train/baseline.yaml
    python -m src.training.train --config configs/train/longtail_lossreweight.yaml
"""

import argparse
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from src.data.prepare_dataset import write_dataset_yaml
from src.losses.class_balanced import class_balanced_weights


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


def build_long_tail_trainer(beta: float) -> type:
    """Return a DetectionTrainer subclass whose compute_class_weights uses class_balanced_weights(beta=beta)."""

    class LongTailDetectionTrainer(DetectionTrainer):
        def compute_class_weights(self, class_counts):
            """Class-balanced (Cui et al., 2019) weights, overriding the built-in inverse-frequency formula."""
            counts = [int(round(n)) for n in class_counts]
            weights = class_balanced_weights(counts, beta=beta)
            return np.array(weights, dtype=np.float32)

    return LongTailDetectionTrainer


def main() -> None:
    args = parse_args()
    config = load_train_config(args.config)

    dataset_root = resolve_dataset_root(config["data"])
    dataset_yaml_path = write_dataset_yaml(dataset_root, Path("outputs/dataset.yaml"))

    model_config = load_model_config(config["model"])
    weights = resolve_weights(model_config)

    train_kwargs = {
        "data": str(dataset_yaml_path),
        "epochs": config["epochs"],
        "batch": config["batch"],
        "imgsz": model_config["input_size"],
        "project": str(Path("outputs/runs").resolve()),
        "name": config["name"],
    }

    long_tail = config.get("long_tail", {})
    if long_tail.get("enabled") and long_tail.get("strategy") == "class_balanced":
        train_kwargs["trainer"] = build_long_tail_trainer(beta=long_tail["beta"])
        train_kwargs["cls_pw"] = 1.0

    YOLO(weights).train(**train_kwargs)


if __name__ == "__main__":
    main()
