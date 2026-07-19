"""Training CLI entry point.

Usage:
    python -m src.training.train --config configs/train/baseline.yaml
    python -m src.training.train --config configs/train/longtail_lossreweight.yaml
"""

import argparse
from pathlib import Path

import numpy as np
import yaml
from ultralytics import RTDETR, YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

_LONG_TAIL_SUPPORTED_FAMILIES = ("yolo11", "yolo26")
_MODEL_CLASS_BY_FAMILY = {"yolo11": YOLO, "yolo26": YOLO, "rtdetr": RTDETR}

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


def resolve_model_class(model_config: dict) -> type:
    """Return the Ultralytics model class (YOLO or RTDETR) for model_config['family']."""
    family = model_config["family"]
    if family not in _MODEL_CLASS_BY_FAMILY:
        raise ValueError(f"unknown_family: {family!r}; expected one of {list(_MODEL_CLASS_BY_FAMILY)}")
    return _MODEL_CLASS_BY_FAMILY[family]


def validate_long_tail_support(model_config: dict, long_tail: dict) -> None:
    """Raise if long_tail.enabled is requested for a family without a supported hook.

    build_long_tail_trainer only overrides DetectionTrainer.compute_class_weights,
    which YOLO11/YOLO26 use. RT-DETR's RTDETRDetectionLoss is hardcoded
    (use_vfl=True, gamma=1.5 in RTDETRDetectionModel.init_criterion) and doesn't
    read model.class_weights, so the same override has no effect there.
    """
    family = model_config["family"]
    if long_tail.get("enabled") and family not in _LONG_TAIL_SUPPORTED_FAMILIES:
        raise NotImplementedError(
            f"long_tail.enabled=True is not supported for family={family!r} yet "
            f"(only {_LONG_TAIL_SUPPORTED_FAMILIES} use the compute_class_weights hook)."
        )


def should_disable_amp(model_config: dict) -> bool:
    """Return True if AMP (mixed precision) must be disabled for this family.

    RT-DETR's deformable attention (grid_sample) triggers
    `CUBLAS_STATUS_INTERNAL_ERROR` during the FP16 backward pass on this
    machine's RTX 5090 (confirmed by reproducing the crash twice, then
    reproducing a clean run with amp=False using the same weights/data).
    YOLO11/YOLO26 train fine with AMP on the same hardware.
    """
    return model_config["family"] == "rtdetr"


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
    model_cls = resolve_model_class(model_config)

    long_tail = config.get("long_tail", {})
    validate_long_tail_support(model_config, long_tail)

    train_kwargs = {
        "data": str(dataset_yaml_path),
        "epochs": config["epochs"],
        "batch": config["batch"],
        "imgsz": model_config["input_size"],
        "project": str(Path("outputs/runs").resolve()),
        "name": config["name"],
    }

    if should_disable_amp(model_config):
        train_kwargs["amp"] = False

    if long_tail.get("enabled") and long_tail.get("strategy") == "class_balanced":
        train_kwargs["trainer"] = build_long_tail_trainer(beta=long_tail["beta"])
        train_kwargs["cls_pw"] = 1.0

    model_cls(weights).train(**train_kwargs)


if __name__ == "__main__":
    main()
