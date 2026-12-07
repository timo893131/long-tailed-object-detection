"""Training CLI entry point.

Usage:
    python -m src.training.train --config configs/train/baseline.yaml
    python -m src.training.train --config configs/train/s1_yolo11n_baseline.yaml --seed 1 \
        --output-root /content/drive/MyDrive/ltod/outputs

Re-running the same command after a disconnect resumes from `last.pt`; a run
that already finished is skipped (marker file `train_done.json`).
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import yaml
from ultralytics import RTDETR, YOLO
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.models.yolo.detect import DetectionTrainer

_LONG_TAIL_SUPPORTED_FAMILIES = ("yolo11", "yolo26", "rtdetr")
_MODEL_CLASS_BY_FAMILY = {"yolo11": YOLO, "yolo26": YOLO, "rtdetr": RTDETR}

from src.data.classes import load_class_names
from src.data.prepare_dataset import write_dataset_yaml
from src.data.split import materialize_split
from src.losses.class_balanced import class_balanced_weights
from src.training.train_data import effective_epochs, prepare_train_data, scaled_schedule, train_list_digest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a detector on the long-tailed drone dataset.")
    parser.add_argument("--config", type=Path, required=True, help="Path to a configs/train/*.yaml file.")
    parser.add_argument("--seed", type=int, default=None, help="Training seed; the run is named <name>_seed<k>.")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"), help="Where runs/ and splits/ go.")
    parser.add_argument("--epochs", type=int, default=None, help="Override the config's epochs (timing pilots).")
    parser.add_argument("--name-suffix", default="", help="Appended to the run name, e.g. _pilot.")
    parser.add_argument(
        "--scratch-root", type=Path, default=None,
        help="Where generated training images go (copy-paste); default <output-root>/scratch. Use local disk on Colab.",
    )
    return parser.parse_args()


def load_train_config(train_config_path: Path) -> dict:
    """Load a configs/train/*.yaml, resolving its data/model fields to absolute paths."""
    config = yaml.safe_load(train_config_path.read_text())
    base = train_config_path.parent
    config["data"] = (base / config["data"]).resolve()
    config["model"] = (base / config["model"]).resolve()
    if config.get("split"):
        config["split"] = (base / config["split"]).resolve()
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

    YOLO11/YOLO26 consume model.class_weights in Ultralytics' own loss. RT-DETR's
    stock RTDETRDetectionLoss ignores them, so build_long_tail_trainer swaps in
    ClassWeightedRTDETRModel (src/losses/rtdetr_class_weighted.py) for it.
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


def _class_balanced_array(class_counts, beta: float) -> np.ndarray:
    counts = [int(round(n)) for n in class_counts]
    return np.array(class_balanced_weights(counts, beta=beta), dtype=np.float32)


def build_long_tail_trainer(beta: float, family: str = "yolo11") -> type:
    """Trainer subclass whose compute_class_weights uses class_balanced_weights(beta=beta).

    For RT-DETR the trainer also (1) counts classes -- the stock RTDETRTrainer
    returns no counts, which silently skips weighting -- and (2) builds the
    class-weighted RT-DETR model so the weights reach the loss.
    """
    if family != "rtdetr":

        class LongTailDetectionTrainer(DetectionTrainer):
            def compute_class_weights(self, class_counts):
                """Class-balanced (Cui et al., 2019) weights, overriding the built-in inverse-frequency formula."""
                return _class_balanced_array(class_counts, beta)

        return LongTailDetectionTrainer

    from ultralytics.utils import RANK

    from src.losses.rtdetr_class_weighted import ClassWeightedRTDETRModel

    class LongTailRTDETRTrainer(RTDETRTrainer):
        get_class_counts = DetectionTrainer.get_class_counts

        def compute_class_weights(self, class_counts):
            return _class_balanced_array(class_counts, beta)

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = ClassWeightedRTDETRModel(cfg, nc=self.data["nc"], ch=self.data["channels"],
                                             verbose=verbose and RANK == -1)
            model = self.set_model_names_for_load(model)
            if weights:
                model.load(weights)
            return model

    return LongTailRTDETRTrainer


_CORE_TRAIN_KEYS = {"data", "epochs", "batch", "imgsz", "project", "name", "seed", "exist_ok", "trainer", "cls_pw", "amp"}


def run_name(config: dict, seed: int | None, suffix: str = "") -> str:
    """`<name>` or `<name>_seed<k>`, plus an optional suffix (e.g. `_pilot`)."""
    base = config["name"] if seed is None else f"{config['name']}_seed{seed}"
    return base + suffix


def build_train_kwargs(
    config: dict, model_config: dict, data_yaml: Path, project_dir: Path, seed: int | None, epochs: int | None, name: str
) -> dict:
    """Keyword arguments for Ultralytics `model.train()`, derived only from the YAML configs.

    `train_overrides` in the training config passes extra Ultralytics options
    (cache, workers, patience, ...) but may not silently replace a core key.
    """
    overrides = dict(config.get("train_overrides") or {})
    clash = sorted(set(overrides) & _CORE_TRAIN_KEYS)
    if clash:
        raise ValueError(f"train_overrides may not set core keys {clash}; set them in the config proper")
    kwargs = {
        "data": str(data_yaml),
        "epochs": epochs if epochs is not None else config["epochs"],
        "batch": config["batch"],
        "imgsz": config.get("imgsz", model_config["input_size"]),
        # Absolute path: a relative `project` gets nested under Ultralytics' runs_dir.
        "project": str(project_dir.resolve()),
        "name": name,
        "exist_ok": True,
        **overrides,
    }
    if seed is not None:
        kwargs["seed"] = seed
    if should_disable_amp(model_config):
        kwargs["amp"] = False
    long_tail = config.get("long_tail", {})
    if long_tail.get("enabled") and long_tail.get("strategy") == "class_balanced":
        kwargs["trainer"] = build_long_tail_trainer(beta=long_tail["beta"], family=model_config["family"])
        kwargs["cls_pw"] = 1.0
    return kwargs


def resolve_data_yaml(config: dict, output_root: Path) -> Path:
    """Split-based data YAML if the config names a split, else the original train/val layout."""
    if config.get("split"):
        return materialize_split(config["split"], output_root / "splits" / config["split"].stem)
    dataset_root = resolve_dataset_root(config["data"])
    return write_dataset_yaml(dataset_root, output_root / "dataset.yaml", load_class_names(config["data"]))


def checkpoint_is_final(last_pt: Path) -> bool:
    """True if `last_pt` was written at the end of training.

    Ultralytics' strip_optimizer sets `epoch` to -1 in the final checkpoints;
    resuming such a file fails, which would otherwise happen if Colab
    disconnected between the end of training and our done-marker write. Only
    checkpoints this project produced are loaded here.
    """
    import torch

    return torch.load(last_pt, map_location="cpu", weights_only=False).get("epoch", 0) == -1


def readable_checkpoint(last_pt: Path) -> bool:
    """False (and the file renamed to *.corrupt) if `last_pt` cannot be loaded.

    A disconnect while Ultralytics writes last.pt to Google Drive can leave a
    truncated file; without this every retry would crash at the same place.
    """
    try:
        checkpoint_is_final(last_pt)
        return True
    except Exception as exc:  # truncated/corrupt pickle or zip: any load error means unusable
        corrupt = last_pt.with_suffix(".pt.corrupt")
        last_pt.rename(corrupt)
        print(f"[warn] {last_pt} is unreadable ({type(exc).__name__}); moved to {corrupt.name}")
    # During training Ultralytics writes best.pt in the same resumable format (with optimizer state),
    # so resuming from it loses only the epochs since the best one, instead of the whole run
    # (a session time limit can cut the write of last.pt; restarting would waste hours of GPU time).
    best = last_pt.with_name("best.pt")
    try:
        if best.exists() and not checkpoint_is_final(best):
            shutil.copy2(best, last_pt)
            print(f"[warn] resuming from {best.name} instead")
            return True
    except Exception as exc:  # best.pt unreadable too: nothing left to resume from
        print(f"[warn] {best} is unreadable as well ({type(exc).__name__})")
    print("[warn] training restarts from scratch")
    return False


def prepare_derived_data(
    config: dict, data_yaml: Path, output_root: Path, scratch_root: Path | None, seed: int | None, name: str
) -> tuple[Path, dict | None]:
    """Apply the config's `train_data` (RFS / copy-paste), if any; return the data YAML to train on."""
    train_data = config.get("train_data")
    if not train_data:
        return data_yaml, None
    if not config.get("split"):
        raise ValueError("train_data needs a `split:` in the training config (it expands the split's train list)")
    scratch = (scratch_root or output_root / "scratch") / config["name"]
    num_classes = len(yaml.safe_load(data_yaml.read_text())["names"])
    return prepare_train_data(train_data, data_yaml, output_root / "derived" / name, scratch, seed, num_classes)


def lock_derived_schedule(
    config: dict, data_yaml: Path, data_report: dict, run_dir: Path, epochs: int | None
) -> tuple[int, dict]:
    """Epochs and schedule for a derived-list run, fixed at its first start (run_dir/train_data_lock.json).

    A resume must train on the very same list with the same schedule; if the
    rebuilt list differs (code or config changed mid-run) the run is refused
    rather than silently mixing two experiments.
    """
    lock_path = run_dir / "train_data_lock.json"
    digest = train_list_digest(data_yaml)
    if lock_path.exists():
        lock = json.loads(lock_path.read_text())
        if lock["train_list_sha256"] != digest:
            raise RuntimeError(f"{run_dir.name}: the rebuilt training list differs from the one this run started "
                               f"with; delete {run_dir} to restart it under the new settings")
        return lock["epochs"], lock["schedule"]
    if epochs is None:
        epochs = effective_epochs(config["epochs"], data_report)
        schedule = scaled_schedule(config.get("train_overrides") or {}, epochs / config["epochs"])
    else:  # explicit epochs (timing pilot): keep Ultralytics' schedule as is
        schedule = {}
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = {"train_list_sha256": digest, "epochs": epochs, "schedule": schedule}
    lock_path.write_text(json.dumps(lock, indent=2))
    (run_dir / "train_data_report.json").write_text(json.dumps({**data_report, **lock}, indent=2, default=str))
    return epochs, schedule


def run_training(
    config_path: Path, seed: int | None = None, output_root: Path = Path("outputs"), epochs: int | None = None,
    name_suffix: str = "", scratch_root: Path | None = None,
) -> Path:
    """Train (or resume, or skip if finished) one run; return its run directory.

    With `train_data` in the config the expanded training list is rebuilt
    before every start or resume (generated images may live on local disk
    that a Colab disconnect wipes), and unless `epochs` is given explicitly
    the epoch count is matched to the baseline's number of iterations.
    """
    config = load_train_config(config_path)
    model_config = load_model_config(config["model"])
    validate_long_tail_support(model_config, config.get("long_tail", {}))
    project_dir = output_root / "runs"
    name = run_name(config, seed, name_suffix)
    run_dir = project_dir / name
    done_marker = run_dir / "train_done.json"
    if done_marker.exists():
        print(f"[skip] {name} already finished")
        return run_dir

    data_yaml = resolve_data_yaml(config, output_root)
    data_yaml, data_report = prepare_derived_data(config, data_yaml, output_root, scratch_root, seed, name)
    schedule: dict = {}
    if data_report is not None:
        epochs, schedule = lock_derived_schedule(config, data_yaml, data_report, run_dir, epochs)
    kwargs = build_train_kwargs(config, model_config, data_yaml, project_dir, seed, epochs, name)
    kwargs.update(schedule)
    model_cls = resolve_model_class(model_config)
    last = run_dir / "weights" / "last.pt"
    # An unreadable last.pt is moved aside by readable_checkpoint, so the
    # `elif last.exists()` branch below then falls through to a fresh run.
    if last.exists() and readable_checkpoint(last) and checkpoint_is_final(last):
        print(f"[skip] {name} finished before its done-marker was written")
    elif last.exists():
        print(f"[resume] {name} from {last}")
        trainer = kwargs.get("trainer")
        model_cls(str(last)).train(resume=True, **({"trainer": trainer} if trainer else {}))
    else:
        model_cls(resolve_weights(model_config)).train(**kwargs)

    done_marker.write_text(json.dumps({"config": str(config_path), "seed": seed, "epochs": kwargs["epochs"]}))
    return run_dir


def main() -> None:
    args = parse_args()
    run_training(args.config, args.seed, args.output_root, args.epochs, args.name_suffix, args.scratch_root)


if __name__ == "__main__":
    main()
