"""Data-side long-tail methods (RFS, copy-paste) as a derived training list.

A training config may contain

    train_data:
      copy_paste: {classes: [1, 2, 3], variants_per_image: 1, objects_per_image: [1, 3], seed: 0}
      repeat_factor: {threshold: 0.3}
      match_iterations: true

The split's train list is expanded (copy-paste variants are appended first,
then repeat factor sampling runs over the result), written with a data YAML
that keeps the split's val/test untouched, and -- with match_iterations --
the epoch count is shortened so the run takes the same number of gradient
steps as the baseline. Without this, any gain could come from training longer.
"""

import json
from pathlib import Path

import yaml

from src.data.copy_paste import generate_copy_paste
from src.data.sampling import matched_epochs, repeat_factor_list

_KNOWN_KEYS = {"copy_paste", "repeat_factor", "match_iterations"}


def validate_train_data(train_data: dict) -> None:
    """Reject unknown keys and empty specs early (before any GPU time is spent)."""
    unknown = sorted(set(train_data) - _KNOWN_KEYS)
    if unknown:
        raise ValueError(f"unknown train_data keys {unknown}; expected a subset of {sorted(_KNOWN_KEYS)}")
    if not ({"copy_paste", "repeat_factor"} & set(train_data)):
        raise ValueError("train_data needs copy_paste and/or repeat_factor")


def _read_list(path: Path) -> list[Path]:
    return [Path(line) for line in path.read_text().splitlines() if line.strip()]


def prepare_train_data(
    train_data: dict, split_data_yaml: Path, derived_dir: Path, scratch_dir: Path, seed: int | None, num_classes: int,
) -> tuple[Path, dict]:
    """Write derived_dir/{train.txt,data.yaml,train_data_report.json}; return the YAML and the report.

    Generated images go to `scratch_dir` (local disk on Colab: regenerated
    deterministically after a disconnect). Safe to call again before a resume.
    """
    validate_train_data(train_data)
    split_yaml = yaml.safe_load(split_data_yaml.read_text())
    originals = _read_list(Path(split_yaml["train"]))
    images = list(originals)
    report: dict = {"original_images": len(originals), "steps": []}

    if "copy_paste" in train_data:
        settings = dict(train_data["copy_paste"])
        variants, cp_report = generate_copy_paste(originals, scratch_dir / "copy_paste", settings,
                                                  int(settings.get("seed", 0)))
        images += variants
        report["steps"].append(cp_report)
    if "repeat_factor" in train_data:
        images, rfs_report = repeat_factor_list(images, float(train_data["repeat_factor"]["threshold"]),
                                                0 if seed is None else seed, num_classes)
        report["steps"].append(rfs_report)

    report["train_images"] = len(images)
    report["match_iterations"] = bool(train_data.get("match_iterations", True))
    derived_dir.mkdir(parents=True, exist_ok=True)
    train_list = derived_dir / "train.txt"
    train_list.write_text("".join(f"{p.resolve()}\n" for p in images))
    data_yaml = derived_dir / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({**split_yaml, "train": str(train_list.resolve())}, sort_keys=False))
    (derived_dir / "train_data_report.json").write_text(json.dumps(report, indent=2, default=str))
    return data_yaml, report


def effective_epochs(base_epochs: int, report: dict) -> int:
    """Epochs for the expanded list: matched to the baseline's iterations unless disabled."""
    if not report["match_iterations"]:
        return base_epochs
    return matched_epochs(base_epochs, report["original_images"], report["train_images"])
