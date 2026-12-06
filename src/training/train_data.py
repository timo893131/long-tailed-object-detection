"""Data-side long-tail methods (RFS, copy-paste) as a derived training list.

A training config may contain

    train_data:
      copy_paste: {classes: [1, 2, 3], variants_per_image: 1, objects_per_image: [1, 3]}
      repeat_factor: {threshold: 0.3}
      match_iterations: true

The split's train list is expanded (copy-paste variants are appended first,
then repeat factor sampling runs over the result), written with a data YAML
that keeps the split's val/test untouched, and -- with match_iterations --
the epoch count is shortened so the run takes the same number of gradient
steps as the baseline. Without this, any gain could come from training longer.
Ultralytics counts two schedule phases in *epochs* -- the mosaic-free tail
(`close_mosaic`) and the warm-up -- so those are shortened by the same ratio;
otherwise a halved run would spend twice the share of its steps without
mosaic, which on its own moves mAP. Remaining differences (the LR schedule
steps once per epoch; best.pt is chosen among fewer validations) are listed
as limitations in docs/plan.md.

The copy-paste images use the training seed (unless `seed` is set), so the
spread across seeds includes the randomness of the generated data, as it
does for RFS.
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
        cp_seed = int(settings.pop("seed", 0 if seed is None else seed))
        variants, cp_report = generate_copy_paste(originals, scratch_dir, settings, cp_seed)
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


def train_list_digest(data_yaml: Path) -> str:
    """sha256 of the training list a data YAML points to (detects a list changed between start and resume)."""
    import hashlib

    return hashlib.sha256(Path(yaml.safe_load(data_yaml.read_text())["train"]).read_bytes()).hexdigest()


def scaled_schedule(train_overrides: dict, ratio: float) -> dict:
    """close_mosaic / warmup_epochs shortened by `ratio` (epochs actually run / configured epochs).

    Base values come from the config's train_overrides or Ultralytics' defaults.
    close_mosaic stays at least 1 when it was enabled.
    """
    from ultralytics.cfg import DEFAULT_CFG_DICT

    close = train_overrides.get("close_mosaic", DEFAULT_CFG_DICT["close_mosaic"])
    warmup = train_overrides.get("warmup_epochs", DEFAULT_CFG_DICT["warmup_epochs"])
    return {"close_mosaic": max(1, round(close * ratio)) if close > 0 else 0, "warmup_epochs": warmup * ratio}


def effective_epochs(base_epochs: int, report: dict) -> int:
    """Epochs for the expanded list: matched to the baseline's iterations unless disabled."""
    if not report["match_iterations"]:
        return base_epochs
    return matched_epochs(base_epochs, report["original_images"], report["train_images"])
