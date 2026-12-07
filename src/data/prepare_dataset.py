"""Validate the train/val split and materialize the Ultralytics dataset YAML.

Checks that every images/{split} image (PNG/JPEG) has a matching labels/{split}/*.txt
(or is legitimately empty), then writes out a resolved dataset.yaml that
Ultralytics' train()/val() calls can consume via `data=`.
"""

from pathlib import Path

import yaml

from src.data.classes import list_images


def validate_split(images_dir: Path, labels_dir: Path) -> None:
    """Raise if any image is missing its label file or vice versa."""
    image_stems = {p.stem for p in list_images(images_dir)}
    label_stems = {p.stem for p in labels_dir.glob("*.txt")}

    missing_labels = sorted(image_stems - label_stems)
    missing_images = sorted(label_stems - image_stems)

    if missing_labels or missing_images:
        parts = []
        if missing_labels:
            parts.append(
                f"{len(missing_labels)} image(s) missing a label file "
                f"(e.g. {missing_labels[:10]})"
            )
        if missing_images:
            parts.append(
                f"{len(missing_images)} label file(s) missing an image "
                f"(e.g. {missing_images[:10]})"
            )
        raise ValueError("; ".join(parts))


def write_dataset_yaml(dataset_root: Path, output_path: Path, class_names: dict[int, str]) -> Path:
    """Write an Ultralytics-format dataset YAML pointing at dataset_root, return its path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = {
        "path": str(dataset_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": class_names,
    }
    with output_path.open("w") as f:
        yaml.safe_dump(content, f, sort_keys=False, allow_unicode=True)
    return output_path
