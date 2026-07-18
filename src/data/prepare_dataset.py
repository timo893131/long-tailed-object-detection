"""Validate the train/val split and materialize the Ultralytics dataset YAML.

Checks that every images/{split}/*.png has a matching labels/{split}/*.txt
(or is legitimately empty), then writes out a resolved dataset.yaml that
Ultralytics' train()/val() calls can consume via `data=`.
"""

from pathlib import Path


def validate_split(images_dir: Path, labels_dir: Path) -> None:
    """Raise if any image is missing its label file or vice versa."""
    raise NotImplementedError


def write_dataset_yaml(dataset_root: Path, output_path: Path) -> Path:
    """Write an Ultralytics-format dataset YAML pointing at dataset_root, return its path."""
    raise NotImplementedError
