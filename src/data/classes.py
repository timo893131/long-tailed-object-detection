"""Class names and image files, read from the dataset instead of hard-coded.

The project started on a 4-class dataset (car/hov/person/motorcycle) whose
names were written into several modules. The datasets differ in class count
and image format (PNG vs JPEG), so both now come from the dataset YAML / the
files on disk, and every consumer gets them from here.
"""

from pathlib import Path

import yaml

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def list_images(directory: Path) -> list[Path]:
    """Image files directly in `directory` (PNG or JPEG, any case), sorted by name."""
    return sorted((p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
                  key=lambda p: p.name)


def normalize_names(names) -> dict[int, str]:
    """Ultralytics `names` (a list or an {id: name} mapping) as {int id: name}; ids must be 0..n-1."""
    mapping = dict(enumerate(names)) if isinstance(names, list) else {int(k): str(v) for k, v in names.items()}
    if not mapping or sorted(mapping) != list(range(len(mapping))):
        raise ValueError(f"class ids must be 0..n-1, got {sorted(mapping)}")
    return mapping


def load_class_names(dataset_yaml: Path) -> dict[int, str]:
    """{class id: name} from an Ultralytics dataset YAML (raises if it has no `names`)."""
    content = yaml.safe_load(Path(dataset_yaml).read_text()) or {}
    if "names" not in content:
        raise ValueError(f"{dataset_yaml} has no `names`")
    return normalize_names(content["names"])
