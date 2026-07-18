"""Per-class object count / imbalance-ratio statistics for the dataset.

Long-tail severity (car:hov ~= 17.3:1) is measured here so training configs
(see configs/train/longtail_lossreweight.yaml) can derive re-weighting
coefficients from real data rather than hardcoded guesses.
"""

from pathlib import Path


def count_objects_per_class(labels_dir: Path) -> dict[int, int]:
    """Count objects per class id across all YOLO-format .txt label files in labels_dir."""
    raise NotImplementedError


def class_weights_from_counts(counts: dict[int, int], beta: float = 0.999) -> dict[int, float]:
    """Derive class-balanced re-weighting coefficients (Cui et al., 2019) from raw counts."""
    raise NotImplementedError
