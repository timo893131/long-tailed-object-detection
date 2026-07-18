"""mAP@50:95 evaluation with a per-class breakdown.

Per-class AP is the metric used to demonstrate long-tail improvement:
compare rare-class (hov, person) AP between configs/train/baseline.yaml
and configs/train/longtail_lossreweight.yaml runs.
"""

from pathlib import Path


def evaluate(predictions_path: Path, ground_truth_dir: Path) -> dict[str, float]:
    """Return {'mAP50:95': ..., 'AP_car': ..., 'AP_hov': ..., 'AP_person': ..., 'AP_motorcycle': ...}."""
    raise NotImplementedError
