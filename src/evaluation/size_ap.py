"""COCO-style AP broken down by object size, to separate "small object" from "rare class" effects.

Area thresholds follow COCO (small < 32^2, medium < 96^2, large otherwise),
measured in original-image pixels. A ground truth outside the bin is ignored
(not counted as missed), a detection matched to it is ignored, and an
unmatched detection outside the bin is ignored -- so each bin's AP measures
how well objects *of that size* are found, independent of the others.
"""

import numpy as np

from src.evaluation.matching import class_ap, match_class

SIZE_BINS = {
    "small": (0.0, 32.0**2),
    "medium": (32.0**2, 96.0**2),
    "large": (96.0**2, float("inf")),
}


def box_area(item: dict) -> float:
    """Pixel area of a detection or ground truth with an (l, t, w, h) box."""
    return float(item["box"][2] * item["box"][3])


def size_stratified_ap(
    detections: list[dict], ground_truths: list[dict], class_names: dict[int, str]
) -> dict[str, dict[str, dict]]:
    """Return {class_name: {bin: {"ap50_95", "ap50", "num_gt"}}}.

    AP is NaN for a bin that has no ground truth of that class, so a table can
    show "no objects of this size" distinctly from "found none of them".
    """
    result: dict[str, dict[str, dict]] = {}
    for class_id, name in class_names.items():
        result[name] = {}
        for bin_name, (low, high) in SIZE_BINS.items():
            outside = lambda item, lo=low, hi=high: not (lo <= box_area(item) < hi)  # noqa: E731
            matches = match_class(detections, ground_truths, class_id, gt_ignore_fn=outside, det_ignore_fn=outside)
            num_gt = int(sum(matches.num_gt_per_image.values()))
            aps = class_ap(matches) if num_gt else np.full(10, np.nan)
            result[name][bin_name] = {"ap50_95": float(np.mean(aps)), "ap50": float(aps[0]), "num_gt": num_gt}
    return result


def size_distribution(ground_truths: list[dict], class_names: dict[int, str]) -> dict[str, dict]:
    """Per-class box-size summary: count per COCO bin and sqrt(area) percentiles in pixels."""
    summary = {}
    for class_id, name in class_names.items():
        areas = np.array([box_area(g) for g in ground_truths if g["class_id"] == class_id])
        bins = {b: int(((areas >= lo) & (areas < hi)).sum()) for b, (lo, hi) in SIZE_BINS.items()}
        sides = np.sqrt(areas) if len(areas) else np.array([np.nan])
        summary[name] = {
            "count": int(len(areas)),
            "per_bin": bins,
            "sqrt_area_px": {f"p{q}": float(np.percentile(sides, q)) for q in (10, 50, 90)},
        }
    return summary
