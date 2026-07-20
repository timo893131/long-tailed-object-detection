"""mAP@50:95 evaluation with a per-class breakdown.

Per-class AP is the metric used to demonstrate long-tail improvement:
compare rare-class (hov, person) AP between configs/train/baseline.yaml
and configs/train/longtail_lossreweight.yaml runs.

Implements COCO-style average precision from scratch (IoU matching +
precision-recall envelope integration, averaged over IoU thresholds
0.50:0.05:0.95) rather than delegating to Ultralytics, so it can score a
standalone predictions CSV (src/inference/predict.py's output format)
against raw ground-truth label files -- decoupled from re-running a model.
"""

import itertools
from pathlib import Path


def compute_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """IoU between two (left, top, width, height) boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h

    union = aw * ah + bw * bh - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def compute_average_precision(
    detections: list[dict], ground_truths: list[dict], iou_threshold: float
) -> float:
    """Single-class, single-IoU-threshold average precision.

    `detections` items: {"image_id": int, "confidence": float, "box": (l, t, w, h)}.
    `ground_truths` items: {"image_id": int, "box": (l, t, w, h)}.
    Uses greedy highest-IoU matching per image (each ground truth box can be
    matched by at most one detection) and exact area-under-the-precision-
    envelope integration (the continuous form of the standard AP definition).
    """
    if not ground_truths:
        raise ValueError("ground_truths is empty; AP is undefined without any ground truth")

    num_gt = len(ground_truths)
    sorted_detections = sorted(detections, key=lambda d: -d["confidence"])
    gt_used = [False] * num_gt

    tp = []
    fp = []
    for det in sorted_detections:
        best_iou = 0.0
        best_gt_idx = -1
        for idx, gt in enumerate(ground_truths):
            if gt_used[idx] or gt["image_id"] != det["image_id"]:
                continue
            iou = compute_iou(det["box"], gt["box"])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = idx

        if best_gt_idx >= 0 and best_iou >= iou_threshold:
            tp.append(1)
            fp.append(0)
            gt_used[best_gt_idx] = True
        else:
            tp.append(0)
            fp.append(1)

    if not tp:
        return 0.0

    cum_tp = list(itertools.accumulate(tp))
    cum_fp = list(itertools.accumulate(fp))
    recalls = [t / num_gt for t in cum_tp]
    precisions = [t / (t + f) if (t + f) > 0 else 0.0 for t, f in zip(cum_tp, cum_fp)]

    envelope = precisions[:]
    for i in range(len(envelope) - 2, -1, -1):
        envelope[i] = max(envelope[i], envelope[i + 1])

    ap = 0.0
    prev_recall = 0.0
    for recall, precision in zip(recalls, envelope):
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    return ap


def evaluate(predictions_path: Path, ground_truth_dir: Path) -> dict[str, float]:
    """Return {'mAP50:95': ..., 'AP_car': ..., 'AP_hov': ..., 'AP_person': ..., 'AP_motorcycle': ...}."""
    raise NotImplementedError
