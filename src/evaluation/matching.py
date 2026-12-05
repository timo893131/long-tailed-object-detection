"""Vectorized detection-to-ground-truth matching, shared by every metric in this package.

`map_eval.compute_average_precision` is the readable reference implementation,
but it is O(detections x all ground truths) per IoU threshold in pure Python,
which is far too slow for low-confidence (conf=0.001) predictions, bootstrap
resampling, size-stratified AP and error analysis. This module computes the
same greedy matching per image with numpy IoU matrices once, then exposes
per-detection true-positive flags at every IoU threshold so any metric (or any
resampled subset of images) is a cheap array operation.

Matching semantics are identical to the reference implementation: detections
are processed in descending confidence order (stable for ties); each one takes
the unused ground truth of the same class with the highest IoU, and counts as
a true positive only if that IoU reaches the threshold. Ground truths flagged
`ignore` (e.g. outside a size range) are only matched after all non-ignored
ones are exhausted, and detections matched to them are excluded from AP, as in
COCO's area-range evaluation.
"""

from dataclasses import dataclass

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N, 4) and (M, 4) arrays of (left, top, width, height) boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)))
    a = np.asarray(boxes_a, dtype=float)
    b = np.asarray(boxes_b, dtype=float)
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    inter_w = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0, None], b[None, :, 0]), 0, None)
    inter_h = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1, None], b[None, :, 1]), 0, None)
    inter = inter_w * inter_h
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


@dataclass
class ClassMatches:
    """Per-detection matching results for one class over a set of images.

    `tp[t, i]` is True if detection i is a true positive at IOU_THRESHOLDS[t];
    `ignored[t, i]` marks detections excluded from AP at that threshold.
    `num_gt_per_image` counts non-ignored ground truths, so AP can be recomputed
    for any resampling of images via per-image weights.
    """

    scores: np.ndarray
    image_ids: np.ndarray
    tp: np.ndarray
    ignored: np.ndarray
    num_gt_per_image: dict[int, int]


def _greedy_match(iou: np.ndarray, gt_ignore: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Greedy match of score-sorted detections (rows) to ground truths (columns) in one image."""
    num_dets, num_gts = iou.shape
    tp = np.zeros(num_dets, dtype=bool)
    ignored = np.zeros(num_dets, dtype=bool)
    used = np.zeros(num_gts, dtype=bool)
    for det in range(num_dets):
        for want_ignored in (False, True):
            candidates = (~used) & (gt_ignore == want_ignored)
            if not candidates.any():
                continue
            masked = np.where(candidates, iou[det], -1.0)
            best = int(np.argmax(masked))
            if masked[best] >= threshold and masked[best] > 0:
                used[best] = True
                tp[det] = not want_ignored
                ignored[det] = want_ignored
                break
    return tp, ignored


def match_class(
    detections: list[dict],
    ground_truths: list[dict],
    class_id: int,
    gt_ignore_fn=None,
    det_ignore_fn=None,
    thresholds: np.ndarray = IOU_THRESHOLDS,
) -> ClassMatches:
    """Match one class's detections to its ground truths at every IoU threshold.

    `gt_ignore_fn(gt) -> bool` and `det_ignore_fn(det) -> bool` implement COCO
    area ranges: unmatched detections for which det_ignore_fn is True are also
    excluded from AP. Pass `thresholds=(0.5,)` when only AP50 is needed.
    """
    dets = [d for d in detections if d["class_id"] == class_id]
    gts = [g for g in ground_truths if g["class_id"] == class_id]
    order = sorted(range(len(dets)), key=lambda i: -dets[i]["confidence"])
    dets = [dets[i] for i in order]

    num_thr = len(thresholds)
    tp = np.zeros((num_thr, len(dets)), dtype=bool)
    ignored = np.zeros((num_thr, len(dets)), dtype=bool)
    num_gt_per_image: dict[int, int] = {}

    gts_by_image: dict[int, list[int]] = {}
    for idx, gt in enumerate(gts):
        gts_by_image.setdefault(gt["image_id"], []).append(idx)
        if not (gt_ignore_fn and gt_ignore_fn(gt)):
            num_gt_per_image[gt["image_id"]] = num_gt_per_image.get(gt["image_id"], 0) + 1

    dets_by_image: dict[int, list[int]] = {}
    for idx, det in enumerate(dets):
        dets_by_image.setdefault(det["image_id"], []).append(idx)

    for image_id, det_idx in dets_by_image.items():
        gt_idx = gts_by_image.get(image_id, [])
        gt_boxes = np.array([gts[i]["box"] for i in gt_idx]).reshape(-1, 4)
        det_boxes = np.array([dets[i]["box"] for i in det_idx]).reshape(-1, 4)
        gt_ignore = np.array([bool(gt_ignore_fn and gt_ignore_fn(gts[i])) for i in gt_idx], dtype=bool)
        iou = iou_matrix(det_boxes, gt_boxes)
        for t, threshold in enumerate(thresholds):
            img_tp, img_ignored = _greedy_match(iou, gt_ignore, float(threshold))
            tp[t, det_idx] = img_tp
            ignored[t, det_idx] = img_ignored

    if det_ignore_fn is not None:
        unmatched_outside = np.array([det_ignore_fn(d) for d in dets], dtype=bool)[None, :] & ~tp & ~ignored
        ignored |= unmatched_outside

    return ClassMatches(
        scores=np.array([d["confidence"] for d in dets], dtype=float),
        image_ids=np.array([d["image_id"] for d in dets], dtype=int),
        tp=tp,
        ignored=ignored,
        num_gt_per_image=num_gt_per_image,
    )


def average_precision_from_flags(tp: np.ndarray, num_gt: float, weights: np.ndarray | None = None) -> float:
    """Area under the precision envelope for score-sorted TP flags (non-ignored detections only).

    `weights` (one per detection) lets bootstrap resampling count a detection
    as many times as its image was drawn without materializing copies.
    """
    if num_gt <= 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    w = np.ones(len(tp)) if weights is None else np.asarray(weights, dtype=float)
    cum_tp = np.cumsum(w * tp)
    cum_fp = np.cumsum(w * ~tp)
    recalls = cum_tp / num_gt
    with np.errstate(divide="ignore", invalid="ignore"):
        precisions = np.where(cum_tp + cum_fp > 0, cum_tp / (cum_tp + cum_fp), 0.0)
    envelope = np.maximum.accumulate(precisions[::-1])[::-1]
    recall_steps = np.diff(np.concatenate([[0.0], recalls]))
    return float(np.sum(recall_steps * envelope))


def class_ap(matches: ClassMatches, image_weights: dict[int, float] | None = None) -> np.ndarray:
    """AP at every matched IoU threshold for one class; `image_weights` maps image_id -> multiplicity."""
    if image_weights is None:
        det_w = np.ones(len(matches.scores))
        num_gt = float(sum(matches.num_gt_per_image.values()))
    else:
        det_w = np.array([image_weights.get(int(i), 0.0) for i in matches.image_ids], dtype=float)
        num_gt = float(sum(n * image_weights.get(i, 0.0) for i, n in matches.num_gt_per_image.items()))
    aps = []
    for t in range(matches.tp.shape[0]):
        keep = ~matches.ignored[t] & (det_w > 0)
        aps.append(average_precision_from_flags(matches.tp[t][keep], num_gt, det_w[keep]))
    return np.array(aps)
