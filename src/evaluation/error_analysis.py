"""TIDE-style error decomposition (Bolya et al., ECCV 2020), implemented on this repo's matcher.

Every false positive at IoU 0.5 is assigned exactly one cause, checked in
the same order as the reference implementation (tidecv 1.0.1, quantify.py):

- localization:   0.1 <= best IoU <= 0.5 with a same-class GT (right object, sloppy box)
- classification: IoU >= 0.5 with a GT of another class (e.g. a car predicted as hov)
- duplicate:      IoU >= 0.5 with a same-class GT that a higher-scoring detection already took
- background:     IoU <= 0.1 with every GT (or the image has no GT)
- both:           anything else (wrong class and poor box)

A GT that no detection found and that is not the target of a classification
or localization error is "missed". Each error's impact is reported as
"delta AP50": mean AP50 after an oracle fixes only that error type, minus the
baseline -- so the numbers say where the remaining AP actually goes, rather
than which error is merely most frequent. Fixes follow TIDE's BestGTMatch:
a classification/localization error is re-labelled / re-boxed onto its target
GT only if that GT was not found and this is the highest-scoring error aimed
at it; every other such error is dropped (a GT can be fixed once).
Duplicate/both/background detections are dropped and missed GTs removed.
"""

from collections import Counter

import numpy as np

from src.evaluation.matching import class_ap, iou_matrix, match_class

ERROR_TYPES = ("classification", "localization", "both", "duplicate", "background", "missed")
_FG, _BG = 0.5, 0.1


def mean_ap50(detections: list[dict], ground_truths: list[dict], class_ids: list[int]) -> float:
    """AP50 averaged over classes that have ground truth."""
    aps = [
        float(class_ap(match_class(detections, ground_truths, c, thresholds=(_FG,)))[0])
        for c in class_ids
        if any(g["class_id"] == c for g in ground_truths)
    ]
    return float(np.mean(aps)) if aps else float("nan")


def _match_at_fg(detections, ground_truths):
    """Greedy AP50 matching over all classes: returns (tp flags, matched GT index per detection)."""
    order = sorted(range(len(detections)), key=lambda i: -detections[i]["confidence"])
    gt_used = [False] * len(ground_truths)
    matched = [-1] * len(detections)
    gts_by_key: dict[tuple[int, int], list[int]] = {}
    for idx, g in enumerate(ground_truths):
        gts_by_key.setdefault((g["image_id"], g["class_id"]), []).append(idx)
    for i in order:
        det = detections[i]
        candidates = [g for g in gts_by_key.get((det["image_id"], det["class_id"]), []) if not gt_used[g]]
        if not candidates:
            continue
        ious = iou_matrix(np.array([det["box"]]), np.array([ground_truths[g]["box"] for g in candidates]))[0]
        best = int(np.argmax(ious))
        if ious[best] >= _FG:
            gt_used[candidates[best]] = True
            matched[i] = candidates[best]
    return matched, gt_used


def classify_errors(detections: list[dict], ground_truths: list[dict]) -> tuple[list[str | None], list[int], list[bool]]:
    """Return (error type or None for true positives, target GT index or -1, missed flag per GT)."""
    matched, gt_used = _match_at_fg(detections, ground_truths)
    gts_by_image: dict[int, list[int]] = {}
    for idx, g in enumerate(ground_truths):
        gts_by_image.setdefault(g["image_id"], []).append(idx)

    errors: list[str | None] = []
    targets: list[int] = []
    for i, det in enumerate(detections):
        if matched[i] >= 0:
            errors.append(None)
            targets.append(matched[i])
            continue
        idxs = gts_by_image.get(det["image_id"], [])
        if not idxs:
            errors.append("background")
            targets.append(-1)
            continue
        ious = iou_matrix(np.array([det["box"]]), np.array([ground_truths[g]["box"] for g in idxs]))[0]
        same = np.array([ground_truths[g]["class_id"] == det["class_id"] for g in idxs], dtype=bool)
        best_same = float(ious[same].max()) if same.any() else 0.0
        best_other = float(ious[~same].max()) if (~same).any() else 0.0
        target = -1
        if same.any() and _BG <= best_same <= _FG:
            kind, target = "localization", idxs[int(np.argmax(np.where(same, ious, -1)))]
        elif best_other >= _FG:
            kind, target = "classification", idxs[int(np.argmax(np.where(~same, ious, -1)))]
        elif best_same >= _FG:
            kind = "duplicate"
        elif max(best_same, best_other) <= _BG:
            kind = "background"
        else:
            kind = "both"
        errors.append(kind)
        targets.append(target)

    explained = {t for e, t in zip(errors, targets) if e in ("classification", "localization")}
    missed = [not used and idx not in explained for idx, used in enumerate(gt_used)]
    return errors, targets, missed


def _fix_owners(detections, errors, targets, gt_found) -> dict[int, int]:
    """For each fixable GT, the index of the highest-scoring classification/localization error aimed at it."""
    owners: dict[int, int] = {}
    for i, (err, target) in enumerate(zip(errors, targets)):
        if err in ("classification", "localization") and not gt_found[target]:
            if target not in owners or detections[i]["confidence"] > detections[owners[target]]["confidence"]:
                owners[target] = i
    return owners


def _apply_fix(error_type, detections, ground_truths, errors, targets, missed, gt_found):
    if error_type == "missed":
        return detections, [g for g, m in zip(ground_truths, missed) if not m]
    owners = _fix_owners(detections, errors, targets, gt_found)
    fixed = []
    for i, (det, err, target) in enumerate(zip(detections, errors, targets)):
        if err != error_type:
            fixed.append(det)
        elif err in ("classification", "localization") and owners.get(target) == i:
            gt = ground_truths[target]
            fixed.append({**det, "class_id": gt["class_id"], "box": gt["box"]})
    return fixed, ground_truths


def error_breakdown(
    detections: list[dict], ground_truths: list[dict], class_names: dict[int, str], count_min_conf: float = 0.25
) -> dict:
    """Delta-AP50 per error type, error counts (at confidence >= count_min_conf) and confusion pairs."""
    class_ids = list(class_names)
    errors, targets, missed = classify_errors(detections, ground_truths)
    gt_found = [False] * len(ground_truths)
    for err, target in zip(errors, targets):
        if err is None:
            gt_found[target] = True

    base = mean_ap50(detections, ground_truths, class_ids)
    delta = {}
    for error_type in ERROR_TYPES:
        dets, gts = _apply_fix(error_type, detections, ground_truths, errors, targets, missed, gt_found)
        delta[error_type] = mean_ap50(dets, gts, class_ids) - base

    counts = Counter(e for d, e in zip(detections, errors) if e and d["confidence"] >= count_min_conf)
    counts["missed"] = int(sum(missed))
    confusion = Counter(
        f"{class_names[ground_truths[t]['class_id']]}->{class_names[d['class_id']]}"
        for d, e, t in zip(detections, errors, targets)
        if e == "classification" and d["confidence"] >= count_min_conf
    )
    missed_per_class = Counter(class_names[g["class_id"]] for g, m in zip(ground_truths, missed) if m)
    return {
        "baseline_ap50": base,
        "delta_ap50": delta,
        "counts": {k: int(counts.get(k, 0)) for k in ERROR_TYPES},
        "classification_pairs_gt_to_pred": dict(confusion),
        "missed_per_class": dict(missed_per_class),
        "count_min_conf": count_min_conf,
    }
