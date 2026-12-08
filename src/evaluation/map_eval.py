"""mAP@50:95 evaluation with a per-class breakdown.

Per-class AP is the metric used to demonstrate long-tail improvement:
compare rare-class AP between a baseline and a long-tail config. Class names
come from the dataset YAML (src.data.classes), never from this module.

Implements COCO-style average precision from scratch (IoU matching +
precision-recall envelope integration, averaged over IoU thresholds
0.50:0.05:0.95) rather than delegating to Ultralytics, so it can score a
standalone predictions CSV (src/inference/predict.py's output format)
against raw ground-truth label files -- decoupled from re-running a model.
"""

import itertools
from pathlib import Path

from PIL import Image

from src.data.classes import IMAGE_SUFFIXES
from src.data.split import label_path_for
from src.evaluation.matching import class_ap, match_class

_IOU_THRESHOLDS = [0.5 + 0.05 * i for i in range(10)]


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


def compute_map_50_95(detections: list[dict], ground_truths: list[dict], class_id: int) -> float:
    """Average precision for one class, averaged over IoU thresholds 0.50:0.05:0.95."""
    class_detections = [d for d in detections if d["class_id"] == class_id]
    class_ground_truths = [g for g in ground_truths if g["class_id"] == class_id]
    aps = [
        compute_average_precision(class_detections, class_ground_truths, threshold)
        for threshold in _IOU_THRESHOLDS
    ]
    return sum(aps) / len(aps)


def parse_predictions_csv(predictions_path: Path) -> list[dict]:
    """Parse a src/inference/predict.py-format submission CSV into a flat detection list."""
    detections = []
    lines = predictions_path.read_text().splitlines()
    for line in lines[1:]:  # skip header
        image_id_str, _, prediction_string = line.partition(",")
        if not prediction_string:
            continue
        image_id = int(image_id_str)
        fields = prediction_string.split()
        for i in range(0, len(fields), 6):
            conf, left, top, width, height, class_id = fields[i : i + 6]
            detections.append(
                {
                    "image_id": image_id,
                    "class_id": int(class_id),
                    "confidence": float(conf),
                    "box": (float(left), float(top), float(width), float(height)),
                }
            )
    return detections


def parse_ground_truth_dir(ground_truth_dir: Path, images_dir: Path) -> list[dict]:
    """Read YOLO-format normalized labels and convert to pixel-space ground truth boxes.

    Assigns image_id by sorting label filenames the same way
    src.inference.predict.assign_image_ids sorts image filenames, so IDs
    line up between a predictions CSV and this function's output as long as
    both directories cover the same image set.
    """
    label_paths = sorted(ground_truth_dir.glob("*.txt"), key=lambda p: p.name)
    pairs = [(_image_for(images_dir, label_path.stem), label_path) for label_path in label_paths]
    return _ground_truths_from_pairs(pairs)


def _image_for(images_dir: Path, stem: str) -> Path:
    """The image (PNG or JPEG) named `stem` in images_dir; a missing image is an error."""
    for suffix in IMAGE_SUFFIXES:
        for candidate in (images_dir / f"{stem}{suffix}", images_dir / f"{stem}{suffix.upper()}"):
            if candidate.exists():
                return candidate
    raise FileNotFoundError(f"no image for label {stem} in {images_dir}")


def parse_ground_truth_for_images(image_paths: list[Path]) -> list[dict]:
    """Ground truth for an explicit image list (e.g. a split's test.txt), IDs in filename order.

    Labels are found the Ultralytics way: the last `images` directory in the
    path becomes `labels`. A missing label file is an error, not "no objects".
    """
    ordered = sorted(image_paths, key=lambda p: p.name)
    pairs = []
    for image_path in ordered:
        label_path = label_path_for(image_path)
        if not label_path.exists():
            raise FileNotFoundError(f"label file missing for {image_path}: expected {label_path}")
        pairs.append((image_path, label_path))
    return _ground_truths_from_pairs(pairs)


def _ground_truths_from_pairs(pairs: list[tuple[Path, Path]]) -> list[dict]:
    ground_truths = []
    for image_id, (image_path, label_path) in enumerate(pairs, start=1):
        with Image.open(image_path) as img:
            width, height = img.size
        for line in label_path.read_text().splitlines():
            if not line.strip():
                continue
            class_id, cx, cy, w, h = line.split()
            cx, cy, w, h = float(cx) * width, float(cy) * height, float(w) * width, float(h) * height
            box = (cx - w / 2, cy - h / 2, w, h)
            ground_truths.append({"image_id": image_id, "class_id": int(class_id), "box": box})
    return ground_truths


def evaluate(predictions_path: Path, ground_truth_dir: Path, images_dir: Path,
             class_names: dict[int, str]) -> dict[str, float]:
    """Score a submission.csv-format predictions file against YOLO-format ground truth.

    `images_dir` is required (beyond the original 2-arg signature) to
    convert normalized ground-truth boxes to pixel space, matching
    predictions which are already denormalized -- discovered while
    implementing this function; see commit history for the original
    2-arg stub this replaces.

    Classes with no ground truth instances anywhere in `ground_truth_dir`
    are omitted from the result (and the mAP50:95 average), matching the
    standard COCO convention, rather than raising.
    """
    detections = parse_predictions_csv(predictions_path)
    ground_truths = parse_ground_truth_dir(ground_truth_dir, images_dir)

    # The vectorized engine gives the same AP as compute_map_50_95 (see
    # tests/evaluation/test_matching.py) but stays fast at conf=0.001.
    per_class_ap = {}
    for class_id, name in class_names.items():
        if not any(g["class_id"] == class_id for g in ground_truths):
            continue
        per_class_ap[name] = float(class_ap(match_class(detections, ground_truths, class_id)).mean())

    if not per_class_ap:
        raise ValueError(f"no ground truth for any known class found in {ground_truth_dir}")

    result = {"mAP50:95": sum(per_class_ap.values()) / len(per_class_ap)}
    for name, ap in per_class_ap.items():
        result[f"AP_{name}"] = ap
    return result
