"""Render best / worst test images with their detections -- for local viewing only.

    python -m src.analysis.visualize_cases --predictions <test_predictions.csv> \
        --images <splits/split_s1/test.txt> --out outputs/cases

The output contains dataset imagery, whose licence does not allow
redistribution, so it goes under outputs/ (git-ignored) and is never added to
the README or to result zips. Anyone with the dataset can regenerate it.

Images are ranked by per-image F1 at IoU 0.5 and a deployment threshold
(conf 0.25 by default). Colours: green = correct detection, red = false
positive (wrong class, poor box or background), yellow = missed object.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.data.classes import load_class_names
from src.evaluation.map_eval import parse_ground_truth_for_images, parse_predictions_csv
from src.evaluation.matching import iou_matrix

GREEN, RED, YELLOW = (60, 200, 60), (40, 40, 230), (0, 220, 255)


def match_image(dets: list[dict], gts: list[dict], conf: float, iou_threshold: float = 0.5):
    """Greedy same-class matching on one image: (tp detections, fp detections, missed ground truths)."""
    dets = sorted((d for d in dets if d["confidence"] >= conf), key=lambda d: -d["confidence"])
    used, tp, fp = set(), [], []
    for det in dets:
        candidates = [i for i, g in enumerate(gts) if g["class_id"] == det["class_id"] and i not in used]
        if candidates:
            ious = iou_matrix(np.array([det["box"]]), np.array([gts[i]["box"] for i in candidates]))[0]
            best = int(np.argmax(ious))
            if ious[best] >= iou_threshold:
                used.add(candidates[best])
                tp.append(det)
                continue
        fp.append(det)
    missed = [g for i, g in enumerate(gts) if i not in used]
    return tp, fp, missed


def image_f1(tp: int, fp: int, missed: int) -> float:
    """F1 of one image; an image with nothing to find and nothing found counts as perfect."""
    if tp + fp + missed == 0:
        return 1.0
    return 2 * tp / (2 * tp + fp + missed)


def rank_images(detections: list[dict], ground_truths: list[dict], num_images: int, conf: float) -> list[dict]:
    """Per-image matching results sorted from worst to best F1."""
    rows = []
    for image_id in range(1, num_images + 1):
        tp, fp, missed = match_image([d for d in detections if d["image_id"] == image_id],
                                     [g for g in ground_truths if g["image_id"] == image_id], conf)
        rows.append({"image_id": image_id, "tp": tp, "fp": fp, "missed": missed,
                     "f1": image_f1(len(tp), len(fp), len(missed))})
    return sorted(rows, key=lambda r: (r["f1"], r["image_id"]))


def draw_case(image: np.ndarray, row: dict, class_names: dict[int, str] | None = None) -> np.ndarray:
    """Boxes coloured by outcome, labelled with the class name (or the id when no names are given)."""
    out = image.copy()
    for items, color in ((row["missed"], YELLOW), (row["fp"], RED), (row["tp"], GREEN)):
        for item in items:
            left, top, width, height = (int(round(v)) for v in item["box"])
            cv2.rectangle(out, (left, top), (left + width, top + height), color, 2)
            label = (class_names or {}).get(item["class_id"], str(item["class_id"]))
            cv2.putText(out, label, (left, max(top - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    cv2.putText(out, f"F1@0.5 = {row['f1']:.2f}  TP {len(row['tp'])}  FP {len(row['fp'])}  missed {len(row['missed'])}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Render best/worst test images (local only, never committed).")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="test.txt of the split the predictions belong to")
    parser.add_argument("--out", type=Path, default=Path("outputs/cases"))
    parser.add_argument("--count", type=int, default=4, help="images per group (worst and best)")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--data-yaml", type=Path, default=None,
                        help="dataset YAML with class names (default: data.yaml next to --images, if present)")
    args = parser.parse_args()
    data_yaml = args.data_yaml or args.images.parent / "data.yaml"
    class_names = load_class_names(data_yaml) if data_yaml.exists() else None
    images = sorted((Path(line) for line in args.images.read_text().splitlines() if line.strip()), key=lambda p: p.name)
    ranked = rank_images(parse_predictions_csv(args.predictions), parse_ground_truth_for_images(images),
                         len(images), args.conf)
    args.out.mkdir(parents=True, exist_ok=True)
    for group, rows in (("worst", ranked[: args.count]), ("best", ranked[::-1][: args.count])):
        for row in rows:
            image = cv2.imread(str(images[row["image_id"] - 1]), cv2.IMREAD_COLOR)
            path = args.out / f"{group}_{images[row['image_id'] - 1].stem}.png"
            cv2.imwrite(str(path), draw_case(image, row, class_names))
            print(f"{path}  F1={row['f1']:.2f}")


if __name__ == "__main__":
    main()
