"""Inference CLI: run a trained checkpoint over a directory of images and
write a submission CSV in the format:

    Image_ID,PredictionString
    1,<conf> <bb_left> <bb_top> <bb_width> <bb_height> <class> ...

Kept for format compatibility with the reference Kaggle competition format
even though this project does not submit to Kaggle — it
doubles as the format for any external evaluation against held-out images.

Usage:
    python -m src.inference.predict --weights outputs/runs/baseline_rtdetr/weights/best.pt \
        --model-config configs/models/rtdetr.yaml --images data/content/dataset/images/val
"""

import argparse
from pathlib import Path

from src.training.train import load_model_config, resolve_model_class


def xyxy_to_ltwh(xyxy: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Convert (x1, y1, x2, y2) corner coordinates to (left, top, width, height)."""
    x1, y1, x2, y2 = xyxy
    return (x1, y1, x2 - x1, y2 - y1)


def format_prediction_string(
    class_ids: list[int],
    confidences: list[float],
    boxes_ltwh: list[tuple[float, float, float, float]],
) -> str:
    """Format detections into the '<conf> <left> <top> <width> <height> <class> ...' string."""
    parts = []
    for cls, conf, (left, top, width, height) in zip(class_ids, confidences, boxes_ltwh):
        parts.append(f"{conf:.6f} {left:.2f} {top:.2f} {width:.2f} {height:.2f} {cls}")
    return " ".join(parts)


def assign_image_ids(image_paths: list[Path]) -> dict[Path, int]:
    """Sort image_paths by filename and assign 1-based sequential IDs.

    Matches the reference format's "Image_ID is the index of images in the
    test set" -- there's no natural numeric ID otherwise.
    """
    sorted_paths = sorted(image_paths, key=lambda p: p.name)
    return {path: i + 1 for i, path in enumerate(sorted_paths)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference and write a submission CSV.")
    parser.add_argument("--weights", type=Path, required=True, help="Path to a trained checkpoint (.pt).")
    parser.add_argument(
        "--model-config",
        type=Path,
        required=True,
        help="Path to a configs/models/*.yaml file (determines which Ultralytics model class to load).",
    )
    parser.add_argument(
        "--images", type=Path, required=True, help="Directory of .png images, or a .txt list of image paths."
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/submissions/submission.csv"))
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence floor. Use 0.001 for mAP evaluation: 0.25 truncates the PR curve.",
    )
    parser.add_argument("--max-det", type=int, default=300, help="Maximum detections per image.")
    parser.add_argument("--imgsz", type=int, default=None, help="Inference size; default = model config input_size.")
    return parser.parse_args()


def list_images(images: Path) -> list[Path]:
    """Images from a directory (*.png) or a newline-separated list file, sorted by filename."""
    if images.is_dir():
        paths = list(images.glob("*.png"))
    elif images.suffix == ".txt":
        paths = [Path(line.strip()) for line in images.read_text().splitlines() if line.strip()]
    else:
        raise ValueError(f"--images must be a directory or a .txt list, got {images}")
    if not paths:
        raise FileNotFoundError(f"no images found in {images}")
    return sorted(paths, key=lambda p: p.name)


def predict_to_csv(model, image_paths: list[Path], out: Path, conf: float, max_det: int, imgsz: int) -> Path:
    """Run `model` on every image and write the submission-format CSV; image IDs follow filename order."""
    image_ids = assign_image_ids(image_paths)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        f.write("Image_ID,PredictionString\n")
        for path in sorted(image_paths, key=lambda p: p.name):
            result = model.predict(str(path), conf=conf, max_det=max_det, imgsz=imgsz, verbose=False)[0]
            class_ids = [int(c) for c in result.boxes.cls.tolist()]
            confidences = result.boxes.conf.tolist()
            boxes_ltwh = [xyxy_to_ltwh(tuple(box)) for box in result.boxes.xyxy.tolist()]
            f.write(f"{image_ids[path]},{format_prediction_string(class_ids, confidences, boxes_ltwh)}\n")
    return out


def main() -> None:
    args = parse_args()
    model_config = load_model_config(args.model_config)
    model = resolve_model_class(model_config)(str(args.weights))
    image_paths = list_images(args.images)
    imgsz = args.imgsz or model_config["input_size"]
    predict_to_csv(model, image_paths, args.out, args.conf, args.max_det, imgsz)
    print(f"Wrote {args.out} ({len(image_paths)} images, conf>={args.conf}, imgsz={imgsz})")


if __name__ == "__main__":
    main()
