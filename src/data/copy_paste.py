"""Offline copy-paste of rare-class objects (box crops) into other training images.

Why offline and box-based: the dataset has boxes only (no masks), and
Ultralytics' built-in `copy_paste` needs segments. Each pasted object is the
rectangular crop of a real labeled instance from the *training* list (never
val/test), pasted at the same pixel scale -- every frame is a drone view at a
similar altitude, so an object's size is already plausible anywhere in another
frame. A feathered alpha edge hides the hard crop border. Placement rejects
any position that touches an existing or already pasted box.

Known limitation (stated in the report, not hidden): a crop carries its own
background patch and is not adjusted for lighting or road layout, so a
motorcycle can land on a roof. That realism gap is part of what the ablation
measures.

Generated images are deterministic for a given seed and written once; the
training list becomes originals + variants, and `train.py` shortens the epochs
so the number of gradient steps matches the baseline.
"""

from pathlib import Path

import cv2
import numpy as np

from src.data.split import label_path_for


def read_yolo_labels(label_path: Path) -> np.ndarray:
    """(N, 5) array of class, cx, cy, w, h (normalized); empty file -> (0, 5)."""
    if not label_path.exists():
        raise FileNotFoundError(f"label file missing: {label_path}")
    rows = [line.split() for line in label_path.read_text().splitlines() if line.strip()]
    for row in rows:
        if len(row) != 5:
            raise ValueError(f"{label_path}: expected 5 fields per line, got {row}")
    return np.array(rows, dtype=float).reshape(-1, 5)


def yolo_to_pixel_boxes(labels: np.ndarray, width: int, height: int) -> np.ndarray:
    """Normalized cx,cy,w,h -> integer x1,y1,x2,y2 clipped to the image."""
    cx, cy, w, h = labels[:, 1] * width, labels[:, 2] * height, labels[:, 3] * width, labels[:, 4] * height
    boxes = np.stack([np.floor(cx - w / 2), np.floor(cy - h / 2), np.ceil(cx + w / 2), np.ceil(cy + h / 2)], axis=1)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
    return boxes.astype(int)


def build_instance_pool(image_paths: list[Path], classes: list[int], min_side: int = 4) -> list[dict]:
    """All labeled instances of `classes` in `image_paths` whose crop is at least min_side px."""
    pool = []
    for path in image_paths:
        labels = read_yolo_labels(label_path_for(path))
        keep = np.isin(labels[:, 0].astype(int), classes)
        if not keep.any():
            continue
        height, width = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).shape[:2]
        for label, box in zip(labels[keep], yolo_to_pixel_boxes(labels[keep], width, height)):
            if min(box[2] - box[0], box[3] - box[1]) >= min_side:
                pool.append({"image": path, "class_id": int(label[0]), "box": box.tolist()})
    return pool


def feather_mask(height: int, width: int, border: int) -> np.ndarray:
    """Alpha in [0, 1]: 1 inside, ramping down over `border` px at the crop edge."""
    if border <= 0:
        return np.ones((height, width), dtype=np.float32)
    ys = np.minimum(np.arange(height), np.arange(height)[::-1]) + 1
    xs = np.minimum(np.arange(width), np.arange(width)[::-1]) + 1
    ramp = np.minimum(ys[:, None], xs[None, :]).astype(np.float32) / (border + 1)
    return np.clip(ramp, 0.0, 1.0)


def _overlaps(box: np.ndarray, others: np.ndarray, margin: int) -> bool:
    if len(others) == 0:
        return False
    x1, y1, x2, y2 = box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin
    return bool(((others[:, 0] < x2) & (others[:, 2] > x1) & (others[:, 1] < y2) & (others[:, 3] > y1)).any())


def find_free_position(
    crop_w: int, crop_h: int, width: int, height: int, occupied: np.ndarray, rng: np.random.Generator,
    margin: int, tries: int,
) -> np.ndarray | None:
    """Random x1,y1,x2,y2 that fits in the image and clears `occupied` by `margin`; None if none found."""
    if crop_w > width or crop_h > height:
        return None
    for _ in range(tries):
        x1 = int(rng.integers(0, width - crop_w + 1))
        y1 = int(rng.integers(0, height - crop_h + 1))
        box = np.array([x1, y1, x1 + crop_w, y1 + crop_h])
        if not _overlaps(box, occupied, margin):
            return box
    return None


def paste_objects(
    image: np.ndarray, labels: np.ndarray, pool: list[dict], classes: list[int], num_objects: int,
    rng: np.random.Generator, settings: dict, crop_reader,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Paste up to `num_objects` instances; classes are drawn uniformly, then an instance of that class.

    Returns the new image, the new label array and the class ids actually pasted.
    """
    height, width = image.shape[:2]
    by_class = {c: [p for p in pool if p["class_id"] == c] for c in classes}
    available = [c for c in classes if by_class[c]]
    out = image.copy()
    occupied = yolo_to_pixel_boxes(labels, width, height) if len(labels) else np.zeros((0, 4), dtype=int)
    new_rows, pasted = [], []
    for _ in range(num_objects if available else 0):
        class_id = available[int(rng.integers(len(available)))]
        instance = by_class[class_id][int(rng.integers(len(by_class[class_id])))]
        crop = crop_reader(instance)
        crop_h, crop_w = crop.shape[:2]
        box = find_free_position(crop_w, crop_h, width, height, occupied, rng,
                                 settings.get("margin_px", 2), settings.get("placement_tries", 50))
        if box is None:
            continue
        alpha = feather_mask(crop_h, crop_w, settings.get("feather_px", 2))[..., None]
        region = out[box[1]:box[3], box[0]:box[2]].astype(np.float32)
        out[box[1]:box[3], box[0]:box[2]] = (alpha * crop + (1 - alpha) * region).round().astype(image.dtype)
        occupied = np.vstack([occupied, box[None]])
        cx, cy = (box[0] + box[2]) / 2 / width, (box[1] + box[3]) / 2 / height
        new_rows.append([class_id, cx, cy, crop_w / width, crop_h / height])
        pasted.append(class_id)
    new_labels = np.vstack([labels, np.array(new_rows)]) if new_rows else labels
    return out, new_labels, pasted


def _format_labels(labels: np.ndarray) -> str:
    return "".join(f"{int(r[0])} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f}\n" for r in labels)


class _CropReader:
    """Reads crops, keeping only the most recent source image decoded."""

    def __init__(self):
        self._path, self._image = None, None

    def __call__(self, instance: dict) -> np.ndarray:
        if instance["image"] != self._path:
            self._path, self._image = instance["image"], cv2.imread(str(instance["image"]), cv2.IMREAD_COLOR)
        x1, y1, x2, y2 = instance["box"]
        return self._image[y1:y2, x1:x2].astype(np.float32)


def generate_copy_paste(image_paths: list[Path], out_dir: Path, settings: dict, seed: int) -> tuple[list[Path], dict]:
    """Write `variants_per_image` pasted copies of every training image under out_dir/{images,labels}.

    Idempotent: an existing image+label pair is reused. Returns the variant
    paths and a report (pool sizes, objects pasted per class).
    """
    classes = [int(c) for c in settings["classes"]]
    low, high = settings.get("objects_per_image", [1, 3])
    if not 0 < low <= high:
        raise ValueError(f"objects_per_image must satisfy 0 < low <= high, got {[low, high]}")
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    pool = build_instance_pool(image_paths, classes, settings.get("min_side_px", 4))
    reader = _CropReader()
    variants, pasted_counts = [], {c: 0 for c in classes}
    for index, path in enumerate(image_paths):
        for variant in range(int(settings.get("variants_per_image", 1))):
            target = out_dir / "images" / f"{path.stem}_cp{variant}.png"
            label_out = label_path_for(target)
            variants.append(target)
            if target.exists() and label_out.exists():
                continue
            rng = np.random.default_rng([seed, index, variant])
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"cannot read image {path}")
            labels = read_yolo_labels(label_path_for(path))
            new_image, new_labels, pasted = paste_objects(
                image, labels, pool, classes, int(rng.integers(low, high + 1)), rng, settings, reader)
            for class_id in pasted:
                pasted_counts[class_id] += 1
            label_out.write_text(_format_labels(new_labels))
            partial = target.with_name(target.stem + ".partial.png")
            if not cv2.imwrite(str(partial), new_image):
                raise OSError(f"cannot write {partial}")
            partial.replace(target)  # image last and atomic: its presence marks a complete pair
    report = {
        "strategy": "copy_paste",
        "seed": seed,
        "classes": classes,
        "pool_instances_per_class": {c: sum(p["class_id"] == c for p in pool) for c in classes},
        "objects_pasted_per_class_this_call": pasted_counts,
        "variants": len(variants),
        "settings": settings,
    }
    return variants, report
