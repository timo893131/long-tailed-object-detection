"""Offline copy-paste of rare-class objects (box crops) into other training images.

Why offline and box-based: the dataset has boxes only (no masks), and
Ultralytics' built-in `copy_paste` needs segments. Each pasted object is a
real labeled instance from the *training* list (never val/test), pasted at the
same scale relative to the frame. VisDrone mixes frame sizes (960x540 up to
2000x1500), so with `scale_by_width` a crop is resized by target width /
source width: an object cut from a 1920-px frame would otherwise be about twice
too large in a 960-px one. This assumes a similar field of view and altitude
across cameras, which the dataset does not guarantee (stated in the report).
With `output_format: jpg` the variants are saved as JPEG like the originals, so
a lossless pasted frame cannot be told apart by its missing compression artefacts.

Details that matter for small objects (a person can be 6 px wide):
- The crop is the object's box plus a ring of `feather_px` background pixels;
  only that ring is alpha-blended, so the object's own pixels are copied
  unchanged and its edges are not faded.
- The pasted label is the original float box shifted by the paste offset, not
  the integer crop size, so labels do not grow by rounding.
Placement rejects any position whose crop (ring included) touches an existing
or already pasted box.

Known limitations (stated in the report): a crop carries its own background
ring and is not adjusted for lighting or road layout, so a motorcycle can land
on a roof; a crop can also carry a sliver of an unlabeled neighbour.

Generated images are deterministic for (settings, seed) and stored in a
directory named after a hash of both, so changing a setting can never reuse
stale images.
"""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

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
    """Normalized cx,cy,w,h -> float x1,y1,x2,y2 in pixels, clipped to the image."""
    cx, cy, w, h = labels[:, 1] * width, labels[:, 2] * height, labels[:, 3] * width, labels[:, 4] * height
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
    return boxes


def crop_bounds(box: np.ndarray, ring: int, width: int, height: int) -> tuple[int, int, int, int]:
    """Integer crop covering the float `box` plus `ring` px on every side, clipped to the image."""
    return (max(0, int(np.floor(box[0])) - ring), max(0, int(np.floor(box[1])) - ring),
            min(width, int(np.ceil(box[2])) + ring), min(height, int(np.ceil(box[3])) + ring))


def build_instance_pool(image_paths: list[Path], classes: list[int], ring: int, min_side: float = 4) -> list[dict]:
    """Labeled instances of `classes` with side >= min_side px; reads image headers only (no decoding)."""
    pool = []
    for path in image_paths:
        labels = read_yolo_labels(label_path_for(path))
        keep = np.isin(labels[:, 0].astype(int), classes)
        if not keep.any():
            continue
        with Image.open(path) as im:
            width, height = im.size
        for label, box in zip(labels[keep], yolo_to_pixel_boxes(labels[keep], width, height)):
            if min(box[2] - box[0], box[3] - box[1]) >= min_side:
                pool.append({"image": path, "class_id": int(label[0]), "box": box.tolist(),
                             "crop": crop_bounds(box, ring, width, height), "source_width": width})
    return pool


def load_crops(pool: list[dict]) -> None:
    """Decode each source image once and store its crops (uint8) on the pool entries."""
    by_image: dict[Path, list[dict]] = {}
    for instance in pool:
        by_image.setdefault(instance["image"], []).append(instance)
    for path, instances in by_image.items():
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"cannot read image {path}")
        for instance in instances:
            x1, y1, x2, y2 = instance["crop"]
            instance["pixels"] = image[y1:y2, x1:x2].copy()


def ring_alpha(crop_h: int, crop_w: int, object_rect: tuple[int, int, int, int], ring: int) -> np.ndarray:
    """Alpha 1 on the object's pixels, fading to 0 across the background ring around it."""
    x1, y1, x2, y2 = object_rect
    ys, xs = np.arange(crop_h)[:, None], np.arange(crop_w)[None, :]
    dist = np.maximum(np.maximum(x1 - xs, xs - (x2 - 1)), np.maximum(y1 - ys, ys - (y2 - 1))).clip(0)
    return np.clip(1.0 - dist / (ring + 1), 0.0, 1.0).astype(np.float32)


def _overlaps(box: np.ndarray, others: np.ndarray, margin: float) -> bool:
    if len(others) == 0:
        return False
    x1, y1, x2, y2 = box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin
    return bool(((others[:, 0] < x2) & (others[:, 2] > x1) & (others[:, 1] < y2) & (others[:, 3] > y1)).any())


def find_free_position(
    crop_w: int, crop_h: int, width: int, height: int, occupied: np.ndarray, rng: np.random.Generator,
    margin: float, tries: int,
) -> np.ndarray | None:
    """Random integer x1,y1,x2,y2 that fits in the image and clears `occupied` by `margin`; None if none found."""
    if crop_w > width or crop_h > height:
        return None
    for _ in range(tries):
        x1 = int(rng.integers(0, width - crop_w + 1))
        y1 = int(rng.integers(0, height - crop_h + 1))
        box = np.array([x1, y1, x1 + crop_w, y1 + crop_h])
        if not _overlaps(box, occupied, margin):
            return box
    return None


def _scaled_instance(instance: dict, scale: float) -> tuple[np.ndarray, tuple[int, int, int, int], np.ndarray]:
    """Crop pixels, integer object rect and float box (both in crop coordinates), resized by `scale`."""
    cx1, cy1 = instance["crop"][:2]
    box = np.array(instance["box"], dtype=float) - [cx1, cy1, cx1, cy1]
    crop = instance["pixels"]
    if abs(scale - 1.0) > 1e-9:
        size = (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale)))
        crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        box = box * scale
    crop_h, crop_w = crop.shape[:2]
    rect = (max(0, int(np.floor(box[0]))), max(0, int(np.floor(box[1]))),
            min(crop_w, int(np.ceil(box[2]))), min(crop_h, int(np.ceil(box[3]))))
    return crop, rect, box


def paste_objects(
    image: np.ndarray, labels: np.ndarray, pool: list[dict], classes: list[int], num_objects: int,
    rng: np.random.Generator, settings: dict,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Paste up to `num_objects` instances (pool entries need `pixels`); classes drawn uniformly, then an instance.

    Returns the new image, the new label array and the class ids actually pasted.
    """
    height, width = image.shape[:2]
    ring = int(settings.get("feather_px", 2))
    by_class = {c: [p for p in pool if p["class_id"] == c] for c in classes}
    available = [c for c in classes if by_class[c]]
    out = image.copy()
    occupied = yolo_to_pixel_boxes(labels, width, height) if len(labels) else np.zeros((0, 4))
    new_rows, pasted = [], []
    for _ in range(num_objects if available else 0):
        class_id = available[int(rng.integers(len(available)))]
        instance = by_class[class_id][int(rng.integers(len(by_class[class_id])))]
        crop, rect, box = _scaled_instance(instance, width / instance["source_width"]
                                           if settings.get("scale_by_width") else 1.0)
        if min(box[2] - box[0], box[3] - box[1]) < settings.get("min_side_px", 4):
            continue  # shrunk below what the pool admits as a labelable object
        crop_h, crop_w = crop.shape[:2]
        place = find_free_position(crop_w, crop_h, width, height, occupied, rng,
                                   settings.get("margin_px", 2), settings.get("placement_tries", 50))
        if place is None:
            continue
        alpha = ring_alpha(crop_h, crop_w, rect, ring)[..., None]
        region = out[place[1]:place[3], place[0]:place[2]].astype(np.float32)
        out[place[1]:place[3], place[0]:place[2]] = (alpha * crop + (1 - alpha) * region).round().astype(image.dtype)
        occupied = np.vstack([occupied, place[None].astype(float)])
        # label = the (scaled) float box, in crop coordinates, moved to the paste position
        bx1, by1, bx2, by2 = box[0] + place[0], box[1] + place[1], box[2] + place[0], box[3] + place[1]
        new_rows.append([class_id, (bx1 + bx2) / 2 / width, (by1 + by2) / 2 / height,
                         (bx2 - bx1) / width, (by2 - by1) / height])
        pasted.append(class_id)
    new_labels = np.vstack([labels, np.array(new_rows)]) if new_rows else labels
    return out, new_labels, pasted


_WRITE_PARAMS = {
    "png": lambda settings: [],
    "jpg": lambda settings: [cv2.IMWRITE_JPEG_QUALITY, int(settings.get("jpeg_quality", 95))],
}


def _format_labels(labels: np.ndarray) -> str:
    return "".join(f"{int(r[0])} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f}\n" for r in labels)


def settings_hash(settings: dict, seed: int) -> str:
    """Short, stable id of everything that determines the generated images."""
    payload = json.dumps({"settings": settings, "seed": seed}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:10]


def _pasted_counts(pairs: list[tuple[Path, Path]], classes: list[int]) -> dict[int, int]:
    """Objects in each (source, variant) variant label file beyond the source's rows, per class."""
    counts = {c: 0 for c in classes}
    for source, variant in pairs:
        extra = read_yolo_labels(label_path_for(variant))[len(read_yolo_labels(label_path_for(source))):]
        for class_id in extra[:, 0].astype(int):
            counts[int(class_id)] = counts.get(int(class_id), 0) + 1
    return counts


def generate_copy_paste(image_paths: list[Path], out_root: Path, settings: dict, seed: int) -> tuple[list[Path], dict]:
    """Write `variants_per_image` pasted copies of every training image under out_root/<hash>/{images,labels}.

    Idempotent: an existing image+label pair is reused (the directory name pins
    settings and seed). Returns the variant paths and a report whose counts
    are read back from the label files, so it is right on every call.
    """
    classes = [int(c) for c in settings["classes"]]
    low, high = settings.get("objects_per_image", [1, 3])
    if not 0 < low <= high:
        raise ValueError(f"objects_per_image must satisfy 0 < low <= high, got {[low, high]}")
    output_format = settings.get("output_format", "png")
    if output_format not in _WRITE_PARAMS:
        raise ValueError(f"output_format must be one of {sorted(_WRITE_PARAMS)}, got {output_format!r}")
    write_params = _WRITE_PARAMS[output_format](settings)
    out_dir = out_root / f"copy_paste_{settings_hash(settings, seed)}"
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    ring = int(settings.get("feather_px", 2))
    pool = build_instance_pool(image_paths, classes, ring, settings.get("min_side_px", 4))
    jobs = []
    for index, path in enumerate(image_paths):
        for variant in range(int(settings.get("variants_per_image", 1))):
            target = out_dir / "images" / f"{path.stem}_cp{variant}.{output_format}"
            jobs.append((index, variant, path, target))
    missing = [job for job in jobs if not (job[3].exists() and label_path_for(job[3]).exists())]
    if missing:
        load_crops(pool)
    for index, variant, path, target in missing:
        rng = np.random.default_rng([seed, index, variant])
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"cannot read image {path}")
        labels = read_yolo_labels(label_path_for(path))
        new_image, new_labels, _ = paste_objects(image, labels, pool, classes,
                                                 int(rng.integers(low, high + 1)), rng, settings)
        label_path_for(target).write_text(_format_labels(new_labels))
        partial = target.with_name(f"{target.stem}.partial{target.suffix}")
        if not cv2.imwrite(str(partial), new_image, write_params):
            raise OSError(f"cannot write {partial}")
        partial.replace(target)  # image last and atomic: its presence marks a complete pair
    variants = [job[3] for job in jobs]
    report = {
        "strategy": "copy_paste",
        "seed": seed,
        "directory": str(out_dir),
        "classes": classes,
        "pool_instances_per_class": {c: sum(p["class_id"] == c for p in pool) for c in classes},
        "objects_pasted_per_class": _pasted_counts([(job[2], job[3]) for job in jobs], classes),
        "variants": len(variants),
        "generated_this_call": len(missing),
        "settings": settings,
    }
    return variants, report
