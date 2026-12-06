"""Sliced (tiled) inference for small objects, implemented here instead of adding SAHI.

The detector is trained on the whole 1920-px frame resized to `imgsz`, so a
20-px person shrinks to ~10 px. Predicting overlapping full-resolution tiles
at the same `imgsz` shows the model those objects at 2x the scale; a pass on
the whole frame is kept for objects larger than a tile. Detections from all
passes are shifted back to frame coordinates and merged with class-wise NMS.

No retraining is needed, so A5 is evaluated on the A0 checkpoints. The cost
is (tiles + 1) forward passes per frame; `benchmark` reports the latency.
"""

import numpy as np


def tile_origins(length: int, tile: int, overlap: float) -> list[int]:
    """Start offsets covering [0, length) with tiles of `tile` px overlapping by `overlap` (fraction).

    The last tile is aligned to the far edge instead of running past it.
    """
    if tile <= 0 or not 0 <= overlap < 1:
        raise ValueError(f"need tile > 0 and 0 <= overlap < 1, got tile={tile}, overlap={overlap}")
    if length <= tile:
        return [0]
    stride = max(1, int(tile * (1 - overlap)))
    origins = list(range(0, length - tile, stride))
    origins.append(length - tile)
    return sorted(set(origins))


def tile_grid(width: int, height: int, tile: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """(x1, y1, x2, y2) of every tile; tiles never exceed the frame."""
    return [
        (x, y, min(x + tile, width), min(y + tile, height))
        for y in tile_origins(height, tile, overlap)
        for x in tile_origins(width, tile, overlap)
    ]


def _area(boxes: np.ndarray) -> np.ndarray:
    return (boxes[..., 2] - boxes[..., 0]) * (boxes[..., 3] - boxes[..., 1])


def nms_per_class(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Indices kept by greedy NMS run separately per class, sorted by descending score."""
    keep_all = []
    for class_id in np.unique(classes):
        idx = np.where(classes == class_id)[0]
        idx = idx[np.argsort(-scores[idx], kind="stable")]
        while len(idx):
            best, rest = idx[0], idx[1:]
            keep_all.append(best)
            if not len(rest):
                break
            x1 = np.maximum(boxes[best, 0], boxes[rest, 0])
            y1 = np.maximum(boxes[best, 1], boxes[rest, 1])
            x2 = np.minimum(boxes[best, 2], boxes[rest, 2])
            y2 = np.minimum(boxes[best, 3], boxes[rest, 3])
            inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
            union = _area(boxes[best]) + _area(boxes[rest]) - inter
            iou = np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)
            idx = rest[iou <= iou_threshold]
    keep = np.array(keep_all, dtype=int)
    return keep[np.argsort(-scores[keep], kind="stable")] if len(keep) else keep


def _detections(result) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    boxes = result.boxes
    return (np.asarray(boxes.xyxy.tolist(), dtype=float).reshape(-1, 4),
            np.asarray(boxes.conf.tolist(), dtype=float), np.asarray(boxes.cls.tolist(), dtype=int))


def sliced_predict(model, image: np.ndarray, settings: dict, conf: float, max_det: int, imgsz: int):
    """Detections (xyxy, scores, classes) on one BGR frame from tiles (+ the full frame), merged by NMS.

    settings: tile (px, required), overlap (default 0.25), include_full (default
    True), nms_iou (default 0.6).
    """
    height, width = image.shape[:2]
    parts = []
    if settings.get("include_full", True):
        parts.append((_detections(model.predict(image, conf=conf, max_det=max_det, imgsz=imgsz, verbose=False)[0]),
                      0, 0))
    for x1, y1, x2, y2 in tile_grid(width, height, int(settings["tile"]), float(settings.get("overlap", 0.25))):
        crop = np.ascontiguousarray(image[y1:y2, x1:x2])
        parts.append((_detections(model.predict(crop, conf=conf, max_det=max_det, imgsz=imgsz, verbose=False)[0]),
                      x1, y1))
    boxes = np.concatenate([d[0] + np.array([dx, dy, dx, dy]) for d, dx, dy in parts]) if parts else np.zeros((0, 4))
    scores = np.concatenate([d[1] for d, _, _ in parts]) if parts else np.zeros(0)
    classes = np.concatenate([d[2] for d, _, _ in parts]) if parts else np.zeros(0, dtype=int)
    keep = nms_per_class(boxes, scores, classes, float(settings.get("nms_iou", 0.6)))[:max_det]
    return boxes[keep], scores[keep], classes[keep]
