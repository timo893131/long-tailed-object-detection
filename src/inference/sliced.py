"""Sliced (tiled) inference for small objects, implemented here instead of adding SAHI.

The detector is trained on the whole frame resized to `imgsz`, so on a
1360-1920 px wide aerial frame a 15-px pedestrian shrinks to 8-11 px.
Predicting overlapping full-resolution tiles at the same `imgsz` shows the
model those objects at frame_width / imgsz times that scale (1x when the frame
is no wider than a tile -- then slicing changes nothing); a pass on the whole frame is kept
for objects larger than a tile. Detections from all
passes are shifted back to frame coordinates and merged with class-wise NMS.

An object cut by a tile border yields a truncated box whose IoU with the full
box is often below the NMS threshold, i.e. a duplicate false positive. Tile
detections touching an *interior* tile edge are therefore dropped: with 25 %
overlap an object narrower than the overlap lies whole inside a neighbouring
tile, and larger ones are found by the full-frame pass.

Limitations, stated with every A5 result: the merge is plain NMS (no
SAHI-style box merging), and tiles show objects up to 2x the scale A0 saw in
training (it trained on whole frames shrunk to imgsz), which may be outside
what it learned. A negative A5 result therefore means "this simple slicing
does not help A0", not "slicing cannot help".

No retraining is needed, so A5 is evaluated on the A0 checkpoints. The cost
is (tiles + 1) forward passes per frame.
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


def interior_edge_mask(boxes: np.ndarray, tile: tuple[int, int, int, int], width: int, height: int,
                       margin: float) -> np.ndarray:
    """True for tile-local boxes that touch a tile edge lying inside the frame (within `margin` px)."""
    x1, y1, x2, y2 = tile
    tw, th = x2 - x1, y2 - y1
    touch = np.zeros(len(boxes), dtype=bool)
    if x1 > 0:
        touch |= boxes[:, 0] <= margin
    if y1 > 0:
        touch |= boxes[:, 1] <= margin
    if x2 < width:
        touch |= boxes[:, 2] >= tw - margin
    if y2 < height:
        touch |= boxes[:, 3] >= th - margin
    return touch


def _detections(result) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    boxes = result.boxes
    return (np.asarray(boxes.xyxy.tolist(), dtype=float).reshape(-1, 4),
            np.asarray(boxes.conf.tolist(), dtype=float), np.asarray(boxes.cls.tolist(), dtype=int))


def sliced_predict(model, image: np.ndarray, settings: dict, conf: float, max_det: int, imgsz: int):
    """Detections (xyxy, scores, classes) on one BGR frame from tiles (+ the full frame), merged by NMS.

    settings: tile (px, required), overlap (default 0.25), include_full (default
    True), nms_iou (default 0.6), drop_tile_edge_px (default 2; 0 keeps every
    tile detection).
    """
    height, width = image.shape[:2]
    parts = []
    if settings.get("include_full", True):
        parts.append((_detections(model.predict(image, conf=conf, max_det=max_det, imgsz=imgsz, verbose=False)[0]),
                      0, 0))
    margin = float(settings.get("drop_tile_edge_px", 2))
    for tile in tile_grid(width, height, int(settings["tile"]), float(settings.get("overlap", 0.25))):
        x1, y1, x2, y2 = tile
        crop = np.ascontiguousarray(image[y1:y2, x1:x2])
        boxes, scores, classes = _detections(
            model.predict(crop, conf=conf, max_det=max_det, imgsz=imgsz, verbose=False)[0])
        if margin > 0:
            keep = ~interior_edge_mask(boxes, tile, width, height, margin)
            boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
        parts.append(((boxes, scores, classes), x1, y1))
    boxes = np.concatenate([d[0] + np.array([dx, dy, dx, dy]) for d, dx, dy in parts]) if parts else np.zeros((0, 4))
    scores = np.concatenate([d[1] for d, _, _ in parts]) if parts else np.zeros(0)
    classes = np.concatenate([d[2] for d, _, _ in parts]) if parts else np.zeros(0, dtype=int)
    keep = nms_per_class(boxes, scores, classes, float(settings.get("nms_iou", 0.6)))[:max_det]
    return boxes[keep], scores[keep], classes[keep]
