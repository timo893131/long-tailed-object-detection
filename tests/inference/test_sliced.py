"""Sliced inference: tile coverage, NMS merge, coordinate shift back to the frame."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from src.inference.sliced import nms_per_class, sliced_predict, tile_grid, tile_origins


class TestTiles:
    def test_origins_cover_the_whole_length_and_end_flush(self):
        assert tile_origins(1920, 960, 0.25) == [0, 720, 960]
        assert tile_origins(1080, 960, 0.25) == [0, 120]

    def test_short_side_gets_one_tile(self):
        assert tile_origins(500, 960, 0.25) == [0]

    def test_grid_never_leaves_the_frame_and_covers_every_pixel(self):
        tiles = tile_grid(1920, 1080, 960, 0.25)
        covered = np.zeros((1080, 1920), dtype=bool)
        for x1, y1, x2, y2 in tiles:
            assert 0 <= x1 < x2 <= 1920 and 0 <= y1 < y2 <= 1080
            covered[y1:y2, x1:x2] = True
        assert covered.all() and len(tiles) == 6

    def test_rejects_bad_settings(self):
        with pytest.raises(ValueError):
            tile_origins(100, 0, 0.2)
        with pytest.raises(ValueError):
            tile_origins(100, 50, 1.0)


class TestNms:
    def test_suppresses_same_class_overlap_only(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [0, 0, 10, 10], [50, 50, 60, 60]], dtype=float)
        scores = np.array([0.9, 0.8, 0.7, 0.6])
        classes = np.array([0, 0, 1, 0])
        assert nms_per_class(boxes, scores, classes, 0.5).tolist() == [0, 2, 3]

    def test_empty_input(self):
        assert len(nms_per_class(np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int), 0.5)) == 0


class FakeModel:
    """Finds one object at a fixed frame position whenever it is fully inside the input it gets."""

    def __init__(self, frame_box, origin_of):
        self.frame_box, self.origin_of, self.calls = np.array(frame_box, dtype=float), origin_of, []

    def predict(self, image, **kwargs):
        h, w = image.shape[:2]
        ox, oy = self.origin_of(w, h)
        local = self.frame_box - np.array([ox, oy, ox, oy])
        self.calls.append((w, h, kwargs))
        inside = local[0] >= 0 and local[1] >= 0 and local[2] <= w and local[3] <= h
        xyxy = torch.tensor([local.tolist()]) if inside else torch.zeros((0, 4))
        n = len(xyxy)
        boxes = SimpleNamespace(xyxy=xyxy, conf=torch.full((n,), 0.9), cls=torch.full((n,), 2.0))
        return [SimpleNamespace(boxes=boxes)]


def test_sliced_predict_maps_tiles_back_and_merges_duplicates():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # The fake needs each call's origin: tiles are visited row by row, after the full frame.
    origins = iter([(0, 0)] + [(x, y) for y in (0, 120) for x in (0, 720, 960)])
    model = FakeModel([1000, 500, 1020, 540], lambda w, h: next(origins))
    boxes, scores, classes = sliced_predict(model, frame, {"tile": 960, "overlap": 0.25}, 0.001, 300, 960)
    assert len(model.calls) == 7  # full frame + 6 tiles
    assert all(c[2]["imgsz"] == 960 and c[2]["conf"] == 0.001 for c in model.calls)
    # the object is seen in several passes but survives NMS once, in frame coordinates
    assert boxes.tolist() == [[1000.0, 500.0, 1020.0, 540.0]] and classes.tolist() == [2]


def test_sliced_predict_without_full_frame():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    model = FakeModel([10, 10, 20, 20], lambda w, h: (0, 0))
    sliced_predict(model, frame, {"tile": 100, "include_full": False}, 0.001, 300, 960)
    assert len(model.calls) == 1


def test_predict_to_csv_uses_sliced_path(tmp_path):
    from src.inference.predict import predict_to_csv

    path = tmp_path / "a.png"
    cv2.imwrite(str(path), np.zeros((100, 100, 3), dtype=np.uint8))
    model = FakeModel([10, 10, 20, 30], lambda w, h: (0, 0))
    out = predict_to_csv(model, [path], tmp_path / "o.csv", 0.001, 300, 960, sliced={"tile": 100, "overlap": 0.2})
    assert out.read_text().splitlines()[1] == "1,0.900000 10.00 10.00 10.00 20.00 2"
    assert len(model.calls) == 2  # full frame + one tile


def test_predict_to_csv_sliced_missing_image_raises(tmp_path):
    from src.inference.predict import predict_to_csv

    with pytest.raises(FileNotFoundError):
        predict_to_csv(FakeModel([0, 0, 1, 1], lambda w, h: (0, 0)), [tmp_path / "x.png"], tmp_path / "o.csv",
                       0.001, 300, 960, sliced={"tile": 100})
