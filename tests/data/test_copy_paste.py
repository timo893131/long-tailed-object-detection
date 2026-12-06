"""Offline copy-paste: geometry, label correctness, idempotence, error handling."""

import cv2
import numpy as np
import pytest

from src.data.copy_paste import (
    build_instance_pool,
    feather_mask,
    find_free_position,
    generate_copy_paste,
    read_yolo_labels,
    yolo_to_pixel_boxes,
)

W, H = 200, 100


def _frame(root, name, rows, color):
    image = np.full((H, W, 3), color, dtype=np.uint8)
    for c, cx, cy, w, h in rows:  # draw each object so pasted pixels can be checked
        x1, y1 = int((cx - w / 2) * W), int((cy - h / 2) * H)
        image[y1:y1 + int(h * H), x1:x1 + int(w * W)] = (0, 0, 255) if c == 2 else (255, 0, 0)
    cv2.imwrite(str(root / "images" / f"{name}.png"), image)
    (root / "labels" / f"{name}.txt").write_text("".join(f"{c} {cx} {cy} {w} {h}\n" for c, cx, cy, w, h in rows))
    return root / "images" / f"{name}.png"


@pytest.fixture
def frames(tmp_path):
    ds = tmp_path / "ds"
    (ds / "images").mkdir(parents=True)
    (ds / "labels").mkdir()
    return [
        _frame(ds, "a", [(0, 0.1, 0.1, 0.1, 0.2)], 40),
        _frame(ds, "b", [(2, 0.9, 0.8, 0.05, 0.2), (0, 0.5, 0.5, 0.1, 0.1)], 80),
        _frame(ds, "c", [], 120),
    ]


SETTINGS = {"classes": [2], "variants_per_image": 1, "objects_per_image": [2, 2], "feather_px": 0, "margin_px": 1}


class TestHelpers:
    def test_pixel_boxes_are_clipped(self):
        boxes = yolo_to_pixel_boxes(np.array([[0, 0.02, 0.5, 0.1, 0.2]]), W, H)
        assert boxes.tolist() == [[0, 40, 14, 60]]

    def test_feather_mask_is_one_inside_and_ramps_at_edges(self):
        mask = feather_mask(10, 10, border=2)
        assert mask[5, 5] == 1.0 and 0 < mask[0, 0] < mask[1, 1] < 1.0
        assert feather_mask(3, 3, border=0).min() == 1.0

    def test_free_position_avoids_occupied_and_gives_up(self):
        rng = np.random.default_rng(0)
        occupied = np.array([[0, 0, 100, 100]])
        box = find_free_position(10, 10, 200, 100, occupied, rng, margin=0, tries=200)
        assert box is not None and box[0] >= 100
        full = np.array([[0, 0, 200, 100]])
        assert find_free_position(10, 10, 200, 100, full, rng, margin=0, tries=20) is None
        assert find_free_position(300, 10, 200, 100, occupied, rng, margin=0, tries=5) is None

    def test_read_labels_rejects_malformed_and_missing(self, tmp_path):
        bad = tmp_path / "bad.txt"
        bad.write_text("0 0.5 0.5\n")
        with pytest.raises(ValueError):
            read_yolo_labels(bad)
        with pytest.raises(FileNotFoundError):
            read_yolo_labels(tmp_path / "missing.txt")
        empty = tmp_path / "empty.txt"
        empty.write_text("")
        assert read_yolo_labels(empty).shape == (0, 5)

    def test_pool_only_holds_requested_classes(self, frames):
        pool = build_instance_pool(frames, classes=[2])
        assert len(pool) == 1 and pool[0]["class_id"] == 2 and pool[0]["image"] == frames[1]


class TestGenerate:
    def test_variants_keep_originals_and_add_pasted_labels(self, frames, tmp_path):
        out = tmp_path / "cp"
        variants, report = generate_copy_paste(frames, out, SETTINGS, seed=0)
        assert [v.name for v in variants] == ["a_cp0.png", "b_cp0.png", "c_cp0.png"]
        for src, variant in zip(frames, variants):
            original = read_yolo_labels(src.parent.parent / "labels" / f"{src.stem}.txt")
            labels = read_yolo_labels(out / "labels" / f"{variant.stem}.txt")
            np.testing.assert_allclose(labels[: len(original)], original, atol=1e-6)
            assert (labels[len(original):, 0] == 2).all()  # only the requested class is pasted
        assert report["objects_pasted_per_class_this_call"][2] == 6  # 2 per frame, room for all of them

    def test_pasted_label_covers_pasted_pixels(self, frames, tmp_path):
        out = tmp_path / "cp"
        generate_copy_paste(frames, out, SETTINGS, seed=1)
        image = cv2.imread(str(out / "images" / "c_cp0.png"))
        for _, cx, cy, w, h in read_yolo_labels(out / "labels" / "c_cp0.txt"):
            x1, y1 = int(round((cx - w / 2) * W)), int(round((cy - h / 2) * H))
            x2, y2 = int(round((cx + w / 2) * W)), int(round((cy + h / 2) * H))
            assert (image[y1:y2, x1:x2] == (0, 0, 255)).all()  # the red person crop, not background

    def test_pasted_boxes_never_overlap_existing_ones(self, frames, tmp_path):
        out = tmp_path / "cp"
        generate_copy_paste(frames, out, {**SETTINGS, "objects_per_image": [4, 4]}, seed=2)
        for label_file in (out / "labels").glob("*.txt"):
            boxes = yolo_to_pixel_boxes(read_yolo_labels(label_file), W, H)
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    a, b = boxes[i], boxes[j]
                    assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]

    def test_deterministic_and_idempotent(self, frames, tmp_path):
        generate_copy_paste(frames, tmp_path / "x", SETTINGS, seed=5)
        generate_copy_paste(frames, tmp_path / "y", SETTINGS, seed=5)
        assert (tmp_path / "x/labels/b_cp0.txt").read_text() == (tmp_path / "y/labels/b_cp0.txt").read_text()
        (tmp_path / "x/labels/b_cp0.txt").write_text("sentinel")
        generate_copy_paste(frames, tmp_path / "x", SETTINGS, seed=5)
        assert (tmp_path / "x/labels/b_cp0.txt").read_text() == "sentinel"  # existing pair reused

    def test_no_pool_instances_means_plain_copies(self, frames, tmp_path):
        variants, report = generate_copy_paste(frames, tmp_path / "cp", {**SETTINGS, "classes": [3]}, seed=0)
        assert report["pool_instances_per_class"] == {3: 0}
        assert read_yolo_labels(tmp_path / "cp/labels/c_cp0.txt").shape == (0, 5)

    def test_rejects_bad_object_range(self, frames, tmp_path):
        with pytest.raises(ValueError):
            generate_copy_paste(frames, tmp_path / "cp", {**SETTINGS, "objects_per_image": [3, 1]}, seed=0)
