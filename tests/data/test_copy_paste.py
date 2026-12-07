"""Offline copy-paste: geometry, label precision, idempotence, error handling."""

import cv2
import numpy as np
import pytest

from src.data.copy_paste import (
    build_instance_pool,
    crop_bounds,
    find_free_position,
    generate_copy_paste,
    read_yolo_labels,
    ring_alpha,
    settings_hash,
    yolo_to_pixel_boxes,
)

W, H = 200, 100
PERSON = (0, 0, 255)


def _frame(root, name, rows, color):
    image = np.full((H, W, 3), color, dtype=np.uint8)
    for c, cx, cy, w, h in rows:  # draw each object exactly on its box so pasted pixels can be checked
        x1, y1 = round((cx - w / 2) * W), round((cy - h / 2) * H)
        image[y1:y1 + round(h * H), x1:x1 + round(w * W)] = PERSON if c == 2 else (255, 0, 0)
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
        _frame(ds, "b", [(2, 0.9, 0.8, 0.05, 0.2), (0, 0.5, 0.5, 0.1, 0.1)], 80),  # person: 10 x 20 px
        _frame(ds, "c", [], 120),
    ]


SETTINGS = {"classes": [2], "variants_per_image": 1, "objects_per_image": [2, 2], "feather_px": 2, "margin_px": 1}


def _out(root, settings=SETTINGS, seed=0):
    return root / f"copy_paste_{settings_hash(settings, seed)}"


class TestHelpers:
    def test_pixel_boxes_are_float_and_clipped(self):
        boxes = yolo_to_pixel_boxes(np.array([[0, 0.02, 0.5, 0.1, 0.2]]), W, H)
        np.testing.assert_allclose(boxes, [[0, 40, 14, 60]])

    def test_crop_bounds_add_ring_and_stay_inside(self):
        assert crop_bounds(np.array([10.4, 20.6, 15.2, 30.0]), 2, W, H) == (8, 18, 18, 32)
        assert crop_bounds(np.array([0.5, 0.5, 5.0, 5.0]), 3, W, H) == (0, 0, 8, 8)

    def test_ring_alpha_keeps_object_opaque_and_fades_ring(self):
        alpha = ring_alpha(10, 10, (2, 2, 8, 8), ring=2)
        assert (alpha[2:8, 2:8] == 1.0).all()  # every object pixel copied unchanged
        assert 0 < alpha[0, 0] < alpha[1, 1] < 1.0

    def test_free_position_avoids_occupied_and_gives_up(self):
        rng = np.random.default_rng(0)
        occupied = np.array([[0, 0, 100, 100]], dtype=float)
        box = find_free_position(10, 10, 200, 100, occupied, rng, margin=0, tries=200)
        assert box is not None and box[0] >= 100
        full = np.array([[0, 0, 200, 100]], dtype=float)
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
        pool = build_instance_pool(frames, classes=[2], ring=2)
        assert len(pool) == 1 and pool[0]["class_id"] == 2 and pool[0]["image"] == frames[1]


class TestGenerate:
    def test_variants_keep_originals_and_add_pasted_labels(self, frames, tmp_path):
        variants, report = generate_copy_paste(frames, tmp_path, SETTINGS, seed=0)
        assert [v.name for v in variants] == ["a_cp0.png", "b_cp0.png", "c_cp0.png"]
        for src, variant in zip(frames, variants):
            original = read_yolo_labels(src.parent.parent / "labels" / f"{src.stem}.txt")
            labels = read_yolo_labels(variant.parent.parent / "labels" / f"{variant.stem}.txt")
            np.testing.assert_allclose(labels[: len(original)], original, atol=1e-6)
            assert (labels[len(original):, 0] == 2).all()  # only the requested class is pasted
        assert report["objects_pasted_per_class"][2] == 6  # 2 per frame, room for all of them

    def test_pasted_label_keeps_size_and_object_pixels_are_untouched(self, frames, tmp_path):
        generate_copy_paste(frames, tmp_path, SETTINGS, seed=1)
        out = _out(tmp_path, seed=1)
        image = cv2.imread(str(out / "images" / "c_cp0.png"))
        rows = read_yolo_labels(out / "labels" / "c_cp0.txt")
        assert len(rows) == 2
        for _, cx, cy, w, h in rows:
            assert w * W == pytest.approx(10, abs=1e-3) and h * H == pytest.approx(20, abs=1e-3)  # no rounding growth
            x1, y1 = round((cx - w / 2) * W), round((cy - h / 2) * H)
            assert (image[y1:y1 + 20, x1:x1 + 10] == PERSON).all()  # feathering never fades the object itself

    def test_pasted_crops_never_overlap_existing_boxes(self, frames, tmp_path):
        settings = {**SETTINGS, "objects_per_image": [4, 4]}
        generate_copy_paste(frames, tmp_path, settings, seed=2)
        for label_file in (_out(tmp_path, settings, 2) / "labels").glob("*.txt"):
            boxes = yolo_to_pixel_boxes(read_yolo_labels(label_file), W, H)
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    a, b = boxes[i], boxes[j]
                    assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]

    def test_deterministic_idempotent_and_report_reads_files(self, frames, tmp_path):
        generate_copy_paste(frames, tmp_path / "x", SETTINGS, seed=5)
        generate_copy_paste(frames, tmp_path / "y", SETTINGS, seed=5)
        lx, ly = _out(tmp_path / "x", seed=5) / "labels/b_cp0.txt", _out(tmp_path / "y", seed=5) / "labels/b_cp0.txt"
        assert lx.read_text() == ly.read_text()
        _, again = generate_copy_paste(frames, tmp_path / "x", SETTINGS, seed=5)
        assert again["generated_this_call"] == 0
        assert again["objects_pasted_per_class"][2] == 6  # counted from the files, not from this call

    def test_changed_settings_or_seed_use_a_new_directory(self, frames, tmp_path):
        a, _ = generate_copy_paste(frames, tmp_path, SETTINGS, seed=0)
        b, _ = generate_copy_paste(frames, tmp_path, {**SETTINGS, "feather_px": 0}, seed=0)
        c, _ = generate_copy_paste(frames, tmp_path, SETTINGS, seed=1)
        assert len({a[0].parent.parent, b[0].parent.parent, c[0].parent.parent}) == 3

    def test_no_pool_instances_means_plain_copies(self, frames, tmp_path):
        settings = {**SETTINGS, "classes": [3]}
        _, report = generate_copy_paste(frames, tmp_path, settings, seed=0)
        assert report["pool_instances_per_class"] == {3: 0}
        assert read_yolo_labels(_out(tmp_path, settings) / "labels/c_cp0.txt").shape == (0, 5)

    def test_rejects_bad_object_range(self, frames, tmp_path):
        with pytest.raises(ValueError):
            generate_copy_paste(frames, tmp_path, {**SETTINGS, "objects_per_image": [3, 1]}, seed=0)


class TestResolutionAndFormat:
    """VisDrone mixes 960x540 .. 2000x1500 frames: a crop must keep its size relative to the frame."""

    @pytest.fixture
    def mixed(self, tmp_path):
        ds = tmp_path / "ds"
        (ds / "images").mkdir(parents=True)
        (ds / "labels").mkdir()
        big = np.full((200, 400, 3), 60, dtype=np.uint8)  # source frame twice as wide as the target
        big[80:120, 180:220] = PERSON  # 40 x 40 px object
        cv2.imwrite(str(ds / "images" / "big.png"), big)
        (ds / "labels" / "big.txt").write_text("2 0.5 0.5 0.1 0.2\n")
        cv2.imwrite(str(ds / "images" / "small.png"), np.full((100, 200, 3), 90, dtype=np.uint8))
        (ds / "labels" / "small.txt").write_text("")
        return [ds / "images" / "big.png", ds / "images" / "small.png"]

    SCALED = {**SETTINGS, "objects_per_image": [1, 1], "scale_by_width": True}

    def test_crop_from_a_wider_frame_is_shrunk_by_the_width_ratio(self, mixed, tmp_path):
        generate_copy_paste(mixed, tmp_path, self.SCALED, seed=0)
        rows = read_yolo_labels(_out(tmp_path, self.SCALED) / "labels" / "small_cp0.txt")
        assert len(rows) == 1
        _, cx, cy, w, h = rows[0]
        assert w * 200 == pytest.approx(20, abs=1e-3) and h * 100 == pytest.approx(20, abs=1e-3)
        image = cv2.imread(str(_out(tmp_path, self.SCALED) / "images" / "small_cp0.png"))
        x1, y1 = round((cx - w / 2) * 200), round((cy - h / 2) * 100)
        inner = image[y1 + 2:y1 + 18, x1 + 2:x1 + 18]
        assert (np.abs(inner.astype(int) - PERSON).max()) <= 2  # the object, resized, sits under its label

    def test_without_scaling_the_same_crop_keeps_its_pixel_size(self, mixed, tmp_path):
        settings = {**self.SCALED, "scale_by_width": False}
        generate_copy_paste(mixed, tmp_path, settings, seed=0)
        rows = read_yolo_labels(_out(tmp_path, settings) / "labels" / "small_cp0.txt")
        assert rows[0][3] * 200 == pytest.approx(40, abs=1e-3)

    def test_jpeg_output_writes_jpg_variants_that_decode(self, frames, tmp_path):
        settings = {**SETTINGS, "output_format": "jpg", "jpeg_quality": 90}
        variants, _ = generate_copy_paste(frames, tmp_path, settings, seed=0)
        assert [v.name for v in variants] == ["a_cp0.jpg", "b_cp0.jpg", "c_cp0.jpg"]
        assert all(cv2.imread(str(v)) is not None for v in variants)
        assert not list(_out(tmp_path, settings).glob("images/*.partial*"))

    def test_rejects_unknown_output_format(self, frames, tmp_path):
        with pytest.raises(ValueError, match="output_format"):
            generate_copy_paste(frames, tmp_path, {**SETTINGS, "output_format": "bmp"}, seed=0)
