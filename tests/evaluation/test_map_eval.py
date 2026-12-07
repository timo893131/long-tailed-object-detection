"""Tests for src.evaluation.map_eval."""

import pytest
from PIL import Image

from src.evaluation.map_eval import (
    compute_average_precision,
    compute_iou,
    compute_map_50_95,
    evaluate,
    parse_ground_truth_dir,
    parse_predictions_csv,
)


class TestComputeIou:
    def test_identical_boxes_gives_iou_one(self):
        box = (10.0, 10.0, 20.0, 20.0)

        assert compute_iou(box, box) == pytest.approx(1.0)

    def test_non_overlapping_boxes_gives_iou_zero(self):
        box_a = (0.0, 0.0, 10.0, 10.0)
        box_b = (100.0, 100.0, 10.0, 10.0)

        assert compute_iou(box_a, box_b) == pytest.approx(0.0)

    def test_known_partial_overlap(self):
        # box_a: (0,0)-(10,10); box_b: (5,5)-(15,15)
        # intersection: (5,5)-(10,10) = 5x5 = 25
        # union: 100 + 100 - 25 = 175
        box_a = (0.0, 0.0, 10.0, 10.0)
        box_b = (5.0, 5.0, 10.0, 10.0)

        assert compute_iou(box_a, box_b) == pytest.approx(25.0 / 175.0)


class TestComputeAveragePrecision:
    def test_perfect_single_match_gives_ap_one(self):
        detections = [{"image_id": 1, "confidence": 0.9, "box": (0.0, 0.0, 10.0, 10.0)}]
        ground_truths = [{"image_id": 1, "box": (0.0, 0.0, 10.0, 10.0)}]

        ap = compute_average_precision(detections, ground_truths, iou_threshold=0.5)

        assert ap == pytest.approx(1.0)

    def test_no_detections_gives_ap_zero(self):
        detections = []
        ground_truths = [{"image_id": 1, "box": (0.0, 0.0, 10.0, 10.0)}]

        ap = compute_average_precision(detections, ground_truths, iou_threshold=0.5)

        assert ap == pytest.approx(0.0)

    def test_detection_below_iou_threshold_gives_ap_zero(self):
        detections = [{"image_id": 1, "confidence": 0.9, "box": (100.0, 100.0, 10.0, 10.0)}]
        ground_truths = [{"image_id": 1, "box": (0.0, 0.0, 10.0, 10.0)}]

        ap = compute_average_precision(detections, ground_truths, iou_threshold=0.5)

        assert ap == pytest.approx(0.0)

    def test_two_perfect_matches_in_different_images_gives_ap_one(self):
        detections = [
            {"image_id": 1, "confidence": 0.9, "box": (0.0, 0.0, 10.0, 10.0)},
            {"image_id": 2, "confidence": 0.8, "box": (0.0, 0.0, 10.0, 10.0)},
        ]
        ground_truths = [
            {"image_id": 1, "box": (0.0, 0.0, 10.0, 10.0)},
            {"image_id": 2, "box": (0.0, 0.0, 10.0, 10.0)},
        ]

        ap = compute_average_precision(detections, ground_truths, iou_threshold=0.5)

        assert ap == pytest.approx(1.0)

    def test_higher_confidence_false_positive_before_true_positive_halves_ap(self):
        # Highest-confidence detection is a pure FP (no overlap with any GT);
        # the true positive comes second. GT count is 1, so recall jumps
        # straight to 1.0 only at the second detection, and the precision
        # envelope at recall=1.0 is 0.5 (1 TP / 2 total) -> AP = 0.5.
        detections = [
            {"image_id": 1, "confidence": 0.9, "box": (100.0, 100.0, 10.0, 10.0)},
            {"image_id": 1, "confidence": 0.5, "box": (0.0, 0.0, 10.0, 10.0)},
        ]
        ground_truths = [{"image_id": 1, "box": (0.0, 0.0, 10.0, 10.0)}]

        ap = compute_average_precision(detections, ground_truths, iou_threshold=0.5)

        assert ap == pytest.approx(0.5)

    def test_no_ground_truths_raises(self):
        detections = [{"image_id": 1, "confidence": 0.9, "box": (0.0, 0.0, 10.0, 10.0)}]

        with pytest.raises(ValueError):
            compute_average_precision(detections, [], iou_threshold=0.5)


class TestComputeMap5095:
    def test_perfect_matches_give_ap_one_at_all_thresholds(self):
        detections = [
            {"image_id": 1, "class_id": 0, "confidence": 0.9, "box": (0.0, 0.0, 10.0, 10.0)},
        ]
        ground_truths = [
            {"image_id": 1, "class_id": 0, "box": (0.0, 0.0, 10.0, 10.0)},
        ]

        ap = compute_map_50_95(detections, ground_truths, class_id=0)

        assert ap == pytest.approx(1.0)

    def test_filters_to_requested_class_only(self):
        detections = [
            {"image_id": 1, "class_id": 0, "confidence": 0.9, "box": (0.0, 0.0, 10.0, 10.0)},
        ]
        ground_truths = [
            {"image_id": 1, "class_id": 0, "box": (0.0, 0.0, 10.0, 10.0)},
            {"image_id": 1, "class_id": 1, "box": (50.0, 50.0, 10.0, 10.0)},
        ]

        ap = compute_map_50_95(detections, ground_truths, class_id=0)

        assert ap == pytest.approx(1.0)


class TestParsePredictionsCsv:
    def test_parses_multiple_detections_per_row(self, tmp_path):
        csv_path = tmp_path / "submission.csv"
        csv_path.write_text(
            "Image_ID,PredictionString\n"
            "1,0.900000 10.00 20.00 30.00 40.00 0 0.500000 1.00 2.00 3.00 4.00 2\n"
        )

        result = parse_predictions_csv(csv_path)

        assert result == [
            {"image_id": 1, "class_id": 0, "confidence": 0.9, "box": (10.0, 20.0, 30.0, 40.0)},
            {"image_id": 1, "class_id": 2, "confidence": 0.5, "box": (1.0, 2.0, 3.0, 4.0)},
        ]

    def test_empty_prediction_string_gives_no_detections(self, tmp_path):
        csv_path = tmp_path / "submission.csv"
        csv_path.write_text("Image_ID,PredictionString\n1,\n")

        result = parse_predictions_csv(csv_path)

        assert result == []


class TestParseGroundTruthDir:
    def test_converts_normalized_labels_to_pixel_boxes(self, tmp_path):
        images_dir = tmp_path / "images"
        labels_dir = tmp_path / "labels"
        images_dir.mkdir()
        labels_dir.mkdir()

        Image.new("RGB", (100, 200)).save(images_dir / "img0001.png")
        (labels_dir / "img0001.txt").write_text("0 0.5 0.5 0.2 0.1\n")

        result = parse_ground_truth_dir(labels_dir, images_dir)

        assert result == [{"image_id": 1, "class_id": 0, "box": (40.0, 90.0, 20.0, 20.0)}]

    def test_assigns_sequential_ids_matching_sorted_filename_order(self, tmp_path):
        images_dir = tmp_path / "images"
        labels_dir = tmp_path / "labels"
        images_dir.mkdir()
        labels_dir.mkdir()
        for name in ["img0002", "img0001"]:
            Image.new("RGB", (10, 10)).save(images_dir / f"{name}.png")
            (labels_dir / f"{name}.txt").write_text("1 0.5 0.5 0.2 0.2\n")

        result = parse_ground_truth_dir(labels_dir, images_dir)

        img0001_entry = next(r for r in result if r["image_id"] == 1)
        assert img0001_entry["class_id"] == 1
        assert {r["image_id"] for r in result} == {1, 2}


class TestEvaluate:
    def _make_dataset(self, tmp_path):
        images_dir = tmp_path / "images"
        labels_dir = tmp_path / "labels"
        images_dir.mkdir()
        labels_dir.mkdir()
        Image.new("RGB", (100, 100)).save(images_dir / "img0001.png")
        # class 0 (car) only, at pixel box (40, 40, 20, 20) -> normalized cx=0.5,cy=0.5,w=0.2,h=0.2
        (labels_dir / "img0001.txt").write_text("0 0.5 0.5 0.2 0.2\n")
        return images_dir, labels_dir

    def test_perfect_prediction_gives_map_one_for_present_class(self, tmp_path):
        images_dir, labels_dir = self._make_dataset(tmp_path)
        predictions_path = tmp_path / "submission.csv"
        predictions_path.write_text("Image_ID,PredictionString\n1,0.900000 40.00 40.00 20.00 20.00 0\n")

        result = evaluate(predictions_path, labels_dir, images_dir, {0: "car", 1: "hov"})

        assert result["mAP50:95"] == pytest.approx(1.0)
        assert result["AP_car"] == pytest.approx(1.0)

    def test_skips_class_with_no_ground_truth_present(self, tmp_path):
        images_dir, labels_dir = self._make_dataset(tmp_path)
        predictions_path = tmp_path / "submission.csv"
        predictions_path.write_text("Image_ID,PredictionString\n1,0.900000 40.00 40.00 20.00 20.00 0\n")

        result = evaluate(predictions_path, labels_dir, images_dir, {0: "car", 1: "hov"})

        assert "AP_car" in result
        assert "AP_hov" not in result


class TestParseGroundTruthForImages:
    def test_ids_follow_filename_order_and_boxes_are_pixels(self, tmp_path):
        from src.evaluation.map_eval import parse_ground_truth_for_images

        (tmp_path / "images" / "val").mkdir(parents=True)
        (tmp_path / "labels" / "val").mkdir(parents=True)
        for name in ("b", "a"):
            Image.new("RGB", (100, 50)).save(tmp_path / "images" / "val" / f"{name}.png")
        (tmp_path / "labels" / "val" / "a.txt").write_text("1 0.5 0.5 0.2 0.2\n")
        (tmp_path / "labels" / "val" / "b.txt").write_text("")
        gts = parse_ground_truth_for_images(
            [tmp_path / "images" / "val" / "b.png", tmp_path / "images" / "val" / "a.png"]
        )
        assert gts == [{"image_id": 1, "class_id": 1, "box": pytest.approx((40.0, 20.0, 20.0, 10.0))}]

    def test_missing_label_raises(self, tmp_path):
        from src.evaluation.map_eval import parse_ground_truth_for_images

        (tmp_path / "images").mkdir()
        Image.new("RGB", (10, 10)).save(tmp_path / "images" / "x.png")
        with pytest.raises(FileNotFoundError, match="label file missing"):
            parse_ground_truth_for_images([tmp_path / "images" / "x.png"])


def test_ground_truth_dir_pairs_labels_with_jpeg_images(tmp_path):
    from src.evaluation.map_eval import parse_ground_truth_dir

    images_dir, labels_dir = tmp_path / "images", tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    Image.new("RGB", (200, 100)).save(images_dir / "a.jpg")
    (labels_dir / "a.txt").write_text("3 0.5 0.5 0.1 0.2\n")
    (gt,) = parse_ground_truth_dir(labels_dir, images_dir)
    assert gt["class_id"] == 3 and gt["box"] == pytest.approx((90.0, 40.0, 20.0, 20.0))


def test_ground_truth_dir_without_a_matching_image_raises(tmp_path):
    from src.evaluation.map_eval import parse_ground_truth_dir

    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    with pytest.raises(FileNotFoundError, match="no image"):
        parse_ground_truth_dir(tmp_path / "labels", tmp_path / "images")
