"""Tests for src.evaluation.map_eval."""

import pytest

from src.evaluation.map_eval import compute_average_precision, compute_iou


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
