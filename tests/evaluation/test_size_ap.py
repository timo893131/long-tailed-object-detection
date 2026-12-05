import math

import pytest

from src.evaluation.size_ap import size_distribution, size_stratified_ap

NAMES = {0: "car", 1: "person"}


def _gt(image_id, cls, w, h, x=0.0):
    return {"image_id": image_id, "class_id": cls, "box": (x, 0.0, w, h)}


def _det(image_id, cls, w, h, conf, x=0.0):
    return {"image_id": image_id, "class_id": cls, "confidence": conf, "box": (x, 0.0, w, h)}


class TestSizeStratifiedAp:
    def test_small_objects_missed_large_found_separates_bins(self):
        gts = [_gt(1, 0, 10, 10, x=0), _gt(1, 0, 200, 200, x=500)]
        dets = [_det(1, 0, 200, 200, 0.9, x=500)]
        result = size_stratified_ap(dets, gts, {0: "car"})
        assert result["car"]["small"]["ap50_95"] == 0.0
        assert result["car"]["large"]["ap50_95"] == pytest.approx(1.0)
        assert result["car"]["small"]["num_gt"] == 1

    def test_bin_without_objects_is_nan(self):
        result = size_stratified_ap([], [_gt(1, 1, 10, 10)], NAMES)
        assert math.isnan(result["person"]["large"]["ap50_95"])
        assert result["person"]["large"]["num_gt"] == 0

    def test_false_positive_of_other_size_does_not_hurt_bin(self):
        gts = [_gt(1, 0, 10, 10)]
        dets = [_det(1, 0, 300, 300, 0.99, x=900), _det(1, 0, 10, 10, 0.5)]
        result = size_stratified_ap(dets, gts, {0: "car"})
        assert result["car"]["small"]["ap50"] == pytest.approx(1.0)


class TestSizeDistribution:
    def test_counts_per_bin_and_percentiles(self):
        gts = [_gt(1, 1, 10, 10), _gt(1, 1, 20, 20), _gt(1, 1, 50, 50), _gt(1, 0, 100, 100)]
        summary = size_distribution(gts, NAMES)
        assert summary["person"]["per_bin"] == {"small": 2, "medium": 1, "large": 0}
        assert summary["car"]["per_bin"]["large"] == 1
        assert summary["person"]["sqrt_area_px"]["p50"] == pytest.approx(20.0)

    def test_absent_class_reports_zero_count(self):
        summary = size_distribution([_gt(1, 0, 5, 5)], NAMES)
        assert summary["person"]["count"] == 0
