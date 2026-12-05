import pytest

from src.evaluation.error_analysis import classify_errors, error_breakdown

NAMES = {0: "car", 1: "hov"}


def _gt(cls, x, image_id=1):
    return {"image_id": image_id, "class_id": cls, "box": (x, 0.0, 20.0, 20.0)}


def _det(cls, x, conf, w=20.0, image_id=1):
    return {"image_id": image_id, "class_id": cls, "confidence": conf, "box": (x, 0.0, w, 20.0)}


class TestClassifyErrors:
    def test_each_error_type_is_recognized(self):
        gts = [_gt(0, 0), _gt(1, 100), _gt(0, 200), _gt(1, 300), _gt(0, 600)]
        dets = [
            _det(0, 0, 0.9),            # true positive
            _det(0, 0, 0.8),            # duplicate of the same car
            _det(0, 100, 0.7),          # classification: hov predicted as car
            _det(0, 212, 0.6),          # localization: IoU 0.25 with car at 200
            _det(0, 312, 0.5),          # both: IoU 0.25 only with the hov at 300
            _det(0, 900, 0.4),          # background
        ]
        errors, _, missed = classify_errors(dets, gts)
        assert errors == [None, "duplicate", "classification", "localization", "both", "background"]
        # car at 600 has no detection at all; hov at 100 / car at 200 are explained by errors.
        assert missed == [False, False, False, True, True]

    def test_no_detections_means_every_gt_missed(self):
        _, _, missed = classify_errors([], [_gt(0, 0), _gt(1, 50)])
        assert missed == [True, True]


    def test_localization_is_checked_before_classification_like_tide(self):
        # IoU 0.25 with a car, IoU >= 0.5 with a hov: TIDE calls this a box error.
        gts = [_gt(0, 0), _gt(1, 12)]
        dets = [_det(0, 12, 0.9, w=20.0)]
        errors, targets, _ = classify_errors(dets, gts)
        assert errors == ["localization"]
        assert targets == [0]

    def test_detections_in_image_without_gt_are_background(self):
        errors, _, _ = classify_errors([_det(0, 0, 0.9, image_id=2)], [_gt(0, 0, image_id=1)])
        assert errors == ["background"]


class TestErrorBreakdown:
    def test_only_highest_scoring_error_per_gt_is_fixed(self):
        # Reviewer's case: car A hit only by two sloppy boxes (0.9, 0.8); car B found at 0.7.
        gts = [_gt(0, 0), _gt(0, 400)]
        dets = [_det(0, 12, 0.9), _det(0, 13, 0.8), _det(0, 400, 0.7)]
        result = error_breakdown(dets, gts, {0: "car"})
        # Baseline AP50: FP, FP, TP -> precision 1/3 at recall 0.5 -> AP = 1/6.
        assert result["baseline_ap50"] == pytest.approx(1 / 6)
        # Fixed: TP (re-boxed 0.9), second sloppy box dropped, TP -> AP = 1.0.
        assert result["delta_ap50"]["localization"] == pytest.approx(1.0 - 1 / 6)


    def test_fixing_classification_restores_perfect_ap(self):
        gts = [_gt(0, 0), _gt(1, 100)]
        dets = [_det(0, 0, 0.9), _det(0, 100, 0.8)]
        result = error_breakdown(dets, gts, NAMES)
        assert result["delta_ap50"]["classification"] > 0
        assert result["baseline_ap50"] + result["delta_ap50"]["classification"] == pytest.approx(1.0)
        assert result["classification_pairs_gt_to_pred"] == {"hov->car": 1}

    def test_background_fix_removes_high_scoring_false_positive(self):
        gts = [_gt(0, 0)]
        dets = [_det(0, 500, 0.99), _det(0, 0, 0.5)]
        result = error_breakdown(dets, gts, {0: "car"})
        assert result["baseline_ap50"] == pytest.approx(0.5)
        assert result["delta_ap50"]["background"] == pytest.approx(0.5)
        assert result["counts"]["background"] == 1

    def test_missed_fix_and_counts_respect_confidence_floor(self):
        gts = [_gt(0, 0), _gt(0, 400)]
        dets = [_det(0, 0, 0.9), _det(0, 800, 0.1)]
        result = error_breakdown(dets, gts, {0: "car"}, count_min_conf=0.25)
        assert result["counts"]["background"] == 0
        assert result["counts"]["missed"] == 1
        assert result["delta_ap50"]["missed"] == pytest.approx(0.5)
        assert result["missed_per_class"] == {"car": 1}
