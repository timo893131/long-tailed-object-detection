import numpy as np
import pytest

from src.evaluation.map_eval import compute_average_precision
from src.evaluation.matching import (
    IOU_THRESHOLDS,
    average_precision_from_flags,
    class_ap,
    iou_matrix,
    match_class,
)


def _random_scene(rng, num_images=6, num_classes=2):
    gts, dets = [], []
    for image_id in range(1, num_images + 1):
        for _ in range(rng.integers(0, 6)):
            box = (float(rng.uniform(0, 200)), float(rng.uniform(0, 200)), float(rng.uniform(5, 40)), float(rng.uniform(5, 40)))
            cls = int(rng.integers(0, num_classes))
            gts.append({"image_id": image_id, "class_id": cls, "box": box})
            if rng.random() < 0.8:
                jitter = rng.normal(0, 3, size=4)
                noisy = (box[0] + jitter[0], box[1] + jitter[1], max(1.0, box[2] + jitter[2]), max(1.0, box[3] + jitter[3]))
                dets.append({"image_id": image_id, "class_id": cls, "confidence": float(rng.random()), "box": noisy})
        for _ in range(rng.integers(0, 4)):
            box = (float(rng.uniform(0, 200)), float(rng.uniform(0, 200)), float(rng.uniform(5, 40)), float(rng.uniform(5, 40)))
            dets.append({"image_id": image_id, "class_id": int(rng.integers(0, num_classes)), "confidence": float(rng.random()), "box": box})
    return dets, gts


class TestIouMatrix:
    def test_identical_and_disjoint_boxes(self):
        iou = iou_matrix(np.array([[0, 0, 10, 10]]), np.array([[0, 0, 10, 10], [50, 50, 5, 5]]))
        assert iou[0, 0] == pytest.approx(1.0)
        assert iou[0, 1] == 0.0

    def test_empty_inputs_give_empty_matrix(self):
        assert iou_matrix(np.zeros((0, 4)), np.array([[0, 0, 1, 1]])).shape == (0, 1)


class TestMatchClassAgreesWithReference:
    @pytest.mark.parametrize("seed", range(8))
    def test_ap_equals_reference_implementation_at_every_threshold(self, seed):
        rng = np.random.default_rng(seed)
        dets, gts = _random_scene(rng)
        for class_id in (0, 1):
            class_gts = [g for g in gts if g["class_id"] == class_id]
            if not class_gts:
                continue
            fast = class_ap(match_class(dets, gts, class_id))
            class_dets = [d for d in dets if d["class_id"] == class_id]
            for t, threshold in enumerate(IOU_THRESHOLDS):
                ref = compute_average_precision(class_dets, class_gts, float(threshold))
                assert fast[t] == pytest.approx(ref, abs=1e-12)


class TestIgnoreSemantics:
    def test_detection_matched_to_ignored_gt_is_excluded(self):
        gts = [
            {"image_id": 1, "class_id": 0, "box": (0, 0, 10, 10)},
            {"image_id": 1, "class_id": 0, "box": (100, 100, 50, 50)},
        ]
        dets = [
            {"image_id": 1, "class_id": 0, "confidence": 0.9, "box": (100, 100, 50, 50)},
            {"image_id": 1, "class_id": 0, "confidence": 0.8, "box": (0, 0, 10, 10)},
        ]
        is_large = lambda g: g["box"][2] * g["box"][3] > 1000  # noqa: E731
        matches = match_class(dets, gts, 0, gt_ignore_fn=is_large)
        assert matches.num_gt_per_image == {1: 1}
        assert matches.ignored[0].tolist() == [True, False]
        assert class_ap(matches)[0] == pytest.approx(1.0)

    def test_unmatched_detection_outside_range_is_ignored_not_false_positive(self):
        gts = [{"image_id": 1, "class_id": 0, "box": (0, 0, 10, 10)}]
        dets = [
            {"image_id": 1, "class_id": 0, "confidence": 0.9, "box": (300, 300, 60, 60)},
            {"image_id": 1, "class_id": 0, "confidence": 0.8, "box": (0, 0, 10, 10)},
        ]
        big = lambda b: b["box"][2] * b["box"][3] > 1000  # noqa: E731
        matches = match_class(dets, gts, 0, gt_ignore_fn=big, det_ignore_fn=big)
        assert class_ap(matches)[0] == pytest.approx(1.0)


class TestWeights:
    def test_integer_image_weights_equal_duplicating_images(self):
        rng = np.random.default_rng(3)
        dets, gts = _random_scene(rng, num_images=4, num_classes=1)
        weights = {1: 2.0, 2: 0.0, 3: 1.0, 4: 3.0}
        weighted = class_ap(match_class(dets, gts, 0), image_weights=weights)

        dup_dets, dup_gts, next_id = [], [], 1
        for image_id, copies in weights.items():
            for _ in range(int(copies)):
                dup_dets += [{**d, "image_id": next_id} for d in dets if d["image_id"] == image_id]
                dup_gts += [{**g, "image_id": next_id} for g in gts if g["image_id"] == image_id]
                next_id += 1
        duplicated = class_ap(match_class(dup_dets, dup_gts, 0))
        # Ties in confidence across duplicated copies can reorder, so compare loosely.
        assert weighted == pytest.approx(duplicated, abs=1e-9)

    def test_no_ground_truth_gives_nan(self):
        assert np.isnan(average_precision_from_flags(np.array([True]), 0))

    def test_no_detections_gives_zero(self):
        assert average_precision_from_flags(np.array([], dtype=bool), 3) == 0.0
