"""Per-image matching and ranking for the local success/failure viewer."""

import numpy as np

from src.analysis.visualize_cases import draw_case, image_f1, match_image, rank_images

GT = [{"image_id": 1, "class_id": 2, "box": (10, 10, 10, 20)}, {"image_id": 1, "class_id": 0, "box": (50, 50, 20, 20)}]


def test_match_counts_tp_fp_and_missed():
    dets = [
        {"image_id": 1, "class_id": 2, "confidence": 0.9, "box": (10, 10, 10, 20)},  # TP
        {"image_id": 1, "class_id": 1, "confidence": 0.8, "box": (50, 50, 20, 20)},  # wrong class -> FP, car missed
        {"image_id": 1, "class_id": 2, "confidence": 0.1, "box": (90, 90, 5, 5)},  # below conf: ignored
    ]
    tp, fp, missed = match_image(dets, GT, conf=0.25)
    assert len(tp) == 1 and len(fp) == 1 and [m["class_id"] for m in missed] == [0]


def test_duplicate_detection_is_a_false_positive():
    dets = [{"image_id": 1, "class_id": 2, "confidence": c, "box": (10, 10, 10, 20)} for c in (0.9, 0.8)]
    tp, fp, _ = match_image(dets, GT[:1], conf=0.25)
    assert len(tp) == 1 and len(fp) == 1


def test_f1_edge_cases():
    assert image_f1(0, 0, 0) == 1.0
    assert image_f1(0, 3, 0) == 0.0
    assert image_f1(1, 1, 0) == 2 / 3


def test_rank_worst_first_and_draw_keeps_shape():
    gts = GT + [{"image_id": 2, "class_id": 0, "box": (5, 5, 10, 10)}]
    dets = [{"image_id": 2, "class_id": 0, "confidence": 0.9, "box": (5, 5, 10, 10)}]
    ranked = rank_images(dets, gts, num_images=2, conf=0.25)
    assert [r["image_id"] for r in ranked] == [1, 2] and ranked[1]["f1"] == 1.0
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    drawn = draw_case(image, ranked[0])
    assert drawn.shape == image.shape and drawn.any() and not image.any()
