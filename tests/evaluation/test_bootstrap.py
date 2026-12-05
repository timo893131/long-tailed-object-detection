import numpy as np
import pytest

from src.evaluation.bootstrap import bootstrap_ap, paired_bootstrap_delta
from src.evaluation.matching import class_ap, match_class

NAMES = {0: "car"}


def _scene(num_images, hit_rate, seed):
    rng = np.random.default_rng(seed)
    gts, dets = [], []
    for image_id in range(1, num_images + 1):
        for k in range(3):
            box = (100.0 * k, 0.0, 20.0, 20.0)
            gts.append({"image_id": image_id, "class_id": 0, "box": box})
            if rng.random() < hit_rate:
                dets.append({"image_id": image_id, "class_id": 0, "confidence": float(rng.random()), "box": box})
            else:
                dets.append({"image_id": image_id, "class_id": 0, "confidence": float(rng.random()), "box": (500.0 + 100 * k, 500.0, 20.0, 20.0)})
    return dets, gts


def _run(dets, gts):
    return {"car": match_class(dets, gts, 0)}


IMAGE_IDS = list(range(1, 31))


class TestBootstrapAp:
    def test_observed_equals_full_data_ap_and_ci_brackets_it(self):
        dets, gts = _scene(30, 0.6, seed=1)
        result = bootstrap_ap([_run(dets, gts)], IMAGE_IDS, num_replicates=200, seed=0)
        full = float(class_ap(match_class(dets, gts, 0)).mean())
        assert result["car"]["observed"] == pytest.approx(full)
        low, high = result["car"]["ci95"]
        assert low <= full <= high
        assert result["mean"]["observed"] == pytest.approx(full)

    def test_same_seed_is_reproducible(self):
        dets, gts = _scene(30, 0.6, seed=1)
        a = bootstrap_ap([_run(dets, gts)], IMAGE_IDS, num_replicates=50, seed=7)
        b = bootstrap_ap([_run(dets, gts)], IMAGE_IDS, num_replicates=50, seed=7)
        assert a == b

    def test_unknown_image_id_raises(self):
        dets, gts = _scene(30, 0.6, seed=1)
        with pytest.raises(ValueError, match="image ids"):
            bootstrap_ap([_run(dets, gts)], IMAGE_IDS[:10], num_replicates=5)


class TestPairedDelta:
    def test_identical_configs_have_zero_delta(self):
        dets, gts = _scene(30, 0.6, seed=1)
        run = _run(dets, gts)
        result = paired_bootstrap_delta([run], [run], IMAGE_IDS, num_replicates=100)
        assert result["car"]["observed"] == 0.0
        assert result["car"]["ci95"] == [0.0, 0.0]

    def test_clearly_better_config_has_interval_above_zero(self):
        weak = _run(*_scene(30, 0.3, seed=2))
        strong = _run(*_scene(30, 0.95, seed=2))
        result = paired_bootstrap_delta([weak], [strong], IMAGE_IDS, num_replicates=300)
        assert result["car"]["ci95"][0] > 0
        assert result["car"]["prob_delta_le_0"] == 0.0

    def test_multiple_seeds_are_averaged_per_group(self):
        a1, a2 = _run(*_scene(30, 0.3, seed=3)), _run(*_scene(30, 0.9, seed=4))
        result = paired_bootstrap_delta([a1, a2], [a1, a2], IMAGE_IDS, num_replicates=20)
        assert result["mean"]["observed"] == pytest.approx(0.0)


class TestMissingClassInReplicates:
    def test_rare_class_replicates_without_it_are_excluded(self):
        from src.evaluation.bootstrap import summarize

        assert summarize(np.array([np.nan, np.nan]), 0.3) == {"observed": 0.3, "ci95": [pytest.approx(float("nan"), nan_ok=True)] * 2, "num_replicates": 0}

    def test_prob_le_zero_ignores_nan_replicates(self):
        from src.evaluation.bootstrap import _prob_le_zero

        assert _prob_le_zero(np.array([np.nan, np.nan, 1.0, -1.0])) == 0.5

    def test_class_in_single_image_does_not_crash(self):
        gts = [{"image_id": i, "class_id": 0, "box": (0.0, 0.0, 10.0, 10.0)} for i in range(1, 21)]
        gts.append({"image_id": 1, "class_id": 1, "box": (50.0, 50.0, 10.0, 10.0)})
        dets = [{**g, "confidence": 0.9} for g in gts]
        run = {"car": match_class(dets, gts, 0), "hov": match_class(dets, gts, 1)}
        result = paired_bootstrap_delta([run], [run], list(range(1, 21)), num_replicates=200, seed=0)
        assert result["hov"]["num_replicates"] < 200
        assert result["mean"]["num_replicates"] == result["hov"]["num_replicates"]
