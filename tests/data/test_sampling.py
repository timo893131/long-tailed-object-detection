"""Repeat factor sampling: LVIS formula, stochastic rounding, iteration matching."""

from pathlib import Path

import numpy as np
import pytest

from src.data.sampling import (
    class_image_frequency,
    class_repeat_factors,
    image_repeat_factors,
    matched_epochs,
    repeat_factor_list,
    stochastic_round,
)


def _dataset(tmp_path, per_image_classes):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    paths = []
    for i, classes in enumerate(per_image_classes):
        path = tmp_path / "images" / f"im{i:03d}.png"
        path.write_bytes(b"")
        (tmp_path / "labels" / f"im{i:03d}.txt").write_text("".join(f"{c} 0.5 0.5 0.1 0.1\n" for c in classes))
        paths.append(path)
    return paths


class TestFormula:
    def test_frequency_counts_images_not_instances(self):
        freq = class_image_frequency([{0}, {0, 1}, {0}, set()], num_classes=3)
        assert freq.tolist() == [0.75, 0.25, 0.0]

    def test_repeat_factor_matches_lvis_and_floors_at_one(self):
        factors = class_repeat_factors(np.array([1.0, 0.125, 0.0]), threshold=0.5)
        assert factors[0] == 1.0  # frequent class never repeated
        assert factors[1] == pytest.approx(2.0)  # sqrt(0.5 / 0.125)
        assert factors[2] == 1.0  # absent class: nothing to repeat

    def test_image_factor_is_max_over_its_classes(self):
        factors = image_repeat_factors([{0}, {0, 1}, set()], np.array([1.0, 2.0]))
        assert factors.tolist() == [1.0, 2.0, 1.0]

    def test_stochastic_round_has_the_right_expectation(self):
        counts = stochastic_round(np.full(20000, 1.3), seed=0)
        assert set(np.unique(counts)) == {1, 2}
        assert counts.mean() == pytest.approx(1.3, abs=0.02)

    def test_rejects_bad_threshold_and_class_ids(self):
        with pytest.raises(ValueError):
            class_repeat_factors(np.array([0.5]), threshold=0)
        with pytest.raises(ValueError):
            class_image_frequency([{5}], num_classes=4)
        with pytest.raises(ValueError):
            class_image_frequency([], num_classes=4)


class TestRepeatFactorList:
    def test_rare_class_images_are_repeated(self, tmp_path):
        paths = _dataset(tmp_path, [[0]] * 7 + [[0, 1]])  # class 1 in 1/8 of the images
        expanded, report = repeat_factor_list(paths, threshold=0.5, seed=0, num_classes=2)
        assert report["class_repeat_factor"] == [1.0, 2.0]
        assert expanded.count(paths[-1]) == 2 and all(expanded.count(p) == 1 for p in paths[:-1])
        assert report["expanded_images"] == 9 and report["images_repeated"] == 1

    def test_same_seed_same_list(self, tmp_path):
        paths = _dataset(tmp_path, [[0]] * 5 + [[1]] * 2 + [[2]])
        assert repeat_factor_list(paths, 0.6, 3, 3)[0] == repeat_factor_list(paths, 0.6, 3, 3)[0]

    def test_empty_label_file_counts_as_background(self, tmp_path):
        paths = _dataset(tmp_path, [[], [0]])
        expanded, _ = repeat_factor_list(paths, threshold=0.1, seed=0, num_classes=1)
        assert expanded == paths

    def test_missing_label_raises(self, tmp_path):
        paths = _dataset(tmp_path, [[0]])
        (tmp_path / "labels" / "im000.txt").unlink()
        with pytest.raises(FileNotFoundError):
            repeat_factor_list(paths, 0.5, 0, 1)


class TestMatchedEpochs:
    def test_keeps_iterations_equal(self):
        assert matched_epochs(60, 760, 1520) == 30
        assert matched_epochs(60, 760, 760) == 60

    def test_never_below_one(self):
        assert matched_epochs(1, 10, 1000) == 1

    def test_rejects_shrunk_list(self):
        with pytest.raises(ValueError):
            matched_epochs(60, 760, 700)
