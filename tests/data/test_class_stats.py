"""Tests for src.data.class_stats."""

import pytest

from src.data.class_stats import class_weights_from_counts, count_objects_per_class


def _write_label_file(path, lines):
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


class TestCountObjectsPerClass:
    def test_counts_across_multiple_files(self, tmp_path):
        _write_label_file(
            tmp_path / "img0001.txt",
            ["0 0.5 0.5 0.1 0.1", "1 0.2 0.2 0.05 0.05"],
        )
        _write_label_file(
            tmp_path / "img0002.txt",
            ["0 0.3 0.3 0.1 0.1", "0 0.4 0.4 0.1 0.1", "3 0.6 0.6 0.2 0.2"],
        )

        counts = count_objects_per_class(tmp_path)

        assert counts == {0: 3, 1: 1, 3: 1}

    def test_empty_file_contributes_nothing(self, tmp_path):
        _write_label_file(tmp_path / "img0001.txt", ["0 0.5 0.5 0.1 0.1"])
        _write_label_file(tmp_path / "img0002.txt", [])

        counts = count_objects_per_class(tmp_path)

        assert counts == {0: 1}

    def test_no_label_files_returns_empty_dict(self, tmp_path):
        assert count_objects_per_class(tmp_path) == {}

    def test_nonexistent_dir_returns_empty_dict(self, tmp_path):
        assert count_objects_per_class(tmp_path / "does_not_exist") == {}

    def test_wrong_field_count_raises(self, tmp_path):
        _write_label_file(tmp_path / "bad.txt", ["0 0.5 0.5 0.1"])

        with pytest.raises(ValueError, match="bad.txt"):
            count_objects_per_class(tmp_path)

    def test_non_integer_class_id_raises(self, tmp_path):
        _write_label_file(tmp_path / "bad.txt", ["car 0.5 0.5 0.1 0.1"])

        with pytest.raises(ValueError, match="bad.txt"):
            count_objects_per_class(tmp_path)


class TestClassWeightsFromCounts:
    def test_rare_class_gets_higher_weight(self):
        weights = class_weights_from_counts({0: 20000, 1: 1000}, beta=0.999)

        assert weights[1] > weights[0]

    def test_uniform_counts_gives_equal_weights(self):
        weights = class_weights_from_counts({0: 500, 1: 500, 2: 500}, beta=0.999)

        for w in weights.values():
            assert w == pytest.approx(1.0, rel=1e-6)

    def test_weights_average_to_one(self):
        weights = class_weights_from_counts(
            {0: 23275, 1: 1345, 2: 3363, 3: 5348}, beta=0.999
        )

        assert sum(weights.values()) / len(weights) == pytest.approx(1.0, rel=1e-6)

    def test_empty_counts_raises(self):
        with pytest.raises(ValueError):
            class_weights_from_counts({})

    def test_zero_count_class_raises(self):
        with pytest.raises(ValueError, match="1"):
            class_weights_from_counts({0: 100, 1: 0})
