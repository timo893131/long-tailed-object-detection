import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from src.data.split import (
    build_split,
    choose_val_groups,
    dhash,
    hamming_matrix,
    label_path_for,
    materialize_split,
    near_duplicate_groups,
)


def _noise_image(path, seed):
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (36, 64, 3), dtype=np.uint8)).save(path)


def _make_dataset(root, train_seeds, test_seeds, classes_for):
    for split, seeds in (("train", train_seeds), ("val", test_seeds)):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for i, s in enumerate(seeds):
            _noise_image(root / "images" / split / f"{split}{i:03d}.png", s)
            lines = "".join(f"{c} 0.5 0.5 0.1 0.1\n" for c in classes_for(i))
            (root / "labels" / split / f"{split}{i:03d}.txt").write_text(lines)


NAMES = {0: "a", 1: "b"}

SETTINGS = {
    "train_pool": "images/train",
    "test_from": "images/val",
    "val_size": 4,
    "seed": 0,
    "near_duplicate_hamming": 6,
    "max_leak_drop_fraction": 0.2,
}


class TestHashing:
    def test_identical_images_have_distance_zero_and_noise_differs(self, tmp_path):
        _noise_image(tmp_path / "a.png", 1)
        _noise_image(tmp_path / "b.png", 1)
        _noise_image(tmp_path / "c.png", 2)
        ha, hb, hc = (dhash(tmp_path / f"{n}.png") for n in "abc")
        dist = hamming_matrix([ha], [hb, hc])
        assert dist[0, 0] == 0
        assert dist[0, 1] > 6

    def test_groups_are_transitive(self):
        groups = near_duplicate_groups([0b0000, 0b0001, 0b0011, 0xFFFF], threshold=1)
        assert len(set(groups[:3])) == 1
        assert groups[3] != groups[0]


class TestLabelPath:
    def test_replaces_last_images_component(self):
        assert label_path_for(Path("/a/images/x/images/train/f.png")) == Path("/a/images/x/labels/train/f.txt")


class TestChooseValGroups:
    def test_whole_groups_and_every_class_present(self):
        groups = [0, 0, 1, 2, 3, 4, 5, 6]
        counts = [{0: 5}, {0: 5}, {1: 1}, {0: 3}, {2: 2}, {0: 4}, {1: 1, 2: 1}, {0: 2}]
        chosen = choose_val_groups(groups, counts, val_size=3, seed=0, num_classes=3)
        assert not ({0, 1} & set(chosen)) or {0, 1} <= set(chosen)
        present = {c for i in chosen for c in counts[i]}
        assert present == {0, 1, 2}

    def test_val_size_too_large_raises(self):
        with pytest.raises(ValueError, match="val_size"):
            choose_val_groups([0, 1], [{0: 1}, {0: 1}], val_size=2, seed=0, num_classes=1)


class TestBuildSplit:
    def test_leaking_duplicate_is_dropped_and_test_untouched(self, tmp_path):
        train_seeds = list(range(100, 120)) + [7]  # last training image duplicates a test image
        _make_dataset(tmp_path, train_seeds, [7, 8, 9], classes_for=lambda i: [i % 2])
        result = build_split(tmp_path, SETTINGS, NAMES)
        names = {k: {p.name for p in v} for k, v in result["split"].items()}
        assert "train020.png" not in names["train"] | names["val"]
        assert names["test"] == {"val000.png", "val001.png", "val002.png"}
        assert not (names["train"] & names["val"])
        assert result["report"]["leakage"]["dropped_from_train"] == 1
        assert len(names["val"]) == 4

    def test_too_much_overlap_is_flagged_not_dropped(self, tmp_path):
        _make_dataset(tmp_path, [7] * 10 + [50, 51], [7], classes_for=lambda i: [0])
        result = build_split(tmp_path, SETTINGS, NAMES)
        assert result["report"]["leakage"]["unresolved"] is True
        assert result["report"]["leakage"]["dropped_from_train"] == 0

    def test_missing_label_raises(self, tmp_path):
        _make_dataset(tmp_path, list(range(10)), [99], classes_for=lambda i: [0])
        (tmp_path / "labels" / "train" / "train003.txt").unlink()
        with pytest.raises(FileNotFoundError, match="label file missing"):
            build_split(tmp_path, SETTINGS, NAMES)


class TestMaterialize:
    def test_writes_lists_and_yaml_and_is_idempotent(self, tmp_path):
        root = tmp_path / "ds"
        _make_dataset(root, list(range(100, 112)), [1, 2], classes_for=lambda i: [i % 2])
        (tmp_path / "dataset.yaml").write_text(yaml.safe_dump({"path": "ds", "names": ["a", "b"]}))
        cfg = tmp_path / "split.yaml"
        cfg.write_text(yaml.safe_dump({"dataset": "dataset.yaml", **SETTINGS}))
        out = tmp_path / "out"
        data_yaml = materialize_split(cfg, out)
        content = yaml.safe_load(data_yaml.read_text())
        assert content["test"].endswith("test.txt")
        assert len((out / "test.txt").read_text().splitlines()) == 2
        report = json.loads((out / "split_report.json").read_text())
        assert report["sizes"]["val"] == 4
        assert content["names"] == {0: "a", 1: "b"}
        assert set(report["class_counts"]) == {"a", "b"}
        mtime = (out / "train.txt").stat().st_mtime_ns
        materialize_split(cfg, out)
        assert (out / "train.txt").stat().st_mtime_ns == mtime


class TestJpegAndSubset:
    def _jpeg_dataset(self, root, n_train, n_test):
        for split, n, offset in (("train", n_train, 100), ("val", n_test, 900)):
            (root / "images" / split).mkdir(parents=True)
            (root / "labels" / split).mkdir(parents=True)
            for i in range(n):
                rng = np.random.default_rng(offset + i)
                Image.fromarray(rng.integers(0, 255, (36, 64, 3), dtype=np.uint8)).save(
                    root / "images" / split / f"{split}{i:03d}.jpg")
                (root / "labels" / split / f"{split}{i:03d}.txt").write_text(f"{i % 3} 0.5 0.5 0.1 0.1\n")

    def test_jpeg_images_are_split_like_png(self, tmp_path):
        self._jpeg_dataset(tmp_path, 12, 2)
        result = build_split(tmp_path, SETTINGS, {0: "a", 1: "b", 2: "c"})
        assert result["report"]["sizes"] == {"train": 8, "val": 4, "test": 2}
        assert set(result["report"]["class_counts"]) == {"a", "b", "c"}

    def test_train_subset_is_seeded_disjoint_from_val_and_reported(self, tmp_path):
        self._jpeg_dataset(tmp_path, 30, 2)
        settings = {**SETTINGS, "train_subset": 10}
        first = build_split(tmp_path, settings, {0: "a", 1: "b", 2: "c"})
        again = build_split(tmp_path, settings, {0: "a", 1: "b", 2: "c"})
        assert first["split"]["train"] == again["split"]["train"]
        assert len(first["split"]["train"]) == 10
        assert not set(first["split"]["train"]) & set(first["split"]["val"])
        assert first["report"]["train_subset"] == 10 and first["report"]["train_pool_after_val"] == 26
        other = build_split(tmp_path, {**settings, "seed": 1}, {0: "a", 1: "b", 2: "c"})
        assert other["split"]["train"] != first["split"]["train"]

    @pytest.mark.parametrize("subset", [0, 27])
    def test_train_subset_out_of_range_raises(self, tmp_path, subset):
        self._jpeg_dataset(tmp_path, 30, 2)
        with pytest.raises(ValueError, match="train_subset"):
            build_split(tmp_path, {**SETTINGS, "train_subset": subset}, {0: "a", 1: "b", 2: "c"})

    def test_no_images_raises(self, tmp_path):
        (tmp_path / "images" / "train").mkdir(parents=True)
        (tmp_path / "images" / "val").mkdir(parents=True)
        with pytest.raises(FileNotFoundError, match="no images"):
            build_split(tmp_path, SETTINGS, NAMES)


def test_chunked_hamming_matches_bit_counting():
    rng = np.random.default_rng(0)
    a = [int(x) for x in rng.integers(0, 2**63, 37, dtype=np.uint64)] + [2**64 - 1, 0]
    b = [int(x) for x in rng.integers(0, 2**63, 11, dtype=np.uint64)] + [2**64 - 1]
    expected = np.array([[bin(x ^ y).count("1") for y in b] for x in a])
    assert (hamming_matrix(a, b, chunk=5) == expected).all()


class TestReportAndReuse:
    def _setup(self, tmp_path, names=("a", "b", "c")):
        root = tmp_path / "ds"
        TestJpegAndSubset()._jpeg_dataset(root, 20, 3)
        (tmp_path / "dataset.yaml").write_text(yaml.safe_dump({"path": "ds", "names": list(names)}))
        cfg = tmp_path / "split.yaml"
        cfg.write_text(yaml.safe_dump({"dataset": "dataset.yaml", **SETTINGS, "train_subset": 10}))
        return cfg, tmp_path / "out" / "splits" / "s"

    def test_report_has_frame_sizes_image_frequency_root_and_names(self, tmp_path):
        cfg, out = self._setup(tmp_path, names=("a", "b", "c"))
        materialize_split(cfg, out)
        report = json.loads((out / "split_report.json").read_text())
        assert report["image_sizes"]["test"] == {"64x36": 3}
        assert sum(report["image_sizes"]["train"].values()) == 10
        freq = report["train_class_image_frequency"]
        assert set(freq) == {"a", "b", "c"} and all(0 <= v <= 1 for v in freq.values())
        assert report["dataset_root"] == str((tmp_path / "ds").resolve())
        assert report["names"] == {"0": "a", "1": "b", "2": "c"}

    def test_rebuilt_when_the_subset_changes_and_reused_otherwise(self, tmp_path):
        cfg, out = self._setup(tmp_path)
        materialize_split(cfg, out)
        first = (out / "train.txt").read_text()
        mtime = (out / "train.txt").stat().st_mtime_ns
        materialize_split(cfg, out)
        assert (out / "train.txt").stat().st_mtime_ns == mtime
        cfg.write_text(yaml.safe_dump({"dataset": "dataset.yaml", **SETTINGS, "train_subset": 6}))
        materialize_split(cfg, out)
        assert len((out / "train.txt").read_text().splitlines()) == 6 and (out / "train.txt").read_text() != first

    def test_rebuilt_when_class_names_change(self, tmp_path):
        cfg, out = self._setup(tmp_path)
        materialize_split(cfg, out)
        (tmp_path / "dataset.yaml").write_text(yaml.safe_dump({"path": "ds", "names": ["x", "y", "z"]}))
        materialize_split(cfg, out)
        assert yaml.safe_load((out / "data.yaml").read_text())["names"] == {0: "x", 1: "y", 2: "z"}

    def test_subset_excludes_images_dropped_for_leakage(self, tmp_path):
        TestJpegAndSubset()._jpeg_dataset(tmp_path, 30, 2)
        # make train005 an exact copy of a test image: it must be dropped, never sampled
        import shutil

        shutil.copy(tmp_path / "images" / "val" / "val000.jpg", tmp_path / "images" / "train" / "train005.jpg")
        result = build_split(tmp_path, {**SETTINGS, "train_subset": 25}, {0: "a", 1: "b", 2: "c"})
        names = {p.name for p in result["split"]["train"] + result["split"]["val"]}
        assert "train005.jpg" not in names
        assert result["report"]["train_pool_after_val"] == 30 - 1 - len(result["split"]["val"])
