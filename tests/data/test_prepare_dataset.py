"""Tests for src.data.prepare_dataset."""

import pytest
import yaml

from src.data.prepare_dataset import validate_split, write_dataset_yaml


class TestValidateSplit:
    def test_matched_split_passes(self, tmp_path):
        images_dir = tmp_path / "images"
        labels_dir = tmp_path / "labels"
        images_dir.mkdir()
        labels_dir.mkdir()
        (images_dir / "img0001.png").write_bytes(b"")
        (labels_dir / "img0001.txt").write_text("0 0.5 0.5 0.1 0.1\n")

        validate_split(images_dir, labels_dir)  # must not raise

    def test_empty_label_file_is_valid(self, tmp_path):
        images_dir = tmp_path / "images"
        labels_dir = tmp_path / "labels"
        images_dir.mkdir()
        labels_dir.mkdir()
        (images_dir / "img0001.png").write_bytes(b"")
        (labels_dir / "img0001.txt").write_text("")

        validate_split(images_dir, labels_dir)  # must not raise

    def test_missing_label_raises(self, tmp_path):
        images_dir = tmp_path / "images"
        labels_dir = tmp_path / "labels"
        images_dir.mkdir()
        labels_dir.mkdir()
        (images_dir / "img0001.png").write_bytes(b"")

        with pytest.raises(ValueError, match="img0001"):
            validate_split(images_dir, labels_dir)

    def test_missing_image_raises(self, tmp_path):
        images_dir = tmp_path / "images"
        labels_dir = tmp_path / "labels"
        images_dir.mkdir()
        labels_dir.mkdir()
        (labels_dir / "img0001.txt").write_text("0 0.5 0.5 0.1 0.1\n")

        with pytest.raises(ValueError, match="img0001"):
            validate_split(images_dir, labels_dir)


class TestWriteDatasetYaml:
    def test_writes_expected_structure(self, tmp_path):
        dataset_root = tmp_path / "dataset"
        dataset_root.mkdir()
        output_path = tmp_path / "generated" / "dataset.yaml"

        result = write_dataset_yaml(dataset_root, output_path, {0: "car", 1: "hov", 2: "person", 3: "motorcycle"})

        assert result == output_path
        assert output_path.exists()
        content = yaml.safe_load(output_path.read_text())
        assert content["path"] == str(dataset_root.resolve())
        assert content["train"] == "images/train"
        assert content["val"] == "images/val"
        assert content["names"] == {0: "car", 1: "hov", 2: "person", 3: "motorcycle"}

    def test_creates_missing_parent_directory(self, tmp_path):
        dataset_root = tmp_path / "dataset"
        dataset_root.mkdir()
        output_path = tmp_path / "nested" / "dir" / "dataset.yaml"

        write_dataset_yaml(dataset_root, output_path, {0: "car"})

        assert output_path.exists()
