"""Tests for src.training.train."""

import numpy as np
import pytest
import yaml

from src.losses.class_balanced import class_balanced_weights
from src.training.train import (
    load_model_config,
    load_train_config,
    resolve_dataset_root,
    resolve_weights,
)


def _write_yaml(path, content):
    path.write_text(yaml.safe_dump(content))


class TestLoadTrainConfig:
    def test_resolves_data_and_model_to_absolute_paths(self, tmp_path):
        configs_dir = tmp_path / "configs"
        train_dir = configs_dir / "train"
        train_dir.mkdir(parents=True)
        (configs_dir / "data").mkdir()
        (configs_dir / "models").mkdir()

        train_config_path = train_dir / "baseline.yaml"
        _write_yaml(
            train_config_path,
            {
                "name": "baseline",
                "data": "../data/dataset.yaml",
                "model": "../models/yolo11.yaml",
                "epochs": 100,
                "batch": 16,
                "long_tail": {"enabled": False},
            },
        )

        config = load_train_config(train_config_path)

        assert config["data"] == (configs_dir / "data" / "dataset.yaml").resolve()
        assert config["model"] == (configs_dir / "models" / "yolo11.yaml").resolve()
        assert config["epochs"] == 100
        assert config["batch"] == 16
        assert config["long_tail"] == {"enabled": False}


class TestResolveDatasetRoot:
    def test_resolves_relative_path_field(self, tmp_path):
        data_dir = tmp_path / "configs" / "data"
        data_dir.mkdir(parents=True)
        dataset_config_path = data_dir / "dataset.yaml"
        _write_yaml(dataset_config_path, {"path": "../../data/content/dataset"})

        result = resolve_dataset_root(dataset_config_path)

        assert result == (data_dir / "../../data/content/dataset").resolve()


class TestLoadModelConfig:
    def test_reads_yaml_contents(self, tmp_path):
        model_config_path = tmp_path / "yolo11.yaml"
        _write_yaml(
            model_config_path,
            {
                "family": "yolo11",
                "scale": "n",
                "pretrained": True,
                "weights_pretrained": "yolo11n.pt",
                "weights_scratch": "yolo11n.yaml",
                "input_size": 960,
            },
        )

        result = load_model_config(model_config_path)

        assert result["family"] == "yolo11"
        assert result["input_size"] == 960


class TestResolveWeights:
    def test_pretrained_true_returns_pretrained_weights(self):
        model_config = {
            "pretrained": True,
            "weights_pretrained": "yolo11n.pt",
            "weights_scratch": "yolo11n.yaml",
        }

        assert resolve_weights(model_config) == "yolo11n.pt"

    def test_pretrained_false_returns_scratch_weights(self):
        model_config = {
            "pretrained": False,
            "weights_pretrained": "yolo11n.pt",
            "weights_scratch": "yolo11n.yaml",
        }

        assert resolve_weights(model_config) == "yolo11n.yaml"
