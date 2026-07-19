"""Tests for src.training.train."""

import numpy as np
import pytest
import yaml

from src.losses.class_balanced import class_balanced_weights
from src.training.train import (
    build_long_tail_trainer,
    load_model_config,
    load_train_config,
    resolve_dataset_root,
    resolve_model_class,
    resolve_weights,
    should_disable_amp,
    validate_long_tail_support,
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


class TestBuildLongTailTrainer:
    def test_returns_detection_trainer_subclass(self):
        from ultralytics.models.yolo.detect import DetectionTrainer

        trainer_cls = build_long_tail_trainer(beta=0.999)

        assert issubclass(trainer_cls, DetectionTrainer)

    def test_compute_class_weights_matches_class_balanced_weights(self):
        trainer_cls = build_long_tail_trainer(beta=0.999)
        class_counts = np.array([23275.0, 1345.0, 3363.0, 5348.0], dtype=np.float32)

        result = trainer_cls.compute_class_weights(None, class_counts)

        expected = class_balanced_weights([23275, 1345, 3363, 5348], beta=0.999)
        np.testing.assert_allclose(result, expected, rtol=1e-6)


class TestResolveModelClass:
    def test_yolo11_family_returns_yolo(self):
        from ultralytics import YOLO

        assert resolve_model_class({"family": "yolo11"}) is YOLO

    def test_yolo26_family_returns_yolo(self):
        from ultralytics import YOLO

        assert resolve_model_class({"family": "yolo26"}) is YOLO

    def test_rtdetr_family_returns_rtdetr(self):
        from ultralytics import RTDETR

        assert resolve_model_class({"family": "rtdetr"}) is RTDETR

    def test_unknown_family_raises(self):
        with pytest.raises(ValueError, match="unknown_family"):
            resolve_model_class({"family": "unknown_family"})


class TestValidateLongTailSupport:
    def test_yolo11_with_long_tail_enabled_does_not_raise(self):
        validate_long_tail_support({"family": "yolo11"}, {"enabled": True})

    def test_yolo26_with_long_tail_enabled_does_not_raise(self):
        validate_long_tail_support({"family": "yolo26"}, {"enabled": True})

    def test_rtdetr_with_long_tail_enabled_raises(self):
        with pytest.raises(NotImplementedError, match="rtdetr"):
            validate_long_tail_support({"family": "rtdetr"}, {"enabled": True})

    def test_rtdetr_with_long_tail_disabled_does_not_raise(self):
        validate_long_tail_support({"family": "rtdetr"}, {"enabled": False})

    def test_rtdetr_with_no_long_tail_key_does_not_raise(self):
        validate_long_tail_support({"family": "rtdetr"}, {})


class TestShouldDisableAmp:
    def test_rtdetr_returns_true(self):
        assert should_disable_amp({"family": "rtdetr"}) is True

    def test_yolo11_returns_false(self):
        assert should_disable_amp({"family": "yolo11"}) is False

    def test_yolo26_returns_false(self):
        assert should_disable_amp({"family": "yolo26"}) is False
