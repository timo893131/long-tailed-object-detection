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

    def test_rtdetr_trainer_counts_classes_and_builds_weighted_model(self):
        from ultralytics.models.rtdetr.train import RTDETRTrainer
        from ultralytics.models.yolo.detect import DetectionTrainer

        from src.losses.rtdetr_class_weighted import ClassWeightedRTDETRModel

        trainer_cls = build_long_tail_trainer(beta=0.999, family="rtdetr")
        assert issubclass(trainer_cls, RTDETRTrainer)
        # the stock RTDETRTrainer returns no counts, which would silently skip weighting
        assert trainer_cls.get_class_counts is DetectionTrainer.get_class_counts

        class Stub(trainer_cls):
            def __init__(self):
                from types import SimpleNamespace

                self.args = SimpleNamespace(cls_remap=True)
                self.data = {"nc": 4, "channels": 3, "names": {i: str(i) for i in range(4)}}

        model = Stub().get_model(cfg="rtdetr-l.yaml", verbose=False)
        assert isinstance(model, ClassWeightedRTDETRModel)
        counts = np.array([23275.0, 1345.0, 3363.0, 5348.0], dtype=np.float32)
        np.testing.assert_allclose(trainer_cls.compute_class_weights(None, counts),
                                   class_balanced_weights([23275, 1345, 3363, 5348], beta=0.999), rtol=1e-6)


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

    def test_rtdetr_with_long_tail_enabled_does_not_raise(self):
        validate_long_tail_support({"family": "rtdetr"}, {"enabled": True})

    def test_unsupported_family_with_long_tail_enabled_raises(self):
        with pytest.raises(NotImplementedError, match="yolov5"):
            validate_long_tail_support({"family": "yolov5"}, {"enabled": True})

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


class TestBuildTrainKwargs:
    MODEL = {"family": "yolo11", "input_size": 960}

    def _config(self, **extra):
        return {"name": "exp", "epochs": 60, "batch": 16, "long_tail": {"enabled": False}, **extra}

    def test_seed_overrides_and_absolute_project(self, tmp_path):
        from src.training.train import build_train_kwargs

        cfg = self._config(train_overrides={"cache": "ram", "workers": 2})
        kwargs = build_train_kwargs(cfg, self.MODEL, tmp_path / "d.yaml", tmp_path / "runs", 3, None, "exp_seed3")
        assert kwargs["seed"] == 3
        assert kwargs["cache"] == "ram" and kwargs["workers"] == 2
        assert kwargs["exist_ok"] is True
        assert kwargs["project"] == str((tmp_path / "runs").resolve())
        assert kwargs["imgsz"] == 960

    def test_epochs_override_and_imgsz_from_config(self, tmp_path):
        from src.training.train import build_train_kwargs

        kwargs = build_train_kwargs(self._config(imgsz=1280), self.MODEL, tmp_path, tmp_path, None, 2, "p")
        assert kwargs["epochs"] == 2
        assert kwargs["imgsz"] == 1280
        assert "seed" not in kwargs

    def test_overrides_cannot_replace_core_keys(self, tmp_path):
        from src.training.train import build_train_kwargs

        with pytest.raises(ValueError, match="core keys"):
            build_train_kwargs(self._config(train_overrides={"epochs": 5}), self.MODEL, tmp_path, tmp_path, None, None, "x")

    def test_long_tail_sets_trainer_and_cls_pw(self, tmp_path):
        from src.training.train import build_train_kwargs

        cfg = self._config(long_tail={"enabled": True, "strategy": "class_balanced", "beta": 0.999})
        kwargs = build_train_kwargs(cfg, self.MODEL, tmp_path, tmp_path, 0, None, "x")
        assert kwargs["cls_pw"] == 1.0
        assert "trainer" in kwargs


class TestRunName:
    def test_with_and_without_seed(self):
        from src.training.train import run_name

        assert run_name({"name": "a"}, None) == "a"
        assert run_name({"name": "a"}, 2, "_pilot") == "a_seed2_pilot"


class TestRunTrainingSkipsFinishedRuns:
    def test_done_marker_short_circuits_without_touching_data(self, tmp_path):
        from src.training.train import run_training

        (tmp_path / "configs").mkdir()
        (tmp_path / "configs" / "m.yaml").write_text(yaml.safe_dump({"family": "yolo11", "input_size": 960}))
        cfg = tmp_path / "configs" / "t.yaml"
        cfg.write_text(yaml.safe_dump({"name": "exp", "data": "missing.yaml", "model": "m.yaml", "epochs": 1, "batch": 1}))
        run_dir = tmp_path / "out" / "runs" / "exp_seed0"
        run_dir.mkdir(parents=True)
        (run_dir / "train_done.json").write_text("{}")
        assert run_training(cfg, seed=0, output_root=tmp_path / "out") == run_dir


class TestCheckpointIsFinal:
    def test_detects_final_and_intermediate_checkpoints(self, tmp_path):
        import torch

        from src.training.train import checkpoint_is_final

        torch.save({"epoch": -1}, tmp_path / "final.pt")
        torch.save({"epoch": 7}, tmp_path / "mid.pt")
        assert checkpoint_is_final(tmp_path / "final.pt") is True
        assert checkpoint_is_final(tmp_path / "mid.pt") is False


class TestReadableCheckpoint:
    def test_truncated_checkpoint_is_set_aside(self, tmp_path):
        from src.training.train import readable_checkpoint

        bad = tmp_path / "last.pt"
        bad.write_bytes(b"PK\x03\x04truncated")
        assert readable_checkpoint(bad) is False
        assert not bad.exists()
        assert (tmp_path / "last.pt.corrupt").exists()

    def test_corrupt_last_falls_back_to_an_unfinished_best(self, tmp_path):
        import torch

        from src.training.train import readable_checkpoint

        bad = tmp_path / "last.pt"
        bad.write_bytes(b"PK\x03\x04truncated")
        torch.save({"epoch": 41}, tmp_path / "best.pt")
        assert readable_checkpoint(bad) is True
        assert torch.load(bad, weights_only=False)["epoch"] == 41
        assert (tmp_path / "last.pt.corrupt").exists() and (tmp_path / "best.pt").exists()

    def test_corrupt_last_with_a_final_best_still_restarts(self, tmp_path):
        import torch

        from src.training.train import readable_checkpoint

        bad = tmp_path / "last.pt"
        bad.write_bytes(b"truncated")
        torch.save({"epoch": -1}, tmp_path / "best.pt")  # stripped: cannot be resumed
        assert readable_checkpoint(bad) is False and not bad.exists()

    def test_good_checkpoint_is_kept(self, tmp_path):
        import torch

        from src.training.train import readable_checkpoint

        good = tmp_path / "last.pt"
        torch.save({"epoch": 3}, good)
        assert readable_checkpoint(good) is True and good.exists()
