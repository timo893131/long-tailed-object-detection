"""Derived training lists (RFS / copy-paste) and their wiring into run_training."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from src.training import train as train_module
from src.training.train_data import effective_epochs, prepare_train_data, validate_train_data


@pytest.fixture
def split_yaml(tmp_path):
    ds = tmp_path / "ds"
    (ds / "images" / "train").mkdir(parents=True)
    (ds / "labels" / "train").mkdir(parents=True)
    paths = []
    for i in range(8):
        path = ds / "images" / "train" / f"im{i}.png"
        Image.fromarray(np.full((60, 80, 3), 30 * i, dtype=np.uint8)).save(path)
        rows = "0 0.2 0.2 0.1 0.1\n" + ("2 0.7 0.7 0.1 0.2\n" if i == 7 else "")
        (ds / "labels" / "train" / f"im{i}.txt").write_text(rows)
        paths.append(path)
    split = tmp_path / "split"
    split.mkdir()
    (split / "train.txt").write_text("".join(f"{p}\n" for p in paths))
    data_yaml = split / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({"path": str(ds), "train": str(split / "train.txt"), "val": "v.txt",
                                         "test": "t.txt", "names": {0: "car", 1: "hov", 2: "person", 3: "moto"}}))
    return data_yaml


class TestPrepare:
    def test_rfs_list_and_report(self, split_yaml, tmp_path):
        data_yaml, report = prepare_train_data({"repeat_factor": {"threshold": 0.5}}, split_yaml,
                                               tmp_path / "derived", tmp_path / "scratch", seed=0, num_classes=4)
        derived = yaml.safe_load(data_yaml.read_text())
        assert derived["val"] == "v.txt" and derived["test"] == "t.txt"  # val/test untouched
        lines = (tmp_path / "derived" / "train.txt").read_text().splitlines()
        assert len(lines) == report["train_images"] == 9  # person image (f = 1/8, r = 2) appears twice
        assert report["original_images"] == 8 and effective_epochs(60, report) == 53

    def test_copy_paste_then_rfs(self, split_yaml, tmp_path):
        spec = {"copy_paste": {"classes": [2], "objects_per_image": [1, 1]}, "repeat_factor": {"threshold": 0.1}}
        _, report = prepare_train_data(spec, split_yaml, tmp_path / "d", tmp_path / "s", seed=0, num_classes=4)
        assert [s["strategy"] for s in report["steps"]] == ["copy_paste", "repeat_factor"]
        cp_dir = Path(report["steps"][0]["directory"])
        assert report["train_images"] >= 16 and (cp_dir / "images" / "im0_cp0.png").exists()
        assert cp_dir.parent == tmp_path / "s" and report["steps"][0]["seed"] == 0  # training seed

    def test_match_iterations_can_be_disabled(self, split_yaml, tmp_path):
        spec = {"repeat_factor": {"threshold": 0.5}, "match_iterations": False}
        _, report = prepare_train_data(spec, split_yaml, tmp_path / "d", tmp_path / "s", seed=0, num_classes=4)
        assert effective_epochs(60, report) == 60

    def test_rejects_unknown_and_empty_specs(self):
        with pytest.raises(ValueError, match="unknown"):
            validate_train_data({"repeat_factor": {"threshold": 0.5}, "mixup": {}})
        with pytest.raises(ValueError, match="needs"):
            validate_train_data({"match_iterations": True})


def test_run_training_trains_on_derived_list_with_matched_epochs(split_yaml, tmp_path, monkeypatch):
    cfg = tmp_path / "configs"
    (cfg / "train").mkdir(parents=True)
    (cfg / "models").mkdir()
    (cfg / "models" / "m.yaml").write_text(yaml.safe_dump(
        {"family": "yolo11", "input_size": 64, "pretrained": False, "weights_scratch": "x.yaml"}))
    config_path = cfg / "train" / "rfs.yaml"
    config_path.write_text(yaml.safe_dump({
        "name": "rfs", "data": "d.yaml", "split": "s.yaml", "model": "../models/m.yaml", "epochs": 60, "batch": 2,
        "train_data": {"repeat_factor": {"threshold": 0.5}}}))
    monkeypatch.setattr(train_module, "resolve_data_yaml", lambda config, out: split_yaml)
    calls = []

    class FakeModel:
        def __init__(self, weights):
            pass

        def train(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(train_module, "resolve_model_class", lambda model_config: FakeModel)
    out = tmp_path / "outputs"
    run_dir = train_module.run_training(config_path, seed=1, output_root=out)
    assert calls[0]["epochs"] == 53 and calls[0]["data"].endswith("derived/rfs_seed1/data.yaml")
    # the epoch-counted schedule phases shrink with the epochs (Ultralytics defaults 10 and 3.0)
    assert calls[0]["close_mosaic"] == 9 and calls[0]["warmup_epochs"] == pytest.approx(3.0 * 53 / 60)
    report = json.loads((run_dir / "train_data_report.json").read_text())
    assert report["epochs"] == 53 and report["schedule"]["close_mosaic"] == 9

    # a resume must see the same list; a changed list is refused instead of mixing two experiments
    (run_dir / "train_done.json").unlink()  # pretend the run was interrupted
    lock = run_dir / "train_data_lock.json"
    lock.write_text(json.dumps({**json.loads(lock.read_text()), "train_list_sha256": "different"}))
    with pytest.raises(RuntimeError, match="differs"):
        train_module.run_training(config_path, seed=1, output_root=out)


def test_train_data_without_split_raises(tmp_path):
    with pytest.raises(ValueError, match="split"):
        train_module.prepare_derived_data({"name": "x", "train_data": {"repeat_factor": {"threshold": 0.5}}},
                                          tmp_path / "d.yaml", tmp_path, None, 0, "x")


def test_scaled_schedule_respects_overrides_and_disabled_mosaic():
    from src.training.train_data import scaled_schedule

    assert scaled_schedule({"close_mosaic": 20, "warmup_epochs": 2.0}, 0.5) == {"close_mosaic": 10, "warmup_epochs": 1.0}
    assert scaled_schedule({"close_mosaic": 0}, 0.5)["close_mosaic"] == 0
    assert scaled_schedule({"close_mosaic": 1}, 0.1)["close_mosaic"] == 1
