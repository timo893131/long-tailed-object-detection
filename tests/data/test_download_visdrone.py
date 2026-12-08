"""src.data.download_visdrone: config consistency and the post-download check (no network)."""

from pathlib import Path

import pytest

from src.data.classes import load_class_names, normalize_names
from src.data.download_visdrone import EXPECTED_IMAGES, ultralytics_visdrone_cfg, verify


def test_repo_config_names_match_ultralytics_converter():
    ours = load_class_names(Path(__file__).resolve().parents[2] / "configs" / "data" / "visdrone.yaml")
    assert ours == normalize_names(ultralytics_visdrone_cfg()["names"])


def test_documented_image_counts_match_ultralytics_comments():
    cfg = ultralytics_visdrone_cfg()
    assert cfg["train"] == "images/train" and cfg["val"] == "images/val"
    assert EXPECTED_IMAGES == {"train": 6471, "val": 548}


def _fake(root, counts, drop_label=None):
    for split, n in counts.items():
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for i in range(n):
            (root / "images" / split / f"{i}.jpg").write_bytes(b"")
            if (split, i) != drop_label:
                (root / "labels" / split / f"{i}.txt").write_text("")


def test_verify_accepts_complete_download(tmp_path, monkeypatch):
    monkeypatch.setattr("src.data.download_visdrone.EXPECTED_IMAGES", {"train": 3, "val": 2})
    _fake(tmp_path, {"train": 3, "val": 2})
    verify(tmp_path)


def test_verify_rejects_truncated_download(tmp_path, monkeypatch):
    monkeypatch.setattr("src.data.download_visdrone.EXPECTED_IMAGES", {"train": 3, "val": 2})
    _fake(tmp_path, {"train": 2, "val": 2})
    with pytest.raises(RuntimeError, match="expected 3"):
        verify(tmp_path)


def test_verify_rejects_image_without_label(tmp_path, monkeypatch):
    monkeypatch.setattr("src.data.download_visdrone.EXPECTED_IMAGES", {"train": 3, "val": 2})
    _fake(tmp_path, {"train": 3, "val": 2}, drop_label=("val", 1))
    with pytest.raises(RuntimeError, match="without labels"):
        verify(tmp_path)
