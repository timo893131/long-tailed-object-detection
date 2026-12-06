"""Latency benchmark: statistics, warm-up exclusion, sliced/half wiring."""

import itertools

import numpy as np
import pytest

from src.inference.benchmark import actual_half, latency_stats, precision_kwargs, time_model


class FakeModel:
    def __init__(self):
        self.calls = []

    def predict(self, frame, **kwargs):
        from types import SimpleNamespace

        import torch

        self.calls.append(kwargs)
        boxes = SimpleNamespace(xyxy=torch.zeros((0, 4)), conf=torch.zeros(0), cls=torch.zeros(0))
        return [SimpleNamespace(boxes=boxes)]


def _clock(step_s):
    ticks = itertools.count()
    return lambda: next(ticks) * step_s


def test_latency_stats():
    stats = latency_stats([10.0, 20.0, 30.0, 40.0])
    assert stats["mean_ms"] == 25.0 and stats["fps"] == pytest.approx(40.0) and stats["max_ms"] == 40.0
    with pytest.raises(ValueError):
        latency_stats([])


def test_warmup_calls_are_not_timed():
    model = FakeModel()
    frames = [np.zeros((10, 10, 3), np.uint8)] * 4
    result = time_model(model, frames, imgsz=960, half=True, warmup=3, clock=_clock(0.005))
    assert len(model.calls) == 7 and result["n"] == 4
    assert result["mean_ms"] == pytest.approx(5.0)  # each timed call spans one 5 ms clock tick
    assert all({**c, **precision_kwargs(True)} == c and c["imgsz"] == 960 for c in model.calls)
    assert result["batch"] == 1 and result["conf"] == 0.25


def test_sliced_timing_runs_every_tile_in_half_precision():
    model = FakeModel()
    frames = [np.zeros((100, 200, 3), np.uint8)]
    time_model(model, frames, imgsz=960, half=True, warmup=0, sliced={"tile": 100, "overlap": 0.0})
    assert len(model.calls) == 3  # full frame + 2 tiles
    assert all({**c, **precision_kwargs(True)} == c for c in model.calls)


def test_precision_kwargs_differ_between_fp16_and_fp32():
    assert precision_kwargs(True) != precision_kwargs(False)


def test_no_frames_raises():
    with pytest.raises(ValueError):
        time_model(FakeModel(), [], 960, False, 0)


def test_fake_model_has_no_actual_precision():
    assert actual_half(FakeModel()) is None


def test_actual_precision_is_read_from_a_real_predictor():
    """On CPU Ultralytics silently runs FP32 even when FP16 is requested; the result must say so."""
    from ultralytics import YOLO

    frames = [np.zeros((64, 64, 3), np.uint8)]
    for half in (True, False):
        result = time_model(YOLO("yolo11n.yaml"), frames, imgsz=64, half=half, warmup=0)
        assert result["half"] is half and result["half_actual"] is False
