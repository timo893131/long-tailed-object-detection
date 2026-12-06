"""End-to-end latency / FPS of a checkpoint, as a deployment would see it.

Timed: one `model.predict` call per frame (pre-processing, forward pass, NMS)
on frames already decoded into memory, batch size 1 -- a camera pipeline
hands over decoded frames one at a time. Disk I/O and PNG decoding are
excluded because they depend on storage, not on the model. Warm-up calls are
discarded (CUDA context, cuDNN autotuning, lazy allocations). On a GPU the
device is synchronised before reading the clock, otherwise asynchronous
kernels would make the numbers look faster than they are.

Results record the GPU name, precision and library versions, because a
latency number without its hardware is meaningless.
"""

import platform
import time

import numpy as np


def _sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def environment() -> dict:
    """Hardware and library versions the numbers belong to."""
    import torch
    import ultralytics

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {"gpu": gpu, "cpu": platform.processor() or platform.machine(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "ultralytics": ultralytics.__version__}


def precision_kwargs(half: bool) -> dict:
    """Predict kwargs for FP16/FP32: `quantize` on Ultralytics versions that replaced `half`, else `half`."""
    from ultralytics.cfg import DEFAULT_CFG_DICT

    if "quantize" in DEFAULT_CFG_DICT:
        return {"quantize": 16 if half else 32}
    return {"half": half}


def actual_half(model) -> bool | None:
    """Precision the predictor really ran in (None if the model has no Ultralytics predictor).

    Requested and actual precision can differ: CPU silently falls back to
    FP32, and some Ultralytics versions keep the first call's precision for
    later calls on the same model object.
    """
    predictor = getattr(model, "predictor", None)
    backend = getattr(predictor, "model", None)
    return None if backend is None else bool(getattr(backend, "fp16", False))


def latency_stats(milliseconds: list[float]) -> dict:
    """Mean / median / p90 / max latency in ms and FPS = 1000 / mean."""
    if not milliseconds:
        raise ValueError("no timed iterations")
    arr = np.array(milliseconds, dtype=float)
    return {"n": len(arr), "mean_ms": float(arr.mean()), "p50_ms": float(np.percentile(arr, 50)),
            "p90_ms": float(np.percentile(arr, 90)), "max_ms": float(arr.max()), "fps": float(1000.0 / arr.mean())}


def time_model(model, frames: list[np.ndarray], imgsz: int, half: bool, warmup: int, sliced: dict | None = None,
               conf: float = 0.25, clock=time.perf_counter) -> dict:
    """Latency over `frames` after `warmup` untimed calls; frames are cycled if warmup > len(frames).

    conf=0.25 is a deployment threshold (fewer boxes to post-process than the
    0.001 used for mAP), so it is recorded with the result. Pass a freshly
    loaded model per precision (see step_benchmark) and check `half_actual`.
    """
    if not frames:
        raise ValueError("no frames to time")
    if sliced:
        from src.inference.sliced import sliced_predict

        target = _PrecisionModel(model, precision_kwargs(half))

        def run(frame):
            sliced_predict(target, frame, sliced, conf, 300, imgsz)
    else:

        extra = precision_kwargs(half)

        def run(frame):
            model.predict(frame, imgsz=imgsz, conf=conf, verbose=False, **extra)

    for i in range(warmup):
        run(frames[i % len(frames)])
    timings = []
    for frame in frames:
        _sync()
        start = clock()
        run(frame)
        _sync()
        timings.append((clock() - start) * 1000.0)
    return {**latency_stats(timings), "imgsz": imgsz, "half": half, "half_actual": actual_half(model),
            "conf": conf, "batch": 1, "warmup": warmup, "sliced": sliced}


class _PrecisionModel:
    """Forwards predict() with fixed precision kwargs, so sliced inference is timed at that precision too."""

    def __init__(self, model, extra: dict):
        self._model, self._extra = model, extra

    def predict(self, *args, **kwargs):
        return self._model.predict(*args, **kwargs, **self._extra)
