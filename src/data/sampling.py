"""Repeat Factor Sampling (Gupta et al., LVIS, CVPR 2019) as an expanded training list.

For each class c, f(c) is the fraction of training images containing c and
the class repeat factor is r(c) = max(1, sqrt(t / f(c))). An image is
repeated r(i) = max over its classes of r(c) times per epoch.

LVIS applies stochastic rounding of r(i) every epoch. Ultralytics builds its
dataset once, so here the rounding is done once with a fixed seed and the
image appears floor(r) or ceil(r) times in the training list. The resulting
epoch is longer; `train.py` shortens the number of epochs so the total
number of gradient steps matches the baseline (see `matched_epochs`), which
keeps the ablation about *what* the model sees, not *how long* it trains.
"""

import math
from pathlib import Path

import numpy as np

from src.data.split import image_class_counts


def class_image_frequency(per_image_classes: list[set[int]], num_classes: int) -> np.ndarray:
    """Fraction of images that contain each class (0 for a class never seen)."""
    if not per_image_classes:
        raise ValueError("no training images")
    freq = np.zeros(num_classes)
    for classes in per_image_classes:
        for class_id in classes:
            if not 0 <= class_id < num_classes:
                raise ValueError(f"class id {class_id} outside [0, {num_classes})")
            freq[class_id] += 1
    return freq / len(per_image_classes)


def class_repeat_factors(freq: np.ndarray, threshold: float) -> np.ndarray:
    """r(c) = max(1, sqrt(t / f(c))); absent classes get 1 (nothing to repeat)."""
    if threshold <= 0:
        raise ValueError(f"threshold must be > 0, got {threshold}")
    with np.errstate(divide="ignore"):
        factors = np.sqrt(threshold / freq)
    return np.where(freq > 0, np.maximum(1.0, factors), 1.0)


def image_repeat_factors(per_image_classes: list[set[int]], class_factors: np.ndarray) -> np.ndarray:
    """r(i) = max over classes in the image of r(c); background-only images get 1."""
    return np.array([max((class_factors[c] for c in classes), default=1.0) for classes in per_image_classes])


def stochastic_round(factors: np.ndarray, seed: int) -> np.ndarray:
    """floor(r) + Bernoulli(r - floor(r)), so the expected count equals r."""
    rng = np.random.default_rng(seed)
    floor = np.floor(factors)
    return (floor + (rng.random(len(factors)) < factors - floor)).astype(int)


def repeat_factor_list(image_paths: list[Path], threshold: float, seed: int, num_classes: int) -> tuple[list[Path], dict]:
    """Expanded training list plus a report of the factors actually used.

    Copies of an image are spread out (the list is the originals in order,
    followed by the extra copies) -- Ultralytics shuffles every epoch anyway.
    """
    per_image = [set(image_class_counts(p)) for p in image_paths]
    freq = class_image_frequency(per_image, num_classes)
    class_factors = class_repeat_factors(freq, threshold)
    counts = stochastic_round(image_repeat_factors(per_image, class_factors), seed)
    expanded = list(image_paths)
    for path, count in zip(image_paths, counts):
        expanded.extend([path] * (count - 1))
    report = {
        "strategy": "repeat_factor",
        "threshold": threshold,
        "seed": seed,
        "class_image_frequency": freq.round(4).tolist(),
        "class_repeat_factor": class_factors.round(4).tolist(),
        "original_images": len(image_paths),
        "expanded_images": len(expanded),
        "images_repeated": int((counts > 1).sum()),
    }
    return expanded, report


def matched_epochs(base_epochs: int, original_size: int, expanded_size: int) -> int:
    """Epochs that keep total iterations close to `base_epochs` on the original list (at least 1)."""
    if original_size <= 0 or expanded_size < original_size:
        raise ValueError(f"expanded list ({expanded_size}) must be at least the original ({original_size})")
    return max(1, math.floor(base_epochs * original_size / expanded_size + 0.5))
