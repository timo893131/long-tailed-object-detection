"""Long-tail loss re-weighting strategies (class-balanced, focal).

Pluggable so a training run can switch strategies via
configs/train/*.yaml -> long_tail.strategy without touching Ultralytics'
internal loss classes directly.
"""

from typing import Sequence


def class_balanced_weights(class_counts: Sequence[int], beta: float = 0.999) -> list[float]:
    """Effective-number-of-samples re-weighting (Cui et al., CVPR 2019)."""
    raise NotImplementedError


def focal_weight(prob: float, gamma: float = 2.0) -> float:
    """Per-sample focal-loss modulating factor (1 - p)^gamma."""
    raise NotImplementedError
