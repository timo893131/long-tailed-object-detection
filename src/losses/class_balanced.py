"""Long-tail loss re-weighting strategies (class-balanced, focal).

Pluggable so a training run can switch strategies via
configs/train/*.yaml -> long_tail.strategy without touching Ultralytics'
internal loss classes directly.
"""

from typing import Sequence

from src.data.class_stats import class_weights_from_counts


def class_balanced_weights(class_counts: Sequence[int], beta: float = 0.999) -> list[float]:
    """Effective-number-of-samples re-weighting (Cui et al., CVPR 2019)."""
    counts = {class_id: n for class_id, n in enumerate(class_counts)}
    weights = class_weights_from_counts(counts, beta=beta)
    return [weights[class_id] for class_id in range(len(class_counts))]


def focal_weight(prob: float, gamma: float = 2.0) -> float:
    """Per-sample focal-loss modulating factor (1 - p)^gamma."""
    if not 0.0 <= prob <= 1.0:
        raise ValueError(f"prob must be in [0, 1], got {prob}")
    return (1.0 - prob) ** gamma
