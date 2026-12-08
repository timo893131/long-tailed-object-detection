"""Bootstrap confidence intervals for per-class AP, and paired comparisons between configs.

The test set has only 95 images, so a single AP number hides a lot of
sampling noise. Resampling *images* with replacement (objects in the same image
are correlated, so images are the right unit) gives a distribution of AP.

For "is config B better than config A?", the comparison is **paired**: every
bootstrap replicate draws one set of images and scores both configs on that
same draw, so image difficulty cancels out of the difference. With several
seeds per config, each replicate averages AP over that config's seeds first,
so the interval reflects both test-set and training-seed variability only
through the seeds actually run (no extrapolation).

A replicate that happens to draw no image containing some class has no AP for
that class; such replicates are left out of that class's interval (and of the
class-mean interval), i.e. the bootstrap is conditional on every class being
present. `num_replicates` in every result says how many replicates were used.
"""

from dataclasses import dataclass

import numpy as np

from src.evaluation.matching import ClassMatches, average_precision_from_flags


@dataclass
class _Prepared:
    det_image_index: np.ndarray
    gt_counts: np.ndarray
    tp: np.ndarray
    ignored: np.ndarray


def _prepare(matches: ClassMatches, image_ids: list[int]) -> _Prepared:
    position = {image_id: i for i, image_id in enumerate(image_ids)}
    unknown = set(matches.num_gt_per_image) - set(position)
    if unknown:
        raise ValueError(f"ground truth references image ids not in image_ids: {sorted(unknown)[:5]}")
    det_index = np.array([position.get(int(i), -1) for i in matches.image_ids], dtype=int)
    if (det_index < 0).any():
        raise ValueError("detections reference image ids not in image_ids")
    counts = np.zeros(len(image_ids))
    for image_id, n in matches.num_gt_per_image.items():
        counts[position[image_id]] = n
    return _Prepared(det_index, counts, matches.tp, matches.ignored)


def _ap50_95(prepared: _Prepared, weights: np.ndarray) -> float:
    det_w = weights[prepared.det_image_index]
    num_gt = float(prepared.gt_counts @ weights)
    aps = []
    for t in range(prepared.tp.shape[0]):
        keep = ~prepared.ignored[t] & (det_w > 0)
        aps.append(average_precision_from_flags(prepared.tp[t][keep], num_gt, det_w[keep]))
    return float(np.mean(aps))


def _draw_weights(rng: np.random.Generator, num_images: int, num_replicates: int) -> np.ndarray:
    return rng.multinomial(num_images, np.full(num_images, 1.0 / num_images), size=num_replicates).astype(float)


def _group_samples(groups: list[list[dict]], class_name: str, image_ids: list[int], weights: np.ndarray) -> np.ndarray:
    """AP samples per group: shape (num_groups, num_replicates), seeds averaged within a group."""
    out = np.zeros((len(groups), len(weights)))
    for g, runs in enumerate(groups):
        prepared = [_prepare(run[class_name], image_ids) for run in runs]
        for r, w in enumerate(weights):
            seed_aps = np.array([_ap50_95(p, w) for p in prepared])
            # All seeds share the same draw, so a class absent from it is NaN for every seed.
            out[g, r] = np.nan if np.isnan(seed_aps).all() else float(np.nanmean(seed_aps))
    return out


def summarize(samples: np.ndarray, observed: float) -> dict:
    """Point estimate plus the 2.5/97.5 percentile interval of bootstrap samples."""
    valid = samples[~np.isnan(samples)]
    if len(valid) == 0:
        return {"observed": float(observed), "ci95": [float("nan"), float("nan")], "num_replicates": 0}
    return {
        "observed": float(observed),
        "ci95": [float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))],
        "num_replicates": int(len(valid)),
    }


def _prob_le_zero(delta: np.ndarray) -> float:
    """Share of usable replicates where the candidate is not better (NaN replicates excluded)."""
    valid = delta[~np.isnan(delta)]
    return float(np.mean(valid <= 0)) if len(valid) else float("nan")


def bootstrap_ap(runs: list[dict], image_ids: list[int], num_replicates: int = 1000, seed: int = 0) -> dict:
    """CI of AP50:95 per class (and their mean) for one config, averaged over its seed runs.

    `runs` is a list (one per seed) of {class_name: ClassMatches}.
    """
    weights = _draw_weights(np.random.default_rng(seed), len(image_ids), num_replicates)
    identity = np.ones(len(image_ids))
    result, per_class = {}, []
    for name in runs[0]:
        samples = _group_samples([runs], name, image_ids, weights)[0]
        observed = _group_samples([runs], name, image_ids, identity[None])[0, 0]
        result[name] = summarize(samples, observed)
        per_class.append((samples, observed))
    result["mean"] = summarize(np.mean([s for s, _ in per_class], axis=0), np.mean([o for _, o in per_class]))
    return result


def paired_bootstrap_delta(
    runs_a: list[dict], runs_b: list[dict], image_ids: list[int], num_replicates: int = 1000, seed: int = 0
) -> dict:
    """Paired bootstrap of AP50:95(B) - AP50:95(A) per class and for the class mean.

    `prob_delta_le_0` is the share of replicates where B is not better; an
    interval excluding 0 is the bar this project uses for "the change is real".
    """
    weights = _draw_weights(np.random.default_rng(seed), len(image_ids), num_replicates)
    identity = np.ones((1, len(image_ids)))
    result, deltas = {}, []
    for name in runs_a[0]:
        samples = _group_samples([runs_a, runs_b], name, image_ids, weights)
        observed = _group_samples([runs_a, runs_b], name, image_ids, identity)[:, 0]
        delta = samples[1] - samples[0]
        result[name] = {**summarize(delta, observed[1] - observed[0]), "prob_delta_le_0": _prob_le_zero(delta)}
        deltas.append((delta, observed[1] - observed[0]))
    mean_delta = np.mean([d for d, _ in deltas], axis=0)
    result["mean"] = {
        **summarize(mean_delta, float(np.mean([o for _, o in deltas]))),
        "prob_delta_le_0": _prob_le_zero(mean_delta),
    }
    return result
