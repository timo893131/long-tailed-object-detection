"""Stage-1 diagnosis: where does AP go, and is a weak class a small-object or a rare-class problem?

For every seed of a config: size-stratified AP and a TIDE-style error
breakdown on the held-out test set; then mean ± std across seeds. Box-size
distributions are computed from labels of the train and test splits. Figures
are plots only (no dataset imagery), so they can be published.

How "small or few" is decided for each low-AP class (written down before
seeing results; VisDrone has both kinds of candidates -- tiny pedestrian /
people boxes and rare tricycle / awning-tricycle / bus):
- If the class's AP within a size bin is close to the other classes' AP in the
  same bin, and most of its boxes fall in the small bin, the deficit is a size
  effect -> resolution / sliced inference (A4, A5).
- If it stays far below other classes *within the same size bin*, size alone
  does not explain it; class-level causes (few samples, confusion with a
  similar class -- read the classification-error pairs) come next -> RFS /
  copy-paste (A2, A3).
- Instance counts are not the deciding evidence on their own: on the earlier
  4-class dataset, hov had fewer instances than person yet much higher AP.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.evaluation.error_analysis import ERROR_TYPES, error_breakdown  # noqa: E402
from src.evaluation.map_eval import parse_ground_truth_for_images, parse_predictions_csv  # noqa: E402
from src.evaluation.size_ap import SIZE_BINS, size_distribution, size_stratified_ap  # noqa: E402

_BLUE = "#257de0"


def _stat(values):
    arr = np.array([v for v in values if v is not None and not np.isnan(v)], dtype=float)
    if len(arr) == 0:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else None, "n": len(arr)}


def diagnose_runs(prediction_csvs: list[Path], test_images: list[Path], train_images: list[Path],
                  class_names: dict[int, str]) -> dict:
    """Aggregate per-seed diagnostics for one config from its seeds' test-set prediction CSVs."""
    test_gts = parse_ground_truth_for_images(test_images)
    per_seed = []
    for csv_path in prediction_csvs:
        dets = parse_predictions_csv(csv_path)
        per_seed.append({
            "run": csv_path.parent.name,
            "size_ap": size_stratified_ap(dets, test_gts, class_names),
            "errors": error_breakdown(dets, test_gts, class_names),
        })
    size_ap = {
        cls: {b: {"ap50_95": _stat([s["size_ap"][cls][b]["ap50_95"] for s in per_seed]),
                  "ap50": _stat([s["size_ap"][cls][b]["ap50"] for s in per_seed]),
                  "num_gt": per_seed[0]["size_ap"][cls][b]["num_gt"]} for b in SIZE_BINS}
        for cls in class_names.values()
    }
    errors = {
        "delta_ap50": {e: _stat([s["errors"]["delta_ap50"][e] for s in per_seed]) for e in ERROR_TYPES},
        "counts": {e: _stat([s["errors"]["counts"][e] for s in per_seed]) for e in ERROR_TYPES},
        "classification_pairs_gt_to_pred_per_seed": [s["errors"]["classification_pairs_gt_to_pred"] for s in per_seed],
        "missed_per_class_per_seed": [s["errors"]["missed_per_class"] for s in per_seed],
        "count_min_conf": per_seed[0]["errors"]["count_min_conf"],
    }
    return {
        "runs": [str(p.parent) for p in prediction_csvs],
        "predictions": [str(p) for p in prediction_csvs],
        "size_stratified_ap": size_ap,
        "errors": errors,
        "size_distribution": {
            "test": size_distribution(test_gts, class_names),
            "train": size_distribution(parse_ground_truth_for_images(train_images), class_names),
        },
        "per_seed": per_seed,
    }


def _pct(stat):
    if stat["mean"] is None:
        return "no objects"
    return f"{100 * stat['mean']:.1f}" + ("" if stat["std"] is None else f" ± {100 * stat['std']:.1f}")


def render_markdown(name: str, diag: dict) -> str:
    """Tables for the README / interview notes; every table names its source file."""
    lines = [f"## Diagnostics: {name}", "", "### Box size distribution (train split, original pixels)", "",
             "| class | instances | small (<32²) | medium | large (≥96²) | median √area px |", "|---|---|---|---|---|---|"]
    for cls, d in diag["size_distribution"]["train"].items():
        b = d["per_bin"]
        lines.append(f"| {cls} | {d['count']} | {b['small']} | {b['medium']} | {b['large']} | {d['sqrt_area_px']['p50']:.1f} |")
    lines += ["", "### AP50-95 by object size (test set, %, mean ± std over seeds; n = GT count)", "",
              "| class | " + " | ".join(SIZE_BINS) + " |", "|---|" + "---|" * len(SIZE_BINS)]
    for cls, bins in diag["size_stratified_ap"].items():
        cells = [f"{_pct(v['ap50_95'])} (n={v['num_gt']})" for v in bins.values()]
        lines.append(f"| {cls} | " + " | ".join(cells) + " |")
    lines += ["", f"### Error breakdown (TIDE-style, test set; counts at conf ≥ {diag['errors']['count_min_conf']})", "",
              "| error | ΔAP50 if fixed (pp) | count |", "|---|---|---|"]
    for e in ERROR_TYPES:
        delta, count = diag["errors"]["delta_ap50"][e], diag["errors"]["counts"][e]
        cnt = f"{count['mean']:.0f}" + ("" if count["std"] is None else f" ± {count['std']:.0f}")
        lines.append(f"| {e} | {_pct(delta)} | {cnt} |")
    lines += ["", "Classification confusions per seed (GT → predicted): "
              + "; ".join(json.dumps(p) for p in diag["errors"]["classification_pairs_gt_to_pred_per_seed"]),
              "", "Sources: " + ", ".join(diag["predictions"])]
    return "\n".join(lines) + "\n"


def plot_figures(name: str, diag: dict, out_dir: Path) -> list[Path]:
    """Error-impact bars and size-bin AP bars (plots only, no dataset imagery)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=200)
    means = [100 * (diag["errors"]["delta_ap50"][e]["mean"] or 0) for e in ERROR_TYPES]
    stds = [100 * (diag["errors"]["delta_ap50"][e]["std"] or 0) for e in ERROR_TYPES]
    ax.bar(ERROR_TYPES, means, yerr=stds, color=_BLUE, width=0.5, capsize=3, zorder=3)
    ax.set_ylabel("AP50 gained if fixed (pp)")
    ax.set_title(f"Where AP50 is lost — {name}", loc="left", fontsize=11, fontweight="bold")
    ax.grid(axis="y", color="#e6e6e6", zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.text(0.01, 0.01, "Test set, mean ± std over seeds. Source: test_predictions.csv", fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    paths.append(out_dir / f"{name}_error_breakdown.png")
    fig.savefig(paths[-1], facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4), dpi=200)
    classes = list(diag["size_stratified_ap"])
    width = 0.8 / len(classes)
    colors = plt.cm.tab10(np.arange(len(classes)) % 10)  # one colour per class; zip() with 4 dropped classes
    for i, (cls, color) in enumerate(zip(classes, colors)):
        vals = [100 * (diag["size_stratified_ap"][cls][b]["ap50_95"]["mean"] or 0) for b in SIZE_BINS]
        ax.bar(np.arange(len(SIZE_BINS)) + i * width - 0.4 + width / 2, vals, width * 0.92, color=color, label=cls, zorder=3)
    ax.set_xticks(range(len(SIZE_BINS)), list(SIZE_BINS))
    ax.set_ylabel("AP50-95 (%)")
    ax.set_title(f"AP by object size — {name}", loc="left", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, ncol=5, fontsize=7)
    ax.grid(axis="y", color="#e6e6e6", zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.text(0.01, 0.01, "Bins with no objects of a class are drawn as 0; see diagnostics.md for counts.",
             fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    paths.append(out_dir / f"{name}_size_ap.png")
    fig.savefig(paths[-1], facecolor="white")
    plt.close(fig)
    return paths
