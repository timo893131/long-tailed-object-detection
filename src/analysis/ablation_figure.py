"""Headline figure: each method's paired AP50-95 change vs A0, per class, rarest class last.

    python -m src.analysis.ablation_figure --results results \
        --split-report results/local/split_visdrone_report.json --out docs/figures/ablation_deltas.png

Drawn only from the paired-bootstrap comparisons in results/**/summary.json
(the same numbers as the README table); a method without a comparison is left
out rather than drawn as zero. Classes run from most to fewest training
instances, so "does it help the rare classes?" reads left to right. The source
files are printed on the figure.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.analysis.readme_tables import ABLATIONS, latest_comparison, load_summaries  # noqa: E402

BASELINE = "abl_a0_yolo11n_baseline"
# Figure legend in English: matplotlib's default fonts have no CJK glyphs.
LEGEND = {"A1": "class-balanced loss", "A2": "repeat factor sampling", "A3": "rare-class copy-paste",
          "A4": "input 960 -> 1280", "A5": "sliced inference", "A6": "1280 + sliced inference"}


def collect_deltas(results: Path) -> tuple[list[dict], list[Path]]:
    """[{id, label, delta: {class: (observed, ci_low, ci_high) in pp}}] in README order, plus the source files."""
    summaries = load_summaries(results)
    rows, sources = [], []
    for row_id, name, label in ABLATIONS:
        found = latest_comparison(summaries, BASELINE, name)
        if found is None:
            continue
        path, delta = found
        rows.append({"id": row_id, "label": LEGEND.get(row_id, label),
                     "delta": {c: (100 * d["observed"], 100 * d["ci95"][0], 100 * d["ci95"][1])
                               for c, d in delta.items()}})
        if path not in sources:
            sources.append(path)
    if not rows:
        raise FileNotFoundError(f"no paired comparisons against {BASELINE} under {results}")
    return rows, sources


def order_classes(classes: list[str], class_counts: dict) -> list[str]:
    """Most to fewest training instances; the overall mean last."""
    per_class = sorted((c for c in classes if c != "mean"), key=lambda c: -class_counts[c]["train"])
    return per_class + (["mean"] if "mean" in classes else [])


def draw(rows: list[dict], classes: list[str], sources: list[Path], out: Path, counts: dict | None = None) -> None:
    """One marker + 95% CI bar per (method, class); filled when the CI excludes 0."""
    fig, ax = plt.subplots(figsize=(12, 4.8))
    width = 0.8 / len(rows)
    colors = plt.cm.tab10.colors
    for i, row in enumerate(rows):
        for j, cls in enumerate(classes):
            if cls not in row["delta"]:
                continue
            observed, low, high = row["delta"][cls]
            x = j - 0.4 + width * (i + 0.5)
            significant = low > 0 or high < 0
            ax.errorbar(x, observed, yerr=[[observed - low], [high - observed]], fmt="o", ms=5, capsize=2,
                        color=colors[i % 10], mfc=colors[i % 10] if significant else "white",
                        label=f"{row['id']} {row['label']}" if j == 0 else None)
    ax.axhline(0, color="black", lw=0.8)
    ticks = [f"{c}\n(n={counts[c]['train']})" if counts and c in counts else c for c in classes]
    ax.set_xticks(range(len(classes)), ticks, fontsize=8)
    ax.set_ylabel("ΔAP50-95 vs A0 (pp)")
    ax.set_title("Paired bootstrap change vs baseline (95% CI; filled = CI excludes 0). "
                 "Classes: most -> fewest training instances")
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    fig.text(0.01, 0.01, "Source: " + ", ".join(str(p) for p in sources), fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--split-report", type=Path, required=True, help="split report with class_counts")
    parser.add_argument("--out", type=Path, default=Path("docs/figures/ablation_deltas.png"))
    args = parser.parse_args()
    counts = json.loads(args.split_report.read_text())["class_counts"]
    rows, sources = collect_deltas(args.results)
    classes = order_classes(sorted({c for r in rows for c in r["delta"]}), counts)
    draw(rows, classes, sources, args.out, counts)
    print(f"wrote {args.out} from {', '.join(map(str, sources))}")


if __name__ == "__main__":
    main()
