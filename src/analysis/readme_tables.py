"""Fill the README's result tables from result files -- never by hand.

    python -m src.analysis.readme_tables --results results --readme README.md

`results/` holds the unzipped `s*_results.zip` packages (reports/<plan>/...).
Each table sits between `<!-- table:<name>:start -->` and
`<!-- table:<name>:end -->` markers and is regenerated as a whole. A config
with no result file is written as 「未測」, and every table ends with the
paths of the files its numbers came from, so a reader can check any cell.
"""

import argparse
import json
import re
from pathlib import Path

UNTESTED = "未測"

# (row id, config name, what changes vs A0) -- order is the README order.
ABLATIONS = [
    ("A0", "abl_a0_yolo11n_baseline", "Baseline：YOLO11n @960"),
    ("A1", "abl_a1_yolo11n_classbalanced", "＋ class-balanced loss"),
    ("A2", "abl_a2_yolo11n_rfs", "＋ Repeat Factor Sampling"),
    ("A3", "abl_a3_yolo11n_copypaste", "＋ 稀有類別 copy-paste"),
    ("A4", "abl_a4_yolo11n_1280", "輸入 960 → 1280"),
    ("A5", "abl_a5_yolo11n_sliced", "＋ 切片推論（A0 權重，不重訓）"),
    ("A6", "abl_a6_yolo11n_1280_sliced", "A4 ＋ A5：1280 權重＋切片推論"),
]
CONFIRM = [
    ("YOLO26s", "confirm_yolo26s_baseline", "Baseline：YOLO26s @1280"),
    ("YOLO26s", "confirm_yolo26s_sliced", "＋ 切片推論（同權重，不重訓）"),
]
RTDETR = [
    ("RT-DETR-l", "abl_rtdetr_l_baseline", "Baseline：RT-DETR-l @960"),
    ("RT-DETR-l", "abl_rtdetr_l_classbalanced", "＋ class-balanced loss（新）"),
]
NO_CLASSES = ("各類別",)  # header placeholder until a result file says which classes exist


def load_summaries(results: Path) -> list[tuple[Path, dict]]:
    """Every reports/*/summary.json under `results`, oldest stage first."""
    return [(p, json.loads(p.read_text())) for p in sorted(results.glob("**/reports/*/summary.json"))]


def latest_config(summaries: list[tuple[Path, dict]], name: str) -> tuple[Path, dict] | None:
    """The summary entry for `name` with the most seeds (ties: the later stage)."""
    found = [(path, s["configs"][name]) for path, s in summaries if name in s["configs"]]
    return max(found, key=lambda item: len(item[1]["seeds"])) if found else None


def latest_comparison(summaries: list[tuple[Path, dict]], baseline: str, candidate: str) -> tuple[Path, dict] | None:
    found = [(path, c["delta_ap50_95"]) for path, s in summaries for c in s.get("comparisons", [])
             if c["baseline"] == baseline and c["candidate"] == candidate]
    return found[-1] if found else None


def fmt_stat(stat: dict | None) -> str:
    """'27.0 ± 0.4' in AP percentage points; one seed is labelled as such."""
    if stat is None or stat.get("mean") is None:
        return UNTESTED
    if stat.get("std") is None:
        return f"{100 * stat['mean']:.1f}（1 seed）"
    return f"{100 * stat['mean']:.1f} ± {100 * stat['std']:.1f}"


def fmt_delta(delta: dict | None) -> str:
    """'+1.2 [+0.3, +2.0]' for the mean-class paired delta; '—' when there is nothing to compare."""
    if delta is None:
        return "—"
    mean = delta["mean"]
    return f"{100 * mean['observed']:+.1f} [{100 * mean['ci95'][0]:+.1f}, {100 * mean['ci95'][1]:+.1f}]"


def table_classes(rows: list[tuple[str, str, str]], summaries: list[tuple[Path, dict]]) -> tuple[str, ...]:
    """Per-class columns, in the order the result files list them (the dataset's class order)."""
    classes: list[str] = []
    for _, name, _ in rows:
        entry = latest_config(summaries, name)
        for c in (entry[1]["per_class_ap50_95"] if entry else {}):
            if c not in classes:
                classes.append(c)
    return tuple(classes) or NO_CLASSES


def model_table(rows: list[tuple[str, str, str]], summaries: list[tuple[Path, dict]], baseline: str | None) -> str:
    """Seed mean ± std per config, per-class AP and the paired delta vs `baseline` with its 95% CI."""
    classes = table_classes(rows, summaries)
    lines = ["| 編號 | 改變的因素 | seeds | mAP50-95 | " + " | ".join(classes) + " | Δ vs 基準 [95% CI] |",
             "|---|---|---|---|" + "---|" * len(classes) + "---|"]
    sources = set()
    for row_id, name, change in rows:
        entry = latest_config(summaries, name)
        if entry is None:
            lines.append(f"| {row_id} | {change} | — | {UNTESTED} | " + " | ".join([UNTESTED] * len(classes))
                         + f" | {UNTESTED} |")
            continue
        path, stats = entry
        sources.add(path)
        comparison = latest_comparison(summaries, baseline, name) if baseline and name != baseline else None
        if comparison:
            sources.add(comparison[0])
        delta = fmt_delta(comparison[1] if comparison else None) if name != baseline else "（基準）"
        per_class = " | ".join(fmt_stat(stats["per_class_ap50_95"].get(c)) for c in classes)
        lines.append(f"| {row_id} | {change} | {len(stats['seeds'])} | {fmt_stat(stats['map50_95'])} | {per_class} "
                     f"| {delta} |")
    lines += ["", "AP50-95（%），獨立測試集，seed 平均 ± 樣本標準差；Δ 為配對 bootstrap（測試圖重抽 1000 次）"
              "的整體 mAP 差異，信賴區間不含 0 才算有效。", _sources_line(sources)]
    return "\n".join(lines)


def benchmark_table(results: Path, plan: str) -> str:
    files = sorted(results.glob(f"**/reports/{plan}/benchmark.json"))
    if not files:
        return f"T4 延遲：{UNTESTED}（還沒有 `reports/{plan}/benchmark.json`）。"
    data = json.loads(files[-1].read_text())
    env = data["environment"]
    hardware = env["gpu"] or f"CPU（{env['cpu']}）——不是 T4 數字"
    lines = [f"硬體：{hardware}；batch 1，影像預先解碼，計時 `predict()` 端到端（前處理＋推論＋NMS）。", "",
             "| 設定 | 精度（實際） | imgsz | 平均 ms | p90 ms | FPS | 權重 |", "|---|---|---|---|---|---|---|"]
    for r in data["rows"]:
        actual = {True: "fp16", False: "fp32", None: "?"}[r.get("half_actual")]
        weights = "官方 COCO 權重，只量延遲" if str(r.get("note", "")).startswith("latency only") else "本資料集訓練"
        lines.append(f"| {r['config']} | {r['precision']}（{actual}） | {r['imgsz']} | {r['mean_ms']:.1f} "
                     f"| {r['p90_ms']:.1f} | {r['fps']:.1f} | {weights} |")
    return "\n".join(lines + ["", _sources_line({files[-1]})])


def _sources_line(paths: set[Path]) -> str:
    if not paths:
        return "來源：尚無結果檔。"
    return "來源：" + "、".join(f"`{p.as_posix()}`" for p in sorted(paths))


def render_tables(results: Path) -> dict[str, str]:
    summaries = load_summaries(results)
    return {
        "ablation": model_table(ABLATIONS, summaries, baseline="abl_a0_yolo11n_baseline"),
        "confirm": model_table(CONFIRM, summaries, baseline="confirm_yolo26s_baseline"),
        "rtdetr": model_table(RTDETR, summaries, baseline="abl_rtdetr_l_baseline"),
        "benchmark": benchmark_table(results, "s3"),
    }


def replace_blocks(text: str, tables: dict[str, str]) -> str:
    """Swap every marked block for its regenerated table; unknown or missing markers are an error."""
    for name, table in tables.items():
        pattern = re.compile(rf"(<!-- table:{name}:start -->).*?(<!-- table:{name}:end -->)", re.S)
        if not pattern.search(text):
            raise ValueError(f"README has no <!-- table:{name}:start/end --> block")
        text = pattern.sub(lambda m: m.group(1) + "\n" + table + "\n" + m.group(2), text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate README result tables from result files.")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    args = parser.parse_args()
    args.readme.write_text(replace_blocks(args.readme.read_text(), render_tables(args.results)))
    print(f"updated {args.readme} from {args.results}")


if __name__ == "__main__":
    main()
