"""README tables come only from result files; missing results render as 未測."""

import json
from pathlib import Path

import pytest

from src.analysis.readme_tables import UNTESTED, fmt_stat, render_tables, replace_blocks

STAT = {"mean": 0.25, "std": 0.01, "n": 3}


def _summary(configs, comparisons=()):
    def cfg(seeds, mean):
        stat = {"mean": mean, "std": 0.01 if len(seeds) > 1 else None, "n": len(seeds)}
        return {"seeds": seeds, "map50_95": stat, "map50": stat,
                "per_class_ap50_95": {c: stat for c in ("car", "hov", "person", "motorcycle")}}
    return {"configs": {name: cfg(seeds, mean) for name, (seeds, mean) in configs.items()},
            "comparisons": [{"baseline": b, "candidate": c,
                             "delta_ap50_95": {"mean": {"observed": d, "ci95": [d - 0.01, d + 0.01]}}}
                            for b, c, d in comparisons]}


def _write(results, plan, summary):
    path = results / plan / "reports" / plan / "summary.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(summary))
    return path


def test_everything_untested_without_results(tmp_path):
    tables = render_tables(tmp_path)
    assert tables["ablation"].count(UNTESTED) >= 6 * 3  # mAP, the placeholder class column and the delta per row
    assert "尚無結果檔" in tables["ablation"] and UNTESTED in tables["benchmark"]


def test_rows_use_the_summary_with_most_seeds_and_cite_it(tmp_path):
    _write(tmp_path, "s1", _summary({"abl_a0_yolo11n_baseline": ([0], 0.20)}))
    s2 = _write(tmp_path, "s2", _summary(
        {"abl_a0_yolo11n_baseline": ([0, 1, 2], 0.24), "abl_a2_yolo11n_rfs": ([0, 1, 2], 0.26)},
        [("abl_a0_yolo11n_baseline", "abl_a2_yolo11n_rfs", 0.02)]))
    table = render_tables(tmp_path)["ablation"]
    a0 = next(line for line in table.splitlines() if line.startswith("| A0 "))
    a2 = next(line for line in table.splitlines() if line.startswith("| A2 "))
    a3 = next(line for line in table.splitlines() if line.startswith("| A3 "))
    assert "| 3 | 24.0 ± 1.0 |" in a0 and "（基準）" in a0
    assert "+2.0 [+1.0, +3.0]" in a2
    assert a3.count(UNTESTED) == 6  # not run -> never estimated
    assert s2.as_posix() in table


def test_single_seed_is_labelled():
    assert fmt_stat({"mean": 0.3, "std": None, "n": 1}) == "30.0（1 seed）"
    assert fmt_stat(None) == UNTESTED


def test_benchmark_names_hardware(tmp_path):
    path = tmp_path / "s3" / "reports" / "s3" / "benchmark.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"environment": {"gpu": "Tesla T4", "cpu": "x"}, "rows": [
        {"config": "a", "precision": "fp16", "imgsz": 960, "mean_ms": 9.5, "p90_ms": 11.0, "fps": 105.3,
         "half_actual": True, "note": "trained run a_seed0"},
        {"config": "arch", "precision": "fp32", "imgsz": 960, "mean_ms": 20.0, "p90_ms": 21.0, "fps": 50.0,
         "half_actual": False, "note": "latency only: published weights"}]}))
    table = render_tables(tmp_path)["benchmark"]
    assert "Tesla T4" in table and "| a | fp16（fp16） | 960 | 9.5 | 11.0 | 105.3 | 本資料集訓練 |" in table
    assert "| arch | fp32（fp32） | 960 | 20.0 | 21.0 | 50.0 | 官方 COCO 權重，只量延遲 |" in table


def test_replace_blocks_requires_markers():
    text = "x\n<!-- table:ablation:start -->\nold\n<!-- table:ablation:end -->\ny"
    assert replace_blocks(text, {"ablation": "new"}) == "x\n<!-- table:ablation:start -->\nnew\n<!-- table:ablation:end -->\ny"
    with pytest.raises(ValueError, match="benchmark"):
        replace_blocks(text, {"benchmark": "t"})


def test_repo_readme_is_in_sync_with_committed_results():
    """The committed README must equal what the generator produces from the committed results."""
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    import os

    cwd = os.getcwd()
    os.chdir(repo)  # sources are cited relative to the repo root
    try:
        readme = (repo / "README.md").read_text()
        assert replace_blocks(readme, render_tables(Path("results"))) == readme
    finally:
        os.chdir(cwd)


def test_class_columns_follow_the_result_files_not_a_fixed_list():
    from src.analysis.readme_tables import NO_CLASSES, table_classes

    stat = {"mean": 0.3, "std": 0.01, "n": 3}
    summaries = [(Path("r/reports/s2/summary.json"), {"configs": {
        "abl_a0_yolo11n_baseline": {"seeds": [0, 1, 2], "map50_95": stat, "map50": stat,
                                    "per_class_ap50_95": {"pedestrian": stat, "car": stat, "bus": stat}}}})]
    rows = [("A0", "abl_a0_yolo11n_baseline", "x"), ("A1", "missing", "y")]
    assert table_classes(rows, summaries) == ("pedestrian", "car", "bus")
    assert table_classes(rows, []) == NO_CLASSES
