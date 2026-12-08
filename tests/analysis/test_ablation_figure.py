"""The README's headline figure is drawn only from result files, rarest class last."""

import json

import pytest

from src.analysis.ablation_figure import collect_deltas, draw, order_classes


def _summary(results, plan, comparisons):
    path = results / plan / "reports" / plan / "summary.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"configs": {}, "comparisons": [
        {"baseline": "abl_a0_yolo11n_baseline", "candidate": cand,
         "delta_ap50_95": {c: {"observed": d, "ci95": [d - 0.01, d + 0.01]} for c, d in deltas.items()}}
        for cand, deltas in comparisons.items()]}))
    return path


def test_deltas_are_in_points_ordered_like_the_readme_and_cite_their_source(tmp_path):
    src = _summary(tmp_path, "s2", {"abl_a4_yolo11n_1280": {"car": 0.04, "mean": 0.04},
                                    "abl_a1_yolo11n_classbalanced": {"car": 0.001, "mean": 0.001}})
    rows, sources = collect_deltas(tmp_path)
    assert [r["id"] for r in rows] == ["A1", "A4"]  # README order, not file order
    assert rows[1]["delta"]["car"] == pytest.approx((4.0, 3.0, 5.0))
    assert sources == [src]


def test_missing_comparisons_are_left_out_not_drawn_as_zero(tmp_path):
    _summary(tmp_path, "s2", {"abl_a2_yolo11n_rfs": {"car": 0.002, "mean": 0.002}})
    rows, _ = collect_deltas(tmp_path)
    assert [r["id"] for r in rows] == ["A2"]


def test_classes_go_from_most_to_fewest_training_instances_then_mean():
    counts = {"car": {"train": 900}, "bus": {"train": 50}, "van": {"train": 300}}
    assert order_classes(["bus", "mean", "car", "van"], counts) == ["car", "van", "bus", "mean"]


def test_draw_writes_a_png(tmp_path):
    _summary(tmp_path, "s2", {"abl_a4_yolo11n_1280": {"car": 0.04, "bus": 0.06, "mean": 0.04}})
    rows, sources = collect_deltas(tmp_path)
    out = tmp_path / "fig.png"
    draw(rows, ["car", "bus", "mean"], sources, out)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_no_results_is_an_error_not_an_empty_figure(tmp_path):
    with pytest.raises(FileNotFoundError, match="no paired comparisons"):
        collect_deltas(tmp_path)
