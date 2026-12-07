"""src.experiments.diagnose figures: every class of the dataset must be drawn."""

import matplotlib.axes

from src.evaluation.error_analysis import ERROR_TYPES
from src.evaluation.size_ap import SIZE_BINS
from src.experiments.diagnose import plot_figures

TEN = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]


def _diag(classes):
    stat = {"mean": 0.2, "std": 0.01, "n": 3}
    return {"size_stratified_ap": {c: {b: {"ap50_95": stat, "ap50": stat, "num_gt": 5} for b in SIZE_BINS}
                                   for c in classes},
            "errors": {"delta_ap50": {e: stat for e in ERROR_TYPES}}}


def test_size_ap_figure_draws_a_bar_series_for_each_of_ten_classes(tmp_path, monkeypatch):
    labels = []
    original = matplotlib.axes.Axes.bar

    def spy(self, *args, **kwargs):
        labels.append(kwargs.get("label"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "bar", spy)
    paths = plot_figures("a0", _diag(TEN), tmp_path)
    assert all(p.exists() for p in paths)
    assert [label for label in labels if label] == TEN
