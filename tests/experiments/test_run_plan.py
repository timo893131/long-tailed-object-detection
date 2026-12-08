"""End-to-end test of the plan runner on a synthetic dataset with faked training output."""

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from src.experiments import run_plan
from src.experiments.run_plan import (
    load_plan,
    mean_std,
    planned_runs,
    project_budget,
    render_summary_md,
    seconds_per_epoch,
    step_diagnose,
    step_package,
    step_summarize,
)


def _write_image_and_label(root, split, name, seed, boxes):
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (108, 192, 3), dtype=np.uint8)).save(root / "images" / split / f"{name}.png")
    (root / "labels" / split / f"{name}.txt").write_text("".join(f"{c} {cx} {cy} {w} {h}\n" for c, cx, cy, w, h in boxes))


NAMES = {0: "car", 1: "hov", 2: "person", 3: "motorcycle"}
BOXES = [(0, 0.2, 0.2, 0.2, 0.2), (1, 0.6, 0.6, 0.3, 0.3), (2, 0.85, 0.2, 0.05, 0.05), (3, 0.4, 0.8, 0.1, 0.1)]


@pytest.fixture
def workspace(tmp_path):
    ds = tmp_path / "ds"
    for split in ("train", "val"):
        (ds / "images" / split).mkdir(parents=True)
        (ds / "labels" / split).mkdir(parents=True)
    for i in range(12):
        _write_image_and_label(ds, "train", f"t{i:02d}", 100 + i, BOXES)
    for i in range(5):
        _write_image_and_label(ds, "val", f"v{i:02d}", 500 + i, BOXES)

    cfg = tmp_path / "configs"
    (cfg / "data").mkdir(parents=True)
    (cfg / "train").mkdir()
    (cfg / "models").mkdir()
    (cfg / "experiments").mkdir()
    (cfg / "data" / "dataset.yaml").write_text(yaml.safe_dump({"path": "../../ds", "names": NAMES}))
    (cfg / "data" / "split_t.yaml").write_text(yaml.safe_dump({
        "dataset": "dataset.yaml", "train_pool": "images/train", "test_from": "images/val", "val_size": 3,
        "seed": 0, "near_duplicate_hamming": 6, "max_leak_drop_fraction": 0.2}))
    (cfg / "models" / "m.yaml").write_text(yaml.safe_dump({"family": "yolo11", "input_size": 192}))
    for name in ("base", "cand"):
        (cfg / "train" / f"{name}.yaml").write_text(yaml.safe_dump({
            "name": name, "data": "../data/dataset.yaml", "split": "../data/split_t.yaml", "model": "../models/m.yaml",
            "epochs": 10, "batch": 2, "long_tail": {"enabled": False}}))
    plan_path = cfg / "experiments" / "p.yaml"
    plan_path.write_text(yaml.safe_dump({
        "name": "p", "split": "../data/split_t.yaml",
        "runs": [{"config": "../train/base.yaml", "seeds": [0, 1]}, {"config": "../train/cand.yaml", "seeds": [0, 1]}],
        "evaluation": {"conf": 0.001, "max_det": 300}, "bootstrap": {"replicates": 50, "seed": 0},
        "diagnose": ["base"], "comparisons": [{"baseline": "base", "candidate": "cand"}],
        "budget_projection": [{"config": "../train/base.yaml", "runs": 3}, {"config": "../train/cand.yaml", "runs": 1}]}))
    return tmp_path, load_plan(plan_path)


def _fake_training_and_eval(plan, output_root, hit):
    """Pretend each run trained, then write predictions: GT boxes found with probability `hit[config]`."""
    run_plan.materialize_split(plan["split"], run_plan.split_dir(plan, output_root))
    images = run_plan.test_images(plan, output_root)
    gts = run_plan.parse_ground_truth_for_images(images)
    for run in planned_runs(plan, output_root):
        rng = np.random.default_rng(run["seed"])
        run["run_dir"].mkdir(parents=True)
        (run["run_dir"] / "train_done.json").write_text("{}")
        (run["run_dir"] / "best.pt").write_text("weights must never be packaged")
        rows = {}
        for g in gts:
            l, t, w, h = g["box"]
            if rng.random() < hit[run["config_name"]]:
                rows.setdefault(g["image_id"], []).append(f"{rng.random():.4f} {l:.2f} {t:.2f} {w:.2f} {h:.2f} {g['class_id']}")
            rows.setdefault(g["image_id"], []).append(f"{rng.random() * 0.5:.4f} 1.00 90.00 5.00 5.00 0")
        csv = run["run_dir"] / "test_predictions.csv"
        csv.write_text("Image_ID,PredictionString\n" + "".join(f"{i},{' '.join(rows.get(i, []))}\n" for i in range(1, len(images) + 1)))
        metrics = run_plan.score_predictions(csv, gts, NAMES)
        (run["run_dir"] / "test_metrics.json").write_text(json.dumps(metrics))


class TestHelpers:
    def test_mean_std_single_and_multiple(self):
        assert mean_std([0.2])["std"] is None
        stat = mean_std([0.2, 0.4])
        assert stat["mean"] == pytest.approx(0.3) and stat["std"] == pytest.approx(np.std([0.2, 0.4], ddof=1))

    def test_seconds_per_epoch_skips_first_epoch(self, tmp_path):
        csv = tmp_path / "results.csv"
        csv.write_text("epoch,time,metrics/mAP50-95(B)\n1,100,0.1\n2,130,0.2\n3,162,0.3\n")
        assert seconds_per_epoch(csv) == pytest.approx(31.0)

    def test_seconds_per_epoch_handles_clock_reset_after_resume(self, tmp_path):
        csv = tmp_path / "results.csv"
        csv.write_text("epoch,time\n1,40\n2,70\n3,31\n4,61\n")
        assert seconds_per_epoch(csv) == pytest.approx(30.0)

    def test_seconds_per_epoch_rejects_empty(self, tmp_path):
        csv = tmp_path / "results.csv"
        csv.write_text("epoch,time\n")
        with pytest.raises(ValueError):
            seconds_per_epoch(csv)

    def test_budget_projection_marks_unmeasured_configs(self, workspace):
        _, plan = workspace
        budget = project_budget(plan, {"base": 36.0})
        base, cand = budget["rows"]
        assert base["projected_gpu_hours"] == pytest.approx(36 * 10 * 3 / 3600)
        assert cand["projected_gpu_hours"] is None
        assert budget["projected_total_gpu_hours"] == pytest.approx(0.3)


class TestPipeline:
    def test_summarize_diagnose_package(self, workspace):
        tmp_path, plan = workspace
        out = tmp_path / "outputs"
        _fake_training_and_eval(plan, out, {"base": 0.5, "cand": 1.0})

        summary = step_summarize(plan, out)
        base, cand = summary["configs"]["base"], summary["configs"]["cand"]
        assert base["seeds"] == [0, 1] and base["map50_95"]["n"] == 2
        assert cand["map50_95"]["mean"] > base["map50_95"]["mean"]
        comp = summary["comparisons"][0]["delta_ap50_95"]["mean"]
        assert comp["observed"] > 0
        md = (out / "reports" / "p" / "summary.md").read_text()
        assert "Sources:" in md and "test_metrics.json" in md

        step_diagnose(plan, out)
        diag = json.loads((out / "reports" / "p" / "diagnostics_base.json").read_text())
        assert set(diag["size_stratified_ap"]) == {"car", "hov", "person", "motorcycle"}
        assert (out / "reports" / "p" / "figures" / "base_error_breakdown.png").exists()
        assert "Sources:" in (out / "reports" / "p" / "diagnostics.md").read_text()

        zip_path = step_package(plan, out, tmp_path / "p_results.zip")
        names = zipfile.ZipFile(zip_path).namelist()
        assert "runs/base_seed0/test_metrics.json" in names
        assert "splits/split_t/split_report.json" in names
        assert not any(n.endswith((".pt", ".png")) and n.startswith("runs/") for n in names)

    def test_summarize_without_results_raises(self, workspace):
        tmp_path, plan = workspace
        with pytest.raises(RuntimeError, match="no evaluated runs"):
            step_summarize(plan, tmp_path / "outputs")

    def test_render_summary_handles_single_seed(self):
        stat = {"mean": 0.25, "std": None, "n": 1}
        ci = {"ci95": [0.2, 0.3], "num_replicates": 1000}
        summary = {"test_images": 3, "comparisons": [], "configs": {"a": {
            "seeds": [0], "map50_95": stat, "map50": stat, "per_class_ap50_95": {"car": stat},
            "bootstrap_ci95_seed_averaged": {"mean": ci, "car": ci}, "sources": ["x"]}}}
        assert "25.0 (1 seed)" in render_summary_md(summary)


class TestInferenceVariants:
    def test_variant_is_scored_summarized_and_packaged(self, workspace):
        tmp_path, plan = workspace
        out = tmp_path / "outputs"
        _fake_training_and_eval(plan, out, {"base": 0.5, "cand": 1.0})
        plan["inference_variants"] = [{"name": "sl", "base": "base", "sliced": {"tile": 100}}]
        plan["comparisons"].append({"baseline": "base", "candidate": "sl"})
        entries = run_plan.inference_variants(plan, out)
        assert [e["predictions"].name for e in entries] == ["test_predictions_sl.csv"] * 2
        assert all(e["sliced"] == {"tile": 100} for e in entries)
        gts = run_plan.parse_ground_truth_for_images(run_plan.test_images(plan, out))
        for entry in entries:  # pretend sliced inference found everything the base run found
            entry["predictions"].write_text((entry["run_dir"] / "test_predictions.csv").read_text())
            entry["metrics_path"].write_text(json.dumps(run_plan.score_predictions(entry["predictions"], gts, NAMES)))

        summary = step_summarize(plan, out)
        assert summary["configs"]["sl"]["map50_95"]["mean"] == pytest.approx(summary["configs"]["base"]["map50_95"]["mean"])
        assert summary["comparisons"][-1]["delta_ap50_95"]["mean"]["observed"] == pytest.approx(0.0)
        names = zipfile.ZipFile(step_package(plan, out, tmp_path / "z.zip")).namelist()
        assert "runs/base_seed1/test_metrics_sl.json" in names and "runs/base_seed1/test_predictions_sl.csv" in names

    def test_unknown_base_raises(self, workspace):
        tmp_path, plan = workspace
        plan["inference_variants"] = [{"name": "sl", "base": "nope", "sliced": {"tile": 100}}]
        with pytest.raises(ValueError, match="not in the plan"):
            run_plan.inference_variants(plan, tmp_path / "outputs")


def test_repo_plans_load_and_reference_existing_configs():
    repo = Path(__file__).resolve().parents[2]
    for plan_path in sorted((repo / "configs" / "experiments").glob("*.yaml")):
        plan = load_plan(plan_path)
        names = {run_plan.load_train_config(r["config"])["name"] for r in plan["runs"]}
        for variant in plan.get("inference_variants") or []:
            assert variant["base"] in names
        evaluated = names | {v["name"] for v in plan.get("inference_variants") or []}
        for comp in plan.get("comparisons") or []:
            assert {comp["baseline"], comp["candidate"]} <= evaluated, plan_path.name
        for name in plan.get("diagnose") or []:
            assert name in evaluated, plan_path.name


class TestStaleAndOwnership:
    def test_changed_slicing_settings_trigger_re_evaluation(self, workspace, monkeypatch):
        tmp_path, plan = workspace
        out = tmp_path / "outputs"
        _fake_training_and_eval(plan, out, {"base": 0.5, "cand": 1.0})
        run = planned_runs(plan, out)[0]
        stale = {"map50_95": 0.123, "source": {"conf": 0.001, "max_det": 300, "sliced": None}}
        run["metrics_path"].write_text(json.dumps(stale))
        assert run_plan.evaluate_run(run, [], [], plan["evaluation"], NAMES) == stale  # same settings: reused
        def would_predict(_):
            raise RuntimeError("would predict again")

        monkeypatch.setattr(run_plan, "load_train_config", would_predict)
        with pytest.raises(RuntimeError, match="would predict"):  # different conf: the stale file is not reused
            run_plan.evaluate_run(run, [], [], {**plan["evaluation"], "conf": 0.01}, NAMES)

    def test_runs_owned_by_an_earlier_stage_are_never_trained(self, workspace, monkeypatch, capsys):
        tmp_path, plan = workspace
        plan["runs"][0]["train"] = False
        trained = []
        monkeypatch.setattr(run_plan, "run_training", lambda cfg, seed, out, scratch_root=None: trained.append(cfg))
        run_plan.step_train(plan, tmp_path / "outputs")
        assert all(c == plan["runs"][1]["config"] for c in trained) and len(trained) == 2
        assert "[missing] base_seed0" in capsys.readouterr().out

    def test_a_failing_run_does_not_stop_the_others_and_is_reported(self, workspace, monkeypatch, capsys):
        tmp_path, plan = workspace
        attempted = []

        def train(cfg, seed, out, scratch_root=None):
            attempted.append((cfg.stem, seed))
            if (cfg.stem, seed) == ("base", 0):
                raise RuntimeError("CUDA out of memory")

        monkeypatch.setattr(run_plan, "run_training", train)
        with pytest.raises(RuntimeError, match="1 of 4 runs failed: base_seed0"):
            run_plan.step_train(plan, tmp_path / "outputs")
        assert attempted == [("base", 0), ("base", 1), ("cand", 0), ("cand", 1)]
        assert "CUDA out of memory" in capsys.readouterr().out

        for name in (plan.get("benchmark") or {}).get("configs", []):
            assert name in evaluated, plan_path.name


class TestBenchmarkTargets:
    def test_picks_lowest_seed_and_rejects_unknown(self, workspace):
        tmp_path, plan = workspace
        model_cfg = tmp_path / "configs" / "models" / "m.yaml"
        plan["benchmark"] = {"configs": ["cand"], "frames": 2,
                             "architectures": [{"name": "arch", "weights": "x.pt", "model_config": model_cfg}]}
        target, arch = run_plan.benchmark_targets(plan, tmp_path / "outputs")
        assert target["label"] == "cand" and target["weights"].endswith("cand_seed0/weights/best.pt")
        assert target["imgsz"] == 192 and target["note"] == "trained run cand_seed0"
        assert arch["label"] == "arch" and arch["note"].startswith("latency only")
        plan["benchmark"]["configs"] = ["nope"]
        with pytest.raises(ValueError, match="nope"):
            run_plan.benchmark_targets(plan, tmp_path / "outputs")

    def test_render_names_hardware(self):
        md = run_plan.render_benchmark_md({
            "environment": {"gpu": "Tesla T4", "cpu": "x86_64", "torch": "2.8", "cuda": "12.6", "ultralytics": "8.4"},
            "frames": 50, "rows": [{"config": "a", "precision": "fp16", "imgsz": 960, "mean_ms": 12.0, "p50_ms": 11.0,
                                    "p90_ms": 14.0, "fps": 83.3, "note": "latency only", "half_actual": True}]})
        assert "Tesla T4" in md and "| a | fp16 (fp16) | 960 | 12.0 | 11.0 | 14.0 | 83.3 | latency only |" in md
