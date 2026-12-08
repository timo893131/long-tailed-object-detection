"""Run one stage's experiment plan end to end, resumably (built for Colab disconnects).

    python -m src.experiments.run_plan --plan configs/experiments/s1.yaml \
        --output-root /content/drive/MyDrive/ltod/outputs <step>

Steps: split | pilot | train | evaluate | summarize | diagnose | benchmark | package | all.
Every step skips work whose output already exists, so after a disconnect the
same cell can simply be re-run. Every number written to a report carries the
path of the result file it came from.
"""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import yaml

from src.data.split import materialize_split
from src.evaluation.bootstrap import bootstrap_ap, paired_bootstrap_delta
from src.data.classes import load_class_names
from src.evaluation.map_eval import parse_ground_truth_for_images, parse_predictions_csv
from src.evaluation.matching import class_ap, match_class
from src.training.train import load_model_config, load_train_config, run_name, run_training

STEPS = ("split", "pilot", "train", "evaluate", "summarize", "diagnose", "benchmark", "package")
OPTIONAL_STEPS = ("pilot", "benchmark")  # not part of `all`: run explicitly (need a GPU to mean anything)


def load_plan(plan_path: Path) -> dict:
    """Read a configs/experiments/*.yaml plan, resolving config paths relative to it."""
    plan = yaml.safe_load(plan_path.read_text())
    base = plan_path.parent
    plan["split"] = (base / plan["split"]).resolve()
    for run in plan.get("runs", []):
        run["config"] = (base / run["config"]).resolve()
    if plan.get("pilot"):
        plan["pilot"]["configs"] = [(base / c).resolve() for c in plan["pilot"]["configs"]]
    for item in plan.get("budget_projection", []):
        item["config"] = (base / item["config"]).resolve()
    for arch in (plan.get("benchmark") or {}).get("architectures", []):
        arch["model_config"] = (base / arch["model_config"]).resolve()
    return plan


def split_dir(plan: dict, output_root: Path) -> Path:
    return output_root / "splits" / plan["split"].stem


def report_dir(plan: dict, output_root: Path) -> Path:
    out = output_root / "reports" / plan["name"]
    out.mkdir(parents=True, exist_ok=True)
    return out


def planned_runs(plan: dict, output_root: Path) -> list[dict]:
    """One entry per (config, seed): name, config name, run dir, train config path, result paths."""
    runs = []
    for run in plan.get("runs", []):
        config = load_train_config(run["config"])
        for seed in run["seeds"]:
            run_dir = output_root / "runs" / run_name(config, seed)
            runs.append(
                {"config_path": run["config"], "config_name": config["name"], "seed": seed, "run_dir": run_dir,
                 "predictions": run_dir / "test_predictions.csv", "metrics_path": run_dir / "test_metrics.json",
                 "sliced": None, "train": run.get("train", True)}
            )
    return runs


def inference_variants(plan: dict, output_root: Path) -> list[dict]:
    """Inference-only variants (e.g. A5 sliced inference) of trained runs: no extra training.

    Each plan entry {name, base, sliced} yields one evaluation entry per seed
    of the `base` config, whose predictions/metrics sit next to the base run's
    as test_predictions_<name>.csv / test_metrics_<name>.json.
    """
    base_runs = planned_runs(plan, output_root)
    entries = []
    for variant in plan.get("inference_variants") or []:
        bases = [r for r in base_runs if r["config_name"] == variant["base"]]
        if not bases:
            raise ValueError(f"inference variant {variant['name']!r}: base {variant['base']!r} is not in the plan's runs")
        for base in bases:
            entries.append({**base, "config_name": variant["name"], "sliced": dict(variant["sliced"]),
                            "predictions": base["run_dir"] / f"test_predictions_{variant['name']}.csv",
                            "metrics_path": base["run_dir"] / f"test_metrics_{variant['name']}.json"})
    return entries


def evaluation_entries(plan: dict, output_root: Path) -> list[dict]:
    """Everything that gets scored on the test set: trained runs, then inference variants."""
    return planned_runs(plan, output_root) + inference_variants(plan, output_root)


def class_names(plan: dict, output_root: Path) -> dict[int, str]:
    """Class names of the plan's dataset, as written into the split's data.yaml."""
    return load_class_names(split_dir(plan, output_root) / "data.yaml")


def test_images(plan: dict, output_root: Path) -> list[Path]:
    listing = split_dir(plan, output_root) / "test.txt"
    return [Path(line) for line in listing.read_text().splitlines() if line.strip()]


# --------------------------------------------------------------------------- timing


def seconds_per_epoch(results_csv: Path) -> float:
    """Median wall-clock seconds per epoch from Ultralytics' cumulative `time` column.

    The first epoch is skipped when possible: it includes RAM caching and
    CUDA warm-up, which full runs pay only once. After a resume Ultralytics
    restarts the cumulative clock, so a non-increasing value is taken as that
    epoch's own duration.
    """
    rows = [line.split(",") for line in results_csv.read_text().splitlines()]
    header = [h.strip() for h in rows[0]]
    times = [float(r[header.index("time")]) for r in rows[1:] if r and r[0].strip()]
    if not times:
        raise ValueError(f"{results_csv} has no epoch rows")
    per_epoch = np.array([t - prev if t > prev else t for prev, t in zip([0.0] + times[:-1], times)])
    return float(np.median(per_epoch[1:] if len(per_epoch) > 1 else per_epoch))


def project_budget(plan: dict, pilot_seconds: dict[str, float]) -> dict:
    """Projected GPU hours = epochs x runs x measured seconds/epoch of the matching pilot."""
    rows, total = [], 0.0
    for item in plan.get("budget_projection", []):
        config = load_train_config(item["config"])
        sec = pilot_seconds.get(config["name"])
        hours = None if sec is None else sec * config["epochs"] * item["runs"] / 3600
        total += hours or 0.0
        rows.append({"config": config["name"], "runs": item["runs"], "epochs": config["epochs"],
                     "measured_sec_per_epoch": sec, "projected_gpu_hours": hours})
    return {"rows": rows, "projected_total_gpu_hours": total,
            "note": "Projection = pilot seconds/epoch x epochs x runs; excludes evaluation and Colab queueing."}


def step_pilot(plan: dict, output_root: Path) -> dict:
    """Short timing runs. An interrupted pilot is restarted from scratch, not resumed:
    Ultralytics restarts its clock on resume, which would corrupt the timing."""
    import shutil

    measured = {}
    for config_path in plan["pilot"]["configs"]:
        pilot_dir = output_root / "runs" / (run_name(load_train_config(config_path), 0) + "_pilot")
        if pilot_dir.exists() and not (pilot_dir / "train_done.json").exists():
            print(f"[restart] {pilot_dir.name} was interrupted; timing it again from scratch")
            shutil.rmtree(pilot_dir)
        run_dir = run_training(config_path, seed=0, output_root=output_root,
                               epochs=plan["pilot"]["epochs"], name_suffix="_pilot")
        measured[load_train_config(config_path)["name"]] = seconds_per_epoch(run_dir / "results.csv")
    budget = {"pilot_epochs": plan["pilot"]["epochs"], "measured_sec_per_epoch": measured,
              **project_budget(plan, measured)}
    out = report_dir(plan, output_root)
    (out / "budget.json").write_text(json.dumps(budget, indent=2))
    lines = ["| config | runs | epochs | s/epoch (measured) | projected GPU h |", "|---|---|---|---|---|"]
    for r in budget["rows"]:
        sec = "not measured" if r["measured_sec_per_epoch"] is None else f"{r['measured_sec_per_epoch']:.1f}"
        hrs = "-" if r["projected_gpu_hours"] is None else f"{r['projected_gpu_hours']:.1f}"
        lines.append(f"| {r['config']} | {r['runs']} | {r['epochs']} | {sec} | {hrs} |")
    lines.append(f"\nProjected total: {budget['projected_total_gpu_hours']:.1f} GPU h. {budget['note']}")
    lines.append("Source: runs/*_pilot/results.csv")
    (out / "budget.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return budget


# --------------------------------------------------------------------------- evaluation


def _same_evaluation(source: dict, run: dict, settings: dict) -> bool:
    return (source.get("sliced") == run["sliced"] and source.get("conf") == settings["conf"]
            and source.get("max_det") == settings["max_det"])


def evaluate_run(run: dict, images: list[Path], ground_truths: list[dict], settings: dict,
                 names: dict[int, str]) -> dict:
    """Predict on the held-out test images with best.pt, then score.

    Skipped if already done with the same settings; if the plan's evaluation
    or slicing settings changed since, the stale result is recomputed rather
    than reported under the new settings.
    """
    metrics_path = run["metrics_path"]
    if metrics_path.exists():
        existing = json.loads(metrics_path.read_text())
        if _same_evaluation(existing.get("source", {}), run, settings):
            return existing
        print(f"[re-evaluate] {metrics_path.name} in {run['run_dir'].name} was made with other settings")
    from src.inference.predict import predict_to_csv
    from src.training.train import resolve_model_class

    config = load_train_config(run["config_path"])
    model_config = load_model_config(config["model"])
    weights = run["run_dir"] / "weights" / "best.pt"
    model = resolve_model_class(model_config)(str(weights))
    imgsz = config.get("imgsz", model_config["input_size"])
    csv_path = predict_to_csv(model, images, run["predictions"], settings["conf"], settings["max_det"], imgsz,
                              run["sliced"])
    metrics = score_predictions(csv_path, ground_truths, names)
    metrics["source"] = {"predictions": str(csv_path), "weights": str(weights), "imgsz": imgsz,
                         "sliced": run["sliced"], **settings}
    metrics_path.write_text(json.dumps(metrics, indent=2))
    return metrics


def score_predictions(csv_path: Path, ground_truths: list[dict], names: dict[int, str]) -> dict:
    """AP50:95 and AP50 per class (classes with test ground truth only) plus their means."""
    detections = parse_predictions_csv(csv_path)
    result = {"per_class": {}}
    for class_id, name in names.items():
        if any(g["class_id"] == class_id for g in ground_truths):
            aps = class_ap(match_class(detections, ground_truths, class_id))
            result["per_class"][name] = {"ap50_95": float(aps.mean()), "ap50": float(aps[0])}
    result["map50_95"] = float(np.mean([v["ap50_95"] for v in result["per_class"].values()]))
    result["map50"] = float(np.mean([v["ap50"] for v in result["per_class"].values()]))
    return result


def step_train(plan: dict, output_root: Path, scratch_root: Path | None = None) -> None:
    """Train every planned run; runs marked `train: false` (owned by an earlier stage) are only checked.

    A run that raises (e.g. out of memory) does not stop the runs after it --
    on a GPU session with a time limit that would waste the rest of it. The
    failures are raised together at the end. KeyboardInterrupt (the session
    budget's stop signal) is not caught and stops training at once.
    """
    failed = []
    for run in planned_runs(plan, output_root):
        if not run["train"]:
            if not (run["run_dir"] / "train_done.json").exists():
                print(f"[missing] {run['run_dir'].name} belongs to an earlier stage and has not finished; "
                      "finish it with that stage's notebook (this plan will not train it, to avoid two "
                      "sessions writing the same run)")
            continue
        try:
            run_training(run["config_path"], run["seed"], output_root, scratch_root=scratch_root)
        except Exception as exc:  # any failure of one run; reported below, the next run still trains
            print(f"[failed] {run['run_dir'].name}: {type(exc).__name__}: {exc}", flush=True)
            failed.append(run["run_dir"].name)
    if failed:
        total = sum(1 for r in planned_runs(plan, output_root) if r["train"])
        raise RuntimeError(f"{len(failed)} of {total} runs failed: {', '.join(failed)}")


def step_evaluate(plan: dict, output_root: Path) -> None:
    images = test_images(plan, output_root)
    ground_truths = parse_ground_truth_for_images(images)
    names = class_names(plan, output_root)
    for run in evaluation_entries(plan, output_root):
        if not (run["run_dir"] / "train_done.json").exists():
            print(f"[wait] {run['run_dir'].name} has not finished training; skipped")
            continue
        metrics = evaluate_run(run, images, ground_truths, plan["evaluation"], names)
        print(f"{run['config_name']} ({run['run_dir'].name}): test mAP50-95 = {metrics['map50_95']:.4f}")


# --------------------------------------------------------------------------- summary


def mean_std(values: list[float]) -> dict:
    """Mean and sample std (ddof=1); std is None with fewer than two seeds."""
    arr = np.array(values, dtype=float)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else None, "n": len(arr)}


def _completed_by_config(plan: dict, output_root: Path) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for run in evaluation_entries(plan, output_root):
        if run["metrics_path"].exists():
            grouped.setdefault(run["config_name"], []).append(
                {**run, "metrics": json.loads(run["metrics_path"].read_text())}
            )
    return grouped


def _matches_for(run: dict, ground_truths: list[dict], names: dict[int, str]) -> dict:
    detections = parse_predictions_csv(run["predictions"])
    present = {g["class_id"] for g in ground_truths}
    return {name: match_class(detections, ground_truths, cid) for cid, name in names.items() if cid in present}


def summarize_config(runs: list[dict]) -> dict:
    """Seed statistics for one config's completed runs."""
    classes = list(runs[0]["metrics"]["per_class"])
    return {
        "seeds": [r["seed"] for r in runs],
        "map50_95": mean_std([r["metrics"]["map50_95"] for r in runs]),
        "map50": mean_std([r["metrics"]["map50"] for r in runs]),
        "per_class_ap50_95": {c: mean_std([r["metrics"]["per_class"][c]["ap50_95"] for r in runs]) for c in classes},
        "sources": [str(r["metrics_path"]) for r in runs],
    }


def _fmt(stat: dict) -> str:
    if stat["std"] is None:
        return f"{100 * stat['mean']:.1f} (1 seed)"
    return f"{100 * stat['mean']:.1f} ± {100 * stat['std']:.1f}"


def step_summarize(plan: dict, output_root: Path) -> dict:
    grouped = _completed_by_config(plan, output_root)
    if not grouped:
        raise RuntimeError("no evaluated runs yet; run the train and evaluate steps first")
    images = test_images(plan, output_root)
    ground_truths = parse_ground_truth_for_images(images)
    image_ids = list(range(1, len(images) + 1))
    boot = plan["bootstrap"]
    names = class_names(plan, output_root)
    matches = {name: [_matches_for(r, ground_truths, names) for r in runs] for name, runs in grouped.items()}

    summary = {"test_images": len(images), "configs": {}, "comparisons": []}
    for name, runs in grouped.items():
        summary["configs"][name] = {
            **summarize_config(runs),
            "bootstrap_ci95_seed_averaged": bootstrap_ap(matches[name], image_ids, boot["replicates"], boot["seed"]),
        }
    for comp in plan.get("comparisons") or []:
        a, b = comp["baseline"], comp["candidate"]
        if a in matches and b in matches:
            delta = paired_bootstrap_delta(matches[a], matches[b], image_ids, boot["replicates"], boot["seed"])
            summary["comparisons"].append({"baseline": a, "candidate": b, "delta_ap50_95": delta})

    out = report_dir(plan, output_root)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "summary.md").write_text(render_summary_md(summary))
    print(render_summary_md(summary))
    return summary


def render_summary_md(summary: dict) -> str:
    """Markdown tables: seed mean ± std, bootstrap CIs and paired deltas, all in AP percentage points."""
    classes = list(next(iter(summary["configs"].values()))["per_class_ap50_95"])
    lines = [f"Test set: {summary['test_images']} held-out images (never used for checkpoint selection).", "",
             "| config | seeds | mAP50-95 | mAP50 | " + " | ".join(classes) + " |",
             "|---|---|---|---|" + "---|" * len(classes)]
    for name, s in summary["configs"].items():
        per_class = " | ".join(_fmt(s["per_class_ap50_95"][c]) for c in classes)
        lines.append(f"| {name} | {len(s['seeds'])} | {_fmt(s['map50_95'])} | {_fmt(s['map50'])} | {per_class} |")
    lines += ["", "Values: AP (%) mean ± sample std over seeds.", "",
              "Bootstrap 95% CI of AP50-95 (%), test images resampled, seeds averaged; "
              "n = replicates in which the class was present:", "",
              "| config | mean | " + " | ".join(classes) + " |", "|---|---|" + "---|" * len(classes)]
    for name, s in summary["configs"].items():
        ci = s["bootstrap_ci95_seed_averaged"]
        cells = [f"[{100 * ci[k]['ci95'][0]:.1f}, {100 * ci[k]['ci95'][1]:.1f}] (n={ci[k]['num_replicates']})"
                 for k in ["mean", *classes]]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    for comp in summary["comparisons"]:
        lines += ["", f"Paired bootstrap: {comp['candidate']} − {comp['baseline']} (AP50-95, pp):", "",
                  "| class | observed Δ | 95% CI | P(Δ ≤ 0) | replicates |", "|---|---|---|---|---|"]
        for k, d in comp["delta_ap50_95"].items():
            lines.append(f"| {k} | {100 * d['observed']:+.2f} | [{100 * d['ci95'][0]:+.2f}, {100 * d['ci95'][1]:+.2f}] "
                         f"| {d['prob_delta_le_0']:.3f} | {d['num_replicates']} |")
    lines += ["", "Sources: " + ", ".join(src for s in summary["configs"].values() for src in s["sources"])]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- benchmark


def benchmark_targets(plan: dict, output_root: Path) -> list[dict]:
    """What to time: {label, weights, model_config, imgsz, sliced, note}.

    `configs`: the lowest-seed run (or inference variant) of each named config,
    timed with its own best.pt. `architectures`: published weights (e.g. COCO
    rtdetr-l.pt) timed for latency only -- for a model whose training is out
    of budget; the note travels with the number so it is never read as a
    trained-model result.
    """
    entries = evaluation_entries(plan, output_root)
    targets = []
    for name in plan["benchmark"].get("configs", []):
        matching = sorted((e for e in entries if e["config_name"] == name), key=lambda e: e["seed"])
        if not matching:
            raise ValueError(f"benchmark: {name!r} is not a run or inference variant of this plan")
        entry = matching[0]
        config = load_train_config(entry["config_path"])
        model_config = load_model_config(config["model"])
        targets.append({"label": name, "weights": str(entry["run_dir"] / "weights" / "best.pt"),
                        "model_config": model_config, "imgsz": config.get("imgsz", model_config["input_size"]),
                        "sliced": entry["sliced"], "note": f"trained run {entry['run_dir'].name}",
                        "run_dir": entry["run_dir"]})
    for arch in plan["benchmark"].get("architectures", []):
        model_config = load_model_config(arch["model_config"])
        targets.append({"label": arch["name"], "weights": arch["weights"], "model_config": model_config,
                        "imgsz": arch.get("imgsz", model_config["input_size"]), "sliced": None,
                        "note": "latency only: published weights, not trained on this dataset", "run_dir": None})
    return targets


def step_benchmark(plan: dict, output_root: Path) -> dict:
    """Latency/FPS on the test frames for each configured model and precision; skips untrained runs."""
    import cv2

    from src.inference.benchmark import environment, time_model
    from src.training.train import resolve_model_class

    settings = plan["benchmark"]
    paths = test_images(plan, output_root)[: settings["frames"]]
    frames = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in paths]
    unreadable = [str(p) for p, f in zip(paths, frames) if f is None]
    if unreadable:
        raise FileNotFoundError(f"cannot read {len(unreadable)} test frames, e.g. {unreadable[0]}")
    env = environment()
    if env["gpu"] is None:
        print("[warn] no GPU visible: these latencies are CPU numbers and are labelled as such")
    rows = []
    for target in benchmark_targets(plan, output_root):
        if target["run_dir"] is not None and not (target["run_dir"] / "train_done.json").exists():
            print(f"[wait] {target['run_dir'].name} has not finished training; {target['label']} not benchmarked")
            continue
        for precision in settings.get("precisions", ["fp16", "fp32"]):
            # A fresh model per precision: some Ultralytics versions keep the first call's FP16 setting.
            model = resolve_model_class(target["model_config"])(target["weights"])
            stats = time_model(model, frames, target["imgsz"], precision == "fp16", settings.get("warmup", 10),
                               target["sliced"])
            rows.append({"config": target["label"], "precision": precision, "weights": target["weights"],
                         "note": target["note"], **stats})
            print(f"{target['label']} {precision}: {stats['mean_ms']:.1f} ms/frame, {stats['fps']:.1f} FPS")
    result = {"environment": env, "frames": len(frames), "rows": rows}
    out = report_dir(plan, output_root)
    (out / "benchmark.json").write_text(json.dumps(result, indent=2))
    (out / "benchmark.md").write_text(render_benchmark_md(result))
    return result


def render_benchmark_md(result: dict) -> str:
    env = result["environment"]
    lines = [f"Hardware: {env['gpu'] or 'CPU only (' + env['cpu'] + ')'}; torch {env['torch']}, CUDA {env['cuda']}, "
             f"ultralytics {env['ultralytics']}. Batch 1, {result['frames']} test frames decoded in memory, "
             "end-to-end predict() (pre-process + forward + post-process/NMS). "
             "'actual' is the precision the predictor really ran in.", "",
             "| config | precision (actual) | imgsz | mean ms | p50 ms | p90 ms | FPS | weights |",
             "|---|---|---|---|---|---|---|---|"]
    for r in result["rows"]:
        actual = {True: "fp16", False: "fp32", None: "?"}[r.get("half_actual")]
        lines.append(f"| {r['config']} | {r['precision']} ({actual}) | {r['imgsz']} | {r['mean_ms']:.1f} "
                     f"| {r['p50_ms']:.1f} | {r['p90_ms']:.1f} | {r['fps']:.1f} | {r.get('note', '')} |")
    lines += ["", "Source: benchmark.json (same folder)"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- package


_PACKAGED_RUN_FILES = ("results.csv", "args.yaml", "train_done.json", "test_metrics.json", "test_predictions.csv",
                       "diagnostics.json", "train_data_report.json")
_PACKAGED_RUN_PATTERNS = ("test_metrics_*.json", "test_predictions_*.csv", "benchmark*.json")


def step_package(plan: dict, output_root: Path, zip_path: Path) -> Path:
    """Zip reports, split lists/report and per-run result files -- never weights or images."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(report_dir(plan, output_root).rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(output_root))
        for path in sorted(split_dir(plan, output_root).glob("*")):
            if path.suffix in (".txt", ".json", ".yaml"):
                zf.write(path, path.relative_to(output_root))
        for run_dir in sorted((output_root / "runs").glob("*")):
            files = [run_dir / name for name in _PACKAGED_RUN_FILES if (run_dir / name).exists()]
            files += sorted(f for pattern in _PACKAGED_RUN_PATTERNS for f in run_dir.glob(pattern))
            for path in files:
                zf.write(path, path.relative_to(output_root))
    print(f"Wrote {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
    return zip_path


# --------------------------------------------------------------------------- diagnose / CLI


def step_diagnose(plan: dict, output_root: Path) -> None:
    from src.experiments.diagnose import diagnose_runs, plot_figures, render_markdown

    grouped = _completed_by_config(plan, output_root)
    images = test_images(plan, output_root)
    train_list = split_dir(plan, output_root) / "train.txt"
    train_images = [Path(line) for line in train_list.read_text().splitlines() if line.strip()]
    out = report_dir(plan, output_root)
    sections = []
    for name in plan.get("diagnose") or []:
        if name not in grouped:
            print(f"[wait] {name} has no evaluated runs; skipped")
            continue
        diag = diagnose_runs([r["predictions"] for r in grouped[name]], images, train_images,
                             class_names(plan, output_root))
        (out / f"diagnostics_{name}.json").write_text(json.dumps(diag, indent=2))
        plot_figures(name, diag, out / "figures")
        sections.append(render_markdown(name, diag))
    if sections:
        (out / "diagnostics.md").write_text("\n".join(sections))
        print("\n".join(sections))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a stage's experiment plan (resumable).")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--zip", type=Path, default=None, help="Zip path for the package step.")
    parser.add_argument("--scratch-root", type=Path, default=None,
                        help="Local disk for generated training images (copy-paste); default <output-root>/scratch.")
    parser.add_argument("step", choices=[*STEPS, "all"])
    args = parser.parse_args()
    plan = load_plan(args.plan)
    steps = [s for s in STEPS if s not in OPTIONAL_STEPS] if args.step == "all" else [args.step]
    for step in steps:
        print(f"===== {step} =====")
        if step == "split":
            materialize_split(plan["split"], split_dir(plan, args.output_root))
            print((split_dir(plan, args.output_root) / "split_report.json").read_text())
        elif step == "pilot":
            step_pilot(plan, args.output_root)
        elif step == "train":
            step_train(plan, args.output_root, args.scratch_root)
        elif step == "evaluate":
            step_evaluate(plan, args.output_root)
        elif step == "summarize":
            step_summarize(plan, args.output_root)
        elif step == "diagnose":
            step_diagnose(plan, args.output_root)
        elif step == "benchmark":
            step_benchmark(plan, args.output_root)
        elif step == "package":
            step_package(plan, args.output_root, args.zip or args.output_root / f"{plan['name']}_results.zip")


if __name__ == "__main__":
    main()
