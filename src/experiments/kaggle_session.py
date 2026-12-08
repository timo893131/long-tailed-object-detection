"""Session logic for the Kaggle runner (kaggle/runner_template.py), kept here so it is unit-tested.

A stage may span several Kaggle sessions ("parts"); each part restores the
outputs of earlier parts, runs the plan's steps within a time budget and
writes a stamp. Two things must never happen on a 12-hour GPU session:

- a stale copy of a run replacing a newer one (e.g. a half-trained A0 carried
  by a parallel stage overwriting the finished A0), and
- one failing step (a crashed run, "no evaluated runs yet") skipping the
  evaluation, packaging and stamp of everything that did work.
"""

import csv
import json
import shutil
import time
from pathlib import Path

STAMP = "kaggle_stamp.json"


def run_progress(run_dir: Path) -> tuple[int, int]:
    """(finished?, epochs logged) of a run directory; higher is more advanced."""
    done = int((run_dir / "train_done.json").exists())
    results = run_dir / "results.csv"
    epochs = 0
    if results.exists():
        with results.open() as f:
            epochs = max(sum(1 for _ in csv.reader(f)) - 1, 0)
    return done, epochs


def stamp_time(source: Path) -> float:
    """When the part that produced `source` finished (0 if it never wrote a stamp)."""
    stamp = source / STAMP
    if not stamp.exists():
        return 0.0
    content = json.loads(stamp.read_text())
    return float(content.get("finished_at") or 0.0)


def restore_outputs(sources: list[Path], out: Path) -> list[str]:
    """Merge earlier parts' output trees into `out`; returns a log of what each run was taken from.

    Sources are applied oldest first. Shared files (splits, reports, derived
    lists) follow "newest part wins". A run directory is copied as a whole and
    only when it is at least as advanced as the one already restored (finished
    beats unfinished, then more epochs) -- so an older or parallel part can
    never put an earlier checkpoint over a later one. Zips and stamps are not restored.
    """
    log = []
    out.mkdir(parents=True, exist_ok=True)
    for source in sorted(sources, key=lambda s: (stamp_time(s), str(s))):
        shutil.copytree(source, out, dirs_exist_ok=True,
                        ignore=lambda d, names: [n for n in names if n.endswith(".zip") or n == STAMP
                                                 or (Path(d) == source and n == "runs")])
        for run in sorted((source / "runs").glob("*")) if (source / "runs").is_dir() else []:
            target = out / "runs" / run.name
            if target.exists() and run_progress(run) < run_progress(target):
                log.append(f"keep {run.name} {run_progress(target)} over {source} {run_progress(run)}")
                continue
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(run, target)
            log.append(f"take {run.name} {run_progress(run)} from {source}")
    stale = out / STAMP
    if stale.exists():
        stale.unlink()
    return log


def run_steps(steps: list[str], run_step, train_budget_min) -> dict:
    """Run every step even if an earlier one failed; returns {"errors", "training_finished"}.

    `run_step(step, timeout_min)` returns False if it was stopped by the
    timeout (only the train step gets one) and raises on failure.
    `train_budget_min()` is called when training starts, so time spent on
    earlier steps is accounted for.
    """
    errors, training_finished = {}, True
    for step in steps:
        timeout = train_budget_min() if step == "train" else None
        if timeout is not None and timeout <= 5:
            errors[step] = f"no time left for training ({timeout:.0f} min)"
            training_finished = False
            continue
        try:
            completed = run_step(step, timeout)
            if step == "train" and completed is False:
                training_finished = False
        except Exception as exc:  # recorded in the stamp; the remaining steps still run
            errors[step] = f"{type(exc).__name__}: {exc}"
            if step == "train":
                training_finished = False
            print(f"[step failed] {step}: {errors[step]}", flush=True)
    return {"errors": errors, "training_finished": training_finished}


def write_stamp(out: Path, info: dict) -> dict:
    """Stamp this part's output with what finished (read by the operator and by the next part)."""
    runs = sorted(p for p in (out / "runs").glob("*") if not p.name.endswith("_pilot")) \
        if (out / "runs").is_dir() else []
    stamp = {**info, "finished_at": time.time(),
             "runs_done": [r.name for r in runs if (r / "train_done.json").exists()],
             "runs_unfinished": [r.name for r in runs if not (r / "train_done.json").exists()]}
    (out / STAMP).write_text(json.dumps(stamp, indent=2))
    return stamp
