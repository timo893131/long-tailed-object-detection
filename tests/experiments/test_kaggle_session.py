"""src.experiments.kaggle_session: restoring earlier parts and surviving failed steps."""

import json

import pytest

from src.experiments.kaggle_session import STAMP, restore_outputs, run_progress, run_steps, write_stamp


def _part(root, name, finished_at, runs, extra=None):
    part = root / name / "ltod_outputs"
    for run, (done, epochs, weight) in runs.items():
        d = part / "runs" / run
        (d / "weights").mkdir(parents=True)
        (d / "results.csv").write_text("epoch\n" + "".join(f"{i}\n" for i in range(epochs)))
        (d / "weights" / "best.pt").write_text(weight)
        if done:
            (d / "train_done.json").write_text("{}")
    for rel, text in (extra or {}).items():
        (part / rel).parent.mkdir(parents=True, exist_ok=True)
        (part / rel).write_text(text)
    if finished_at is not None:
        (part / STAMP).write_text(json.dumps({"finished_at": finished_at}))
    return part


def test_progress_orders_finished_before_epochs(tmp_path):
    a = _part(tmp_path, "a", 1, {"r": (False, 40, "x")}) / "runs" / "r"
    b = _part(tmp_path, "b", 1, {"r": (True, 10, "x")}) / "runs" / "r"
    assert run_progress(a) == (0, 40) and run_progress(b) == (1, 10)
    assert run_progress(a) < run_progress(b)


def test_a_newer_part_with_a_stale_run_never_overwrites_the_finished_run(tmp_path):
    finished = _part(tmp_path, "s1p2", 100, {"a0": (True, 60, "final")})
    parallel = _part(tmp_path, "s2p1", 200, {"a0": (False, 30, "half"), "a1": (True, 60, "a1")},
                     extra={"reports/s2/summary.json": "s2"})
    out = tmp_path / "out"
    restore_outputs([parallel, finished], out)
    assert (out / "runs" / "a0" / "weights" / "best.pt").read_text() == "final"
    assert (out / "runs" / "a0" / "train_done.json").exists()
    assert len((out / "runs" / "a0" / "results.csv").read_text().splitlines()) == 61  # not a mix of both copies
    assert (out / "runs" / "a1" / "train_done.json").exists()
    assert (out / "reports" / "s2" / "summary.json").read_text() == "s2"


def test_a_further_trained_unfinished_run_replaces_a_shorter_one(tmp_path):
    p1 = _part(tmp_path, "p1", 100, {"a0": (False, 20, "e20")})
    p2 = _part(tmp_path, "p2", 200, {"a0": (False, 45, "e45")})
    out = tmp_path / "out"
    restore_outputs([p2, p1], out)
    assert (out / "runs" / "a0" / "weights" / "best.pt").read_text() == "e45"


def test_shared_files_follow_the_newest_part_and_stamps_and_zips_are_dropped(tmp_path):
    old = _part(tmp_path, "old", 1, {}, extra={"splits/s/train.txt": "old", "s1_results.zip": "z"})
    new = _part(tmp_path, "new", 2, {}, extra={"splits/s/train.txt": "new"})
    unstamped = _part(tmp_path, "crashed", None, {}, extra={"splits/s/train.txt": "crashed"})
    out = tmp_path / "out"
    restore_outputs([new, old, unstamped], out)
    assert (out / "splits" / "s" / "train.txt").read_text() == "new"
    assert not (out / STAMP).exists() and not (out / "s1_results.zip").exists()


def test_failed_steps_are_recorded_and_later_steps_still_run():
    ran = []

    def run_step(step, timeout):
        ran.append((step, timeout))
        if step in ("train", "summarize"):
            raise RuntimeError(f"{step} broke")
        return True

    status = run_steps(["split", "train", "evaluate", "summarize", "package"], run_step, lambda: 300)
    assert [s for s, _ in ran] == ["split", "train", "evaluate", "summarize", "package"]
    assert dict(ran)["train"] == 300 and dict(ran)["evaluate"] is None
    assert set(status["errors"]) == {"train", "summarize"} and status["training_finished"] is False


def test_a_train_timeout_is_not_an_error_but_marks_training_unfinished():
    status = run_steps(["train", "package"], lambda step, t: step != "train", lambda: 100)
    assert status == {"errors": {}, "training_finished": False}


def test_no_budget_left_skips_training():
    called = []
    status = run_steps(["train", "package"], lambda step, t: called.append(step), lambda: 3)
    assert called == ["package"] and "no time left" in status["errors"]["train"]


def test_stamp_lists_done_and_unfinished_runs_and_skips_pilots(tmp_path):
    part = _part(tmp_path, "p", None, {"a0_seed0": (True, 60, "x"), "a0_seed1": (False, 5, "x"),
                                       "a0_seed0_pilot": (True, 3, "x")})
    stamp = write_stamp(part, {"stage": "s1"})
    assert stamp["runs_done"] == ["a0_seed0"] and stamp["runs_unfinished"] == ["a0_seed1"]
    assert json.loads((part / STAMP).read_text())["stage"] == "s1"


@pytest.mark.parametrize("missing", ["results.csv", "runs"])
def test_progress_and_restore_tolerate_missing_pieces(tmp_path, missing):
    part = _part(tmp_path, "p", 1, {"r": (False, 3, "x")})
    if missing == "results.csv":
        (part / "runs" / "r" / "results.csv").unlink()
        assert run_progress(part / "runs" / "r") == (0, 0)
    else:
        import shutil

        shutil.rmtree(part / "runs")
    restore_outputs([part], tmp_path / "out")
