"""Push one stage (or one continuation part of it) to Kaggle as a private T4 script kernel.

    python scripts/kaggle_push.py --user <kaggle user> --competition <slug> --stage s1 [--part 2] \
        [--commit <sha>] [--inputs <user/slug> ...] [--dry-run]

Each part is one Kaggle batch session (at most 12 h). A kernel reads earlier
kernels' outputs through `kernel_sources` and restores them before it starts,
so a stage whose training does not fit one session is continued by pushing
part 2, 3, ... (each lists the earlier parts as inputs); finished runs are
skipped and a cut-off run resumes from its last.pt. Default inputs:

    s1 part 1: none          s2 part 1: s1 part 1          s3 part 1: s1 part 1, s2 part 1
    part k > 1: the default inputs of part 1 plus parts 1..k-1 of the same stage

Pass --inputs to override (e.g. when s1 needed two parts, s2 should read s1-p2).
The code is cloned at a fixed, already pushed commit; the dataset comes from the
competition mount inside the session and is never uploaded. Needs the Kaggle CLI.
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
TEMPLATE = HERE / "kaggle" / "runner_template.py"
ULTRALYTICS = "ultralytics>=8.4.175,<8.5"  # same pin as requirements.txt
BUDGET_MIN = 650   # of the 12 h session: leaves ~1 h for setup and Kaggle's own packaging
RESERVE_MIN = 45   # of the budget, kept back from training for the steps after it

STAGES = {
    "s1": {"steps": ["split", "pilot", "train", "evaluate", "summarize", "diagnose", "package"], "inputs": []},
    "s2": {"steps": ["split", "train", "evaluate", "summarize", "diagnose", "package"], "inputs": ["s1"]},
    "s3": {"steps": ["split", "train", "evaluate", "summarize", "diagnose", "benchmark", "package"],
           "inputs": ["s1", "s2"]},
}


def kernel_slug(stage: str, part: int) -> str:
    return f"ltod-{stage}-p{part}"


def default_inputs(user: str, stage: str, part: int) -> list[str]:
    """Earlier stages' first parts, then this stage's earlier parts (see module docstring)."""
    refs = [kernel_slug(s, 1) for s in STAGES[stage]["inputs"]]
    refs += [kernel_slug(stage, p) for p in range(1, part)]
    return [f"{user}/{ref}" for ref in refs]


def render_runner(stage: str, part: int, commit: str, competition: str) -> str:
    """Fill the runner template; refuses a commit that is not a full sha (the run must be reproducible)."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"commit must be a full 40-character sha, got {commit!r}")
    values = {"STAGE": stage, "PART": str(part), "STEPS": repr(STAGES[stage]["steps"]), "COMMIT": commit,
              "COMPETITION": competition, "ULTRALYTICS": ULTRALYTICS, "BUDGET_MIN": str(BUDGET_MIN),
              "RESERVE_MIN": str(RESERVE_MIN)}
    code = TEMPLATE.read_text()
    for key, value in values.items():
        code = code.replace(f"@@{key}@@", value)
    leftover = re.findall(r"@@[A-Z_]+@@", code)
    if leftover:
        raise ValueError(f"unfilled template placeholders: {sorted(set(leftover))}")
    return code


def build(user: str, stage: str, part: int, commit: str, competition: str, inputs: list[str] | None,
          out_dir: Path) -> dict:
    """Write runner.py + kernel-metadata.json into out_dir and return the metadata."""
    if part < 1:
        raise ValueError("part starts at 1")
    slug = kernel_slug(stage, part)
    (out_dir / "runner.py").write_text(render_runner(stage, part, commit, competition))
    meta = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": "runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [competition],
        "kernel_sources": default_inputs(user, stage, part) if inputs is None else inputs,
        "model_sources": [],
    }
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--user", required=True)
    parser.add_argument("--competition", required=True, help="Kaggle competition slug that holds the dataset")
    parser.add_argument("--stage", choices=sorted(STAGES), required=True)
    parser.add_argument("--part", type=int, default=1)
    parser.add_argument("--commit", help="full sha to run (default: HEAD; must already be pushed)")
    parser.add_argument("--inputs", nargs="*", help="kernel_sources override, as user/slug")
    parser.add_argument("--kaggle", default="kaggle", help="Kaggle CLI command")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    commit = args.commit or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    with tempfile.TemporaryDirectory() as tmp:
        meta = build(args.user, args.stage, args.part, commit, args.competition, args.inputs, Path(tmp))
        print(json.dumps(meta, indent=1))
        if not args.dry_run:
            subprocess.run(args.kaggle.split() + ["kernels", "push", "-p", tmp], check=True)


if __name__ == "__main__":
    sys.exit(main())
