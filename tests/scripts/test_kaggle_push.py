"""scripts/kaggle_push.py: kernel metadata, input chaining and the rendered runner."""

import ast
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("kaggle_push", ROOT / "scripts" / "kaggle_push.py")
kaggle_push = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kaggle_push)

SHA = "0123456789abcdef0123456789abcdef01234567"


def test_metadata_is_a_private_t4_script_kernel_with_no_data_sources(tmp_path):
    meta = kaggle_push.build("someone", "s1", 1, SHA, None, tmp_path)
    assert meta["id"] == "someone/ltod-s1-p1"
    assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4" and meta["kernel_type"] == "script"
    assert meta["competition_sources"] == [] and meta["dataset_sources"] == []  # data is downloaded in-session
    assert meta["kernel_sources"] == []
    assert json.loads((tmp_path / "kernel-metadata.json").read_text()) == meta
    assert (tmp_path / meta["code_file"]).exists()


@pytest.mark.parametrize("stage, part, expected", [
    ("s1", 1, []),
    ("s1", 3, ["u/ltod-s1-p1", "u/ltod-s1-p2"]),
    ("s2", 1, ["u/ltod-s1-p1"]),
    ("s2", 2, ["u/ltod-s1-p1", "u/ltod-s2-p1"]),
    ("s3", 1, ["u/ltod-s1-p1", "u/ltod-s2-p1"]),
])
def test_default_inputs_chain_earlier_stages_and_parts(stage, part, expected):
    assert kaggle_push.default_inputs("u", stage, part) == expected


def test_explicit_inputs_override_the_default(tmp_path):
    meta = kaggle_push.build("u", "s2", 1, SHA, ["u/ltod-s1-p2"], tmp_path)
    assert meta["kernel_sources"] == ["u/ltod-s1-p2"]


def test_runner_is_valid_python_with_every_placeholder_filled():
    code = kaggle_push.render_runner("s2", 2, SHA)
    ast.parse(code)
    assert "@@" not in code
    assert f'COMMIT = "{SHA}"' in code and "PART = 2" in code
    assert 'PLAN = "configs/experiments/s2.yaml"' in code
    assert repr(kaggle_push.STAGES["s2"]["steps"]) in code


@pytest.mark.parametrize("commit", ["HEAD", "0123abc", SHA.upper(), SHA + "0"])
def test_runner_refuses_anything_but_a_full_sha(commit):
    with pytest.raises(ValueError, match="sha"):
        kaggle_push.render_runner("s1", 1, commit)


def test_part_must_start_at_one(tmp_path):
    with pytest.raises(ValueError, match="part"):
        kaggle_push.build("u", "s1", 0, SHA, None, tmp_path)


def test_every_stage_runs_steps_run_plan_knows_and_has_a_plan_file():
    from src.experiments.run_plan import STEPS

    for stage, spec in kaggle_push.STAGES.items():
        assert set(spec["steps"]) <= set(STEPS)
        assert spec["steps"][-1] == "package"
        assert (ROOT / "configs" / "experiments" / f"{stage}.yaml").exists()


def test_kaggle_pins_one_exact_ultralytics_release_inside_the_requirements_range():
    requirements = (ROOT / "requirements.txt").read_text().splitlines()
    spec = next(line.split("#")[0].strip() for line in requirements if line.startswith("ultralytics"))
    assert spec == "ultralytics>=8.4.175,<8.5"
    name, version = kaggle_push.ULTRALYTICS.split("==")
    major, minor, patch = (int(x) for x in version.split("."))
    assert name == "ultralytics" and (major, minor) == (8, 4) and patch >= 175


def test_runner_downloads_the_dataset_instead_of_reading_kaggle_inputs():
    code = kaggle_push.render_runner("s1", 1, SHA)
    assert "src.data.download_visdrone" in code and "data/visdrone" in code
