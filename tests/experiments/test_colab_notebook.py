"""Guards against the Colab runner drifting from the code it drives."""

import json
import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO / "notebooks" / "colab_runner.ipynb"


def _code_cells():
    nb = json.loads(NOTEBOOK.read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_is_valid_json_with_code_cells():
    assert len(_code_cells()) >= 8


def test_every_referenced_plan_and_step_exists():
    from src.experiments.run_plan import STEPS

    source = "\n".join(_code_cells())
    plans = set(re.findall(r"--plan (\S+)", source))
    assert plans, "notebook should drive run_plan"
    for plan in plans:
        assert (REPO / plan).exists(), plan
        yaml.safe_load((REPO / plan).read_text())
    steps = set(re.findall(r"\} (\w+)\s*$", source, flags=re.M)) | {"evaluate", "summarize", "diagnose"}
    assert steps <= set(STEPS) | {"OUTPUT_ROOT"}


def test_package_never_includes_weights():
    from src.experiments.run_plan import _PACKAGED_RUN_FILES

    assert not any(name.endswith((".pt", ".png", ".jpg")) for name in _PACKAGED_RUN_FILES)
