"""Guards against the Colab runner drifting from the code it drives."""

import json
import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
NOTEBOOKS = sorted((REPO / "notebooks").glob("*.ipynb"))


def _code_cells(notebook):
    nb = json.loads(notebook.read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_valid_json_with_code_cells(notebook):
    assert len(_code_cells(notebook)) >= 8


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_clones_an_existing_branch_name_format(notebook):
    source = "\n".join(_code_cells(notebook))
    assert re.search(r"BRANCH = '(feature|master)[\w/.-]*'", source)


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.name)
def test_every_referenced_plan_and_step_exists(notebook):
    from src.experiments.run_plan import STEPS

    source = "\n".join(_code_cells(notebook))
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
