# Data Layer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the two `src/data/` module stubs (`class_stats.py`, `prepare_dataset.py`) with real logic and full pytest coverage, per `SPEC.md`.

**Architecture:** Four pure functions, no shared state: `count_objects_per_class` and `class_weights_from_counts` in `class_stats.py`; `validate_split` and `write_dataset_yaml` in `prepare_dataset.py`. Each is independently unit-testable with synthetic `tmp_path` fixtures — no dependency on the real dataset in tests.

**Tech Stack:** Python 3.9+ (matches the interpreter actually used to run these commands — `python3 --version` reported 3.9.23 earlier in this session), pytest, PyYAML.

## Global Constraints

- Every test uses `tmp_path` (pytest fixture) for synthetic data — do not read from or write to `data/content/dataset/` in any unit test (per `SPEC.md` §3 and §4).
- TDD discipline: write the failing test, run it and confirm the failure reason, implement the minimal code, run it and confirm it passes, then commit — for every function (per `SPEC.md` §3).
- `ValueError` messages for malformed/missing data must include the offending filename or class id — never a bare "invalid input" (per `SPEC.md` §2.1–§2.3).
- `write_dataset_yaml`'s `path:` field must be an absolute path (`dataset_root.resolve()`), and the 4 class names are hardcoded (`{0: car, 1: hov, 2: person, 3: motorcycle}`), matching the already-committed `configs/data/dataset.yaml` (per `SPEC.md` §2.4).
- Do not implement `src/losses/`, `src/training/`, `src/inference/`, or `src/evaluation/` in this plan — out of scope (per `SPEC.md` §4).
- Run tests with `python3 -m pytest` (not bare `pytest`) from the repo root, so `import src...` resolves correctly.

---

### Task 1: `count_objects_per_class`

**Files:**
- Create: `tests/__init__.py` (empty)
- Create: `tests/data/__init__.py` (empty)
- Create: `tests/data/test_class_stats.py`
- Modify: `src/data/class_stats.py`

**Interfaces:**
- Produces: `count_objects_per_class(labels_dir: Path) -> dict[int, int]`, used by Task 2's tests indirectly (via realistic count dicts) and by the Task 5 integration check.

- [ ] **Step 1: Create empty test package files**

```bash
mkdir -p /media/SSD2/m11102129/Long-Tailed_ObjectDetection/tests/data
touch /media/SSD2/m11102129/Long-Tailed_ObjectDetection/tests/__init__.py
touch /media/SSD2/m11102129/Long-Tailed_ObjectDetection/tests/data/__init__.py
```

- [ ] **Step 2: Write the failing tests**

Create `/media/SSD2/m11102129/Long-Tailed_ObjectDetection/tests/data/test_class_stats.py`:

```python
"""Tests for src.data.class_stats."""

import pytest

from src.data.class_stats import count_objects_per_class


def _write_label_file(path, lines):
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


class TestCountObjectsPerClass:
    def test_counts_across_multiple_files(self, tmp_path):
        _write_label_file(
            tmp_path / "img0001.txt",
            ["0 0.5 0.5 0.1 0.1", "1 0.2 0.2 0.05 0.05"],
        )
        _write_label_file(
            tmp_path / "img0002.txt",
            ["0 0.3 0.3 0.1 0.1", "0 0.4 0.4 0.1 0.1", "3 0.6 0.6 0.2 0.2"],
        )

        counts = count_objects_per_class(tmp_path)

        assert counts == {0: 3, 1: 1, 3: 1}

    def test_empty_file_contributes_nothing(self, tmp_path):
        _write_label_file(tmp_path / "img0001.txt", ["0 0.5 0.5 0.1 0.1"])
        _write_label_file(tmp_path / "img0002.txt", [])

        counts = count_objects_per_class(tmp_path)

        assert counts == {0: 1}

    def test_no_label_files_returns_empty_dict(self, tmp_path):
        assert count_objects_per_class(tmp_path) == {}

    def test_nonexistent_dir_returns_empty_dict(self, tmp_path):
        assert count_objects_per_class(tmp_path / "does_not_exist") == {}

    def test_wrong_field_count_raises(self, tmp_path):
        _write_label_file(tmp_path / "bad.txt", ["0 0.5 0.5 0.1"])

        with pytest.raises(ValueError, match="bad.txt"):
            count_objects_per_class(tmp_path)

    def test_non_integer_class_id_raises(self, tmp_path):
        _write_label_file(tmp_path / "bad.txt", ["car 0.5 0.5 0.1 0.1"])

        with pytest.raises(ValueError, match="bad.txt"):
            count_objects_per_class(tmp_path)
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && python3 -m pytest tests/data/test_class_stats.py -v`
Expected: all 6 tests FAIL with `NotImplementedError` (the current stub body)

- [ ] **Step 4: Implement `count_objects_per_class`**

Replace the body of `count_objects_per_class` in `/media/SSD2/m11102129/Long-Tailed_ObjectDetection/src/data/class_stats.py` (keep `class_weights_from_counts` untouched, still `NotImplementedError`):

```python
"""Per-class object count / imbalance-ratio statistics for the dataset.

Long-tail severity (car:hov ~= 17.3:1) is measured here so training configs
(see configs/train/longtail_lossreweight.yaml) can derive re-weighting
coefficients from real data rather than hardcoded guesses.
"""

from pathlib import Path


def count_objects_per_class(labels_dir: Path) -> dict[int, int]:
    """Count objects per class id across all YOLO-format .txt label files in labels_dir."""
    counts: dict[int, int] = {}
    if not labels_dir.is_dir():
        return counts

    for label_file in sorted(labels_dir.glob("*.txt")):
        for line_no, line in enumerate(label_file.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(
                    f"{label_file}: line {line_no} has {len(fields)} fields, expected 5: {line!r}"
                )
            try:
                class_id = int(fields[0])
            except ValueError as exc:
                raise ValueError(
                    f"{label_file}: line {line_no} has a non-integer class id: {line!r}"
                ) from exc
            counts[class_id] = counts.get(class_id, 0) + 1

    return counts


def class_weights_from_counts(counts: dict[int, int], beta: float = 0.999) -> dict[int, float]:
    """Derive class-balanced re-weighting coefficients (Cui et al., 2019) from raw counts."""
    raise NotImplementedError
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && python3 -m pytest tests/data/test_class_stats.py -v`
Expected: 6 passed

- [ ] **Step 6: Commit**

```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection
git add tests/__init__.py tests/data/__init__.py tests/data/test_class_stats.py src/data/class_stats.py
git commit -m "$(cat <<'EOF'
feat: implement count_objects_per_class

First real logic in src/data/ — tallies per-class object counts from
YOLO-format label files, the input the class-balanced loss weighting
(next task) and long-tail reporting will run on.
EOF
)"
```

---

### Task 2: `class_weights_from_counts`

**Files:**
- Modify: `tests/data/test_class_stats.py` (append a new test class)
- Modify: `src/data/class_stats.py`

**Interfaces:**
- Consumes: nothing from Task 1 directly (takes a `dict[int, int]` counts argument, doesn't call `count_objects_per_class` itself).
- Produces: `class_weights_from_counts(counts: dict[int, int], beta: float = 0.999) -> dict[int, float]`, which `src/losses/class_balanced.py` (future work, out of scope here) will consume.

- [ ] **Step 1: Write the failing tests**

Append to `/media/SSD2/m11102129/Long-Tailed_ObjectDetection/tests/data/test_class_stats.py` (add this import to the top alongside the existing one, and add the new class at the end of the file):

```python
import pytest

from src.data.class_stats import class_weights_from_counts, count_objects_per_class
```

(replace the existing `from src.data.class_stats import count_objects_per_class` line with the two-name import above)

```python
class TestClassWeightsFromCounts:
    def test_rare_class_gets_higher_weight(self):
        weights = class_weights_from_counts({0: 20000, 1: 1000}, beta=0.999)

        assert weights[1] > weights[0]

    def test_uniform_counts_gives_equal_weights(self):
        weights = class_weights_from_counts({0: 500, 1: 500, 2: 500}, beta=0.999)

        for w in weights.values():
            assert w == pytest.approx(1.0, rel=1e-6)

    def test_weights_average_to_one(self):
        weights = class_weights_from_counts(
            {0: 23275, 1: 1345, 2: 3363, 3: 5348}, beta=0.999
        )

        assert sum(weights.values()) / len(weights) == pytest.approx(1.0, rel=1e-6)

    def test_empty_counts_raises(self):
        with pytest.raises(ValueError):
            class_weights_from_counts({})

    def test_zero_count_class_raises(self):
        with pytest.raises(ValueError, match="1"):
            class_weights_from_counts({0: 100, 1: 0})
```

- [ ] **Step 2: Run tests to verify the new ones fail**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && python3 -m pytest tests/data/test_class_stats.py -v -k ClassWeights`
Expected: all 5 `TestClassWeightsFromCounts` tests FAIL with `NotImplementedError`

- [ ] **Step 3: Implement `class_weights_from_counts`**

Replace its body in `/media/SSD2/m11102129/Long-Tailed_ObjectDetection/src/data/class_stats.py`:

```python
def class_weights_from_counts(counts: dict[int, int], beta: float = 0.999) -> dict[int, float]:
    """Derive class-balanced re-weighting coefficients (Cui et al., 2019) from raw counts."""
    if not counts:
        raise ValueError("counts is empty; cannot compute class weights")

    zero_count_classes = sorted(c for c, n in counts.items() if n <= 0)
    if zero_count_classes:
        raise ValueError(
            f"class(es) {zero_count_classes} have a non-positive count; "
            "class-balanced weights are undefined for unobserved classes"
        )

    raw_weights = {
        class_id: (1.0 - beta) / (1.0 - beta**n) for class_id, n in counts.items()
    }
    mean_raw_weight = sum(raw_weights.values()) / len(raw_weights)
    return {class_id: w / mean_raw_weight for class_id, w in raw_weights.items()}
```

- [ ] **Step 4: Run the full file's tests to verify everything passes**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && python3 -m pytest tests/data/test_class_stats.py -v`
Expected: 11 passed (6 from Task 1 + 5 new)

- [ ] **Step 5: Commit**

```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection
git add tests/data/test_class_stats.py src/data/class_stats.py
git commit -m "$(cat <<'EOF'
feat: implement class_weights_from_counts

Effective-Number-of-Samples re-weighting (Cui et al., CVPR 2019),
normalized so weights average to 1.0. Rejects empty/zero-count inputs
instead of silently producing inf/nan, since a class-balanced weight is
mathematically undefined without observed samples.
EOF
)"
```

---

### Task 3: `validate_split`

**Files:**
- Create: `tests/data/test_prepare_dataset.py`
- Modify: `src/data/prepare_dataset.py`

**Interfaces:**
- Produces: `validate_split(images_dir: Path, labels_dir: Path) -> None`, used by Task 5's integration check against the real dataset.

- [ ] **Step 1: Write the failing tests**

Create `/media/SSD2/m11102129/Long-Tailed_ObjectDetection/tests/data/test_prepare_dataset.py`:

```python
"""Tests for src.data.prepare_dataset."""

import pytest

from src.data.prepare_dataset import validate_split


class TestValidateSplit:
    def test_matched_split_passes(self, tmp_path):
        images_dir = tmp_path / "images"
        labels_dir = tmp_path / "labels"
        images_dir.mkdir()
        labels_dir.mkdir()
        (images_dir / "img0001.png").write_bytes(b"")
        (labels_dir / "img0001.txt").write_text("0 0.5 0.5 0.1 0.1\n")

        validate_split(images_dir, labels_dir)  # must not raise

    def test_empty_label_file_is_valid(self, tmp_path):
        images_dir = tmp_path / "images"
        labels_dir = tmp_path / "labels"
        images_dir.mkdir()
        labels_dir.mkdir()
        (images_dir / "img0001.png").write_bytes(b"")
        (labels_dir / "img0001.txt").write_text("")

        validate_split(images_dir, labels_dir)  # must not raise

    def test_missing_label_raises(self, tmp_path):
        images_dir = tmp_path / "images"
        labels_dir = tmp_path / "labels"
        images_dir.mkdir()
        labels_dir.mkdir()
        (images_dir / "img0001.png").write_bytes(b"")

        with pytest.raises(ValueError, match="img0001"):
            validate_split(images_dir, labels_dir)

    def test_missing_image_raises(self, tmp_path):
        images_dir = tmp_path / "images"
        labels_dir = tmp_path / "labels"
        images_dir.mkdir()
        labels_dir.mkdir()
        (labels_dir / "img0001.txt").write_text("0 0.5 0.5 0.1 0.1\n")

        with pytest.raises(ValueError, match="img0001"):
            validate_split(images_dir, labels_dir)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && python3 -m pytest tests/data/test_prepare_dataset.py -v`
Expected: all 4 tests FAIL with `NotImplementedError`

- [ ] **Step 3: Implement `validate_split`**

Replace the body of `validate_split` in `/media/SSD2/m11102129/Long-Tailed_ObjectDetection/src/data/prepare_dataset.py` (keep `write_dataset_yaml` untouched, still `NotImplementedError`):

```python
"""Validate the train/val split and materialize the Ultralytics dataset YAML.

Checks that every images/{split}/*.png has a matching labels/{split}/*.txt
(or is legitimately empty), then writes out a resolved dataset.yaml that
Ultralytics' train()/val() calls can consume via `data=`.
"""

from pathlib import Path


def validate_split(images_dir: Path, labels_dir: Path) -> None:
    """Raise if any image is missing its label file or vice versa."""
    image_stems = {p.stem for p in images_dir.glob("*.png")}
    label_stems = {p.stem for p in labels_dir.glob("*.txt")}

    missing_labels = sorted(image_stems - label_stems)
    missing_images = sorted(label_stems - image_stems)

    if missing_labels or missing_images:
        parts = []
        if missing_labels:
            parts.append(
                f"{len(missing_labels)} image(s) missing a label file "
                f"(e.g. {missing_labels[:10]})"
            )
        if missing_images:
            parts.append(
                f"{len(missing_images)} label file(s) missing an image "
                f"(e.g. {missing_images[:10]})"
            )
        raise ValueError("; ".join(parts))


def write_dataset_yaml(dataset_root: Path, output_path: Path) -> Path:
    """Write an Ultralytics-format dataset YAML pointing at dataset_root, return its path."""
    raise NotImplementedError
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && python3 -m pytest tests/data/test_prepare_dataset.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection
git add tests/data/test_prepare_dataset.py src/data/prepare_dataset.py
git commit -m "$(cat <<'EOF'
feat: implement validate_split

Bidirectional image<->label filename check with a descriptive ValueError
(names, not just a count) so a broken split is easy to fix by hand.
Empty label files (0-object images) are explicitly valid, matching the
2 empty label files present in the real train split.
EOF
)"
```

---

### Task 4: `write_dataset_yaml`

**Files:**
- Modify: `tests/data/test_prepare_dataset.py` (append a new test class)
- Modify: `src/data/prepare_dataset.py`

**Interfaces:**
- Produces: `write_dataset_yaml(dataset_root: Path, output_path: Path) -> Path`, used by Task 5's integration check.

- [ ] **Step 1: Write the failing tests**

Append to `/media/SSD2/m11102129/Long-Tailed_ObjectDetection/tests/data/test_prepare_dataset.py` (add `import yaml` at the top and update the `from src.data.prepare_dataset import ...` line to include both names):

```python
import yaml

from src.data.prepare_dataset import validate_split, write_dataset_yaml
```

(replace the existing single-name import with the two-name import above)

```python
class TestWriteDatasetYaml:
    def test_writes_expected_structure(self, tmp_path):
        dataset_root = tmp_path / "dataset"
        dataset_root.mkdir()
        output_path = tmp_path / "generated" / "dataset.yaml"

        result = write_dataset_yaml(dataset_root, output_path)

        assert result == output_path
        assert output_path.exists()
        content = yaml.safe_load(output_path.read_text())
        assert content["path"] == str(dataset_root.resolve())
        assert content["train"] == "images/train"
        assert content["val"] == "images/val"
        assert content["names"] == {0: "car", 1: "hov", 2: "person", 3: "motorcycle"}

    def test_creates_missing_parent_directory(self, tmp_path):
        dataset_root = tmp_path / "dataset"
        dataset_root.mkdir()
        output_path = tmp_path / "nested" / "dir" / "dataset.yaml"

        write_dataset_yaml(dataset_root, output_path)

        assert output_path.exists()
```

- [ ] **Step 2: Run tests to verify the new ones fail**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && python3 -m pytest tests/data/test_prepare_dataset.py -v -k WriteDatasetYaml`
Expected: both `TestWriteDatasetYaml` tests FAIL with `NotImplementedError`

- [ ] **Step 3: Implement `write_dataset_yaml`**

In `/media/SSD2/m11102129/Long-Tailed_ObjectDetection/src/data/prepare_dataset.py`, add `import yaml` to the imports and a module-level constant, then replace `write_dataset_yaml`'s body:

```python
"""Validate the train/val split and materialize the Ultralytics dataset YAML.

Checks that every images/{split}/*.png has a matching labels/{split}/*.txt
(or is legitimately empty), then writes out a resolved dataset.yaml that
Ultralytics' train()/val() calls can consume via `data=`.
"""

from pathlib import Path

import yaml

_CLASS_NAMES = {0: "car", 1: "hov", 2: "person", 3: "motorcycle"}


def validate_split(images_dir: Path, labels_dir: Path) -> None:
    """Raise if any image is missing its label file or vice versa."""
    image_stems = {p.stem for p in images_dir.glob("*.png")}
    label_stems = {p.stem for p in labels_dir.glob("*.txt")}

    missing_labels = sorted(image_stems - label_stems)
    missing_images = sorted(label_stems - image_stems)

    if missing_labels or missing_images:
        parts = []
        if missing_labels:
            parts.append(
                f"{len(missing_labels)} image(s) missing a label file "
                f"(e.g. {missing_labels[:10]})"
            )
        if missing_images:
            parts.append(
                f"{len(missing_images)} label file(s) missing an image "
                f"(e.g. {missing_images[:10]})"
            )
        raise ValueError("; ".join(parts))


def write_dataset_yaml(dataset_root: Path, output_path: Path) -> Path:
    """Write an Ultralytics-format dataset YAML pointing at dataset_root, return its path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = {
        "path": str(dataset_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": _CLASS_NAMES,
    }
    with output_path.open("w") as f:
        yaml.safe_dump(content, f, sort_keys=False, allow_unicode=True)
    return output_path
```

- [ ] **Step 4: Run the full file's tests to verify everything passes**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && python3 -m pytest tests/data/test_prepare_dataset.py -v`
Expected: 6 passed (4 from Task 3 + 2 new)

- [ ] **Step 5: Commit**

```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection
git add tests/data/test_prepare_dataset.py src/data/prepare_dataset.py
git commit -m "$(cat <<'EOF'
feat: implement write_dataset_yaml

Materializes an Ultralytics-format dataset.yaml with an absolute `path`
(avoids relative-path resolution breaking when Ultralytics is invoked
from a different working directory) and the project's fixed 4 class
names, matching the hand-authored configs/data/dataset.yaml.
EOF
)"
```

---

### Task 5: Full suite run + integration sanity check against the real dataset

**Files:**
- None created or modified — this task only runs verification commands. No commit (nothing new to stage).

**Interfaces:**
- Consumes: all four functions from Tasks 1–4, exercised against `data/content/dataset/` (the real, already-committed-as-ignored dataset) instead of synthetic `tmp_path` fixtures.

- [ ] **Step 1: Run the full test suite**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && python3 -m pytest tests/ -v`
Expected: 17 passed (6 from Task 1 + 5 from Task 2 + 4 from Task 3 + 2 from Task 4), 0 failed

- [ ] **Step 2: Sanity-check `count_objects_per_class` against the real dataset**

Run:
```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && python3 -c "
from pathlib import Path
from src.data.class_stats import count_objects_per_class, class_weights_from_counts

train_counts = count_objects_per_class(Path('data/content/dataset/labels/train'))
val_counts = count_objects_per_class(Path('data/content/dataset/labels/val'))
total = {c: train_counts.get(c, 0) + val_counts.get(c, 0) for c in set(train_counts) | set(val_counts)}
print('total counts:', total)

weights = class_weights_from_counts(total, beta=0.999)
print('class-balanced weights:', weights)
"
```
Expected: `total counts: {0: 23275, 1: 1345, 2: 3363, 3: 5348}` (matches `SPEC.md` §1 and the counts already recorded in `CLAUDE.md`'s gotchas section), and `weights` shows class `1` (hov, the rarest) with the highest weight, class `0` (car, the most common) with the lowest

- [ ] **Step 3: Sanity-check `validate_split` against the real dataset**

Run:
```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && python3 -c "
from pathlib import Path
from src.data.prepare_dataset import validate_split

validate_split(Path('data/content/dataset/images/train'), Path('data/content/dataset/labels/train'))
validate_split(Path('data/content/dataset/images/val'), Path('data/content/dataset/labels/val'))
print('train and val splits are valid')
"
```
Expected: `train and val splits are valid` with no traceback

- [ ] **Step 4: Report results to the user**

Summarize: full test count/pass status, the real-dataset counts/weights from Step 2, and confirmation from Step 3 — this is the evidence `CLAUDE.md`'s Verify step requires before the work can be considered done.

---

## Post-plan note

`SPEC.md` §4 explicitly excludes `src/losses/`, `src/training/`, `src/inference/`, and `src/evaluation/` from this plan. The next unit of work (long-tail loss re-weighting in `src/losses/class_balanced.py`) needs its own spec/plan cycle — don't silently continue implementing further layers as a follow-on to this plan.
