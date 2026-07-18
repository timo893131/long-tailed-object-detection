# Long-Tail Loss Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement `src/losses/class_balanced.py`'s two stub functions (`class_balanced_weights`, `focal_weight`) with real logic and full pytest coverage, per `SPEC.md`.

**Architecture:** `class_balanced_weights` is a thin adapter over the already-implemented `src.data.class_stats.class_weights_from_counts` (index-ordered `Sequence[int]` in, index-ordered `list[float]` out — no formula duplication). `focal_weight` is an independent pure function.

**Tech Stack:** Python 3.9+, pytest (same as the data-layer round).

## Global Constraints

- `class_balanced_weights` must call `class_weights_from_counts` internally, not reimplement the Effective-Number-of-Samples formula (per `SPEC.md` §2.1 — DRY, and `CLAUDE.md`'s architecture rule that `losses` may import `data`).
- `focal_weight` must raise `ValueError` (message includes the offending value) for `prob` outside `[0, 1]` — do not let an out-of-range `prob` silently reach Python's `**` operator, which returns a complex number for a negative base and non-integer exponent (per `SPEC.md` §2.2).
- Every test uses synthetic values or `pytest.approx` — no dependency on `data/content/dataset/` inside the pytest suite itself (integration check against real data happens only in Task 3's manual verification step, per `SPEC.md` §3).
- Run tests with `python3 -m pytest` (not bare `pytest`) from the repo root.
- Do not implement `src/training/`, `src/inference/`, or `src/evaluation/` in this plan (per `SPEC.md` §4).

---

### Task 1: `class_balanced_weights`

**Files:**
- Create: `tests/losses/__init__.py` (empty)
- Create: `tests/losses/test_class_balanced.py`
- Modify: `src/losses/class_balanced.py`

**Interfaces:**
- Consumes: `src.data.class_stats.class_weights_from_counts(counts: dict[int, int], beta: float = 0.999) -> dict[int, float]` (already implemented).
- Produces: `class_balanced_weights(class_counts: Sequence[int], beta: float = 0.999) -> list[float]`.

- [ ] **Step 1: Create the test package directory**

```bash
mkdir -p /media/SSD2/m11102129/Long-Tailed_ObjectDetection/tests/losses
touch /media/SSD2/m11102129/Long-Tailed_ObjectDetection/tests/losses/__init__.py
```

- [ ] **Step 2: Write the failing tests**

Create `/media/SSD2/m11102129/Long-Tailed_ObjectDetection/tests/losses/test_class_balanced.py`:

```python
"""Tests for src.losses.class_balanced."""

import pytest

from src.data.class_stats import class_weights_from_counts
from src.losses.class_balanced import class_balanced_weights


class TestClassBalancedWeights:
    def test_matches_class_weights_from_counts_in_index_order(self):
        class_counts = [23275, 1345, 3363, 5348]

        result = class_balanced_weights(class_counts, beta=0.999)

        expected = class_weights_from_counts(
            {i: n for i, n in enumerate(class_counts)}, beta=0.999
        )
        assert result == [expected[0], expected[1], expected[2], expected[3]]

    def test_single_class_gives_weight_one(self):
        result = class_balanced_weights([500])

        assert result == pytest.approx([1.0])

    def test_empty_sequence_raises(self):
        with pytest.raises(ValueError):
            class_balanced_weights([])

    def test_zero_count_raises(self):
        with pytest.raises(ValueError):
            class_balanced_weights([100, 0])
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && python3 -m pytest tests/losses/test_class_balanced.py -v`
Expected: all 4 tests FAIL with `NotImplementedError`

- [ ] **Step 4: Implement `class_balanced_weights`**

Replace the body of `class_balanced_weights` in `/media/SSD2/m11102129/Long-Tailed_ObjectDetection/src/losses/class_balanced.py` (keep `focal_weight` untouched, still `NotImplementedError`), and add the import:

```python
"""Long-tail loss re-weighting strategies (class-balanced, focal).

Pluggable so a training run can switch strategies via
configs/train/*.yaml -> long_tail.strategy without touching Ultralytics'
internal loss classes directly.
"""

from typing import Sequence

from src.data.class_stats import class_weights_from_counts


def class_balanced_weights(class_counts: Sequence[int], beta: float = 0.999) -> list[float]:
    """Effective-number-of-samples re-weighting (Cui et al., CVPR 2019)."""
    counts = {class_id: n for class_id, n in enumerate(class_counts)}
    weights = class_weights_from_counts(counts, beta=beta)
    return [weights[class_id] for class_id in range(len(class_counts))]


def focal_weight(prob: float, gamma: float = 2.0) -> float:
    """Per-sample focal-loss modulating factor (1 - p)^gamma."""
    raise NotImplementedError
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && python3 -m pytest tests/losses/test_class_balanced.py -v`
Expected: 4 passed

- [ ] **Step 6: Commit**

```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection
git add tests/losses/__init__.py tests/losses/test_class_balanced.py src/losses/class_balanced.py
git commit -m "$(cat <<'EOF'
feat: implement class_balanced_weights

Thin adapter over src.data.class_stats.class_weights_from_counts that
takes/returns index-ordered sequences instead of dicts, so a training
loop can pass it straight to a loss function's weight= argument.
Reuses the already-tested Effective-Number-of-Samples formula rather
than duplicating it.
EOF
)"
```

---

### Task 2: `focal_weight`

**Files:**
- Modify: `tests/losses/test_class_balanced.py` (append a new test class)
- Modify: `src/losses/class_balanced.py`

**Interfaces:**
- Produces: `focal_weight(prob: float, gamma: float = 2.0) -> float`.

- [ ] **Step 1: Write the failing tests**

Append to `/media/SSD2/m11102129/Long-Tailed_ObjectDetection/tests/losses/test_class_balanced.py` (update the import line to include both names):

```python
from src.losses.class_balanced import class_balanced_weights, focal_weight
```

(replace the existing single-name import with the two-name import above)

```python
class TestFocalWeight:
    def test_prob_zero_gives_weight_one(self):
        assert focal_weight(0.0, gamma=2.0) == pytest.approx(1.0)

    def test_prob_one_gives_weight_zero(self):
        assert focal_weight(1.0, gamma=2.0) == pytest.approx(0.0)

    def test_gamma_zero_gives_weight_one(self):
        assert focal_weight(0.5, gamma=0.0) == pytest.approx(1.0)

    def test_higher_confidence_gives_lower_weight(self):
        assert focal_weight(0.9, gamma=2.0) < focal_weight(0.1, gamma=2.0)

    def test_prob_below_zero_raises(self):
        with pytest.raises(ValueError, match="-0.1"):
            focal_weight(-0.1, gamma=2.0)

    def test_prob_above_one_raises(self):
        with pytest.raises(ValueError, match="1.1"):
            focal_weight(1.1, gamma=2.0)
```

- [ ] **Step 2: Run tests to verify the new ones fail**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && python3 -m pytest tests/losses/test_class_balanced.py -v -k FocalWeight`
Expected: all 6 `TestFocalWeight` tests FAIL with `NotImplementedError`

- [ ] **Step 3: Implement `focal_weight`**

Replace its body in `/media/SSD2/m11102129/Long-Tailed_ObjectDetection/src/losses/class_balanced.py`:

```python
def focal_weight(prob: float, gamma: float = 2.0) -> float:
    """Per-sample focal-loss modulating factor (1 - p)^gamma."""
    if not 0.0 <= prob <= 1.0:
        raise ValueError(f"prob must be in [0, 1], got {prob}")
    return (1.0 - prob) ** gamma
```

- [ ] **Step 4: Run the full file's tests to verify everything passes**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && python3 -m pytest tests/losses/test_class_balanced.py -v`
Expected: 10 passed (4 from Task 1 + 6 new)

- [ ] **Step 5: Commit**

```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection
git add tests/losses/test_class_balanced.py src/losses/class_balanced.py
git commit -m "$(cat <<'EOF'
feat: implement focal_weight

(1 - prob)^gamma modulating factor, with an explicit ValueError for
prob outside [0, 1] -- unvalidated, Python's ** operator silently
returns a complex number for a negative base and non-integer exponent,
which would otherwise corrupt a loss computation without an error.
EOF
)"
```

---

### Task 3: Full suite run + integration sanity check against the real dataset

**Files:**
- None created or modified — this task only runs verification commands, plus committing this plan's own docs (`SPEC.md`, this plan file).

**Interfaces:**
- Consumes: `count_objects_per_class` (Task 1 of the data-layer plan) and `class_balanced_weights` (this plan's Task 1), chained together exactly as a future `src/training/train.py` would.

- [ ] **Step 1: Run the full test suite**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && python3 -m pytest tests/ -v`
Expected: 27 passed (17 from the data-layer round + 4 from Task 1 + 6 from Task 2), 0 failed

- [ ] **Step 2: Sanity-check `class_balanced_weights` against the real dataset, in class-index order**

Run:
```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && python3 -c "
from pathlib import Path
from src.data.class_stats import count_objects_per_class
from src.losses.class_balanced import class_balanced_weights

train_counts = count_objects_per_class(Path('data/content/dataset/labels/train'))
val_counts = count_objects_per_class(Path('data/content/dataset/labels/val'))
total = {c: train_counts.get(c, 0) + val_counts.get(c, 0) for c in set(train_counts) | set(val_counts)}
ordered_counts = [total[i] for i in range(4)]
print('ordered counts (car, hov, person, motorcycle):', ordered_counts)

weights = class_balanced_weights(ordered_counts, beta=0.999)
print('class_balanced_weights:', [round(w, 4) for w in weights])
"
```
Expected: `ordered counts (car, hov, person, motorcycle): [23275, 1345, 3363, 5348]`, and the weights list matches (in the same order) the `{0: 0.9106, 1: 1.2312, 2: 0.9432, 3: 0.915}` values already produced by `class_weights_from_counts` in the data-layer round's Task 5 — i.e. index 1 (hov) has the highest weight, index 0 (car) the lowest

- [ ] **Step 3: Spot-check `focal_weight` at a few representative confidences**

Run:
```bash
python3 -c "
from src.losses.class_balanced import focal_weight
for p in (0.1, 0.5, 0.9, 0.99):
    print(f'prob={p}: focal_weight={focal_weight(p, gamma=2.0):.4f}')
"
```
Expected: monotonically decreasing values as `p` increases (e.g. `prob=0.99` gives a value near 0)

- [ ] **Step 4: Commit the spec and plan docs**

```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection
git add SPEC.md docs/superpowers/plans/2026-07-18-long-tail-loss-implementation.md
git commit -m "$(cat <<'EOF'
docs: spec and plan for long-tail loss implementation

Records why class_balanced_weights delegates to class_weights_from_counts
instead of reimplementing the CB formula, and the prob-range validation
rationale for focal_weight. Supersedes the data-layer SPEC.md (preserved
in commit 2ddf0c7).
EOF
)"
```

- [ ] **Step 5: Verify the working tree is clean**

Run: `git status`
Expected: `nothing to commit, working tree clean`

- [ ] **Step 6: Report results to the user**

Summarize: full test count/pass status, the real-dataset weight values from Step 2, and the monotonicity spot-check from Step 3 — evidence for `CLAUDE.md`'s Verify step.

---

## Post-plan note

`SPEC.md` §4 explicitly excludes `src/training/`, `src/inference/`, and `src/evaluation/` from this plan, and explicitly does not wire `class_balanced_weights`/`focal_weight` into any real Ultralytics loss class. The next unit of work (the `src/training/train.py` entry point, including how to inject these weights into Ultralytics' YOLO11/RT-DETR training loop) needs its own spec/plan cycle — don't silently continue implementing further layers as a follow-on to this plan.
