# Training Entry Point (YOLO11 + class_balanced) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement `src/training/train.py` end-to-end for the single combination YOLO11 + class-balanced loss re-weighting, per `SPEC.md`, and prove it actually trains via a manual dry-run against the real dataset.

**Architecture:** Five small, independently-testable config/plumbing functions (`load_train_config`, `resolve_dataset_root`, `load_model_config`, `resolve_weights`, `build_long_tail_trainer`) feeding a `main()` that wires them into a real `ultralytics.YOLO(...).train(...)` call. `build_long_tail_trainer` returns a `DetectionTrainer` subclass that overrides the verified `compute_class_weights` hook to delegate to the already-implemented `class_balanced_weights`.

**Tech Stack:** Python 3.10 (the `ltod` conda env — this round's code imports `ultralytics`, which is NOT installed in the `clip_env` interpreter used for prior rounds), pytest, PyYAML, `ultralytics==8.4.100`, `torch==2.13.0+cu130`.

## Global Constraints

- Run all commands in this plan with `/home/m11102129/.conda/envs/ltod/bin/python3`, not the bare `python3` used in prior rounds (that resolves to `clip_env`, which has no `ultralytics`).
- Only implement the YOLO11 + class_balanced combination. Do not touch RT-DETR or focal loss (per `SPEC.md` §5).
- `build_long_tail_trainer`'s `compute_class_weights` override must delegate to `src.losses.class_balanced.class_balanced_weights` — do not reimplement the Effective-Number-of-Samples formula (per `SPEC.md` §3.5).
- When the long-tail path is active, `cls_pw` must be set to a nonzero value (e.g. `1.0`) when calling `.train()`, or Ultralytics' built-in `set_class_weights()` early-returns and our override never runs — this is a verified real gotcha in the installed source, not a hypothetical (per `SPEC.md` §1, `engine/trainer.py`'s `set_class_weights`).
- Do not write a pytest test for `main()`'s actual Ultralytics training call — verify it via a real dry-run instead (per `SPEC.md` §4).
- Do not modify the committed `configs/train/baseline.yaml` or `configs/train/longtail_lossreweight.yaml` — dry-run configs with a reduced epoch count go in the scratchpad directory, not the repo.

---

### Task 1: Config-loading functions (`load_train_config`, `resolve_dataset_root`, `load_model_config`, `resolve_weights`)

**Files:**
- Create: `tests/training/__init__.py` (empty)
- Create: `tests/training/test_train.py`
- Modify: `src/training/train.py`

**Interfaces:**
- Produces: `load_train_config(train_config_path: Path) -> dict`, `resolve_dataset_root(dataset_config_path: Path) -> Path`, `load_model_config(model_config_path: Path) -> dict`, `resolve_weights(model_config: dict) -> str` — all consumed by Task 3's `main()`.

- [ ] **Step 1: Create the test package directory**

```bash
mkdir -p /media/SSD2/m11102129/Long-Tailed_ObjectDetection/tests/training
touch /media/SSD2/m11102129/Long-Tailed_ObjectDetection/tests/training/__init__.py
```

- [ ] **Step 2: Write the failing tests**

Create `/media/SSD2/m11102129/Long-Tailed_ObjectDetection/tests/training/test_train.py`:

```python
"""Tests for src.training.train."""

import numpy as np
import pytest
import yaml

from src.losses.class_balanced import class_balanced_weights
from src.training.train import (
    load_model_config,
    load_train_config,
    resolve_dataset_root,
    resolve_weights,
)


def _write_yaml(path, content):
    path.write_text(yaml.safe_dump(content))


class TestLoadTrainConfig:
    def test_resolves_data_and_model_to_absolute_paths(self, tmp_path):
        configs_dir = tmp_path / "configs"
        train_dir = configs_dir / "train"
        train_dir.mkdir(parents=True)
        (configs_dir / "data").mkdir()
        (configs_dir / "models").mkdir()

        train_config_path = train_dir / "baseline.yaml"
        _write_yaml(
            train_config_path,
            {
                "name": "baseline",
                "data": "../data/dataset.yaml",
                "model": "../models/yolo11.yaml",
                "epochs": 100,
                "batch": 16,
                "long_tail": {"enabled": False},
            },
        )

        config = load_train_config(train_config_path)

        assert config["data"] == (configs_dir / "data" / "dataset.yaml").resolve()
        assert config["model"] == (configs_dir / "models" / "yolo11.yaml").resolve()
        assert config["epochs"] == 100
        assert config["batch"] == 16
        assert config["long_tail"] == {"enabled": False}


class TestResolveDatasetRoot:
    def test_resolves_relative_path_field(self, tmp_path):
        data_dir = tmp_path / "configs" / "data"
        data_dir.mkdir(parents=True)
        dataset_config_path = data_dir / "dataset.yaml"
        _write_yaml(dataset_config_path, {"path": "../../data/content/dataset"})

        result = resolve_dataset_root(dataset_config_path)

        assert result == (data_dir / "../../data/content/dataset").resolve()


class TestLoadModelConfig:
    def test_reads_yaml_contents(self, tmp_path):
        model_config_path = tmp_path / "yolo11.yaml"
        _write_yaml(
            model_config_path,
            {
                "family": "yolo11",
                "scale": "n",
                "pretrained": True,
                "weights_pretrained": "yolo11n.pt",
                "weights_scratch": "yolo11n.yaml",
                "input_size": 960,
            },
        )

        result = load_model_config(model_config_path)

        assert result["family"] == "yolo11"
        assert result["input_size"] == 960


class TestResolveWeights:
    def test_pretrained_true_returns_pretrained_weights(self):
        model_config = {
            "pretrained": True,
            "weights_pretrained": "yolo11n.pt",
            "weights_scratch": "yolo11n.yaml",
        }

        assert resolve_weights(model_config) == "yolo11n.pt"

    def test_pretrained_false_returns_scratch_weights(self):
        model_config = {
            "pretrained": False,
            "weights_pretrained": "yolo11n.pt",
            "weights_scratch": "yolo11n.yaml",
        }

        assert resolve_weights(model_config) == "yolo11n.yaml"
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && /home/m11102129/.conda/envs/ltod/bin/python3 -m pytest tests/training/test_train.py -v`
Expected: collection error or `NotImplementedError` failures (the current stub only has `parse_args`/`main`)

- [ ] **Step 4: Implement the four functions**

Replace the full content of `/media/SSD2/m11102129/Long-Tailed_ObjectDetection/src/training/train.py`:

```python
"""Training CLI entry point.

Usage:
    python -m src.training.train --config configs/train/baseline.yaml
    python -m src.training.train --config configs/train/longtail_lossreweight.yaml
"""

import argparse
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a detector on the long-tailed drone dataset.")
    parser.add_argument("--config", type=Path, required=True, help="Path to a configs/train/*.yaml file.")
    return parser.parse_args()


def load_train_config(train_config_path: Path) -> dict:
    """Load a configs/train/*.yaml, resolving its data/model fields to absolute paths."""
    config = yaml.safe_load(train_config_path.read_text())
    base = train_config_path.parent
    config["data"] = (base / config["data"]).resolve()
    config["model"] = (base / config["model"]).resolve()
    return config


def resolve_dataset_root(dataset_config_path: Path) -> Path:
    """Read configs/data/dataset.yaml and resolve its `path:` field to an absolute directory."""
    dataset_config = yaml.safe_load(dataset_config_path.read_text())
    return (dataset_config_path.parent / dataset_config["path"]).resolve()


def load_model_config(model_config_path: Path) -> dict:
    """Load a configs/models/*.yaml file."""
    return yaml.safe_load(model_config_path.read_text())


def resolve_weights(model_config: dict) -> str:
    """Return the Ultralytics weights identifier to pass to YOLO(...), based on model_config['pretrained']."""
    if model_config["pretrained"]:
        return model_config["weights_pretrained"]
    return model_config["weights_scratch"]


def main() -> None:
    args = parse_args()
    config = load_train_config(args.config)
    raise NotImplementedError(f"Trainer wiring not implemented yet (config={args.config}).")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && /home/m11102129/.conda/envs/ltod/bin/python3 -m pytest tests/training/test_train.py -v`
Expected: 5 passed

- [ ] **Step 6: Commit**

```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection
git add tests/training/__init__.py tests/training/test_train.py src/training/train.py
git commit -m "$(cat <<'EOF'
feat: implement train.py config-loading functions

load_train_config/resolve_dataset_root/load_model_config/resolve_weights
turn the configs/{train,data,models}/*.yaml files into the absolute
paths and values main() needs to construct a real Ultralytics YOLO()
call. main() itself still raises NotImplementedError pending the
long-tail trainer wiring (next commit).
EOF
)"
```

---

### Task 2: `build_long_tail_trainer`

**Files:**
- Modify: `tests/training/test_train.py` (append a new test class)
- Modify: `src/training/train.py`

**Interfaces:**
- Consumes: `src.losses.class_balanced.class_balanced_weights` (already implemented), `ultralytics.models.yolo.detect.DetectionTrainer` (verified override point: `compute_class_weights(self, class_counts)`).
- Produces: `build_long_tail_trainer(beta: float) -> type`, consumed by Task 3's `main()`.

- [ ] **Step 1: Write the failing tests**

Append to `/media/SSD2/m11102129/Long-Tailed_ObjectDetection/tests/training/test_train.py` (update the import to add `build_long_tail_trainer`):

```python
from src.training.train import (
    build_long_tail_trainer,
    load_model_config,
    load_train_config,
    resolve_dataset_root,
    resolve_weights,
)
```

(replace the existing 4-name import with the 5-name import above)

```python
class TestBuildLongTailTrainer:
    def test_returns_detection_trainer_subclass(self):
        from ultralytics.models.yolo.detect import DetectionTrainer

        trainer_cls = build_long_tail_trainer(beta=0.999)

        assert issubclass(trainer_cls, DetectionTrainer)

    def test_compute_class_weights_matches_class_balanced_weights(self):
        trainer_cls = build_long_tail_trainer(beta=0.999)
        class_counts = np.array([23275.0, 1345.0, 3363.0, 5348.0], dtype=np.float32)

        result = trainer_cls.compute_class_weights(None, class_counts)

        expected = class_balanced_weights([23275, 1345, 3363, 5348], beta=0.999)
        np.testing.assert_allclose(result, expected, rtol=1e-6)
```

- [ ] **Step 2: Run tests to verify the new ones fail**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && /home/m11102129/.conda/envs/ltod/bin/python3 -m pytest tests/training/test_train.py -v -k BuildLongTailTrainer`
Expected: both tests FAIL with `ImportError`/`AttributeError` (`build_long_tail_trainer` doesn't exist yet)

- [ ] **Step 3: Implement `build_long_tail_trainer`**

In `/media/SSD2/m11102129/Long-Tailed_ObjectDetection/src/training/train.py`, add the imports and the new function (insert after `resolve_weights`, before `main`):

```python
import numpy as np
from ultralytics.models.yolo.detect import DetectionTrainer

from src.losses.class_balanced import class_balanced_weights
```

(add these to the existing `import argparse` / `from pathlib import Path` / `import yaml` block at the top)

```python
def build_long_tail_trainer(beta: float) -> type:
    """Return a DetectionTrainer subclass whose compute_class_weights uses class_balanced_weights(beta=beta)."""

    class LongTailDetectionTrainer(DetectionTrainer):
        def compute_class_weights(self, class_counts):
            """Class-balanced (Cui et al., 2019) weights, overriding the built-in inverse-frequency formula."""
            counts = [int(round(n)) for n in class_counts]
            weights = class_balanced_weights(counts, beta=beta)
            return np.array(weights, dtype=np.float32)

    return LongTailDetectionTrainer
```

- [ ] **Step 4: Run the full file's tests to verify everything passes**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && /home/m11102129/.conda/envs/ltod/bin/python3 -m pytest tests/training/test_train.py -v`
Expected: 7 passed (5 from Task 1 + 2 new)

- [ ] **Step 5: Commit**

```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection
git add tests/training/test_train.py src/training/train.py
git commit -m "$(cat <<'EOF'
feat: implement build_long_tail_trainer

Subclasses the verified DetectionTrainer.compute_class_weights override
point (ultralytics/models/yolo/detect/train.py) to delegate to
class_balanced_weights instead of the built-in inverse-frequency
formula. This is the exact mechanism v8DetectionLoss reads model
.class_weights through to weight the classification BCE loss -- a
supported Ultralytics extension point, not a monkeypatch.
EOF
)"
```

---

### Task 3: Wire up `main()` and verify with a real dry-run

**Files:**
- Modify: `src/training/train.py`

**Interfaces:**
- Consumes: all functions from Tasks 1-2, plus `src.data.prepare_dataset.write_dataset_yaml` (already implemented).

- [ ] **Step 1: Implement `main()`**

Replace `main()`'s body in `/media/SSD2/m11102129/Long-Tailed_ObjectDetection/src/training/train.py`, and add the two remaining imports:

```python
from ultralytics import YOLO

from src.data.prepare_dataset import write_dataset_yaml
```

(add to the existing import block)

```python
def main() -> None:
    args = parse_args()
    config = load_train_config(args.config)

    dataset_root = resolve_dataset_root(config["data"])
    dataset_yaml_path = write_dataset_yaml(dataset_root, Path("outputs/dataset.yaml"))

    model_config = load_model_config(config["model"])
    weights = resolve_weights(model_config)

    train_kwargs = {
        "data": str(dataset_yaml_path),
        "epochs": config["epochs"],
        "batch": config["batch"],
        "imgsz": model_config["input_size"],
        "project": "outputs/runs",
        "name": config["name"],
    }

    long_tail = config.get("long_tail", {})
    if long_tail.get("enabled") and long_tail.get("strategy") == "class_balanced":
        train_kwargs["trainer"] = build_long_tail_trainer(beta=long_tail["beta"])
        train_kwargs["cls_pw"] = 1.0

    YOLO(weights).train(**train_kwargs)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the full pytest suite to confirm nothing broke**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && /home/m11102129/.conda/envs/ltod/bin/python3 -m pytest tests/ -v`
Expected: 34 passed (27 from the prior two rounds + 7 from Tasks 1-2 of this plan), 0 failed

- [ ] **Step 3: Create throwaway dry-run configs (NOT committed to the repo)**

```bash
mkdir -p /tmp/claude-1001/-media-SSD2-m11102129-Long-Tailed-ObjectDetection/944551ce-2b98-458c-8b23-6a20faa33f22/scratchpad
cat > /tmp/claude-1001/-media-SSD2-m11102129-Long-Tailed-ObjectDetection/944551ce-2b98-458c-8b23-6a20faa33f22/scratchpad/baseline_dryrun.yaml <<'EOF'
name: baseline_dryrun
data: /media/SSD2/m11102129/Long-Tailed_ObjectDetection/configs/data/dataset.yaml
model: /media/SSD2/m11102129/Long-Tailed_ObjectDetection/configs/models/yolo11.yaml
epochs: 1
batch: 16
long_tail:
  enabled: false
EOF
cat > /tmp/claude-1001/-media-SSD2-m11102129-Long-Tailed-ObjectDetection/944551ce-2b98-458c-8b23-6a20faa33f22/scratchpad/longtail_dryrun.yaml <<'EOF'
name: longtail_dryrun
data: /media/SSD2/m11102129/Long-Tailed_ObjectDetection/configs/data/dataset.yaml
model: /media/SSD2/m11102129/Long-Tailed_ObjectDetection/configs/models/yolo11.yaml
epochs: 1
batch: 16
long_tail:
  enabled: true
  strategy: class_balanced
  beta: 0.999
EOF
```

(Absolute paths for `data`/`model` are used here deliberately so these scratch configs work regardless of `load_train_config`'s relative-path resolution — `Path(abs) / abs` still resolves to the absolute path.)

- [ ] **Step 4: Run the baseline dry-run and confirm no class-weight log line appears**

Run (from repo root, this downloads `yolo11n.pt` on first run — internet access was confirmed available earlier in this session):
```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && /home/m11102129/.conda/envs/ltod/bin/python3 -m src.training.train --config /tmp/claude-1001/-media-SSD2-m11102129-Long-Tailed-ObjectDetection/944551ce-2b98-458c-8b23-6a20faa33f22/scratchpad/baseline_dryrun.yaml 2>&1 | tee /tmp/baseline_dryrun.log
```
Expected: completes with an "1 epochs completed" (or similar) success message, exit code 0; `grep -c "Class weights" /tmp/baseline_dryrun.log` returns `0`

- [ ] **Step 5: Run the long-tail dry-run and confirm the class-weight log line appears with the expected ordering**

Run:
```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && /home/m11102129/.conda/envs/ltod/bin/python3 -m src.training.train --config /tmp/claude-1001/-media-SSD2-m11102129-Long-Tailed-ObjectDetection/944551ce-2b98-458c-8b23-6a20faa33f22/scratchpad/longtail_dryrun.yaml 2>&1 | tee /tmp/longtail_dryrun.log
grep "Class weights" /tmp/longtail_dryrun.log
```
Expected: completes successfully; the `Class weights: [...]` log line shows 4 values where index 1 (hov) is the highest and index 0 (car) is the lowest, in the same ballpark as the `[0.9106, 1.2312, 0.9432, 0.915]` values from the data-layer and loss rounds' integration checks (won't be bit-identical — Ultralytics' own label-loading path may count instances slightly differently — but the ordering and rough magnitude must match)

- [ ] **Step 6: Clean up dry-run outputs (not part of the repo)**

```bash
rm -rf /media/SSD2/m11102129/Long-Tailed_ObjectDetection/outputs/runs/baseline_dryrun
rm -rf /media/SSD2/m11102129/Long-Tailed_ObjectDetection/outputs/runs/longtail_dryrun
rm -f /media/SSD2/m11102129/Long-Tailed_ObjectDetection/outputs/dataset.yaml
git -C /media/SSD2/m11102129/Long-Tailed_ObjectDetection status --short outputs/
```
Expected: `git status --short outputs/` shows nothing (still gitignored/clean — this just confirms the dry-run artifacts didn't get tracked)

- [ ] **Step 7: Commit**

```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection
git add src/training/train.py
git commit -m "$(cat <<'EOF'
feat: wire up train.py main() for YOLO11 + class_balanced

Verified end-to-end with a real 1-epoch dry-run against the actual
dataset: baseline produces no Class weights log line, the long-tail
config produces one with hov (rarest class) weighted highest and car
(most common) weighted lowest, matching the data-layer round's
integration-check values.
EOF
)"
```

---

### Task 4: Update `CLAUDE.md` to reflect real training commands and the `ltod` environment requirement

**Files:**
- Modify: `CLAUDE.md`

**Interfaces:** None — documentation only.

- [ ] **Step 1: Update the "常用指令" section**

In `/media/SSD2/m11102129/Long-Tailed_ObjectDetection/CLAUDE.md`, replace:

```markdown
## 常用指令(Claude 猜不到的才寫)
> 訓練/推論/評估邏輯尚未實作(見「專案特有的坑」)。以下是**預期**的呼叫方式,
> 實作完成前不保證能執行:
- 訓練(尚未實作):`python -m src.training.train --config configs/train/baseline.yaml`
- 推論/產生 submission(尚未實作):`python -m src.inference.predict --weights <ckpt> --images <dir>`
- 資料集統計(尚未實作):`python -m src.data.class_stats`
```

with:

```markdown
## 常用指令(Claude 猜不到的才寫)
> 從這輪開始,`src/training/train.py` 真的 import `ultralytics`——底下指令
> 一律要用 `ltod` conda 環境的 Python(`/home/m11102129/.conda/envs/ltod/bin/python3`),
> 不能用目前 shell 預設的 `clip_env`(沒有裝 ultralytics)。
- 跑全部測試:`/home/m11102129/.conda/envs/ltod/bin/python3 -m pytest tests/ -v`
- 訓練(YOLO11 + class_balanced,已驗證可跑):
  `/home/m11102129/.conda/envs/ltod/bin/python3 -m src.training.train --config configs/train/longtail_lossreweight.yaml`
- 訓練(baseline,無長尾處理):
  `/home/m11102129/.conda/envs/ltod/bin/python3 -m src.training.train --config configs/train/baseline.yaml`
- 推論/產生 submission(尚未實作):`python -m src.inference.predict --weights <ckpt> --images <dir>`
- 資料集統計:`/home/m11102129/.conda/envs/ltod/bin/python3 -c "from pathlib import Path; from src.data.class_stats import count_objects_per_class; print(count_objects_per_class(Path('data/content/dataset/labels/train')))"`
```

- [ ] **Step 2: Update the "專案特有的坑" section**

In the same file, find the bullet `- src/ 下所有模組目前是空殼(NotImplementedError),見 docs/superpowers/plans/2026-07-18-project-scaffold.md` and replace it with:

```markdown
- `src/data/`、`src/losses/`、`src/training/train.py`(僅 YOLO11 +
  class_balanced 組合)已經是真正可運作的實作。`src/training/train.py`
  尚未支援 RT-DETR 或 focal loss;`src/inference/`、`src/evaluation/`
  仍是空殼。見 `docs/superpowers/plans/` 底下依日期排序的計畫檔案
- YOLO11 的長尾權重靠 override `ultralytics.models.yolo.detect.DetectionTrainer.compute_class_weights`
  接進去,且必須把 `cls_pw` 設成非 0,否則 Ultralytics 內建的早退邏輯會整個
  跳過 class weight 計算(`configs/train/longtail_lossreweight.yaml` 的
  `long_tail.enabled: true` 會觸發這個路徑,不用手動設定 `cls_pw`)
```

- [ ] **Step 3: Verify line count and markdown fence balance**

Run: `wc -l /media/SSD2/m11102129/Long-Tailed_ObjectDetection/CLAUDE.md && grep -c '^```' /media/SSD2/m11102129/Long-Tailed_ObjectDetection/CLAUDE.md`
Expected: still comfortably under 200 lines; even number of code fences

- [ ] **Step 4: Commit CLAUDE.md, SPEC.md, and this plan file together**

```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection
git add CLAUDE.md SPEC.md docs/superpowers/plans/2026-07-18-training-entry-point-yolo11-class-balanced.md
git commit -m "$(cat <<'EOF'
docs: update CLAUDE.md for the working YOLO11 + class_balanced trainer

Removes the "not implemented yet" caveats for training commands now
that they're real and dry-run-verified, documents the ltod conda env
requirement (train.py imports ultralytics, unlike every prior round),
and records the cls_pw gotcha. Also commits the spec/plan for this
round (SPEC.md supersedes commit ab41d15).
EOF
)"
```

- [ ] **Step 5: Verify the working tree is clean**

Run: `git status`
Expected: `nothing to commit, working tree clean`

- [ ] **Step 6: Report results to the user**

Summarize: full test count/pass status (35), the dry-run evidence (baseline vs long-tail log diff, class weight values/ordering), and confirm the working tree is clean.

---

## Post-plan note

`SPEC.md` §5 explicitly excludes RT-DETR (both strategies) and YOLO11 + focal loss from this plan, along with `src/inference/` and `src/evaluation/`, and explicitly does not run a real (100-epoch) training job. The next units of work — e.g. RT-DETR + focal loss (the other "easy" combination per the research), or `src/inference/predict.py` to actually produce a submission CSV from a trained checkpoint — each need their own spec/plan cycle.
