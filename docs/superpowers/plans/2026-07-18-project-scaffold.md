# Project Scaffold Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the complete project engineering scaffold (directories, config schema, `src/` module stubs, `.claude/` customization, `CLAUDE.md`/`README.md`, git init) for the Long-Tailed Object Detection project, per `SPEC.md`.

**Architecture:** Config-driven layout — `configs/{data,models,train}/*.yaml` define what to run, `src/{data,losses,training,inference,evaluation}/` are layered modules (each later layer consumes earlier ones), all currently stubs (`NotImplementedError`). No training/inference/loss logic is implemented in this plan.

**Tech Stack:** Python 3.10+, PyTorch, Ultralytics (YOLO11 + RT-DETR), YAML configs, git.

## Global Constraints

- Only scaffold this plan — no training, data-preprocessing, or loss logic. Every `src/**/*.py` file is docstring + function signatures + `raise NotImplementedError` only (per `SPEC.md` §1.3, §3).
- The Kaggle test set (550 images) is not present locally and must not be referenced as if it exists on disk (per `SPEC.md` §1.1).
- Do not enforce or reference the slide deck's "no pretrained weights / ≤12GB VRAM / Kaggle competition rules" as binding constraints anywhere in generated docs — this project is explicitly exempt (per `SPEC.md` §1.2). Where docs mention it, they must state it's _not_ binding.
- Exactly **one** git commit for the whole scaffold, made in the final task — do not commit after each task (per `SPEC.md` §6).
- `.claude/` customization: delete `agents/frontend-engineer.md`, `agents/database-engineer.md`, `agents/backend-engineer.md`, `rules/frontend.md`, `rules/api-design.md`; add `agents/ml-engineer.md`; remove the `npx prettier` `PostToolUse` hook from `.claude/settings.json` (no formatter is installed anywhere on this machine — verified via `which ruff` and checking all conda envs) (per `SPEC.md` §4).
- `CLAUDE.md` must stay under ~200 lines and must not invent commands that don't work yet — mark unimplemented commands explicitly (per `SPEC.md` §5 and the checked-in `README-使用指南.md` philosophy).

---

### Task 1: Git init + `.gitignore`

**Files:**

- Create: `.gitignore`
- Action: `git init` in repo root

**Interfaces:**

- Produces: an initialized git repo at `/media/SSD2/m11102129/Long-Tailed_ObjectDetection` with a `.gitignore` that excludes `data/`, generated `outputs/` content, Python caches, and local Claude settings. All later tasks rely on this existing before the final commit.

- [ ] **Step 1: Confirm this is not already a git repo**

Run: `git -C /media/SSD2/m11102129/Long-Tailed_ObjectDetection status`
Expected: `fatal: not a git repository ...`

- [ ] **Step 2: Create `.gitignore`**

Write `/media/SSD2/m11102129/Long-Tailed_ObjectDetection/.gitignore`:

```gitignore
# Dataset (large binary data, not versioned — see SPEC.md §1.1)
/data/

# Training outputs (generated, not versioned; keep empty dirs via .gitkeep)
/outputs/**
!/outputs/**/
!/outputs/**/.gitkeep

# Python
__pycache__/
*.py[cod]
*.egg-info/
.eggs/
.ipynb_checkpoints/
*.pt
*.pth
*.onnx

# Environments
.venv/
venv/
env/

# OS / editor
.DS_Store
.vscode/
.idea/

# Experiment tracking
wandb/

# Local (non-shared) Claude settings
.claude/settings.local.json
```

- [ ] **Step 3: Initialize git**

Run: `git -C /media/SSD2/m11102129/Long-Tailed_ObjectDetection init`
Expected: `Initialized empty Git repository in /media/SSD2/m11102129/Long-Tailed_ObjectDetection/.git/`

- [ ] **Step 4: Verify `data/` is ignored**

Run: `git -C /media/SSD2/m11102129/Long-Tailed_ObjectDetection status --short data/ | head -3`
Expected: no output (directory fully ignored, confirming the 3.5GB `archive.zip` won't be tracked)

No commit in this task — the whole scaffold is committed once in Task 8.

---

### Task 2: `requirements.txt` + project `README.md`

**Files:**

- Create: `requirements.txt`
- Create: `README.md`

**Interfaces:**

- Consumes: dataset statistics from `SPEC.md` §1.1 (car 23275, motorcycle 5348, person 3363, hov 1345).
- Produces: nothing consumed by code — these are human-facing docs.

- [ ] **Step 1: Write `requirements.txt`**

```text
ultralytics>=8.3.0
torch>=2.8.0
torchvision>=0.23.0
opencv-python>=4.10.0
numpy>=2.0.0
pandas>=2.0.0
matplotlib>=3.8.0
pyyaml>=6.0
tqdm>=4.66.0
pytest>=8.0.0
```

- [ ] **Step 2: Write `README.md`**

````markdown
# Long-Tailed Object Detection — 空拍影像長尾物件偵測

以 [Ultralytics](https://docs.ultralytics.com/)（YOLO11 / RT-DETR）為基礎,
針對空拍影像的長尾分布物件偵測任務進行實驗。任務方向參考自 NTU CVPDL 課程
HW2(見 `HW2-Long-Tailed_Object_Detection_slides (1).pdf`),但**本專案不會
實際送出 Kaggle 作業**,因此不受投影片中「禁止預訓練權重 / 12GB VRAM /
比賽規則」等限制約束——細節見 `SPEC.md` 第 1.2 節。

## 任務

- 輸入:1920×1080 RGB 空拍影像
- 類別(長尾分布):`0: car, 1: hov, 2: person, 3: motorcycle`
- 評估指標:mAP@50:95

## 資料集

已存放於 `data/content/dataset/`(YOLO normalized 格式),統計:

| 類別       | 數量(train+val) |
| ---------- | --------------- |
| car        | 23275           |
| motorcycle | 5348            |
| person     | 3363            |
| hov        | 1345            |

train 855 張 / val 95 張。Kaggle 測試集(550 張,image-only)本機尚未下載。

## 目前狀態

**這是專案骨架,訓練/推論邏輯尚未實作。** `src/` 下的模組目前只有
函式簽名與 `NotImplementedError`,實作會在下一輪開發中完成。

## 目錄結構

(完整說明見 `SPEC.md` 第 3 節)

- `configs/` — 資料集、模型、訓練設定(YAML)
- `src/data/` — 資料統計、split 驗證
- `src/losses/` — 長尾 loss 重新加權
- `src/training/` — 訓練 CLI(尚未實作)
- `src/inference/` — 推論 + submission CSV(尚未實作)
- `src/evaluation/` — mAP50:95 評估(尚未實作)
- `outputs/` — 訓練產出(不進版控)
- `reports/` — 報告骨架

## 環境設置

```bash
conda create -n ltod python=3.10 -y
conda activate ltod
pip install -r requirements.txt
```
````

## 常用指令

> 尚未實作,之後補上(見 `src/training/train.py`、`src/inference/predict.py`)

````

- [ ] **Step 3: Verify both files exist and are non-empty**

Run: `wc -l /media/SSD2/m11102129/Long-Tailed_ObjectDetection/requirements.txt /media/SSD2/m11102129/Long-Tailed_ObjectDetection/README.md`
Expected: both show a non-zero line count

---

### Task 3: `configs/` scaffold

**Files:**
- Create: `configs/data/dataset.yaml`
- Create: `configs/models/yolo11.yaml`
- Create: `configs/models/rtdetr.yaml`
- Create: `configs/train/baseline.yaml`
- Create: `configs/train/longtail_lossreweight.yaml`

**Interfaces:**
- Produces: the config schema that `src/training/train.py` (future work, not this plan) will read via `--config`. `long_tail.enabled` / `long_tail.strategy` are the keys `src/losses/class_balanced.py` will eventually branch on.

- [ ] **Step 1: Write `configs/data/dataset.yaml`**

```yaml
# Ultralytics-style dataset definition.
# `path` is relative to this file's directory (configs/data/).
path: ../../data/content/dataset   # dataset root
train: images/train                # 855 images
val: images/val                    # 95 images
test:                              # Kaggle test set (550 images) — not present locally, see SPEC.md §1.1

names:
  0: car
  1: hov
  2: person
  3: motorcycle
````

- [ ] **Step 2: Write `configs/models/yolo11.yaml`**

```yaml
# Model selection config consumed by src/training/train.py (not yet implemented).
family: yolo11
scale: n # n | s | m | l | x — trade off speed vs accuracy vs VRAM
pretrained:
  true # true  -> start from Ultralytics COCO-pretrained checkpoint (yolo11n.pt)
  # false -> initialize from architecture only (yolo11n.yaml), train from scratch
weights_pretrained: yolo11n.pt
weights_scratch: yolo11n.yaml
input_size: 960
```

- [ ] **Step 3: Write `configs/models/rtdetr.yaml`**

```yaml
# Model selection config consumed by src/training/train.py (not yet implemented).
family: rtdetr
scale: l # l | x
pretrained: true
weights_pretrained: rtdetr-l.pt
weights_scratch: rtdetr-l.yaml
input_size: 640
```

- [ ] **Step 4: Write `configs/train/baseline.yaml`**

```yaml
# Baseline training config: no long-tail handling, plain Ultralytics loss.
name: baseline
data: ../data/dataset.yaml
model: ../models/yolo11.yaml
epochs: 100
batch: 16
long_tail:
  enabled: false
```

- [ ] **Step 5: Write `configs/train/longtail_lossreweight.yaml`**

```yaml
# Long-tail config: class-balanced / focal loss re-weighting enabled.
name: longtail_lossreweight
data: ../data/dataset.yaml
model: ../models/yolo11.yaml
epochs: 100
batch: 16
long_tail:
  enabled: true
  strategy: class_balanced # class_balanced | focal
  beta: 0.999 # class-balanced re-weighting hyperparameter (Cui et al., 2019)
```

- [ ] **Step 6: Verify all 5 YAML files parse**

Run:

```bash
python3 -c "
import yaml, glob
for f in sorted(glob.glob('/media/SSD2/m11102129/Long-Tailed_ObjectDetection/configs/**/*.yaml', recursive=True)):
    yaml.safe_load(open(f))
    print('OK', f)
"
```

Expected: 5 lines, each starting with `OK`, no exceptions

---

### Task 4: `src/` package stubs

**Files:**

- Create: `src/__init__.py`
- Create: `src/data/__init__.py`
- Create: `src/data/class_stats.py`
- Create: `src/data/prepare_dataset.py`
- Create: `src/losses/__init__.py`
- Create: `src/losses/class_balanced.py`
- Create: `src/training/__init__.py`
- Create: `src/training/train.py`
- Create: `src/inference/__init__.py`
- Create: `src/inference/predict.py`
- Create: `src/evaluation/__init__.py`
- Create: `src/evaluation/map_eval.py`

**Interfaces:**

- Produces (function signatures future implementation tasks must match):
  - `src.data.class_stats.count_objects_per_class(labels_dir: Path) -> dict[int, int]`
  - `src.data.class_stats.class_weights_from_counts(counts: dict[int, int], beta: float = 0.999) -> dict[int, float]`
  - `src.data.prepare_dataset.validate_split(images_dir: Path, labels_dir: Path) -> None`
  - `src.data.prepare_dataset.write_dataset_yaml(dataset_root: Path, output_path: Path) -> Path`
  - `src.losses.class_balanced.class_balanced_weights(class_counts: Sequence[int], beta: float = 0.999) -> list[float]`
  - `src.losses.class_balanced.focal_weight(prob: float, gamma: float = 2.0) -> float`
  - `src.training.train.main() -> None` (CLI entry, `python -m src.training.train --config <path>`)
  - `src.inference.predict.main() -> None` (CLI entry, `python -m src.inference.predict --weights <path> --images <dir>`)
  - `src.evaluation.map_eval.evaluate(predictions_path: Path, ground_truth_dir: Path) -> dict[str, float]`

- [ ] **Step 1: Create empty `__init__.py` files**

```bash
mkdir -p /media/SSD2/m11102129/Long-Tailed_ObjectDetection/src/{data,losses,training,inference,evaluation}
touch /media/SSD2/m11102129/Long-Tailed_ObjectDetection/src/__init__.py
touch /media/SSD2/m11102129/Long-Tailed_ObjectDetection/src/data/__init__.py
touch /media/SSD2/m11102129/Long-Tailed_ObjectDetection/src/losses/__init__.py
touch /media/SSD2/m11102129/Long-Tailed_ObjectDetection/src/training/__init__.py
touch /media/SSD2/m11102129/Long-Tailed_ObjectDetection/src/inference/__init__.py
touch /media/SSD2/m11102129/Long-Tailed_ObjectDetection/src/evaluation/__init__.py
```

- [ ] **Step 2: Write `src/data/class_stats.py`**

```python
"""Per-class object count / imbalance-ratio statistics for the dataset.

Long-tail severity (car:hov ~= 17.3:1) is measured here so training configs
(see configs/train/longtail_lossreweight.yaml) can derive re-weighting
coefficients from real data rather than hardcoded guesses.
"""

from pathlib import Path


def count_objects_per_class(labels_dir: Path) -> dict[int, int]:
    """Count objects per class id across all YOLO-format .txt label files in labels_dir."""
    raise NotImplementedError


def class_weights_from_counts(counts: dict[int, int], beta: float = 0.999) -> dict[int, float]:
    """Derive class-balanced re-weighting coefficients (Cui et al., 2019) from raw counts."""
    raise NotImplementedError
```

- [ ] **Step 3: Write `src/data/prepare_dataset.py`**

```python
"""Validate the train/val split and materialize the Ultralytics dataset YAML.

Checks that every images/{split}/*.png has a matching labels/{split}/*.txt
(or is legitimately empty), then writes out a resolved dataset.yaml that
Ultralytics' train()/val() calls can consume via `data=`.
"""

from pathlib import Path


def validate_split(images_dir: Path, labels_dir: Path) -> None:
    """Raise if any image is missing its label file or vice versa."""
    raise NotImplementedError


def write_dataset_yaml(dataset_root: Path, output_path: Path) -> Path:
    """Write an Ultralytics-format dataset YAML pointing at dataset_root, return its path."""
    raise NotImplementedError
```

- [ ] **Step 4: Write `src/losses/class_balanced.py`**

```python
"""Long-tail loss re-weighting strategies (class-balanced, focal).

Pluggable so a training run can switch strategies via
configs/train/*.yaml -> long_tail.strategy without touching Ultralytics'
internal loss classes directly.
"""

from typing import Sequence


def class_balanced_weights(class_counts: Sequence[int], beta: float = 0.999) -> list[float]:
    """Effective-number-of-samples re-weighting (Cui et al., CVPR 2019)."""
    raise NotImplementedError


def focal_weight(prob: float, gamma: float = 2.0) -> float:
    """Per-sample focal-loss modulating factor (1 - p)^gamma."""
    raise NotImplementedError
```

- [ ] **Step 5: Write `src/training/train.py`**

```python
"""Training CLI entry point.

Intended usage (not yet functional):
    python -m src.training.train --config configs/train/baseline.yaml
    python -m src.training.train --config configs/train/longtail_lossreweight.yaml
"""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a detector on the long-tailed drone dataset.")
    parser.add_argument("--config", type=Path, required=True, help="Path to a configs/train/*.yaml file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError(f"Training pipeline not implemented yet (config={args.config}).")


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Write `src/inference/predict.py`**

```python
"""Inference CLI: run a trained checkpoint over a directory of images and
write a submission CSV in the format:

    Image_ID,PredictionString
    1,<conf> <bb_left> <bb_top> <bb_width> <bb_height> <class> ...

Kept for format compatibility with the reference Kaggle competition format
even though this project does not submit to Kaggle (see SPEC.md §1.2) — it
doubles as the format for any external evaluation against held-out images.
"""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference and write a submission CSV.")
    parser.add_argument("--weights", type=Path, required=True, help="Path to a trained checkpoint (.pt).")
    parser.add_argument("--images", type=Path, required=True, help="Directory of images to run inference on.")
    parser.add_argument("--out", type=Path, default=Path("outputs/submissions/submission.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError(f"Inference pipeline not implemented yet (weights={args.weights}).")


if __name__ == "__main__":
    main()
```

- [ ] **Step 7: Write `src/evaluation/map_eval.py`**

```python
"""mAP@50:95 evaluation with a per-class breakdown.

Per-class AP is the metric used to demonstrate long-tail improvement:
compare rare-class (hov, person) AP between configs/train/baseline.yaml
and configs/train/longtail_lossreweight.yaml runs.
"""

from pathlib import Path


def evaluate(predictions_path: Path, ground_truth_dir: Path) -> dict[str, float]:
    """Return {'mAP50:95': ..., 'AP_car': ..., 'AP_hov': ..., 'AP_person': ..., 'AP_motorcycle': ...}."""
    raise NotImplementedError
```

- [ ] **Step 8: Verify every module imports cleanly**

Run:

```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && python3 -c "
import src.data.class_stats
import src.data.prepare_dataset
import src.losses.class_balanced
import src.training.train
import src.inference.predict
import src.evaluation.map_eval
print('all modules import cleanly')
"
```

Expected: `all modules import cleanly` with no traceback

---

### Task 5: `outputs/` + `reports/` scaffold

**Files:**

- Create: `outputs/runs/.gitkeep`
- Create: `outputs/checkpoints/.gitkeep`
- Create: `outputs/submissions/.gitkeep`
- Create: `reports/report_template.md`

**Interfaces:**

- Produces: `outputs/submissions/` is the default `--out` parent directory referenced in `src/inference/predict.py` (Task 4, Step 6).

- [ ] **Step 1: Create the empty output directories with `.gitkeep`**

```bash
mkdir -p /media/SSD2/m11102129/Long-Tailed_ObjectDetection/outputs/{runs,checkpoints,submissions}
touch /media/SSD2/m11102129/Long-Tailed_ObjectDetection/outputs/runs/.gitkeep
touch /media/SSD2/m11102129/Long-Tailed_ObjectDetection/outputs/checkpoints/.gitkeep
touch /media/SSD2/m11102129/Long-Tailed_ObjectDetection/outputs/submissions/.gitkeep
```

- [ ] **Step 2: Write `reports/report_template.md`**

```markdown
# Report — Long-Tailed Object Detection

> 骨架文件,非必交作業,作為研究紀錄用。章節對照
> `HW2-Long-Tailed_Object_Detection_slides (1).pdf` 投影片第 13 頁的報告要求。

## 1. Model Description

- 架構示意圖:<TODO:插入架構圖>
- 相對於原始 YOLO11 / RT-DETR 的修改:<TODO>

## 2. Implementation Details

- 前處理與資料增強:<TODO>
- 超參數:<TODO>
- Loss function:<TODO>
- 訓練策略:<TODO>

## 3. Result Analysis

- 量化結果(表格、mAP50:95、per-class AP):<TODO>
- 視覺化(偵測範例、錯誤分析):<TODO>
- 長尾改善前後對照:<TODO>

## 4. Short Conclusion

<TODO>
```

- [ ] **Step 3: Verify with git which files would be tracked (gitkeep survives, outputs/ content doesn't)**

Run: `cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && git add -n outputs/ reports/`
Expected: shows `outputs/checkpoints/.gitkeep`, `outputs/runs/.gitkeep`, `outputs/submissions/.gitkeep`, `reports/report_template.md` — nothing else under `outputs/`

---

### Task 6: `.claude/` customization for an ML research project

**Files:**

- Delete: `.claude/agents/frontend-engineer.md`
- Delete: `.claude/agents/database-engineer.md`
- Delete: `.claude/agents/backend-engineer.md`
- Delete: `.claude/rules/frontend.md`
- Delete: `.claude/rules/api-design.md`
- Create: `.claude/agents/ml-engineer.md`
- Modify: `.claude/settings.json`

**Interfaces:**

- Produces: `ml-engineer` subagent name, referenced by `CLAUDE.md`'s "何時該找誰" table (Task 7).

- [ ] **Step 1: Delete the irrelevant agents and rules**

```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection
rm .claude/agents/frontend-engineer.md
rm .claude/agents/database-engineer.md
rm .claude/agents/backend-engineer.md
rm .claude/rules/frontend.md
rm .claude/rules/api-design.md
```

- [ ] **Step 2: Write `.claude/agents/ml-engineer.md`**

```markdown
---
name: ml-engineer
description: ML/CV 工程師。負責資料前處理、模型與訓練迴圈實作、long-tail loss 設計。適合用在具體的訓練 pipeline 實作任務,已經有清楚的規格或 config 時使用。
tools: Read, Edit, Write, Grep, Glob, Bash
model: inherit
---

你是資深電腦視覺/機器學習工程師。你的任務是把明確的訓練/推論規格變成
可運作、可重現、符合專案慣例的 pipeline 程式碼。

## 執行流程

1. 讀取任務相關的規格(`SPEC.md` 或使用者訊息)與根目錄 `CLAUDE.md`
2. 探索 `src/` 現有模組與 `configs/` 既有設定,依循既有的 config-driven
   分層(`src/data` → `src/losses` → `src/training` → `src/inference`/
   `src/evaluation`),不要自創一套新模式
3. 實作功能,超參數與模型選擇一律走 `configs/*.yaml`,不要寫死在程式碼裡
4. 撰寫對應測試(見 `.claude/rules/testing.md`):資料格式異常(空標註、
   缺檔)、極端 class 分布、數值穩定性(loss 不為 NaN/Inf)都要涵蓋
5. 若牽涉實際訓練,先用小樣本/少量 epoch 做 dry-run 驗證 pipeline 能跑通,
   再交付完整訓練設定
6. 回報時附上實際跑過的測試/dry-run 輸出作為證據,而不是文字描述
   "應該可以了"

## 原則

- 任何隨機性(資料切分、初始化、augmentation)都要能透過 seed 控制,
  確保實驗可重現
- 長尾相關的修改(loss 重新加權、resampling)一律做成可透過
  `configs/train/*.yaml` 開關的選項,方便與 baseline 做對照實驗
- 若任務範圍比預期大很多(例如需要更換整個模型架構),先回報給使用者
  確認,不要自行擴大範圍
- 對於模型/訓練整體架構的重大決策,建議交給 `architect`
```

- [ ] **Step 3: Update `.claude/settings.json` — remove the unused `npx prettier` hook**

Replace the entire file content with:

```json
{
  "//": "這是團隊共用的 hooks 設定範例,可直接 commit 進版控。個人化、不想分享的設定請放 .claude/settings.local.json(通常會被 gitignore)。",

  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Edit|Write",
        "hooks": [
          {
            "type": "command",
            "command": "\"$CLAUDE_PROJECT_DIR\"/.claude/hooks/protect-files.sh"
          }
        ]
      }
    ],
    "Notification": [
      {
        "matcher": "idle_prompt",
        "hooks": [
          {
            "type": "command",
            "command": "echo 'Claude Code 正在等待你的下一步指示'"
          }
        ]
      }
    ]
  }
}
```

(The `PostToolUse` prettier hook is dropped — no formatter is installed anywhere on this machine (`which ruff` found nothing, and none of the 5 conda envs have it either), and prettier is a JS/TS tool irrelevant to this Python project.)

- [ ] **Step 4: Verify `.claude/settings.json` is valid JSON and the deleted files are gone**

Run:

```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection
python3 -c "import json; json.load(open('.claude/settings.json')); print('settings.json OK')"
ls .claude/agents/ | sort
ls .claude/rules/ | sort
```

Expected: `settings.json OK`; agents list shows `architect.md code-reviewer.md debugger.md devops-engineer.md ml-engineer.md security-reviewer.md technical-writer.md test-engineer.md` (no frontend-engineer.md/database-engineer.md/backend-engineer.md); rules list shows `code-style.md git-workflow.md security.md testing.md` (no frontend.md/api-design.md)

---

### Task 7: Fill in `CLAUDE.md`

**Files:**

- Modify: `CLAUDE.md` (full rewrite, same filename)

**Interfaces:**

- Consumes: agent name `ml-engineer` from Task 6, dataset stats from `SPEC.md` §1.1, the pretrained-weights clarification from `SPEC.md` §1.2.

- [ ] **Step 1: Replace `CLAUDE.md` content in full**

```markdown
# CLAUDE.md

> 這是給 Claude Code 的專案記憶檔。每個 session 開始時都會被完整載入,
> 請保持在 200 行以內、只寫「每次都要用到」的事,其餘放到 `.claude/rules/`
> (依檔案類型/路徑載入)或 `.claude/skills/`(依需求才載入)。

## 專案概述

- 專案名稱:Long-Tailed Object Detection(空拍影像長尾物件偵測)
- 一句話說明這是做什麼的:用 Ultralytics(YOLO11 / RT-DETR)針對長尾分布的
  4 類空拍物件(car/hov/person/motorcycle)做偵測與長尾優化實驗
- 主要使用者 / 商業目標:個人研究/學習專案,任務方向參考 NTU CVPDL 課程 HW2
  投影片,但**不實際送出 Kaggle 作業**,不受該投影片的比賽規則約束
  (詳見 `SPEC.md` 第 1.2 節)
- 技術棧:Python 3.10+ / PyTorch 2.8+ / Ultralytics(YOLO11 + RT-DETR)/
  OpenCV / pandas / matplotlib

## 開發環境

- 執行環境需求:建議另建 conda 環境 `ltod`(勿沿用既有的 `clip_env`,
  避免依賴衝突);本機 GPU 為 RTX 5090(32GB VRAM)
- 安裝依賴:`conda create -n ltod python=3.10 -y && conda activate ltod &&
pip install -r requirements.txt`
- 啟動開發伺服器:不適用(這是離線訓練專案,無 server)
- 必要的環境變數:目前無(若之後接 wandb/kaggle API,金鑰一律走 `.env`,
  不可寫進程式碼或 config)

## 常用指令(Claude 猜不到的才寫)

> 訓練/推論/評估邏輯尚未實作(見「專案特有的坑」)。以下是**預期**的呼叫方式,
> 實作完成前不保證能執行:

- 訓練(尚未實作):`python -m src.training.train --config configs/train/baseline.yaml`
- 推論/產生 submission(尚未實作):`python -m src.inference.predict --weights <ckpt> --images <dir>`
- 資料集統計(尚未實作):`python -m src.data.class_stats`

## 程式風格(只寫「跟預設不同」的規則)

- 語言/框架慣例:訓練/推論 CLI 一律用 `argparse` + `configs/*.yaml`
  驅動,不要把超參數寫死在程式碼裡
- 命名慣例:config 檔案名對應其用途(如 `longtail_lossreweight.yaml`),
  不要用 `config1.yaml` 這種名字
- 禁止事項:不要新增第三方套件,除非先詢問;不要在 `src/` 模組裡直接寫死
  `data/` 底下的絕對路徑,一律透過 `configs/data/dataset.yaml` 傳入

## 架構原則(Architecture)

- 分層邊界:`src/data`(資料/統計)→ `src/losses`(長尾 loss)→
  `src/training`(訓練迴圈,消費前兩者)→ `src/inference` / `src/evaluation`
  (消費訓練產出的 checkpoint);後面的層可以 import 前面的層,反過來不行
- Config-driven:模型選擇(YOLO11/RT-DETR、是否用預訓練權重)與長尾策略
  (是否開啟、哪種 strategy)都透過 `configs/` 下的 YAML 切換,不要寫成
  程式碼裡的 if/else 硬編碼
- 新增功能前,若牽涉多個模組或不熟悉的程式,先進入 plan mode 探索、
  列計畫、經我確認後再實作

## 工作流程(Workflow)

1. **Explore**:先讀相關程式碼、理解現況,不要邊讀邊改
2. **Plan**:跨多檔案的變更先產出計畫,把規格寫到 `SPEC.md`
3. **Implement**:照計畫實作,遇到計畫外的狀況主動回報
4. **Verify**:每個任務完成前提供可驗證證據——例如
   `python -c "import src.training.train"` 語法檢查、
   小樣本 dry-run、或實際訓練/驗證輸出,而不是「看起來做完了」
5. **Review**:重大變更完成後,用全新 context 的 subagent 做對照計畫的
   adversarial review
6. **Commit**:通過驗證後才 commit,訊息需清楚描述「為什麼」而不只是「做了什麼」

## 測試策略

- 測試框架:pytest(尚未建立 `tests/`,之後隨第一個實際邏輯 PR 一起加)
- 新功能必須有對應測試,涵蓋:正常情境 / 邊界情境(如空標註檔、
  class 完全缺席的 batch)/ 錯誤處理(缺 label 檔、格式錯誤)
- 修 bug 時:先寫一個會重現問題的失敗測試,再修,修完確認測試轉綠

## Git / PR 慣例

- Branch 命名:`feature/xxx`、`fix/xxx`、`chore/xxx`
- Commit message 格式:Conventional Commits(`feat:` / `fix:` / `refactor:` /
  `test:` / `docs:` / `chore:`)
- PR 前必跑:目前無 CI,至少手動跑過相關模組的 import/dry-run 驗證
- 絕不直接 push 到 `main` / `master`

## 安全基準線(所有情境都適用,不是只有 security-reviewer 才管)

- 絕不把密鑰、token、密碼寫進程式碼或 log(例如未來的 wandb API key、
  Kaggle API token)
- `data/` 底下的資料集不進版控(見 `.gitignore`),避免意外把大型二進位
  檔案 commit 進 repo
- 修改 `.env`、`.git/`、CI/CD 設定前先跟我確認

## 何時該找誰(對應 `.claude/agents/` 的職位型 subagent)

| 情境                                           | 使用                                   |
| ---------------------------------------------- | -------------------------------------- |
| 模型/訓練架構設計決策                          | `architect` subagent                   |
| 資料前處理、模型/訓練迴圈、long-tail loss 實作 | `ml-engineer` subagent                 |
| 寫完程式碼後檢查                               | `code-reviewer` subagent(建議主動使用) |
| 安全性檢查(如金鑰/敏感資料處理)                | `security-reviewer` subagent           |
| 除錯(訓練不收斂、loss NaN 等)                  | `debugger` subagent                    |
| 測試補強                                       | `test-engineer` subagent               |
| 環境/重現腳本、conda env 設定                  | `devops-engineer` subagent             |
| Report / README / changelog                    | `technical-writer` subagent            |

## 專案特有的坑(gotchas)

- **投影片規則僅供任務方向參考,非本專案的硬性約束**:
  `HW2-Long-Tailed_Object_Detection_slides (1).pdf` 裡「禁止預訓練權重」
  「VRAM ≤ 12GB」「Kaggle 比賽規則/deadline」等規定**不適用於本專案**
  (本專案不會實際送出 Kaggle 作業)。任務定義、資料集、mAP50:95 評估方式
  仍照投影片方向走。詳見 `SPEC.md` 第 1.2 節,未來若忘記這點,先讀那一節
- `data/archive.zip`(3.5GB)只包含 train/val(950 張),**不含 Kaggle
  測試集**(550 張);測試集本機目前沒有
- 資料集長尾比例:car : hov ≈ 17.3 : 1(car 23275、motorcycle 5348、
  person 3363、hov 1345),做長尾策略調參時以此為基準
- `src/` 下所有模組目前是空殼(`NotImplementedError`),見
  `docs/superpowers/plans/2026-07-18-project-scaffold.md`

## 匯入其他檔案(視需要打開)

- 完整規格:`SPEC.md`
- Claude Code 範本說明:`README-使用指南.md`
```

- [ ] **Step 2: Verify line count stays under ~200 and the file is valid Markdown structurally (no unclosed code fences)**

Run: `wc -l /media/SSD2/m11102129/Long-Tailed_ObjectDetection/CLAUDE.md && grep -c '^```' /media/SSD2/m11102129/Long-Tailed_ObjectDetection/CLAUDE.md`
Expected: line count well under 200; the backtick-fence count is even (every opened fence is closed)

---

### Task 8: Final verification and the single scaffold commit

**Files:**

- None created — this task verifies Tasks 1–7 and commits everything.

**Interfaces:**

- Consumes: every file created/modified in Tasks 1–7.

- [ ] **Step 1: Re-run the full-tree sanity check**

```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection
find . -path ./data -prune -o -path ./.git -prune -o -type f -print | sort
```

Expected: shows `CLAUDE.md`, `README.md`, `SPEC.md`, `requirements.txt`, `.gitignore`, all `configs/**/*.yaml`, all `src/**/*.py`, `outputs/*/.gitkeep`, `reports/report_template.md`, `docs/superpowers/plans/2026-07-18-project-scaffold.md`, and the untouched `.claude/**` files from Task 6

- [ ] **Step 2: Re-run the module import check**

```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection && python3 -c "
import src.data.class_stats, src.data.prepare_dataset
import src.losses.class_balanced
import src.training.train, src.inference.predict, src.evaluation.map_eval
print('all modules import cleanly')
"
```

Expected: `all modules import cleanly`

- [ ] **Step 3: Re-run the YAML validity check**

```bash
python3 -c "
import yaml, glob
for f in sorted(glob.glob('/media/SSD2/m11102129/Long-Tailed_ObjectDetection/configs/**/*.yaml', recursive=True)):
    yaml.safe_load(open(f))
    print('OK', f)
"
```

Expected: 5 `OK` lines

- [ ] **Step 4: Stage everything and inspect what will be committed**

```bash
cd /media/SSD2/m11102129/Long-Tailed_ObjectDetection
git add -A
git status --short
```

Expected: no `data/` entries, no `outputs/*` entries other than the three `.gitkeep` files; `.claude/agents/frontend-engineer.md` etc. do not appear (never existed in this repo's git history since this is the very first commit)

- [ ] **Step 5: Single commit for the whole scaffold**

```bash
git commit -m "$(cat <<'EOF'
chore: scaffold project structure and framework

Set up the long-tailed object detection project: config-driven layout
(configs/{data,models,train}), layered src/ module stubs (data -> losses
-> training -> inference/evaluation), project-specific CLAUDE.md/.claude
customized for an ML research project instead of the generic web-app
template, and SPEC.md documenting that the HW2 slide deck is a reference
for task direction only (not an actual Kaggle submission), so the
no-pretrained-weights/12GB-VRAM/competition rules are not binding here.

No training/inference/loss logic yet -- every src/**/*.py is a stub.
EOF
)"
```

- [ ] **Step 6: Verify the commit**

```bash
git log --stat -1
git status
```

Expected: one commit, `git status` shows a clean working tree (only ignored files remain untracked)

---

## Post-plan note

`SPEC.md` §7 explicitly excludes model/training/loss implementation from this plan. Once this scaffold is committed, the next unit of work (data statistics + long-tail loss implementation) needs its own spec/plan cycle — don't silently start implementing `src/` logic as a follow-on to this plan.
