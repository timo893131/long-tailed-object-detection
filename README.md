# Long-Tailed Object Detection — 空拍影像長尾物件偵測

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8%2B-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO11%20%7C%20YOLO26%20%7C%20RT--DETR-111F68)
[![tests](https://github.com/timo893131/long-tailed-object-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/timo893131/long-tailed-object-detection/actions/workflows/tests.yml)

一套 config 驅動的物件偵測研究框架，系統性比較多種偵測架構
（YOLO11 / YOLO26 / RT-DETR）在類別數量嚴重失衡（17:1）的空拍影像資料集上的
表現，並實作、驗證了 class-balanced loss 長尾優化策略的效果。

> **TL;DR (English)** — A config-driven research framework for long-tailed object
> detection on drone imagery (car : hov ≈ 17:1). Benchmarks 6 training runs across
> YOLO11 / YOLO26 / RT-DETR (best mAP50-95 **28.0%**, RT-DETR-l), shows class-balanced
> loss re-weighting lifts the rarest class by **+2.0pp** on two architectures, and
> ships a from-scratch COCO-style mAP50:95 evaluator cross-checked against
> Ultralytics (within 1pp). 74 unit tests, CI on every PR.

任務方向參考 NTU CVPDL 課程作業，作為個人研究延伸；持續開發中。

## 結果摘要

**3 種架構家族（YOLO11 / YOLO26 / RT-DETR）、6 組完整訓練**，皆為 855 train /
95 val、100 epochs、Ultralytics 預訓練權重：

| 架構 | 解析度 | 長尾（class-balanced loss） | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| YOLO11n | 960 | 否 | 66.5% | 23.9% |
| YOLO11n | 960 | 是 | 67.3% | 24.5% |
| YOLO26s | 1280 | 否 | 74.8% | 27.0% |
| YOLO26s | 1280 | 是 | 75.2% | 27.7% |
| YOLO26m | 1280 | 是 | 75.3% | 27.7% |
| **RT-DETR-l** | 960 | 否 | **77.6%** | **28.0%** |

**Class-balanced loss 在 2 個架構上的效果**（baseline → 長尾）：

| 架構 | mAP50-95 | 最稀有類別 hov 的 mAP50-95 |
| --- | --- | --- |
| YOLO11n | 23.9% → 24.5% | 31.7 → 33.7（+2.0pp） |
| YOLO26s | 27.0% → 27.7%（+0.7pp） | 34.1 → 36.1（+2.0pp） |

![Class-balanced loss 對各類別 mAP50-95 的影響](reports/figures/class_balanced_per_class.png)

> **但書**：這些結果來自單次訓練（未做多 seed 重複），整體 mAP 的差距落在
> 隨機變異可能的範圍內，尚不足以宣稱統計顯著；較站得住腳的是「最稀有類別
> hov 在兩個獨立架構上都進步 +2.0pp」這個一致的模式。
>
> **數字出處**：[`reports/experiment_log.md`](reports/experiment_log.md)（第 1、2 節）、
> [`reports/result_analysis_yolo26s.md`](reports/result_analysis_yolo26s.md)
> （YOLO26s 的 +0.7pp 與單次訓練的統計但書）。

## 亮點

- **系統性比較 3 種架構家族、6 組完整訓練實驗**，用訓練曲線診斷效能瓶頸
  （過擬合 vs. 模型容量不足），而非盲目調參
- **Class-balanced loss 重新加權的效果在兩個獨立架構上方向一致**——最稀有的
  hov 類別都進步 +2.0pp，最大宗的 car 幾乎不受影響
- **從零實作 COCO 風格 mAP50:95 評估**（IoU 配對 + precision-recall
  積分），並用真實資料驗證跟 Ultralytics 官方計算結果誤差 < 1pp
- **排查一個框架層級的 GPU 相容性問題**（RT-DETR 的 deformable attention 與
  新世代 GPU 混合精度訓練衝突），從穩定重現、縮小範圍到依模型家族自動繞過
- **整合 LLM（Gemini API）自動生成量化結果的技術分析文字**
- 測試驅動開發：**74 個單元測試**，GitHub Actions 在每個 PR 自動執行；
  每個技術決策都有 commit 紀錄可追溯

## 技術挑戰與解法

**1. 把長尾權重接進 Ultralytics，而不是 monkeypatch**
讀了實際安裝版本的原始碼後，發現 `DetectionTrainer.compute_class_weights`
是官方設計好的擴充點，而 loss 會讀 `model.class_weights`。所以用子類別
override 這個方法，再透過 `model.train(trainer=...)` 傳進去。
踩到的坑：`cls_pw` 預設是 `0`，這時 Ultralytics 會**直接跳過**權重計算，
override 完全不會生效。現在開啟長尾的 config 會自動把它設成非 0。

**2. RT-DETR 在 RTX 5090 上穩定崩潰（`CUBLAS_STATUS_INTERNAL_ERROR`）**
先穩定重現，再在 CLI 外用同樣的權重和資料單獨測 `amp=False`，確認問題消失，
把範圍縮小到 FP16 backward。根因判斷是 deformable attention（`grid_sample`）
在新世代 GPU 上的混合精度路徑不穩定。修法是依模型家族自動關閉 AMP
（`should_disable_amp()`），YOLO 系列照常用 AMP。

**3. 不讓設定「看起來有開、其實沒效」**
RT-DETR 的 loss 寫死在 `init_criterion()`，不讀 class weights。與其讓
`long_tail.enabled: true` 靜默失效，`validate_long_tail_support()` 會直接拋出
`NotImplementedError`，避免得出錯誤的實驗結論。

**4. 用訓練曲線診斷「加大模型沒用」的原因**
YOLO26m（22M 參數）和 YOLO26s（10M）最終都是 27.7%。看訓練曲線發現 YOLO26m
在 epoch 39 就達到峰值（27.74%），之後訓練 loss 持續下降、驗證 mAP 緩慢下滑：
典型的過擬合。瓶頸是 855 張訓練圖的資料量，不是模型容量。

**5. 從零實作 mAP50:95 並和官方實作對帳**
自己寫 IoU 配對和 precision-recall envelope 積分，拿真實 95 張驗證圖和
Ultralytics 官方數字比對：差距在 1pp 以內、模型排序完全一致。剩下的差距
追到是推論時 `conf=0.25` 門檻截斷了 PR 曲線，方向符合預期。

## 限制與下一步

- **還沒達到 35% 的目標**：目前最好是 RT-DETR baseline 的 28.0%。加大模型、
  換架構、TTA 都試過，在 855 張訓練圖的規模下已接近天花板。
- **每組設定只跑一次**：整體 mAP 的差距落在隨機變異範圍內，要宣稱顯著需要
  3–5 個 seed 重複。
- **下一步方向**：RT-DETR 的長尾客製化（override `init_criterion()`）、
  小物件策略（YOLO26 的 P2 偵測頭）、多模型 ensemble。

完整推理過程見 [`reports/experiment_log.md`](reports/experiment_log.md) 第 2–4 節。

## Quick start

需求：Python 3.10+（建議 conda 環境）。訓練建議使用 NVIDIA GPU；
單元測試不需要 GPU，也不需要資料集。

```bash
# 1. 安裝
conda create -n ltod python=3.10 -y
conda activate ltod
pip install -r requirements.txt

# 2. 跑單元測試（不需要資料集 / GPU）
pytest -q
# 預期輸出：74 passed

# 3. 跑最小的訓練 config（YOLO11n baseline，無長尾處理）
#    需要先把資料集放到 data/content/dataset/{images,labels}/{train,val}/
#    （資料集不進版控，路徑定義在 configs/data/dataset.yaml）
python -m src.training.train --config configs/train/baseline.yaml
```

其他常用指令：

```bash
# 開啟 class-balanced 長尾加權（YOLO26s）
python -m src.training.train --config configs/train/longtail_yolo26s.yaml

# 推論（產生 submission CSV）
python -m src.inference.predict \
  --weights outputs/runs/longtail_yolo26s/weights/best.pt \
  --model-config configs/models/yolo26s.yaml \
  --images data/content/dataset/images/val

# 用從零實作的 mAP50:95 評估 predictions CSV
python -c "
from pathlib import Path
from src.evaluation.map_eval import evaluate
print(evaluate(
    Path('outputs/submissions/submission.csv'),
    Path('data/content/dataset/labels/val'),
    Path('data/content/dataset/images/val'),
))"
```

## 架構

```
資料統計 (src/data/)
    ↓
長尾 loss 重新加權 (src/losses/)
    ↓
訓練 (src/training/) ── config 驅動，YOLO11 / YOLO26 / RT-DETR 共用同一套 CLI
    ↓
推論 (src/inference/) ── 產生標準格式 submission CSV
    ↓
評估 (src/evaluation/) ── 從零實作 mAP50:95
    ↓
LLM 分析 (src/analysis/) ── Gemini API 自動生成報告文字
```

每一層都是純函式 + 薄層 CLI 的組合，方便單元測試；模型架構、資料集、長尾策略
都透過 `configs/*.yaml` 切換，不寫死在程式碼裡。

## 技術棧

Python 3.10 · PyTorch · Ultralytics（YOLO11 / YOLO26 / RT-DETR）· pytest ·
GitHub Actions · Google Gemini API · matplotlib

## 資料集

| 類別 | 數量（train+val） |
| --- | --- |
| car | 23275 |
| motorcycle | 5348 |
| person | 3363 |
| hov | 1345 |

855 張訓練圖 / 95 張驗證圖，1920×1080 空拍影像，長尾比例 car:hov ≈ 17.3:1。

### 來源、授權與取得方式

- **來源**：NTU CVPDL 課程作業（HW2）所附的 Kaggle 課堂競賽資料，
  下載檔為 `archive.zip`（只含 train/val 共 950 張與 YOLO 格式標註；
  競賽的 550 張測試集不在其中）。
- **授權**：目前沒有找到允許再散布的授權條款，因此**本 repo 不附任何影像、
  標註或衍生的資料檔**（`data/` 已列在 `.gitignore`）。
- **如何取得**：需透過該課程提供的 Kaggle 競賽頁面下載 `archive.zip`。
  解壓後放成以下結構即可，路徑定義在 `configs/data/dataset.yaml`：

  ```
  data/content/dataset/
  ├── images/{train,val}/*.png
  └── labels/{train,val}/*.txt   # YOLO 格式：class cx cy w h（正規化座標）
  ```

- **沒有課程權限時**：程式只依賴標準 YOLO 格式，換成其他 YOLO 格式的空拍資料集
  （需自行調整 `configs/data/dataset.yaml` 的路徑與類別名稱）即可跑完整流程；
  單元測試全部使用合成資料，不需要真實資料集。

## 目錄結構

- `configs/` — 資料集、模型、訓練設定（YAML）
- `src/data/` — 資料統計、長尾分析
- `src/losses/` — Class-balanced / focal loss 重新加權
- `src/training/` — 訓練 CLI（支援 YOLO11 / YOLO26 / RT-DETR）
- `src/inference/` — 推論 + submission CSV 產生
- `src/evaluation/` — 從零實作的 mAP50:95 評估
- `src/analysis/` — LLM 自動生成報告分析
- `reports/experiment_log.md` — 完整實驗紀錄與結論
- `reports/figures/` — README 使用的結果圖
- `tests/` — 74 個單元測試（依 `src/` 子模組分資料夾）
- `.github/workflows/tests.yml` — CI：每個 PR 自動跑 pytest
- `CLAUDE.md`、`.claude/` — AI 輔助開發（Claude Code）的專案規範、
  職位型 subagent 與防護 hook

## 專案狀態

持續開發中的個人研究專案。下一步方向見上方「限制與下一步」；完整實驗紀錄見
[`reports/experiment_log.md`](reports/experiment_log.md)，開發慣例見
[`CLAUDE.md`](CLAUDE.md)。
