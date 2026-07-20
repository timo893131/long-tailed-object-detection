# Long-Tailed Object Detection — 空拍影像長尾物件偵測

一套 config 驅動的物件偵測研究框架，系統性比較多種偵測架構
（YOLO11 / YOLO26 / RT-DETR）在類別數量嚴重失衡（17:1）的空拍影像資料集上的
表現，並實作、驗證了 class-balanced loss 長尾優化策略的效果。

> 任務方向參考 NTU CVPDL 課程作業，作為個人研究延伸；持續開發中。

## 亮點

- **系統性比較 3 種架構家族、6 組完整訓練實驗**，用訓練曲線診斷效能瓶頸
  （過擬合 vs. 模型容量不足），而非盲目調參
- **Class-balanced loss 重新加權的改善效果在兩個獨立架構上重現**——稀有類別
  穩定進步，證明不是單次訓練的偶然結果
- **從零實作 COCO 風格 mAP50:95 評估**（IoU 配對 + precision-recall
  積分），並用真實資料驗證跟 Ultralytics 官方計算結果誤差 < 1pp
- **除錯並修復一個框架層級的 GPU 相容性 bug**（RT-DETR 的 deformable
  attention 與新世代 GPU 混合精度訓練衝突，從重現、定位根因到驗證修復）
- **整合 LLM（Gemini API）自動生成量化結果的技術分析文字**
- 全程測試驅動開發，**74 個單元測試**，每個技術決策都有 commit 紀錄可追溯

## 結果

| 架構 | 長尾優化 | mAP50-95 |
| --- | --- | --- |
| YOLO11n | 否 | 23.9% |
| YOLO11n | 是 | 24.5% |
| YOLO26s | 否 | 27.0% |
| YOLO26s | 是 | 27.7% |
| YOLO26m | 是 | 27.7% |
| **RT-DETR-l** | 否 | **28.0%** |

完整逐類別數字、訓練曲線診斷、老實的統計顯著性但書見
[`reports/experiment_log.md`](reports/experiment_log.md)。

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
Google Gemini API

## 快速開始

```bash
conda create -n ltod python=3.10 -y
conda activate ltod
pip install -r requirements.txt

# 跑全部測試
pytest tests/ -v

# 訓練
python -m src.training.train --config configs/train/longtail_yolo26s.yaml

# 推論（產生 submission CSV）
python -m src.inference.predict \
  --weights outputs/runs/longtail_yolo26s/weights/best.pt \
  --model-config configs/models/yolo26s.yaml \
  --images data/content/dataset/images/val

# 評估
python -c "
from pathlib import Path
from src.evaluation.map_eval import evaluate
print(evaluate(
    Path('outputs/submissions/submission.csv'),
    Path('data/content/dataset/labels/val'),
    Path('data/content/dataset/images/val'),
))"
```

## 資料集

| 類別 | 數量（train+val） |
| --- | --- |
| car | 23275 |
| motorcycle | 5348 |
| person | 3363 |
| hov | 1345 |

855 張訓練圖 / 95 張驗證圖，1920×1080 空拍影像，長尾比例 car:hov ≈ 17.3:1。

## 目錄結構

- `configs/` — 資料集、模型、訓練設定（YAML）
- `src/data/` — 資料統計、長尾分析
- `src/losses/` — Class-balanced / focal loss 重新加權
- `src/training/` — 訓練 CLI（支援 YOLO11 / YOLO26 / RT-DETR）
- `src/inference/` — 推論 + submission CSV 產生
- `src/evaluation/` — 從零實作的 mAP50:95 評估
- `src/analysis/` — LLM 自動生成報告分析
- `reports/experiment_log.md` — 完整實驗紀錄與結論
- `tests/` — 74 個單元測試

## 專案狀態

持續開發中的個人研究專案。完整規格見 [`SPEC.md`](SPEC.md)，開發慣例見
[`CLAUDE.md`](CLAUDE.md)。
