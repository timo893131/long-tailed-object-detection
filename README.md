# Long-Tailed Object Detection — 空拍影像長尾物件偵測

以 [Ultralytics](https://docs.ultralytics.com/)(YOLO11 / RT-DETR)為基礎,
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

## 常用指令

> 尚未實作,之後補上(見 `src/training/train.py`、`src/inference/predict.py`)
