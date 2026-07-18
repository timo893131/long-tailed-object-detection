# SPEC — 專案開發框架建置（Long-Tailed Object Detection）

> 狀態：已核准，待實作骨架
> 這份文件記錄「這次要建立的專案工程骨架」的規格，不涵蓋模型/訓練邏輯的實作細節
> （那些會在骨架完成後另外走一輪 spec/plan）。

## 1. 背景與目標

### 1.1 任務方向（來自 `HW2-Long-Tailed_Object_Detection_slides (1).pdf`）

- 課程：CVPDL（Computer Vision Practice with Deep Learning），NTU，鄭文皇教授
- 主題：drone-based intelligent counting 的長尾物件偵測
- 輸入：2D RGB 空拍影像（1920×1080）
- 類別（4 類，長尾分布）：`0: car, 1: hov, 2: person, 3: motorcycle`
- 評估指標：mAP@50:95（COCO 定義）
- 資料集（已存在於 `data/`）：
  - `data/archive.zip`：原始下載檔（950 張圖 + YOLO 格式標註，僅 train/val，無 test）
  - `data/content/dataset/{images,labels}/{train,val}`：已展開的資料，
    train 855 張 / val 95 張，YOLO normalized 格式 `<class> <cx> <cy> <w> <h>`
  - 類別數量統計（train+val 合計）：car 23275、motorcycle 5348、person 3363、hov 1345
    （car : hov ≈ 17.3 : 1，長尾不平衡明顯）
  - Kaggle 測試集（550 張，image-only）**目前本機沒有**，屬於投影片描述的比賽測試集，
    非本專案這階段的必要輸入

### 1.2 重要澄清（避免未來 session 誤判）

**這份投影片只是專案任務方向的參考，本專案不會實際送出 Kaggle 作業。**
因此以下投影片中列出的「違反即算 0 分」規則，**不是本專案的硬性約束**：

- 不可使用任何預訓練權重（含 encoder）
- 總 VRAM 使用量 ≤ 12GB
- Kaggle 帳號/team name/submission 次數等比賽規則
- 2025/10/31 23:59 的繳交期限

本專案仍沿用投影片的：任務定義（4 類長尾偵測）、資料集本身、mAP@50:95 評估方式，
作為技術方向與難度基準，但**允許使用預訓練權重**、**不受 12GB VRAM 限制**（本機為
RTX 5090, 32GB）。

### 1.3 這次要交付的範圍

只建立「專案工程骨架」：目錄結構、config 骨架、模組空殼（含 docstring 與函式簽名，
不含實作邏輯）、專案專屬 `CLAUDE.md`/`.claude/` 客製化、`README.md`、
`requirements.txt`、git 初始化。**不包含**任何模型訓練 / 資料前處理 / loss 的實際邏輯
——那些留到下一輪，以這份骨架為基礎另外設計與實作。

## 2. 技術棧決策

| 項目             | 決定                                                                            | 理由                                                                                                                                 |
| ---------------- | ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| 訓練框架         | [Ultralytics](https://docs.ultralytics.com/)（同時涵蓋 YOLO11 與 RT-DETR）      | 同一套 train/val/predict API 可以切換兩種架構，不用維護兩套訓練程式碼；两者皆支援用 `.yaml` 初始化（從零訓練）或 `.pt`（預訓練）啟動 |
| 是否用預訓練權重 | 允許（見 1.2）                                                                  | 855 張圖的小資料集，預訓練 backbone 對收斂與精度幫助大                                                                               |
| 長尾處理策略     | Loss 重新加權（class-balanced / focal 類變體），實作在獨立的 `src/losses/` 模組 | 資料流程簡單、可與 baseline 做乾淨的 ablation 對照；不把長尾邏輯焊死在 Ultralytics 原生 loss 裡，方便維護與替換                      |
| 語言/版本        | Python 3.10+、PyTorch（沿用現有 CUDA 12.x 環境）                                | 對齊現有機器環境                                                                                                                     |
| 兩種架構的取捨   | YOLO11 與 RT-DETR 都納入 config，可個別訓練比較                                 | 使用者要求同時嘗試兩種架構做比較                                                                                                     |

## 3. 目錄結構

```
Long-Tailed_ObjectDetection/
├── CLAUDE.md                          # 專案記憶檔（本次會被填空）
├── README.md                          # 新建：專案專屬 README（設置、資料、指令）
├── README-使用指南.md                  # 既有範本說明文件，保留不動
├── SPEC.md                            # 本文件
├── requirements.txt                   # 新建：pinned 套件清單
├── .gitignore                         # 新建
├── configs/
│   ├── data/
│   │   └── dataset.yaml               # Ultralytics 格式，指向 data/content/dataset
│   ├── models/
│   │   ├── yolo11.yaml                # YOLO11 模型設定（可切 n/s/m、pretrained 開關）
│   │   └── rtdetr.yaml                # RT-DETR 模型設定
│   └── train/
│       ├── baseline.yaml              # 不含長尾處理的對照組
│       └── longtail_lossreweight.yaml # 開啟 class-balanced/focal 重新加權
├── data/                              # 既有，加入 .gitignore
│   ├── archive.zip
│   └── content/dataset/{images,labels}/{train,val}
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── class_stats.py             # 空殼：計算各類別數量/不平衡比例
│   │   └── prepare_dataset.py         # 空殼：驗證 train/val、產生 Ultralytics data yaml
│   ├── losses/
│   │   ├── __init__.py
│   │   └── class_balanced.py          # 空殼：class-balanced / focal 長尾 loss 重新加權
│   ├── training/
│   │   ├── __init__.py
│   │   └── train.py                   # 空殼：訓練 CLI 入口
│   ├── inference/
│   │   ├── __init__.py
│   │   └── predict.py                 # 空殼：推論 + 輸出 Kaggle 格式 CSV（保留格式相容性）
│   └── evaluation/
│       ├── __init__.py
│       └── map_eval.py                # 空殼：mAP50:95 + per-class AP（長尾前後比較用）
├── outputs/
│   ├── runs/                          # gitignore：Ultralytics 訓練輸出
│   ├── checkpoints/                   # gitignore
│   └── submissions/                   # gitignore：預測 CSV
└── reports/
    └── report_template.md             # 對照投影片報告要求的骨架（非必交，保留紀錄習慣）
```

所有 `src/**/*.py` 這次只建立「模組 docstring + 函式簽名 + `raise NotImplementedError`」，
不寫實際邏輯。

## 4. `.claude/` 客製化

- 刪除：`agents/frontend-engineer.md`、`agents/database-engineer.md`、
  `rules/frontend.md`、`rules/api-design.md`（與 ML 研究專案無關）
- 新增：`agents/ml-engineer.md`（取代 backend-engineer 的定位，負責資料前處理、
  模型/訓練迴圈、long-tail loss 實作），移除 `agents/backend-engineer.md`
- 保留：`architect`、`code-reviewer`、`debugger`、`test-engineer`、
  `technical-writer`、`devops-engineer`、`security-reviewer`
- `CLAUDE.md` 的「何時該找誰」表格同步更新，移除 frontend/database 兩列，
  `backend-engineer` 列改為 `ml-engineer`
- `.claude/hooks/protect-files.sh` 的 `PostToolUse` 目前跑 `npx prettier --write`
  （純前端專案殘留設定，這裡用不到）：檢查本機是否有 `ruff`，有的話換成
  `ruff format`（僅作用於 `.py`），沒有的話直接移除這個 hook 區塊，避免每次存檔
  跑一個用不到的指令
- `protect-files.sh` 的保護清單維持現狀（`.env`、lockfiles、`.git/`、
  `secrets/`、`credentials/`），這對本專案仍然適用（例如未來若有 wandb API key
  寫進 `.env`）

## 5. `CLAUDE.md` 填空內容

- 專案概述：填入實際任務描述、技術棧（Ultralytics YOLO11/RT-DETR、PyTorch）
- 開發環境：conda 環境建議（不強制用現有 `clip_env`，建議另開 `ltod` 環境）、
  GPU 需求（本機 RTX 5090 32GB，理論無 12GB 限制）
- 常用指令：**目前訓練/推論邏輯尚未實作，誠實標記「尚未實作，見
  `src/training/train.py`」**，不編造還不存在的指令
- 架構原則：resampling/loss-reweighting 分工邊界、config-driven 設計原則
- 專案特有的坑：記錄 1.2 節的重要澄清（投影片規則僅供參考、不受 Kaggle 賽規約束）
- 何時該找誰：依 4 節更新

## 6. Git

- 本目錄目前不是 git repo，執行 `git init`
- 新建 `.gitignore`，排除：`data/`（3.5GB+ 資料，不進版控）、`outputs/`、
  `__pycache__/`、`*.pyc`、常見 venv/conda 目錄名、IDE 設定檔
- 骨架建立完成後，做**一個** commit：
  `chore: scaffold project structure and framework`（符合
  `.claude/rules/git-workflow.md` 的 conventional commits 慣例）

## 7. 明確排除範圍（Out of scope，這次不做）

- 任何模型訓練、資料前處理、loss 實作邏輯
- Kaggle 測試集下載或串接
- 實際跑訓練/驗證/產生 submission
- Report 內容撰寫（只建立空白骨架檔）

這些會在骨架 commit 完成、使用者確認後，另開一輪 spec/plan 討論實作。
