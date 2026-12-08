# Long-Tailed Object Detection — 空拍影像長尾＋小物件偵測

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8%2B-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO11%20%7C%20YOLO26%20%7C%20RT--DETR-111F68)
[![tests](https://github.com/timo893131/long-tailed-object-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/timo893131/long-tailed-object-detection/actions/workflows/tests.yml)

## 1. 一句話說明

在類別嚴重失衡（VisDrone 訓練樣本中 car : awning-tricycle ≈ 56 : 1）、而且目標很小（行人只有十幾個像素）的無人機空拍影像上，
**先用可信的評估設計和錯誤診斷找出 AP 掉在哪裡，再用單一因素消融驗證每個改善方法是否真的有效**。

> **TL;DR (English)** — A detection research framework for long-tailed, small-object drone imagery.
> Instead of tuning until a number goes up, it (1) separates model selection from reporting with a
> leak-checked held-out test set, 3 seeds and paired image-level bootstrap CIs, (2) diagnoses errors
> with size-stratified AP and a TIDE-style breakdown, and (3) tests one change at a time — class-balanced
> loss, Repeat Factor Sampling, copy-paste, resolution, sliced inference, and a class-weighted loss written
> for RT-DETR — with iteration-matched training so "trained longer" is never the explanation.
> The COCO-style evaluator is written from scratch and cross-checked against Ultralytics.
> Experiments run on VisDrone2019-DET (10 classes) as private Kaggle T4 kernels. Results of the new design
> are filled in from result files only; anything not yet run says 「未測」.

## 2. 結果亮點

> **資料集已更換**：專案原本使用的課程資料集（4 類、855 張）已無法取得，新的實驗全部改在公開的
> **VisDrone2019-DET**（10 類）上進行（見「資料集」）。下面這張表是**舊資料集的歷史紀錄**，
> 和 §5 的新結果**不能直接比較**；保留它是因為它說明了為什麼要重做評估設計。

**歷史紀錄（舊資料集、舊評估設計）**：3 種架構家族、6 組完整訓練，855 train / 95 val、100 epochs、預訓練權重。

| 架構 | 解析度 | 長尾（class-balanced loss） | mAP50 | mAP50-95 | car | hov | person | motorcycle |
|---|---|---|---|---|---|---|---|---|
| YOLO11n | 960 | 否 | 66.5% | 23.9% | 36.9 | 31.7 | 7.7 | 19.3 |
| YOLO11n | 960 | 是 | 67.3% | 24.5% | 37.1 | 33.7 | 7.0 | 20.2 |
| YOLO26s | 1280 | 否 | 74.8% | 27.0% | 38.6 | 34.1 | 12.4 | 22.8 |
| YOLO26s | 1280 | 是 | 75.2% | 27.7% | 38.3 | 36.1 | 12.4 | 24.0 |
| YOLO26m | 1280 | 是 | 75.3% | 27.7% | 38.7 | 35.2 | 12.5 | 24.5 |
| **RT-DETR-l** | 960 | 否 | **77.6%** | **28.0%** | 37.8 | 36.8 | 13.2 | 24.4 |

來源：[`reports/experiment_log.md`](reports/experiment_log.md) §1（各類別欄位為 mAP50-95，%）。

**這張表為什麼不夠**——也是這個專案接下來要回答的問題：

- 每組只跑 **1 個 seed**，class-balanced loss 的整體進步（+0.6～0.7pp）落在隨機變異範圍內。
- 95 張 val **同時用來挑 `best.pt` 和報告分數**，數字偏樂觀。
- **person 的 AP 只有 7–13%**，但 hov 的樣本比 person 更少、AP 卻高得多——問題可能是「小」，不是「少」。

新的評估設計（§4）把這三點都處理掉；新設計在 VisDrone 上的結果在 §5，還沒跑完的寫「未測」。

## 3. 問題：長尾＋小物件，和 AOI 稀有瑕疵是同一類問題

| 空拍偵測 | AOI 瑕疵檢測 |
|---|---|
| car 佔 44%，awning-tricycle 不到 1% | 正常品佔絕大多數，某些瑕疵一年只出現幾次 |
| 行人在畫面裡只有 10–20 px | 微小刮傷、針孔、異物只有幾個像素 |
| tricycle / awning-tricycle、pedestrian / people 互相混淆 | 相似瑕疵類型互相混淆 |
| 稀有類別在測試集只有幾百個實例，單次結果的雜訊很大 | 稀有瑕疵的驗證樣本少，改善容易是假象 |

兩者要回答的是同一組問題：**稀有類別是因為「少」還是因為「小」而偵測不到？改善是真的，還是 seed 和小樣本的雜訊？
多偵測到的代價（速度、誤報）是多少？** 這個 repo 的評估與診斷工具不依賴空拍資料，換成 YOLO 格式的瑕疵資料集也能直接用。

## 4. 方法

**評估設計**（[`docs/plan.md`](docs/plan.md)）

- **獨立測試集**：VisDrone 官方 val（548 張）當 test，只用來最終評分；另從官方 train 切 200 張 val 挑 checkpoint，
  再從剩下的訓練圖以固定 seed 抽 1000 張訓練（免費 GPU 額度放不下 6,471 張 × 3 seeds × 多組消融；抽樣清單是切分輸出的 `train.txt`）。
- **洩漏檢查**：空拍資料常是影片截圖，相鄰畫面幾乎相同。用 64-bit dHash 找出和測試圖幾乎相同的訓練圖並移除；
  訓練集內的近似重複畫面分在同一組，不會被拆到 train / val 兩邊（`src/data/split.py`）。
- **3 個 seed** 報告平均 ± 標準差；**以圖片為單位的配對 bootstrap**（1000 次）判斷差異是否真實，信賴區間不含 0 才算數。
- **mAP 評估器從零實作**（IoU 配對＋precision envelope 積分）；向量化版本與逐框參考實作在隨機場景上逐項比對
  （`tests/evaluation/test_matching.py`），推論用 conf=0.001，不讓 0.25 的門檻截斷 PR 曲線。

**診斷**（先診斷、再選方法；判準在看結果之前寫好）

- 依物件大小分層的 AP（COCO 門檻：small < 32²、medium < 96² px）。
- TIDE 風格錯誤拆解：類別混淆、框不準、重複、背景誤檢、漏檢，報告「修好這一類錯誤 AP50 會增加多少」（對照 tidecv 原始碼實作）。

**改善方法**（每個只改一個因素）

| 編號 | 方法 | 針對 | 實作 |
|---|---|---|---|
| A1 | Class-balanced loss（Cui et al. 2019） | 長尾 | 透過 Ultralytics 官方擴充點 `compute_class_weights` 接入 |
| A2 | Repeat Factor Sampling（LVIS） | 長尾 | `src/data/sampling.py` |
| A3 | 稀有類別 copy-paste | 長尾 | `src/data/copy_paste.py`（離線、以框為單位、只用訓練集物件） |
| A4 | 輸入 960 → 1280 | 小物件 | config |
| A5 | 切片推論 | 小物件 | `src/inference/sliced.py`（自己實作，不新增 SAHI 依賴） |
| — | RT-DETR 的 class-weighted loss | 長尾 | `src/losses/rtdetr_class_weighted.py`（原生 loss 完全不讀類別權重） |

## 5. 消融結果（新評估設計）

VisDrone2019-DET、YOLO11n @960 為代理模型（最便宜），每個設定 3 seeds；A2/A3 的 epoch 數已調整成和 A0 相同的梯度步數。
這些表格由 `python -m src.analysis.readme_tables` 從 `results/` 裡的結果檔產生，不手動填寫。

<!-- table:ablation:start -->
| 編號 | 改變的因素 | seeds | mAP50-95 | pedestrian | people | bicycle | car | van | truck | tricycle | awning-tricycle | bus | motor | Δ vs 基準 [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | Baseline：YOLO11n @960 | 3 | 16.3 ± 0.1 | 16.8 ± 0.5 | 8.5 ± 0.1 | 2.9 ± 0.1 | 50.5 ± 0.1 | 18.8 ± 0.8 | 14.7 ± 0.4 | 7.9 ± 1.0 | 4.2 ± 0.8 | 24.2 ± 1.1 | 14.4 ± 0.4 | （基準） |
| A1 | ＋ class-balanced loss | 3 | 16.4 ± 0.1 | 17.0 ± 0.3 | 8.3 ± 0.1 | 3.2 ± 0.1 | 50.5 ± 0.3 | 19.2 ± 0.5 | 15.4 ± 0.8 | 8.1 ± 0.9 | 3.2 ± 1.0 | 24.6 ± 1.8 | 14.3 ± 0.5 | +0.1 [-0.2, +0.3] |
| A2 | ＋ Repeat Factor Sampling | 3 | 16.5 ± 0.2 | 16.9 ± 0.1 | 8.4 ± 0.2 | 3.2 ± 0.2 | 50.7 ± 0.2 | 19.0 ± 0.8 | 15.7 ± 0.6 | 7.6 ± 0.8 | 4.5 ± 1.2 | 24.5 ± 1.8 | 14.4 ± 0.3 | +0.2 [-0.1, +0.4] |
| A3 | ＋ 稀有類別 copy-paste | 3 | 16.5 ± 0.1 | 16.9 ± 0.2 | 8.3 ± 0.4 | 3.1 ± 0.0 | 50.7 ± 0.2 | 19.2 ± 0.4 | 15.2 ± 0.7 | 8.0 ± 0.3 | 4.1 ± 0.7 | 24.7 ± 1.0 | 14.5 ± 0.2 | +0.2 [-0.1, +0.5] |
| A4 | 輸入 960 → 1280 | 3 | 20.5 ± 0.5 | 22.4 ± 0.3 | 12.5 ± 0.1 | 6.4 ± 0.4 | 55.2 ± 0.2 | 23.4 ± 0.6 | 18.4 ± 1.8 | 10.6 ± 0.1 | 6.0 ± 0.3 | 30.6 ± 1.7 | 19.1 ± 0.4 | +4.2 [+3.8, +4.6] |
| A5 | ＋ 切片推論（A0 權重，不重訓） | 3 | 18.9 ± 0.1 | 20.7 ± 0.6 | 10.5 ± 0.4 | 5.0 ± 0.5 | 54.2 ± 0.3 | 23.7 ± 0.8 | 16.1 ± 0.3 | 8.5 ± 0.6 | 4.8 ± 0.9 | 29.2 ± 1.1 | 16.5 ± 0.4 | +2.6 [+2.4, +3.0] |
| A6 | A4 ＋ A5：1280 權重＋切片推論 | — | 未測 | 未測 | 未測 | 未測 | 未測 | 未測 | 未測 | 未測 | 未測 | 未測 | 未測 | 未測 |

AP50-95（%），獨立測試集，seed 平均 ± 樣本標準差；Δ 為配對 bootstrap（測試圖重抽 1000 次）的整體 mAP 差異，信賴區間不含 0 才算有效。
來源：`results/s1/reports/s1/summary.json`、`results/s2/reports/s2/summary.json`
<!-- table:ablation:end -->

**大模型確認**（YOLO26s @1280，免費 GPU 額度下 2 seeds）：

<!-- table:confirm:start -->
| 編號 | 改變的因素 | seeds | mAP50-95 | 各類別 | Δ vs 基準 [95% CI] |
|---|---|---|---|---|---|
| YOLO26s | Baseline：YOLO26s @1280 | — | 未測 | 未測 | 未測 |
| YOLO26s | ＋ 切片推論（同權重，不重訓） | — | 未測 | 未測 | 未測 |

AP50-95（%），獨立測試集，seed 平均 ± 樣本標準差；Δ 為配對 bootstrap（測試圖重抽 1000 次）的整體 mAP 差異，信賴區間不含 0 才算有效。
來源：尚無結果檔。
<!-- table:confirm:end -->

**RT-DETR 的長尾 loss**（程式與 CPU 實跑已驗證；GPU 訓練超出免費額度，沒跑就是「未測」）：

<!-- table:rtdetr:start -->
| 編號 | 改變的因素 | seeds | mAP50-95 | 各類別 | Δ vs 基準 [95% CI] |
|---|---|---|---|---|---|
| RT-DETR-l | Baseline：RT-DETR-l @960 | — | 未測 | 未測 | 未測 |
| RT-DETR-l | ＋ class-balanced loss（新） | — | 未測 | 未測 | 未測 |

AP50-95（%），獨立測試集，seed 平均 ± 樣本標準差；Δ 為配對 bootstrap（測試圖重抽 1000 次）的整體 mAP 差異，信賴區間不含 0 才算有效。
來源：尚無結果檔。
<!-- table:rtdetr:end -->

**推論效率**（T4，含切片推論的速度代價；RT-DETR-l 在新設計下沒有訓練，用官方 COCO 權重量架構延遲，並在表中標明）：

<!-- table:benchmark:start -->
T4 延遲：未測（還沒有 `reports/s3/benchmark.json`）。
<!-- table:benchmark:end -->

## 6. 錯誤分析

S1 會產生兩張圖（只有統計圖，不含資料集影像）：依物件大小分層的 AP，以及「修好每一類錯誤後 AP50 增加多少」。
目前：**未測**（等 Kaggle 結果；產生後放在 `results/s1/reports/s1/figures/`，並在這裡顯示）。

判讀方式事先寫好（`src/experiments/diagnose.py`）：AP 低的類別，若在同一個大小區間內和其他類別接近，
就是「小物件」問題（→ A4、A5）；若仍明顯落後，就不只是大小，再看類別混淆與樣本數（→ A1–A3）。
VisDrone 兩種候選都有：很小的 pedestrian / people，以及很少的 tricycle / awning-tricycle / bus。

## 7. 預測結果視覺化

VisDrone 的授權只允許學術、非商業使用，沒有允許再散布影像，所以**含資料集影像的預測圖不放進公開 repo**。
下載資料集後可以在本機產生最好與最差的案例（綠＝正確、紅＝誤檢、黃＝漏檢）：

```bash
python -m src.analysis.visualize_cases \
  --predictions <run>/test_predictions.csv --images <splits/split_visdrone/test.txt> --out outputs/cases
```

## 8. 架構

```mermaid
flowchart LR
    subgraph data["src/data"]
        S[split.py<br/>洩漏檢查切分] --> TD[sampling.py / copy_paste.py<br/>衍生訓練清單]
    end
    subgraph train["src/training + src/losses"]
        T[train.py<br/>config 驅動、可續跑] --- L[class-balanced<br/>RT-DETR weighted loss]
    end
    subgraph infer["src/inference"]
        P[predict.py] --- SL[sliced.py] --- B[benchmark.py]
    end
    subgraph evaluation["src/evaluation"]
        M[matching.py<br/>向量化 AP] --> BS[bootstrap.py] & SA[size_ap.py] & E[error_analysis.py]
    end
    R[src/experiments/run_plan.py<br/>split → train → evaluate → summarize → diagnose → benchmark → package]
    data --> train --> infer --> evaluation
    R -.drives.-> data & train & infer & evaluation
    evaluation --> Z[s*_results.zip<br/>只有數字與統計圖] --> RT[readme_tables.py<br/>README 表格]
```

每一層都是純函式＋薄 CLI，模型、資料、長尾策略都由 `configs/*.yaml` 切換。後面的層可以 import 前面的層，反之不行。

## 9. Quick start

需求：Python 3.10+。單元測試不需要 GPU，也不需要資料集（全部用合成資料）。下載資料集（約 2 GB）：

```bash
python -m src.data.download_visdrone --out data/visdrone
```

```bash
pip install -r requirements.txt
python -m pytest -q          # 全部通過；GitHub Actions 在每個 PR 用 CPU 版 PyTorch 跑同一套
```

完整實驗以 **Kaggle 私人 script kernel（免費 T4）** 執行：kernel 在固定的 commit 上 clone 程式、在 session 內下載資料集，
訓練時間不夠時會在 12 小時上限前停下、留下完成標記，下一段 kernel 讀前一段的輸出接著跑（`scripts/kaggle_push.py`）。

| 階段 | Kernel | 內容 | 輸出 |
|---|---|---|---|
| S1 | `ltod-s1-p*` | 切分＋洩漏檢查、計時測試、A0 × 3 seeds、診斷 | `s1_results.zip` |
| S2 | `ltod-s2-p*` | A1–A5 消融 | `s2_results.zip` |
| S3 | `ltod-s3-p*` | YOLO26s 確認、T4 測速 | `s3_results.zip` |

```bash
python scripts/kaggle_push.py --user <kaggle 帳號> --stage s1   # 需要 Kaggle CLI 與 API token
```

`notebooks/` 裡的 Colab notebook 是為舊資料集寫的（讀 `archive.zip`），還沒改成 VisDrone，目前不能直接用。

每個階段也可以在任何有 GPU 的機器上直接跑：

```bash
python -m src.experiments.run_plan --plan configs/experiments/s1.yaml --output-root outputs all
python -m src.analysis.readme_tables --results results   # 把解壓後的結果寫回 README
```

## 10. 設計決策與取捨

| 決策 | 為什麼 | 代價 |
|---|---|---|
| 官方 val → 獨立 test，另切 val | 選模型和報告分數分開，報告的數字才沒有偏誤 | 少了 200 張可訓練的圖 |
| 訓練只用 1000 張的固定抽樣 | 免費 T4 額度（每週 30 小時）要放下 3 seeds × 多組消融 | 絕對分數會低於用完整 6,471 張的公開結果，不能直接比；消融之間的比較不受影響 |
| 改用 VisDrone | 原資料集已無法取得；VisDrone 同樣是空拍、小物件、長尾，而且可以公開下載 | 舊結果不能和新結果比較（§2 標成歷史紀錄） |
| 3 seeds＋配對 bootstrap | 單次 +0.7pp 無法和雜訊區分；以圖片為單位重抽，因為同一張圖內的物件彼此相關 | GPU 時間 × 3 |
| YOLO11n 當消融代理模型 | 最便宜，結論再用 YOLO26s 確認 | 小模型的結論不一定能推到大模型（所以有確認實驗） |
| RFS／copy-paste 固定梯度步數 | 不然「訓練比較久」本身就可能是進步的原因；Ultralytics 以 epoch 計的 `close_mosaic` 和 warm-up 也同比例縮短 | epoch 少的 run，LR 排程階梯和挑 checkpoint 的次數也較少（寫在限制裡） |
| 切片推論自己寫 | 約 120 行，不新增依賴；可以完整說明合併規則 | 沒有 SAHI 的框合併（NMM），A5 若沒效，結論只限於這個簡單版本 |
| 長尾權重走官方擴充點 | `compute_class_weights` 是 Ultralytics 設計好的 hook，不 monkeypatch 內部函式 | 必須注意 `cls_pw=0` 會讓整段邏輯被跳過（已自動處理） |
| 不支援的設定直接報錯 | 例如 RT-DETR 原本不吃類別權重，與其「看起來有開、其實沒效」，不如拋錯 | — |
| 測速每種精度重新載入模型、記錄實際精度 | 部分 Ultralytics 版本會沿用第一次的 FP16 設定，CPU 也會靜默降成 FP32 | 多花幾秒載入模型 |
| 結果表由程式產生 | 數字只能來自結果檔並標出處；沒跑的寫「未測」 | README 要等 GPU 結果回來才會有新數字 |

## 11. 限制

- **新評估設計的結果還在跑**：§5、§6 目前是「未測」。§2 的舊結果來自另一個資料集，是單一 seed、選模型和評分用同一份 val 得到的。
- **訓練只用 1000 張抽樣**：分數會低於使用完整 VisDrone 訓練集的公開結果，不能拿來和它們比較。
- **評估沒有排除 VisDrone 的 ignored regions**：官方評估會忽略這些區域裡的偵測，這裡把它們算成誤檢，所以分數和官方工具不同（差距沒有量測過）；所有設定都一樣，比較仍然公平。
- **測試集 548 張，但稀有類別仍少**：bus 只有 251 個、awning-tricycle 532 個實例，這些類別的信賴區間會比較寬。
- **RT-DETR 的長尾 loss 只在 CPU 上驗證過程式**：GPU 訓練超出免費額度。
- **步數相同、epoch 數不同的 run**：LR 排程的階梯較少，`best.pt` 也是從較少次的 val 裡挑選。
- **copy-paste 不處理光線與場景合理性**：貼上的物件可能出現在屋頂上，也可能帶到旁邊沒標註的物件碎片。
- **測速只量 PyTorch 推論**：TensorRT／ONNX 等部署最佳化不在範圍內（邊緣部署的比較在另一個專案）。
- **60 epochs 的依據來自舊資料集**：舊實驗中 YOLO26m 在 epoch 39 就過擬合；VisDrone 的訓練抽樣規模相近（1000 vs 760 張），但這仍是推論，不是在 VisDrone 上量到的。

## 資料集

**VisDrone2019-DET**（天津大學 AISKYEYE 團隊；[github.com/VisDrone/VisDrone-Dataset](https://github.com/VisDrone/VisDrone-Dataset)）：
無人機在多個城市拍攝的影像，10 類，標註為水平框。

| 類別 | 訓練抽樣（1000 張） | 測試集（官方 val，548 張） |
| --- | --- | --- |
| car | 23155 | 14064 |
| pedestrian | 11500 | 8844 |
| motor | 4450 | 4886 |
| people | 4060 | 5125 |
| van | 3982 | 1975 |
| truck | 2019 | 750 |
| bicycle | 1567 | 1287 |
| bus | 956 | 251 |
| tricycle | 621 | 1045 |
| awning-tricycle | 414 | 532 |

來源：本機執行 `python -m src.data.split --config configs/data/split_visdrone.yaml` 產生的 `split_report.json`
（class_counts 欄位）；Kaggle 上的 S1 會用同一份設定重新產生，並隨 `s1_results.zip` 一起放進 `results/s1/`。
以 JPEG 儲存，大小不一：官方 train 多為 1400×1050、1400×788、2000×1500；測試集是 1360×765（408 張）、960×540（121 張）、1920×1080（19 張）。
訓練和測試的畫面大小分布不同，診斷比較物件大小時要考慮這點；每個切分的大小分布寫在 `split_report.json` 的 `image_sizes`。

### 授權與取得方式

- **授權**：VisDrone 僅限學術、非商業用途。**本 repo 不附任何影像、標註或衍生的資料檔**（`data/` 已列在 `.gitignore`）。
- **取得**：`python -m src.data.download_visdrone --out data/visdrone` 會用 Ultralytics 內建的 `VisDrone.yaml`
  （Ultralytics 在 GitHub release 的鏡像，約 2 GB）下載並轉成 YOLO 格式，再檢查影像數量與標註是否齊全。
  路徑定義在 `configs/data/visdrone.yaml`；類別名稱也從這裡讀，程式裡沒有寫死。
- **切分**：`configs/data/split_visdrone.yaml`。官方 val → test；官方 train 先移除和 test 幾乎相同的畫面（dHash ≤ 6），
  再切 200 張 val，剩下的以 seed 0 抽 1000 張訓練。
- **舊資料集**：NTU CVPDL 課程作業（HW2）的 Kaggle 課堂競賽資料（car / hov / person / motorcycle，950 張）。
  只透過課程的競賽頁面提供，目前已無法取得；舊設定（`configs/data/dataset.yaml`、`configs/train/baseline*.yaml` 等）保留作為歷史紀錄。

## 延伸閱讀

- [`docs/plan.md`](docs/plan.md)：完整計畫、每個實作決策的理由
- [`docs/interview-notes.md`](docs/interview-notes.md)：可能被追問的問題與回答要點
- [`reports/experiment_log.md`](reports/experiment_log.md)：舊評估設計下的實驗紀錄、GPU 相容性問題的排查過程
- [`CLAUDE.md`](CLAUDE.md)、`.claude/`：AI 輔助開發（Claude Code）的專案規範與防護 hook

## 目錄結構

- `configs/` — 資料、切分、模型、訓練設定、各階段實驗計畫（`experiments/`）
- `src/data/` — 資料集下載、洩漏檢查切分、RFS、copy-paste、類別統計
- `src/losses/` — class-balanced 權重、RT-DETR class-weighted loss
- `src/training/` — 可續跑的訓練 CLI、衍生訓練清單
- `src/inference/` — 推論、切片推論、測速
- `src/evaluation/` — 從零實作的 AP、bootstrap、大小分層 AP、TIDE 風格錯誤拆解
- `src/experiments/` — 階段執行器（`run_plan.py`）與診斷
- `src/analysis/` — README 表格產生器、本機視覺化、Gemini 報告文字
- `scripts/kaggle_push.py`、`kaggle/` — 各階段的 Kaggle T4 kernel
- `notebooks/` — 各階段的 Colab notebook（舊資料集版本，尚未改成 VisDrone）
- `tests/` — 單元測試（依 `src/` 子模組分資料夾）
