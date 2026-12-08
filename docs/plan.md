# 升級計畫：從「單次實驗」到可信的長尾＋小物件偵測研究

> 這份計畫在動工前經過確認（2026-12）。數字欄位一律來自實際結果檔，
> 還沒跑的寫「未測」；本文件只描述**怎麼做與為什麼**，不放結果。

## 更新（2026-12）：改用 VisDrone、改在 Kaggle 執行

原本的 4 類課程資料集只能從課程的 Kaggle 競賽頁面取得，目前已無法取得；免費 Colab 也無法由
AI 工具直接操作。因此在任何新結果產生之前做了兩個更換，下面各節的方法不變，只有資料與平台不同：

- **資料集 → VisDrone2019-DET**：同樣是無人機空拍、小物件、長尾，可公開下載（Ultralytics 的鏡像）。
  10 類；官方 val（548 張）當 test，官方 train 切 200 張 val，剩下的以 seed 0 抽 1000 張訓練
  （`configs/data/split_visdrone.yaml`）。抽樣是為了放進免費 GPU 額度，規模也和原本的 760 張相近。
- **下文提到 person / hov 的地方**：判準本身改寫成「每個 AP 低的類別」都適用
  （`src/experiments/diagnose.py`）。VisDrone 裡「小」的候選是 pedestrian / people，「少」的候選是
  tricycle / awning-tricycle / bus；A3 copy-paste 貼的是後三類（訓練抽樣中實例最少的三類）。
- **RFS 門檻**維持 t = 0.5：在訓練抽樣上給 awning-tricycle 1.66、tricycle 1.40、bus 1.27、bicycle 1.09 倍，其他類別 1 倍。
- **執行平台 → Kaggle 私人 script kernel（T4）**：`scripts/kaggle_push.py` 產生 kernel，
  kernel 在固定 commit 上 clone、在 session 內下載資料集（不上傳），12 小時上限前停止訓練並留下完成標記，
  後一段以 `kernel_sources` 讀前一段的輸出續跑。下文的「Colab」步驟在 Kaggle 上的對應是同名的 run_plan 步驟。
- **評估限制**：VisDrone 的 ignored regions 沒有排除（官方工具會排除），分數和官方工具不同（差距未量測），但所有設定一致。
- **S2 開跑前的決定**（S1 結果回來後做的；資料來源 `results/s1/reports/s1/diagnostics.md`）：
  - **A3 要跑。** awning-tricycle 和 tricycle 在「中型」物件上 AP50-95 也只有 6.8 ± 1.6 / 12.0 ± 2.0，
    同尺寸的 car 是 66.1 ± 0.1、bus 是 34.0 ± 1.9。所以它們不只是「小」，同尺寸下也明顯比較差，符合「少」的假設。
    反過來的證據也要寫：bicycle 訓練實例比這兩類多（1567），中型 AP 卻也只有 8.6 ± 0.9，代表細長外形本身也難；
    而整體最大的錯誤是分類混淆（van→car、people↔pedestrian），A3 只針對稀有類別，不會處理這些。
  - **copy-paste 的解析度**：改成依「目標畫面寬度 ÷ 來源畫面寬度」縮放物件（`scale_by_width`），
    縮放後短邊小於 4 px 的物件不貼。假設各畫面的視角和高度相近，資料集並不保證，會寫進限制。
  - **貼圖存成 JPEG**（`output_format: jpg`），品質 75：VisDrone 原圖的量化表和 libjpeg 品質 75 相同（在訓練集上檢查過）。

## 要解決的弱點

| # | 弱點 | 對策 |
|---|---|---|
| 1 | 改善幅度小（整體 +0.6–0.7pp）、每個設定只跑 1 個 seed | 3 seeds 平均 ± 標準差；配對 bootstrap 判斷差異是否真實 |
| 2 | 95 張 val 同時用來選 `best.pt` 與報告分數 | 原 val 改為**獨立測試集**；從訓練集另切 95 張 val 選模型 |
| 3 | 資料是瓶頸（YOLO26m 在 epoch 39 就過擬合） | 訓練輪數 100 → 60；優先嘗試資料面方法（取樣、增強） |
| 4 | person AP 只有 7–13%，可能是小物件問題而非長尾 | 先做依大小分層 AP、錯誤類型拆解，再決定方法 |
| 5 | RT-DETR 沒有長尾策略 | 實作程式與測試；免費 Colab 預算不足，結果標「未測」 |

## 評估設計

- **切分**：原 95 張 val → test（只用於最終評分）；855 張 train → 760 train + 95 val。
  val 依各類別物件比例最接近訓練集的方式挑選，並確保每類都有。
- **資料洩漏檢查**：空拍資料常從影片截取，相鄰畫面幾乎相同。每張圖算 64-bit dHash；
  訓練圖若和任一測試圖距離 ≤ 6 bits 就從訓練集移除（移除比例超過 20% 時改為保留並在報告中標示），
  訓練集內的近似重複畫面分成同一組，不會被拆到 train / val 兩邊。報告會列出完整距離分布，門檻可以檢驗。
- **Seeds**：重要設定 3 個 seed；報告平均 ± 樣本標準差（ddof=1）。
- **Bootstrap**：以「圖片」為單位重抽 1000 次（同一張圖內的物件彼此相關）。比較兩組設定時用**配對**
  bootstrap：每次重抽同一批圖，兩組都在這批圖上評分，95% 信賴區間不含 0 才算「改善是真的」。
- **評分**：推論用 `conf=0.001`（舊流程的 0.25 會截斷 PR 曲線）；mAP 用本專案從零實作的評估器。

## 診斷

- 依物件大小分層的 AP（COCO 門檻：small < 32²、medium < 96²、large，原圖像素）。
- TIDE 風格錯誤拆解：類別混淆、框不準、兩者皆錯、重複、背景誤檢、漏檢，報告「修好這類錯誤後 AP50 會增加多少」。
- **person 是「小」還是「少」**（判準在看結果前先寫下）：
  - 同一個大小區間內，person 的 AP 若和其他類別接近，且大多數 person 都是小物件 → 小物件問題。
  - 同一個大小區間內 person 仍明顯落後 → 不只是大小，再看類別混淆與標註。
  - 現有數字已有線索：hov 樣本比 person 少，AP 卻高很多（`reports/experiment_log.md` §1）。

## 改善方法（依診斷取捨，每次只改一個因素）

| 編號 | 方法 | 針對 | 理由 |
|---|---|---|---|
| A0 | Baseline（YOLO11n @960） | — | 消融代理模型：最便宜且有舊結果可對照 |
| A1 | Class-balanced loss（既有） | 長尾 | 用新評估設計重新驗證舊結論 |
| A2 | Repeat Factor Sampling（LVIS） | 長尾 | 從取樣下手，和 A1 從 loss 下手互補 |
| A3 | 稀有類別 copy-paste | 長尾 | 視診斷而定；空拍場景的貼上位置合理性要討論 |
| A4 | 輸入 960 → 1280 | 小物件 | 最直接的小物件手段 |
| A5 | 切片推論（自己實作） | 小物件 | 不用重新訓練；不新增 SAHI 依賴 |
| A6 | 有效方法組合 | — | 確認效果可疊加 |
| 確認 | YOLO26s @1280：baseline vs 最佳組合 | — | 確認結論在較大模型上成立（免費 Colab：2 seeds） |

### S2 實作決策（為什麼這樣做）

- **固定梯度步數**：RFS 與 copy-paste 都會讓一個 epoch 變長。若 epoch 數不變，「多訓練了」本身就可能帶來進步，
  消融就不乾淨。因此這兩種方法會依擴充後的清單長度縮短 epoch 數，讓總步數和 A0 相同
  （`src/data/sampling.py: matched_epochs`；實際使用的 epoch 數寫在每個 run 的 `train_data_report.json`）。
  Ultralytics 以 epoch 計算的兩段排程——最後關掉 mosaic 的 `close_mosaic` 與 warm-up——也同比例縮短，
  否則 epoch 減半的 run 會有兩倍比例的步數在「無 mosaic」階段，光這點就會影響 mAP（審查時發現並修正）。
  第一次啟動時清單的雜湊與排程會鎖在 `train_data_lock.json`；續跑時清單若不同就拒絕，不會混成兩個實驗。
- **RFS 以清單實作**：Ultralytics 只建一次 dataset，所以 LVIS 的「每個 epoch 隨機取整」改成用 run 的 seed 取整一次。
  門檻 t = 0.5：只有 4 類、而且 car 幾乎每張都有，LVIS 原本的 t = 0.001 在這裡完全不會產生重複。
- **Copy-paste 是離線、以框為單位**：資料只有框沒有遮罩，Ultralytics 內建的 copy-paste 需要 segment。
  只從訓練清單取物件（不碰 val/test），保持原像素大小（同高度空拍，大小本來就合理），
  貼上位置不得與任何既有框重疊。小物件的細節：只在物件外圍多取的一圈背景做羽化，物件本身的像素原封不動；
  標註用原始浮點框加上位移，不會因取整而變大（6 px 寬的 person 放大 2 px 就是 30%）。
  每個訓練 seed 產生自己的一組貼圖，讓 seed 間的變異包含資料生成的隨機性（和 RFS 一致）。
  已知限制：貼上的物件帶著原本的背景、不調整光線，可能出現在屋頂上；也可能帶到旁邊沒標註的物件碎片。
- **切片推論自己實作**（`src/inference/sliced.py`，約 120 行）：不新增 SAHI 依賴。960 px 的切片用 imgsz 960 推論，
  物件等於放大 2 倍；保留一次全圖推論給大物件；碰到切片「內側邊」的框直接丟掉（被切斷的半個框和完整框的 IoU
  常低於 NMS 門檻，會變成重複的誤檢），再用逐類別 NMS 合併。不用重訓，所以直接用 A0 的權重評估。
  限制：沒有 SAHI 式的框合併，而且切片裡物件的尺度是 A0 訓練時沒看過的 2 倍。
  所以 A5 若沒有幫助，結論是「這個簡單版本對 A0 沒幫助」，不是「切片沒用」。
- **A3 是條件式**：排在 S2 最後。S1 診斷顯示稀有類別在同尺寸下也偏低，所以照跑（理由見上方「S2 開跑前的決定」）。
- **A0 只評估、不訓練**：S2/S3 計畫裡的 A0 標為 `train: false`，避免 S1 還在跑時兩個 session 同時寫同一個 run。
- **評估設定改了就重算**：已存在的 `test_metrics*.json` 只有在 conf、max_det、切片設定都相同時才沿用，
  不會把舊設定的數字報成新設定的結果。
- **仍存在、會寫進報告的限制**：步數相同的情況下，epoch 數較少的 run 學習率排程的階梯較少（Ultralytics 每個 epoch
  更新一次），`best.pt` 也是從較少次的 val 裡挑。兩者影響方向不明確，但都不會碰到 test。

### S3 實作決策

- **RT-DETR 長尾**：Ultralytics 的 YOLO loss 會把 `model.class_weights` 乘在每個類別的 BCE 上，但 RT-DETR 的
  `RTDETRDetectionLoss` 完全不讀；`RTDETRTrainer` 甚至不統計類別數量，權重計算會被靜默跳過。
  `ClassWeightedRTDETRLoss` 用和 YOLO 相同的語意：varifocal（有配對目標時）／focal 的逐元素 loss 沿類別軸乘上 w_c，
  再做原本的 reduction；權重全為 1 時和原生 loss 完全相同（有測試）。訓練程式和 CPU 上 1 個 epoch 的實跑都驗證過，
  **GPU 上的結果標「未測」**：RT-DETR-l 參數量約為 YOLO11n 的 12.6 倍（33.0M vs 2.6M）、必須關 AMP，超出免費 Colab 額度。
  有額度時可跑 `configs/experiments/s3_rtdetr.yaml`。
  設計上的取捨（審查指出）：權重乘在整個類別軸上，也放大了背景 query 在該類別上的負樣本項；DETR 每層有 300 個 query，
  負樣本遠多於正樣本，所以調高 hov 權重的主要效果可能是更用力壓低背景上的 hov 分數。這和 YOLO 的語意一致，
  但對 DETR 不一定最好；「只加權正樣本項」是值得做的下一個消融。beta=0.999 時正規化後的權重本身就很溫和。
  權重在每次算 loss 時重新讀取：AutoBatch 會在 trainer 設定權重之前先算一次 loss，原生程式會把那個沒有權重的
  criterion 永久快取（審查抓到，已有測試）。
- **測速每種精度都重新載入模型，並記錄實際精度**：部分 Ultralytics 版本會沿用第一次呼叫的 FP16 設定，
  CPU 也會靜默降成 FP32；表格同時列出「要求的」和「實際的」精度。`requirements.txt` 的 Ultralytics 下限
  改成實際驗證過的範圍（`cls_pw` 等長尾 API 在 8.3.x 不存在）。
- **測速的定義**：batch 1、影像先解碼在記憶體裡、計時 `predict()` 的端到端時間（前處理＋推論＋NMS），丟掉 warm-up，
  GPU 上每次計時前後都同步。報告一定附上 GPU 型號、精度、套件版本——沒有硬體資訊的延遲數字沒有意義。
  conf=0.25（部署用門檻），和評估 mAP 用的 0.001 分開。切片推論的成本也一起量，因為「不用重訓」不代表「免費」。
- **YOLO26s 確認實驗先只跑 baseline**：「最佳組合」要等 S2 的配對比較（信賴區間不含 0）出來才決定，事前選就是憑感覺。

## 階段

| 階段 | 程式（本機） | Colab | 回傳 |
|---|---|---|---|
| S1 | 切分、多 seed、bootstrap、大小分層 AP、錯誤拆解、可續跑的執行器、notebook | 計時測試、A0 × 3、診斷 | `s1_results.zip` |
| S2 | RFS、copy-paste、切片推論、消融設定 | A1／A2／A4（A3、A6 視結果） | `s2_results.zip` |
| S3 | RT-DETR 長尾程式、T4 測速 | YOLO26s 確認、測速 | `s3_results.zip` |
| S4 | README 產品頁、錯誤分析圖、`docs/interview-notes.md` | — | — |

## GPU 預算

第一次 Colab 執行會先跑計時測試（每種設定 3 個 epoch），用**實測**的每 epoch 秒數推算全部時數，
寫在 `reports/s1/budget.md`。事前的粗估（S1＋S2 約 10–16 小時、全部約 20–30 小時）只用來排程，
以實測值為準。

## 收尾狀態（2026-12-08）

- S1、S2 已完成，結果在 `results/s1/`、`results/s2/`，README 表格與主圖都由結果檔產生。
- **S3 在收尾時仍在 Kaggle 上執行**（kernel `timchen8931/ltod-s3-p1`，commit 8f30505）：
  YOLO26s @1280 兩個 seed、A6（1280＋切片推論）、YOLO26s＋切片推論，以及 T4 延遲測量。
  README 裡這些列目前寫「未測」，等結果取回才會有數字。
- S3 跑完後的接手步驟（不需要再訓練）：
  1. `kaggle kernels output timchen8931/ltod-s3-p1 -p <空資料夾>`，只取 `s3_results.zip`；輸出中的權重和資料快取不進 repo。
  2. 解壓到 `results/s3/`，刪掉 `test_predictions*.csv`（理由見 `results/README.md`），複製 `ltod_outputs/kaggle_stamp.json`。
  3. `python -m src.analysis.readme_tables --results results`
     與 `python -m src.analysis.ablation_figure --results results --split-report results/local/split_visdrone_report.json`。
  4. 若 stamp 的 `training_finished` 是 false，推 `python scripts/kaggle_push.py --user timchen8931 --stage s3 --part 2` 接續。
  5. 依 S3 數字決定 README §2 是否補一句「切片在 1280／YOLO26s 上是否仍有效、速度代價多少」。
