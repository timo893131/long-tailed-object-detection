# Experiment Log — 2026-07-18 夜間迭代

> **歷史紀錄**:這裡的數字來自專案早期的 4 類課程資料集(car/hov/person/motorcycle),
> 該資料集已無法取得,專案自 2026-12 起改用 VisDrone2019-DET。這些結果不能和
> VisDrone 上的新結果比較;新結果見 README §5 與 `results/`。

> 這份文件記錄一夜自主排程的訓練實驗:跑了什麼、結果如何、遇到什麼問題、
> 得出什麼結論。所有原始訓練 log 保留在 `outputs/runs/<name>/`(gitignore,
> 不進版控),數字全部來自各自資料夾裡的 `results.csv` 或 log 檔案的最終驗證輸出。

## 1. 完整結果對照

全部使用真實資料集(855 train / 95 val)、100 epochs、Ultralytics 預訓練權重
(`pretrained: true`)。「長尾」欄指有沒有開 class-balanced loss 重新加權
(`configs/losses/class_balanced.py`,YOLO11/YOLO26 專用,見第 3 節)。

| 架構 | 解析度 | 長尾 | mAP50 | mAP50-95 | car | hov | person | motorcycle |
|---|---|---|---|---|---|---|---|---|
| YOLO11n | 960 | 否 | 66.5% | 23.9% | 36.9 | 31.7 | 7.7 | 19.3 |
| YOLO11n | 960 | 是 | 67.3% | 24.5% | 37.1 | 33.7 | 7.0 | 20.2 |
| YOLO26s | 1280 | 否 | 74.8% | 27.0% | 38.6 | 34.1 | 12.4 | 22.8 |
| YOLO26s | 1280 | 是 | 75.2% | 27.7% | 38.3 | 36.1 | 12.4 | 24.0 |
| YOLO26m | 1280 | 是 | 75.3% | 27.7% | 38.7 | 35.2 | 12.5 | 24.5 |
| **RT-DETR-l** | 960 | 否* | **77.6%** | **28.0%** | 37.8 | 36.8 | **13.2** | 24.4 |

（per-class 欄位為 mAP50-95,百分比）

\* RT-DETR 這輪沒有套用自製的長尾重新加權——見第 3 節說明為什麼。

## 2. 三個主要發現

### 2.1 長尾 loss 重新加權的效果穩定、可重現
在 YOLO11n 跟 YOLO26s 兩個完全不同規模的架構上都觀察到同樣的模式:
**佔比最少的 hov 類別進步最多**(YOLO11n: +2.0pp、YOLO26s: +2.0pp),
佔比最大的 car 幾乎不受影響(甚至微降)。這不是單次訓練的雜訊,而是同一個
機制在兩個獨立架構上重現的一致效果——這是這次實驗裡最站得住腳的結論。

### 2.2 加大模型 / 加長訓練,在這個資料集上已經到頂
YOLO26m(22M 參數)vs YOLO26s(10M 參數)最終結果幾乎完全一樣
(mAP50-95 都是 27.7%)。檢查 YOLO26m 的訓練曲線(`outputs/runs/longtail_yolo26m/results.csv`)
發現 **mAP50-95 在 epoch 39 就達到高峰(27.74%),之後 60 個 epoch 訓練 loss
持續下降、驗證 mAP 反而緩慢下滑**——典型的 overfitting,855 張訓練圖對
現在的模型容量而言已經不是瓶頸,更多可能是資料量本身的限制。
(好消息:Ultralytics 的 `best.pt` checkpoint 選擇機制運作正常,抓到的
就是峰值附近的權重,不是 epoch 100 那個過擬合的版本。)

### 2.3 RT-DETR(Transformer 架構)不用任何客製化就贏過 YOLO26
RT-DETR 內建的 `VarifocalLoss`(IoU-aware,`gamma=1.5`)本身就對長尾/難樣本
有一定程度的處理能力,即使完全沒套用我們自製的 class-balanced 重新加權,
**mAP50-95(28.0%)還是贏過所有 YOLO26 的結果,`person` 類別更是全場最高
(13.2%)**。這說明「換一個真正不同的 loss 設計典範」比「同架構裡加大/
調參」更有效。

## 3. 技術問題與修正

### 3.1 RT-DETR 在這台機器上要關掉 AMP
RT-DETR 訓練一開始用預設設定(AMP 混合精度)**穩定重現**
`CUBLAS_STATUS_INTERNAL_ERROR`(在 backward pass 的 FP16 GEMM 運算失敗)。
用同樣的權重/資料在 CLI 外面單獨測試 `amp=False` 確認問題消失,才把
`should_disable_amp()` 加進 `src/training/train.py`,依 `family` 判斷。
根因判斷:RT-DETR 的 deformable attention(`grid_sample`)在這張
RTX 5090(Blackwell 架構,cuBLAS/驅動對這代硬體的 FP16 tensor core 路徑
可能還不夠成熟)上的 FP16 backward 不穩定;YOLO11/YOLO26 在同一台機器上
用預設 AMP 完全正常。詳見 commit `881a47f`。

### 3.2 RT-DETR 還沒有長尾客製化
`RTDETRDetectionModel.init_criterion()` 是寫死的
(`RTDETRDetectionLoss(nc=self.nc, use_vfl=True)`),不像 YOLO11/YOLO26 有
`compute_class_weights` 這種現成的 override 點。`validate_long_tail_support()`
會在有人對 RT-DETR 開 `long_tail.enabled: true` 時直接拋
`NotImplementedError`,而不是靜默無效——避免以為長尾機制生效了但其實沒有。
真的要做,需要 override `init_criterion()` 換一個會讀
`model.class_weights` 的 loss,是下一輪的工作,這次沒做。

### 3.3 TTA(test-time augmentation)在 RT-DETR 上沒有效果
對表現最好的 RT-DETR checkpoint 試過 `model.val(augment=True)`,
mAP50-95 從 0.2804 幾乎沒變(0.2804 → 0.2804),推測 Ultralytics 的
TTA 邏輯主要是為 YOLO 的 anchor-based/NMS pipeline 設計,對 RT-DETR
這種 end-to-end、無 NMS 的架構沒有明顯幫助。

## 4. 關於 mAP50-95 ≥ 35% 目標的老實結論

**目前最好的結果是 28.0%(RT-DETR baseline),離 35% 還有 7pp 的差距。**
這一夜試過的槓桿:加大模型(YOLO26s → YOLO26m,無效)、換架構典範
(YOLO → RT-DETR,+0.3pp,有效但有限)、TTA(無效)。三個獨立的訊號都
指向同一個結論:**在目前 855 張訓練圖的規模下,標準訓練技巧大概已經逼近
天花板**,不像是「再調一下超參數」就能跳到 35% 的情況。

如果真的要衝 35%,比較合理的下一步方向(不在這次範圍內):
- **更大的 augmentation 力度**或專門針對小物件的策略(YOLO26 的 P2 頭尚未試)
- **RT-DETR 的長尾客製化**(override `init_criterion()`,把 varifocal 的
  `gamma`/class 權重接進去,原本沒做完的部分)
- **Ensemble** 多個已訓練好的模型
- 老實承認:**更多訓練資料**可能是最有效但目前拿不到的槓桿

## 5. 產出的模型 checkpoint

全部在 `outputs/runs/<name>/weights/{best,last}.pt`(gitignore,不進版控,
只存在本機):`baseline`、`longtail_lossreweight`(YOLO11n)、
`baseline_yolo26s`、`longtail_yolo26s`、`longtail_yolo26m`、`baseline_rtdetr`。
