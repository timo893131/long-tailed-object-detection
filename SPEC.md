# SPEC — 訓練入口實作(`src/training/train.py`):YOLO11 + class_balanced

> 狀態:已核准,待實作
> 這份文件取代前一版「長尾 loss 實作」規格(舊版仍保留在 git 歷史,commit
> `ab41d15`)。這一輪的範圍**縮小到單一組合**:YOLO11 + class-balanced
> loss 重新加權。RT-DETR、focal loss 兩種組合留到之後個別討論(見第 5 節)。

## 1. 背景與研究依據

在動手設計之前,先安裝了專案實際會用的環境(`conda create -n ltod
python=3.10`,`pip install -r requirements.txt`,得到 `torch==2.13.0+cu130`
`ultralytics==8.4.100`),並**直接讀取實際安裝的原始碼**確認整合機制
(不是憑記憶),關鍵發現(檔案路徑對應 `ltod` env 裡的
`site-packages/ultralytics/`):

- `models/yolo/detect/train.py` 的 `DetectionTrainer` 有三個相關方法:
  - `get_class_counts(self)`:回傳訓練集各 class 的實際數量
    (`np.bincount`,長度 = `nc`)
  - `compute_class_weights(self, class_counts)`:**這是設計好給人 override
    的擴充點**(`models/yolo/semantic/train.py` 的語意分割版本就是這樣用),
    預設公式是反頻率 `(1.0 / class_counts) ** self.args.cls_pw`
  - `set_class_weights(self)`:呼叫上面兩者,把結果正規化成平均值 1.0,
    設到 `model.class_weights`;**若 `self.args.cls_pw == 0.0` 會直接
    return,完全不計算**(`cls_pw` 預設值就是 `0.0`,見
    `cfg/default.yaml:106`)
  - 呼叫時機:`engine/trainer.py:379` 在 dataloader 準備好之後、
    第一次計算 loss 之前呼叫 `set_class_weights()`
- `utils/loss.py` 的 `v8DetectionLoss.__init__`(line 358-360)用
  `getattr(model, "class_weights", None)` 讀取權重;`__call__` 裡
  (line 437-438)`bce_loss *= self.class_weights`,乘進分類 BCE loss
  ——這條路徑是官方支援的機制,不是 monkeypatch
- `engine/model.py` 的 `Model.train(trainer=None, **kwargs)`:`trainer`
  參數吃一個**類別**(不是實例),內部用
  `self.trainer = (trainer or self._smart_load("trainer"))(overrides=args, ...)`
  實例化——所以我們可以傳自己的 `DetectionTrainer` 子類別進去,不需要碰
  Ultralytics 的其他內部程式碼
- RT-DETR 的 loss(`models/utils/loss.py` 的 `DETRLoss`)完全獨立於
  `v8DetectionLoss`,不讀 `model.class_weights`,而且預設就已經在用
  focal loss(`use_fl=True`,`FocalLoss(gamma=1.5)`)——這是這輪不處理
  RT-DETR 的原因,留到之後個別討論怎麼把 class_balanced 接進 `DETRLoss`

## 2. 範圍

**只做 YOLO11 + class_balanced**,對應已經 scaffold 好的
`configs/train/longtail_lossreweight.yaml`(`model: ../models/yolo11.yaml`,
`long_tail.strategy: class_balanced`)。這是四種組合(YOLO11/RT-DETR ×
class_balanced/focal)裡機制最直接、風險最低的一組,能最快產出第一個真正
可比較(baseline vs 長尾優化)的訓練結果。

## 3. 函式規格(`src/training/train.py`)

### 3.1 `load_train_config(train_config_path: Path) -> dict`
- 讀 `configs/train/*.yaml`,把裡面的 `data`/`model` 欄位(原本是相對於
  該檔案的相對路徑字串)解析成絕對路徑(`Path`),其他欄位(`epochs`、
  `batch`、`long_tail` 等)原樣保留
- 回傳解析後的 dict

### 3.2 `resolve_dataset_root(dataset_config_path: Path) -> Path`
- 讀 `configs/data/dataset.yaml` 的 `path:` 欄位(相對於該檔案自身的相對
  路徑),解析成絕對路徑後回傳

### 3.3 `load_model_config(model_config_path: Path) -> dict`
- 單純讀取並回傳 `configs/models/*.yaml` 的內容(dict)

### 3.4 `resolve_weights(model_config: dict) -> str`
- `model_config["pretrained"]` 為真 → 回傳 `model_config["weights_pretrained"]`
- 否則 → 回傳 `model_config["weights_scratch"]`

### 3.5 `build_long_tail_trainer(beta: float) -> type`
- 回傳一個 `ultralytics.models.yolo.detect.DetectionTrainer` 的子類別,
  override `compute_class_weights`:把傳入的 `class_counts`(numpy 陣列)
  轉成 `list[int]`,呼叫 `src.losses.class_balanced.class_balanced_weights`
  (帶入這個函式閉包住的 `beta`),回傳 `np.ndarray(dtype=np.float32)`
- 這個 override **不使用 `self` 的任何狀態**,純粹依賴傳入的
  `class_counts` 跟閉包的 `beta`,所以可以用
  `TrainerClass.compute_class_weights(None, class_counts)` 直接測試,
  不用真的建立一個 `DetectionTrainer` 實例

### 3.6 `main() -> None`
CLI 入口,流程:
1. `parse_args()`(沿用既有的 `--config` 參數)
2. `config = load_train_config(args.config)`
3. `dataset_root = resolve_dataset_root(config["data"])`
4. `dataset_yaml_path = write_dataset_yaml(dataset_root, Path("outputs/dataset.yaml"))`
   (真正用上上一輪做好的函式,而不是只讀既有的 `configs/data/dataset.yaml`)
5. `model_config = load_model_config(config["model"])`
6. `weights = resolve_weights(model_config)`
7. 組 `train_kwargs = {"data": ..., "epochs": config["epochs"], "batch": config["batch"], "imgsz": model_config["input_size"]}`
8. 若 `config["long_tail"]["enabled"]` 且 `config["long_tail"]["strategy"] == "class_balanced"`:
   `train_kwargs["trainer"] = build_long_tail_trainer(beta=config["long_tail"]["beta"])`,
   `train_kwargs["cls_pw"] = 1.0`(必須非 0,否則官方內建的早退邏輯會
   完全跳過 class weight 計算;數值本身不影響我們自己的公式,因為
   `compute_class_weights` 被整個 override 掉了)
9. `YOLO(weights).train(**train_kwargs)`

## 4. 測試策略

- 純邏輯函式(3.1–3.5)用 pytest + `tmp_path`,不需要 GPU、不需要真的跑
  Ultralytics 訓練:
  - `load_train_config`:給假的 train/data/model yaml,驗證路徑正確解析
  - `resolve_dataset_root`:驗證相對路徑正確解析成絕對路徑
  - `load_model_config`:驗證單純讀取
  - `resolve_weights`:`pretrained=True`/`False` 兩種情境各一條
  - `build_long_tail_trainer`:驗證回傳的類別是 `DetectionTrainer` 子類別,
    且 `compute_class_weights(None, class_counts)` 的結果等於直接呼叫
    `class_balanced_weights(class_counts, beta=beta)`
- `main()`(串真正的 Ultralytics 訓練)**不寫 pytest 測試**,改用手動
  dry-run 驗證:對真實資料集跑 1-2 個 epoch、小 batch,確認:
  1. 訓練流程能跑完不噴錯
  2. log 裡印出的 `Class weights` 符合上一輪算出的長尾權重量級
     (hov 最高、car 最低)
  3. baseline(`long_tail.enabled: false`)跑同樣的 dry-run 不會印出
     `Class weights` 這行 log(確認沒開啟的時候完全不影響原本行為)
- **環境提醒**:這輪開始 `src/training/train.py` 真的 import
  `ultralytics`,測試必須用 `ltod` conda 環境的 Python 執行
  (`/home/m11102129/.conda/envs/ltod/bin/python3 -m pytest`),不能再用
  目前 shell 預設的 `clip_env`(沒有裝 ultralytics)。會同步更新
  `CLAUDE.md` 反映這件事

## 5. 明確排除範圍(Out of scope,這次不做)

- RT-DETR 的任何整合(class_balanced 或 focal)
- YOLO11 + focal loss 組合(YOLO11 預設沒接 focal,需要 override
  `init_criterion()` 換掉整個 loss class,是不同難度的工作)
- `src/inference/predict.py`、`src/evaluation/map_eval.py`
- 正式的完整訓練(100 epochs)——這輪只驗證 pipeline 能跑通,不追求真正
  收斂的模型
