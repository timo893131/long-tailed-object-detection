# SPEC — 資料層實作（`src/data/`）

> 狀態：已核准，待實作
> 這份文件取代先前的「專案骨架建置」規格(舊版仍保留在 git 歷史,commit
> `e416d0a`,也已反映在 `CLAUDE.md` 與
> `docs/superpowers/plans/2026-07-18-project-scaffold.md`)。這一輪的範圍是
> `src/data/class_stats.py` 與 `src/data/prepare_dataset.py` 的實際邏輯,
> 不包含 `src/losses/`、`src/training/` 等其他層(留待下一輪)。

## 1. 背景

骨架階段(見上一版 SPEC 與 `docs/superpowers/plans/2026-07-18-project-scaffold.md`)
已經建立好 `src/data/class_stats.py`、`src/data/prepare_dataset.py` 兩支模組的
空殼(函式簽名 + `NotImplementedError`)。這一輪要把它們實作成可運作的邏輯,
是整條 pipeline(`src/data` → `src/losses` → `src/training` →
`src/inference`/`src/evaluation`)裡第一個要寫實際邏輯的部分,因此也是第一次
需要建立 `tests/` 目錄(`CLAUDE.md` 測試策略:「尚未建立 tests/,之後隨第一個
實際邏輯 PR 一起加」)。

實作前已對真實資料做過掃描確認(`data/content/dataset/`):
- train/val 每一行 label 都恰好 5 欄(`<class> <cx> <cy> <w> <h>`)
- class id 只出現 `{0, 1, 2, 3}`,無異常值
- train/val 的 image ↔ label 檔名一一對應,無缺漏
- train 有 2 個空 label 檔案(0 個物件的圖片),val 沒有;兩者都合法
- 座標值都在 `[0, 1]` 範圍內,無負值或超界

## 2. 函式規格

### 2.1 `count_objects_per_class(labels_dir: Path) -> dict[int, int]`
- 掃描 `labels_dir/*.txt`,逐行取第一欄(以空白分隔)當 class id,計數
- 空檔案(0 行)合法,不視為錯誤,對計數無影響
- 若某行欄位數 ≠ 5,或第一欄無法轉成 `int` → 拋 `ValueError`,訊息需包含
  檔名與該行內容,方便定位壞資料
- 回傳的 dict 只包含實際出現過的 class id(不強制補 0-3 全部);
  `labels_dir` 不存在或底下沒有 `.txt` 檔 → 回傳空 dict `{}`

### 2.2 `class_weights_from_counts(counts: dict[int, int], beta: float = 0.999) -> dict[int, float]`
- 採用 Effective Number of Samples 重新加權(Cui et al., CVPR 2019):
  - `effective_num_c = 1 - beta ** counts[c]`
  - `raw_weight_c = (1 - beta) / effective_num_c`
  - 正規化:`weight_c = raw_weight_c / mean(raw_weight_*)`,讓所有權重的平均值
    為 1.0(維持 loss 整體量級,只調整各 class 間的相對比重)
- 若 `counts` 為空 dict → 拋 `ValueError`(沒有資料可計算權重)
- 若任一 class 的 count `<= 0` → 拋 `ValueError`,訊息包含該 class id
  (`effective_num` 會是 0,除法無意義,不能靜默產生 `inf`/`nan`)
- 數量越少的 class,回傳權重必須嚴格越大(單調關係,測試會驗證這點)

### 2.3 `validate_split(images_dir: Path, labels_dir: Path) -> None`
- 雙向比對:`images_dir/*.png` 的檔名(不含副檔名)集合,與
  `labels_dir/*.txt` 的檔名集合,兩邊必須完全一致
- 空 label 檔案(0 物件)視為合法配對,不算缺漏
- 有缺漏(任一方向)→ 拋 `ValueError`,訊息列出缺漏的檔名(最多列前 10 筆,
  並註明總共缺幾筆),不要只講「有缺漏」卻不給檔名
- 驗證通過 → 正常回傳 `None`,不印任何東西(呼叫端決定要不要印訊息)

### 2.4 `write_dataset_yaml(dataset_root: Path, output_path: Path) -> Path`
- 寫出 Ultralytics 格式的 dataset YAML 到 `output_path`,內容:
  ```yaml
  path: <dataset_root 的絕對路徑>
  train: images/train
  val: images/val
  names:
    0: car
    1: hov
    2: person
    3: motorcycle
  ```
- `path` 一律寫**絕對路徑**(`dataset_root.resolve()`),不要寫相對路徑
  ——避免 Ultralytics 之後從不同工作目錄執行時解析錯誤
- class names 固定寫死這 4 個(不做成參數,因為整個專案只有這 4 類,
  跟已 commit 的 `configs/data/dataset.yaml` 保持一致)
- 若 `output_path` 的父目錄不存在,自動建立
- 回傳 `output_path`(呼叫端可以直接拿這個路徑去餵給 Ultralytics 的 `data=`)

## 3. 測試策略

- 新建 `tests/`,對應 `src/data/test_class_stats.py`、
  `src/data/test_prepare_dataset.py`(pytest 慣例:`test_*.py`)
- 用 `tmp_path` fixture 建立假的 label/image 目錄結構,不依賴
  `data/content/dataset/` 裡的真實資料(單元測試要能獨立、快速、可重現)
- 每個函式至少涵蓋:正常情境、邊界情境(空檔案/空 dict)、錯誤情境
  (格式錯誤/數量為 0/缺漏配對),對照第 2 節逐條驗證
- TDD 流程:先寫失敗測試 → 跑過確認失敗 → 寫最小實作 → 跑過確認轉綠 → commit

## 4. 明確排除範圍(Out of scope,這次不做)

- `src/losses/class_balanced.py`(下一輪)
- `src/training/train.py`、`src/inference/predict.py`、
  `src/evaluation/map_eval.py`(之後的輪次)
- 不對 `data/content/dataset/` 的真實資料做任何寫入或修改,函式只讀取
