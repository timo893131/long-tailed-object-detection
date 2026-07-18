# SPEC — 長尾 Loss 重新加權實作(`src/losses/`)

> 狀態:已核准,待實作
> 這份文件取代前一版「資料層實作」規格(舊版仍保留在 git 歷史,commit
> `2ddf0c7`)。這一輪的範圍是 `src/losses/class_balanced.py` 的兩個函式,
> 不包含 `src/training/`、`src/inference/`、`src/evaluation/`(留待下一輪)。

## 1. 背景

`src/data/class_stats.py` 的 `class_weights_from_counts` 已經在上一輪實作並
測試過(Effective Number of Samples 公式,Cui et al. CVPR 2019)。
`src/losses/class_balanced.py` 的空殼定義了兩個函式,這一輪要把它們實作成
可運作的邏輯,兩者都是無狀態的純函式:

- `class_balanced_weights(class_counts: Sequence[int], beta: float = 0.999) -> list[float]`
- `focal_weight(prob: float, gamma: float = 2.0) -> float`

## 2. 函式規格

### 2.1 `class_balanced_weights(class_counts: Sequence[int], beta: float = 0.999) -> list[float]`
- 輸入是「依 class index 排序的計數清單」(例如 `[23275, 1345, 3363, 5348]`
  代表 class 0~3 的數量),輸出是同樣依 index 排序的權重清單,方便直接當
  loss 函式的 `weight=` 引數使用
- **實作方式:複用 `src/data/class_stats.py` 的 `class_weights_from_counts`**,
  不重新實作 Effective Number of Samples 公式(`.claude/rules/code-style.md`
  的 DRY 原則,且 `CLAUDE.md` 架構原則明確允許 `losses` 層 import `data` 層):
  1. 把 `class_counts` 轉成 `{0: class_counts[0], 1: class_counts[1], ...}`
  2. 呼叫 `class_weights_from_counts(counts, beta=beta)`
  3. 依 index 順序轉回 `list[float]`
- 錯誤處理直接繼承 `class_weights_from_counts`:空清單或任何一個 class
  數量 `<= 0` 都會拋 `ValueError`(不用重寫這段邏輯)

### 2.2 `focal_weight(prob: float, gamma: float = 2.0) -> float`
- 公式:`(1 - prob) ** gamma`
- `prob` 必須驗證在 `[0, 1]` 範圍內,超出範圍拋 `ValueError`(訊息包含實際
  傳入的值)——不驗證的話,`prob > 1` 時 `(負數) ** 非整數 gamma` 在 Python
  會靜默回傳複數而非報錯,是必須主動擋下的陷阱
- `gamma` 不額外驗證(維持函式單純,沒有已知的呼叫情境會傳入負數 gamma)

## 3. 測試策略

- `tests/losses/test_class_balanced.py`(新建 `tests/losses/__init__.py`)
- `class_balanced_weights`:正常情境(驗證回傳值等於直接呼叫
  `class_weights_from_counts` 的結果,且順序對齊 index)、邊界(單一 class)、
  錯誤情境(空清單、0 計數)
- `focal_weight`:正常情境(`prob=0` 給最大權重 1.0、`prob=1` 給最小權重 0.0、
  `gamma=0` 恆為 1.0、confidence 越高權重越低的單調關係)、錯誤情境
  (`prob` 為負值或 `>1`)
- TDD 流程:先寫失敗測試 → 跑過確認失敗 → 寫最小實作 → 跑過確認轉綠 → commit

## 4. 明確排除範圍(Out of scope,這次不做)

- `src/training/train.py`、`src/inference/predict.py`、
  `src/evaluation/map_eval.py`(之後的輪次)
- 不把 `class_balanced_weights` / `focal_weight` 接進任何真正的 Ultralytics
  loss class ——那屬於 `src/training/` 那一輪要處理的整合問題
