# CLAUDE.md

> 這是給 Claude Code 的專案記憶檔。每個 session 開始時都會被完整載入,
> 請保持在 200 行以內、只寫「每次都要用到」的事,其餘放到 `.claude/rules/`
> (依檔案類型/路徑載入)或 `.claude/skills/`(依需求才載入)。

## 專案概述
- 專案名稱:Long-Tailed Object Detection(空拍影像長尾物件偵測)
- 一句話說明這是做什麼的:用 Ultralytics(YOLO11 / YOLO26 / RT-DETR)針對長尾分布的
  空拍物件做偵測與長尾優化實驗。**目前資料集是 VisDrone2019-DET(10 類)**;
  早期實驗用的 4 類課程資料集(car/hov/person/motorcycle)已無法取得,只留歷史紀錄
- 主要使用者 / 商業目標:個人研究/學習專案,任務方向參考 NTU CVPDL 課程 HW2
  投影片,但**不實際送出 Kaggle 作業**,不受該投影片的比賽規則約束
  (見下方「專案特有的坑」第一條)
- 技術棧:Python 3.10+ / PyTorch 2.8+ / Ultralytics(YOLO11 + RT-DETR)/
  OpenCV / pandas / matplotlib

## 開發環境
- 執行環境需求:建議另建 conda 環境 `ltod`;本機 GPU 為 RTX 5090(32GB VRAM)
- 安裝依賴:`conda create -n ltod python=3.10 -y && conda activate ltod &&
  pip install -r requirements.txt`
- 啟動開發伺服器:不適用(這是離線訓練專案,無 server)
- 必要的環境變數:目前無(若之後接 wandb/kaggle API,金鑰一律走 `.env`,
  不可寫進程式碼或 config)

## 常用指令(Claude 猜不到的才寫)
> 底下指令一律在已啟用 `ltod` conda 環境(裝好 `requirements.txt`)的
> shell 裡執行;其他環境可能沒有裝 ultralytics。
- 跑全部測試:`python -m pytest tests/ -v`
- 訓練(YOLO 系列 + class_balanced 長尾加權,已驗證可跑):
  `python -m src.training.train --config configs/train/longtail_yolo26s.yaml`
  (同樣模式的 config 還有 `longtail_lossreweight.yaml`[YOLO11n]、`longtail_yolo26m.yaml`)
- 訓練(baseline,無長尾處理):`python -m src.training.train --config configs/train/baseline_yolo26s.yaml`
  (YOLO11n 版是 `baseline.yaml`)
- 訓練(RT-DETR baseline / 長尾版,長尾版結果尚未在 GPU 上跑過):
  `python -m src.training.train --config configs/train/baseline_rtdetr.yaml`
  (`abl_rtdetr_l_classbalanced.yaml` 是同切分下的長尾版)
- T4 測速(端到端延遲/FPS,batch 1):`python -m src.experiments.run_plan --plan configs/experiments/s3.yaml --output-root <dir> benchmark`
- 推論/產生 submission CSV:
  `python -m src.inference.predict --weights <ckpt> --model-config configs/models/<家族>.yaml --images <dir>`
  (`--model-config` 決定載入 `YOLO` 還是 `RTDETR` 類別,跟 `train.py` 共用同一套判斷邏輯)
- 下載 VisDrone(約 2 GB,轉成 YOLO 格式並檢查數量):`python -m src.data.download_visdrone --out data/visdrone`
- 用真實 predictions CSV + ground truth 算 mAP50:95(從零實作,不靠 Ultralytics;類別名稱一律從資料集 YAML 讀):
  `python -c "from pathlib import Path; from src.data.classes import load_class_names; from src.evaluation.map_eval import evaluate; print(evaluate(Path('<submission.csv>'), Path('data/visdrone/labels/val'), Path('data/visdrone/images/val'), load_class_names(Path('configs/data/visdrone.yaml'))))"`
- 資料集統計:`python -c "from pathlib import Path; from src.data.class_stats import count_objects_per_class; print(count_objects_per_class(Path('data/visdrone/labels/train')))"`
- 在 Kaggle 免費 T4 跑一個階段(私人 script kernel;訓練不完就推 `--part 2` 接續):
  `python scripts/kaggle_push.py --user <kaggle 帳號> --stage s1`
- 跑一個階段的實驗計畫(可中斷續跑;步驟 split|pilot|train|evaluate|summarize|diagnose|package|all):
  `python -m src.experiments.run_plan --plan configs/experiments/s1.yaml --output-root outputs <step>`
  GPU 階段在 Kaggle 跑(`scripts/kaggle_push.py`);`notebooks/colab_*.ipynb` 是舊資料集版本,尚未改成 VisDrone。
  有 copy-paste 的計畫要加 `--scratch-root <本機磁碟>`。計畫與理由見 `docs/plan.md`
- 把 kernel 輸出的 zip 解壓到 `results/s<k>/` 後,更新 README 結果表(不可手填數字):
  `python -m src.analysis.readme_tables --results results`
- 用 Gemini 產生 report 的 Result Analysis 段落(需要 `GEMINI_API_KEY`,
  免費額度、不用綁卡,去 aistudio.google.com 申請):
  `python -m src.analysis.report_generator --metrics <path.json>`

## 程式風格(只寫「跟預設不同」的規則)
- 語言/框架慣例:訓練/推論 CLI 一律用 `argparse` + `configs/*.yaml`
  驅動,不要把超參數寫死在程式碼裡
- 命名慣例:config 檔案名對應其用途(如 `longtail_lossreweight.yaml`),
  不要用 `config1.yaml` 這種名字
- 禁止事項:不要新增第三方套件,除非先詢問;不要在 `src/` 模組裡直接寫死
  `data/` 底下的絕對路徑或類別名稱,一律透過 `configs/data/*.yaml` 傳入
  (`src/data/classes.py` 讀類別名稱、列出 PNG/JPEG 影像)

## 架構原則(Architecture)
- 分層邊界:`src/data`(資料/統計)→ `src/losses`(長尾 loss)→
  `src/training`(訓練迴圈,消費前兩者)→ `src/inference` / `src/evaluation`
  (消費訓練產出的 checkpoint);後面的層可以 import 前面的層,反過來不行
- Config-driven:模型選擇(YOLO11/RT-DETR、是否用預訓練權重)與長尾策略
  (是否開啟、哪種 strategy)都透過 `configs/` 下的 YAML 切換,不要寫成
  程式碼裡的 if/else 硬編碼
- 新增功能前,若牽涉多個模組或不熟悉的程式,先進入 plan mode 探索、
  列計畫、經我確認後再實作

## 工作流程(Workflow)
1. **Explore**:先讀相關程式碼、理解現況,不要邊讀邊改
2. **Plan**:跨多檔案的變更先產出計畫,把該輪規格寫到 `SPEC.md`(完成後可刪,
   決策紀錄留在 commit message)
3. **Implement**:照計畫實作,遇到計畫外的狀況主動回報
4. **Verify**:每個任務完成前提供可驗證證據——例如
   `python -c "import src.training.train"` 語法檢查、
   小樣本 dry-run、或實際訓練/驗證輸出,而不是「看起來做完了」
5. **Review**:重大變更完成後,用全新 context 的 subagent 做對照計畫的
   adversarial review
6. **Commit**:通過驗證後才 commit,訊息需清楚描述「為什麼」而不只是「做了什麼」

## 測試策略
- 測試框架:pytest(`tests/` 依 `src/` 子模組分資料夾)
- 新功能必須有對應測試,涵蓋:正常情境 / 邊界情境(如空標註檔、
  class 完全缺席的 batch)/ 錯誤處理(缺 label 檔、格式錯誤)
- 修 bug 時:先寫一個會重現問題的失敗測試,再修,修完確認測試轉綠

## Git / PR 慣例
- Branch 命名:`feature/xxx`、`fix/xxx`、`chore/xxx`
- Commit message 格式:Conventional Commits(`feat:` / `fix:` / `refactor:` /
  `test:` / `docs:` / `chore:`)
- PR 前必跑:`python -m pytest -q`;GitHub Actions(`.github/workflows/tests.yml`)
  會在每個 PR 和 push 到 master 時用 CPU 版 PyTorch 自動跑一次
- 絕不直接 push 到 `main` / `master`

## 安全基準線(所有情境都適用,不是只有 security-reviewer 才管)
- 絕不把密鑰、token、密碼寫進程式碼或 log(例如未來的 wandb API key、
  Kaggle API token)
- `data/` 底下的資料集不進版控(見 `.gitignore`),避免意外把大型二進位
  檔案 commit 進 repo
- 修改 `.env`、`.git/`、CI/CD 設定前先跟我確認

## 何時該找誰(對應 `.claude/agents/` 的職位型 subagent)
| 情境 | 使用 |
| --- | --- |
| 模型/訓練架構設計決策 | `architect` subagent |
| 資料前處理、模型/訓練迴圈、long-tail loss 實作 | `ml-engineer` subagent |
| 寫完程式碼後檢查 | `code-reviewer` subagent(建議主動使用) |
| 安全性檢查(如金鑰/敏感資料處理) | `security-reviewer` subagent |
| 除錯(訓練不收斂、loss NaN 等) | `debugger` subagent |
| 測試補強 | `test-engineer` subagent |
| Report / README / changelog | `technical-writer` subagent |

## 專案特有的坑(gotchas)
- **投影片規則僅供任務方向參考,非本專案的硬性約束**:
  課程投影片(版權屬課程,不放進 repo)裡「禁止預訓練權重」
  「VRAM ≤ 12GB」「Kaggle 比賽規則/deadline」等規定**不適用於本專案**
  (本專案不會實際送出 Kaggle 作業)。任務定義、資料集、mAP50:95 評估方式
  仍照投影片方向走
- **資料集是 VisDrone2019-DET**(`configs/data/visdrone.yaml`、切分
  `configs/data/split_visdrone.yaml`):官方 val 548 張當 test;官方 train 切 200 張
  val,再以 seed 0 抽 1000 張訓練。訓練抽樣的長尾比例 car : awning-tricycle ≈ 56 : 1
  (car 23155、awning-tricycle 414,見 `results/local/split_visdrone_report.json`)。
  影像是 JPEG,train 與 test 的畫面大小分布不同(見 split_report.json 的 image_sizes)。VisDrone 僅限學術非商業用途,不進 repo
- 舊的 4 類課程資料集(`configs/data/dataset.yaml`、`baseline*.yaml`、`longtail_*.yaml`)
  已無法取得,那些 config 和 `reports/experiment_log.md` 的數字只是歷史紀錄,不可和 VisDrone 結果比較
- `src/` 底下所有模組(`data`、`losses`、`training`、`inference`、
  `evaluation`、`analysis`)都已經是真正可運作的實作,沒有空殼了。
  `src/evaluation/map_eval.py` 的 mAP50:95 是從零實作(IoU 配對 + PR
  envelope 積分),不是包裝 Ultralytics——拿真實 95 張 val 圖驗證過,
  跟 Ultralytics 官方算出來的數字差在 1pp 以內、排序完全一致(差異來自
  `predict.py` 預設 conf=0.25 門檻截斷了 PR 曲線,方向合理)
- YOLO11/YOLO26 的長尾權重靠 override
  `ultralytics.models.yolo.detect.DetectionTrainer.compute_class_weights`
  接進去,且必須把 `cls_pw` 設成非 0,否則 Ultralytics 內建的早退邏輯會整個
  跳過 class weight 計算(`long_tail.enabled: true` 的 config 會觸發這個
  路徑,不用手動設定 `cls_pw`)。**RT-DETR 的長尾**另外接:原生
  `RTDETRDetectionModel.init_criterion()` 寫死 `RTDETRDetectionLoss`、不讀
  `model.class_weights`,`RTDETRTrainer.get_class_counts` 也回傳空的(會靜默跳過),
  所以 `build_long_tail_trainer(family="rtdetr")` 換成
  `src/losses/rtdetr_class_weighted.py` 的 `ClassWeightedRTDETRModel`。
  這個類別會被 pickle 進 checkpoint,載入那些 `.pt` 需要 repo 在 Python path 上
- **RT-DETR 在這台機器(RTX 5090)必須關掉 AMP**,否則 backward pass 會
  穩定重現 `CUBLAS_STATUS_INTERNAL_ERROR`(RT-DETR 的 deformable
  attention/`grid_sample` 在 FP16 不穩定)。`should_disable_amp()` 已經
  依 `family` 自動處理,YOLO 系列不受影響
- `model.train(project=...)` 若傳相對路徑,這版 Ultralytics 會自動接到
  `<runs_dir>/<task>/` 前面(例如變成 `runs/detect/outputs/runs/...`),
  在 repo 根目錄多生出一個沒被 gitignore 的 `runs/` 資料夾。
  `src/training/train.py` 已經修正成傳絕對路徑,新增其他呼叫
  `model.train()` 的地方要記得比照辦理
- **評估一律用 split 設定裡的 test(原 95 張 val),不可拿來選 checkpoint**;
  mAP 推論要用 `conf=0.001`,0.25 會截斷 PR 曲線。`src/evaluation/matching.py`
  是向量化的配對引擎,改它時要讓 `tests/evaluation/test_matching.py` 跟參考實作
  `compute_average_precision` 的對照測試保持全綠
- 舊資料集上的訓練結果(YOLO11n/YOLO26s/YOLO26m/RT-DETR)在 `reports/experiment_log.md`
  (最好是 RT-DETR baseline mAP50-95 = 28.0%);VisDrone 上的新結果只來自
  `results/s<k>/` 的結果檔,由 `src.analysis.readme_tables` 寫進 README
- **Kaggle runner**(`kaggle/runner_template.py`):clone 固定 commit、在 session 內下載
  VisDrone、輸出放 `/kaggle/working/ltod_outputs`(固定絕對路徑,split 清單和 last.pt 都靠它續跑);
  runner 不把資料集寫進 /kaggle/working;下載的 kernel 輸出若含資料快取要刪掉,權重不進 repo

## 匯入其他檔案(視需要打開)
- 舊資料集的實驗結果與結論:`reports/experiment_log.md`
