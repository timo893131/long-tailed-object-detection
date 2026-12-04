# 安全規則

這份檔案沒有 `paths:` 限制,任何 session 都會載入,因為安全紅線不該只在
「碰到某類檔案」時才提醒。真正硬性的禁止行為,建議額外用
`.claude/hooks/` 做強制攔截(見 `.claude/hooks/protect-files.sh` 範例),
CLAUDE.md/rules 只能算「建議」,Claude 仍可能不小心違反。

## 絕對紅線
- 不寫死任何密鑰 / API token / 密碼 / 連線字串在程式碼中,一律走環境變數
  或 secret manager
- 不要記錄(log)使用者的敏感資料(密碼、token、個資、信用卡號)
- 所有外部輸入(標註檔、predictions CSV、config YAML)讀進來時都要驗證格式
- 反序列化不可信輸入時要格外小心(例如避免不安全的 pickle / eval;
  不載入來源不明的 `.pt` checkpoint;YAML 一律 `yaml.safe_load`)

## 依賴與套件
- 新增任何第三方套件前,先確認授權條款與維護狀態,並跟我確認
- 定期檢查已知漏洞(例如 `pip-audit -r requirements.txt`)

## 修改敏感檔案前一定要先問
- `.env`、`.env.*`
- CI/CD 設定(`.github/workflows/**`、`.gitlab-ci.yml` 等)
- 任何 `secrets/`、`credentials/` 目錄

## 交給 security-reviewer 的時機
重大功能(處理外部輸入、接 API 金鑰,例如 Gemini/wandb/Kaggle)完成後,
主動請 `.claude/agents/security-reviewer.md` 做一次專門的安全審查,
不要只靠一般 code review 帶過。
