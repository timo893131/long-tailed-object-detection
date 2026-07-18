---
name: commit
description: 依專案的 git 慣例產生 commit,並在 commit 前自動跑 lint/typecheck/相關測試。只能由使用者手動觸發,Claude 不會自己決定何時 commit。
disable-model-invocation: true
allowed-tools: Bash(git add *) Bash(git commit *) Bash(git status *) Bash(git diff *)
---

# 建立 Commit

## 步驟

1. 執行 `git status` 與 `git diff` 確認目前的變更範圍
2. 若變更牽涉多個不相關的主題,建議拆成多個 commit,並詢問使用者是否要拆分
3. 執行專案的 lint / typecheck / 相關測試指令(見根目錄 `CLAUDE.md` 的
   「常用指令」章節),全部通過才繼續
4. 用 Conventional Commits 格式撰寫 commit message
   (`feat:` / `fix:` / `refactor:` / `test:` / `docs:` / `chore:`),
   內容說明「為什麼」而不只是「做了什麼」
5. `git add` 相關檔案並 `git commit`
6. 顯示最終的 commit hash 與訊息作為確認

## 注意事項
- 不使用 `git push --force`
- 不 commit 明顯是暫存/除錯用的檔案(例如 `*.log`、`.DS_Store`)
- 若 lint/test 失敗,先回報失敗原因,不要略過驗證直接 commit
