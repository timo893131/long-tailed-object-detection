---
name: fix-issue
description: 修復一個 GitHub issue,從讀取 issue 內容、重現問題、撰寫失敗測試、修正、驗證到建立 PR 的完整流程。用 /fix-issue <issue 編號> 觸發。
argument-hint: [issue 編號]
disable-model-invocation: true
---

分析並修復 GitHub issue:$ARGUMENTS

1. 用 `gh issue view $ARGUMENTS` 取得 issue 完整內容
2. 理解 issue 描述的問題,若描述不清楚,先用 `AskUserQuestion` 跟使用者
   確認,不要用猜的
3. 在程式碼庫中找出相關檔案
4. 先寫一個能重現問題的失敗測試(見 `.claude/rules/testing.md`)
5. 實作修正,遵循根目錄 `CLAUDE.md` 與相關 `.claude/rules/` 的規範
6. 執行測試確認轉綠,且沒有讓其他測試變紅
7. 確認通過 lint / typecheck
8. 依 `.claude/rules/git-workflow.md` 的慣例建立 commit
9. 推送分支並用 `gh pr create` 建立 PR,PR 描述需連結原 issue 並說明
   如何驗證修正
