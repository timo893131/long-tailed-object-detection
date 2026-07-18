# Git / 版控慣例

## Branch
- 命名格式:`<type>/<簡短描述>`,例如 `feature/user-auth`、`fix/login-timeout`
- 不直接在 `main`/`master` 上開發,務必先開分支

## Commit
- 採用 Conventional Commits 風格:`feat: ...` / `fix: ...` / `refactor: ...` /
  `test: ...` / `docs: ...` / `chore: ...`
- Commit message 說明「為什麼這樣改」,不是單純重述 diff 內容
- 一個 commit 只做一件事,方便之後 `git bisect` 或 revert

## Pull Request
- PR 描述需包含:改了什麼、為什麼、怎麼驗證(測試/截圖)
- 送出 PR 前務必本機跑過:lint、typecheck、相關測試
- 大型變更建議先開 draft PR 或先與我確認計畫,避免整包重工

## Claude 使用 git 時的限制
- 不使用 `git push --force` 到共用分支
- 不修改 `.git/` 內部檔案
- rebase / 改寫歷史前務必先詢問
