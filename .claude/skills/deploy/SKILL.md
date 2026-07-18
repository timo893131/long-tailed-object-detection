---
name: deploy
description: 將應用程式部署到指定環境,包含跑測試、build、推送與部署後驗證。只能由使用者手動觸發,避免 Claude 在程式碼看起來完成時自作主張部署。
argument-hint: [staging|production]
disable-model-invocation: true
---

部署到環境:$ARGUMENTS(預設為 staging,若要部署 production 請再次跟我確認)

1. 確認目前分支與目標環境相符(例如 production 只能從 `main` 部署)
2. 執行完整測試套件,任何失敗都要先停下來
3. 執行 build:`<填入專案的 build 指令>`
4. 若目標是 production,列出這次部署包含的變更摘要(commit list),
   跟我確認後才繼續
5. 執行部署指令:`<填入專案的部署指令,例如 CI 觸發指令、雲端 CLI 指令>`
6. 部署完成後執行健康檢查 / smoke test:`<填入驗證方式>`
7. 回報部署結果,包含版本號、部署時間、驗證結果
8. 若驗證失敗,說明 rollback 的方式:`<填入 rollback 指令>`
