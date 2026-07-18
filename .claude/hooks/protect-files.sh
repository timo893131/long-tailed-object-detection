#!/bin/bash
# protect-files.sh
# 這是一個 PreToolUse hook,在 Claude 嘗試 Edit/Write 任何檔案前執行。
# 相較於在 CLAUDE.md 裡"用文字要求 Claude 不要改這些檔案"(只是建議,
# Claude 仍可能因為判斷失誤而違反),hook 是「無論 Claude 怎麼決定,
# 都會被強制擋下」的硬性規則,適合用在真正不容出錯的紅線上。

INPUT=$(cat)
FILE_PATH=$(echo "$INPUT" | jq -r '.tool_input.file_path // empty')

# 依專案需求增減下面這份清單
PROTECTED_PATTERNS=(
  ".env"
  ".env."
  "package-lock.json"
  "pnpm-lock.yaml"
  "yarn.lock"
  ".git/"
  "secrets/"
  "credentials/"
)

for pattern in "${PROTECTED_PATTERNS[@]}"; do
  if [[ "$FILE_PATH" == *"$pattern"* ]]; then
    echo "已封鎖:$FILE_PATH 符合受保護的樣式 '$pattern'。如果真的需要修改,請由使用者手動編輯。" >&2
    exit 2
  fi
done

exit 0
