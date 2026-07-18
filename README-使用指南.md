# Claude Code 專案啟動範本 — 使用指南

這份範本整合 Anthropic 官方文件(`docs.claude.com/claude-code`,2026/07 版)
中的最佳實踐,目的是讓你每次開新專案時,能用同一套架構快速「定調」:
一份根層 `CLAUDE.md`、一組路徑限定的 `rules`、一組可重用的 `skills`、
以及一組分工明確的「職位型」`subagents`,外加幾個示範用的 `hooks`。

---

## 1. 核心心智模型:先懂「為什麼」,才知道怎麼配置

Claude Code 官方最佳實踐文件開宗明義的一句話:

> 大部分最佳實踐,都是圍繞同一個限制而生:**Claude 的 context window
> 會很快被填滿,而且填滿之後表現會下降。**

所以每一種擴充機制,本質上都是在回答同一個問題:「這段資訊,應該
**永遠佔用** context、**有條件地**佔用、還是**完全不進**模型的判斷
但仍然被強制執行?」

| 機制 | 誰寫的 | 何時載入 | 強制力 | 適合放什麼 |
| --- | --- | --- | --- | --- |
| **CLAUDE.md** | 你 | 每個 session 開始時,全部載入 | 建議性(Claude 會盡量遵守,但不保證) | 每次都用得到的事實:build 指令、專案級規範、架構原則 |
| **`.claude/rules/*.md`** | 你 | 無 `paths` 則每次載入;有 `paths` 則只在碰到符合的檔案時載入 | 建議性 | 分語言/分模組的細節規範,避免塞爆 CLAUDE.md |
| **Auto memory** | Claude 自己 | 每個 session 開始時載入 `MEMORY.md` 前 200 行 | 建議性 | Claude 自己觀察到的專案眉角、你糾正過的偏好 |
| **`.claude/skills/*/SKILL.md`** | 你 | 只有被呼叫(你或 Claude 主動觸發)時才載入 | 建議性 | 不常用但完整的多步驟流程、參考資料 |
| **`.claude/agents/*.md`(Subagents)** | 你 | 被委派任務時,在**全新、獨立**的 context 中執行 | 建議性(但可搭配專屬 hooks 做硬性限制) | 需要專注、需要限制工具權限、或會產生大量雜訊(如探索、審查)的任務 |
| **`.claude/hooks/`** | 你(shell script) | 在特定生命週期事件觸發,**不經過模型判斷** | **強制性**,無論 Claude 怎麼決定都會被攔截 | 真正的紅線:保護敏感檔案、強制跑 linter、擋掉危險指令 |

一句話總結:**CLAUDE.md/rules/skills/agents 都是「說給 Claude 聽的」,
只有 hooks 是「不管 Claude 怎麼想都會被擋下來的」。** 真正不能出錯的規則,
不要只寫在 CLAUDE.md 裡拜託 Claude 遵守,要用 hook 做技術性強制。

---

## 2. 大神們的黃金流程(Explore → Plan → Code → Verify → Review → Commit)

這是官方 best-practices 文件與社群一致認同的核心工作法:

1. **Explore(探索)**:進入 plan mode,只讀不改,先搞懂現況與既有模式。
   大量閱讀的探索工作丟給 subagent(例如 `Explore` 內建 agent 或
   `architect`),不要讓你的主對話塞滿一堆之後用不到的檔案內容。
2. **Plan(規劃)**:對「牽涉多檔案」或「你不熟悉的程式碼」的任務,先讓
   Claude 產出計畫。範圍不清楚的大功能,用 `.claude/skills/spec-interview`
   讓 Claude 訪談你,把模糊的需求變成 `SPEC.md`。
   > 小提醒:如果你能用一句話講完這次要改的 diff,直接跳過規劃即可,
   > 規劃是有成本的,不要每件小事都走完整流程。
3. **Code(實作)**:照計畫執行,委派給對應職位的 subagent
   (`backend-engineer` / `frontend-engineer` / `database-engineer`)。
4. **Verify(驗證)**:**這是最容易被跳過、卻最關鍵的一步。** 一定要給
   Claude 一個「可以自己判斷成功或失敗」的檢查(測試、build、截圖比對),
   而不是讓「看起來做完了」變成唯一的判斷依據。
5. **Review(對抗式審查)**:重大變更完成後,用一個**全新 context** 的
   subagent(不是剛剛寫程式碼的那個)對照計畫做審查,只挑會影響正確性
   的問題,不要無限上綱到風格偏好。範本內的
   `.claude/skills/review-against-spec` 與官方內建的 `/code-review`
   都是做這件事。
6. **Commit**:通過驗證才 commit,交給 `.claude/skills/commit`。

搭配的操作習慣:
- **積極管理 context**:兩次糾正同一個問題還沒解決,就 `/clear` 重新
  用更精確的 prompt 開始,不要在已經污染的 context 裡繼續糾纏。
- **盡早、頻繁地糾正**:發現方向不對馬上用 `Esc` 打斷、`/rewind` 回溯,
  不要等 Claude 寫完一大段才發現整個方向錯了。
- **一個任務一個 session**:不相關的任務不要塞進同一個對話,`/clear`
  之間切換。

---

## 3. 每個新專案的「啟動定調」SOP

拿到一個新專案(或要把這套範本套用到既有專案)時,建議照這個順序:

### Step 1 — 複製範本骨架
把 `CLAUDE.md`、`.claude/` 整個資料夾複製到專案根目錄。

### Step 2 — 跑 `/init` 補齊 CLAUDE.md
在專案根目錄開 `claude`,執行 `/init`。Claude 會掃描專案,自動補上
build 指令、測試框架、專案結構等內容。若已經有 `CLAUDE.md`,`/init`
會提出改善建議而不是覆蓋掉。

> 若你的 Claude Code 版本支援 `CLAUDE_CODE_NEW_INIT=1`,可以打開互動式
> 多階段流程,`/init` 會直接問你要設定哪些 CLAUDE.md / skills / hooks,
> 並先探索程式碼庫、問你缺的資訊,最後給你一份可以審閱的提案再落地。

### Step 3 — 手動填空 CLAUDE.md
把範本裡 `<...>` 的空格填成專案實際的內容:技術棧、常用指令、
架構原則、安全基準線。記得控制在 **200 行以內**——每一行都自問:
「拿掉這行,Claude 會不會因此犯錯?」不會的話就刪掉。

### Step 4 — 依專案結構調整 `.claude/rules/`
- 單體專案:保留範本現有的 `code-style.md`、`testing.md`、
  `security.md`、`git-workflow.md`,依專案客製化 `api-design.md`、
  `frontend.md` 的 `paths`。
- Monorepo / 大型專案:考慮改用「每個套件自己的 `.claude/rules/`
  與 `.claude/skills/`」而非只在根目錄堆規則,參考官方
  [Monorepo 指南](https://code.claude.com/docs/en/large-codebases)。

### Step 5 — 挑選需要的 Subagents(職位)
範本內建 10 種常見職位,不是每個專案都需要全部,刪掉用不到的,
或依專案領域新增(例如 `data-scientist`、`ml-engineer`、
`mobile-engineer`)。核心概念:**每個 subagent 只做一件事、
只給它需要的工具權限**。

### Step 6 — 決定哪些規則要升級成 Hooks
把 CLAUDE.md/rules 裡「絕對不能被違反」的規則(通常是安全類),
額外用 hook 做強制攔截,範本內的 `protect-files.sh` 是示範。

### Step 7 — 用 `spec-interview` 跑第一個功能
第一次用這套範本開發功能時,建議先用
`.claude/skills/spec-interview` 跑一輪訪談,確認整套流程(spec →
plan → 委派 subagent → verify → review → commit)順不順。

### Step 8 — Commit 這套設定進版控
`CLAUDE.md`、`.claude/rules/`、`.claude/skills/`、`.claude/agents/`、
`.claude/settings.json` 都建議進版控,讓整個團隊共用同一套定調,
並隨專案演進持續修正(把它當程式碼一樣維護,定期修剪過時的規則)。

---

## 4. 自我測試 / 自我審查:怎麼知道這套設定「真的有用」

「原則」寫好不代表 Claude 真的會遵守,以下是幾種驗證方式:

### 4.1 用 A/B 比較驗證 Skill 是否有效
官方 `skill-creator` plugin(`/plugin install skill-creator@claude-plugins-official`)
提供一套完整的評測迴圈:寫測試案例(prompt + 預期行為)→ 用全新
subagent 跑「有 skill / 沒 skill」兩種版本 → 自動比對 pass rate、
token、時間成本,以及版本之間的盲測 A/B。想知道某個 skill 到底有沒有
在幫忙,而不是自己感覺良好,就用這個流程驗證。

### 4.2 對抗式審查(Adversarial Review)
如同上面第 2 節所述,讓一個**沒有參與實作**的全新 subagent 去挑毛病,
比自己審查自己寫的東西更容易抓到問題。這是「大神們」公認最划算的
品質把關手段之一。

### 4.3 Writer / Reviewer 雙 session 模式
開兩個獨立 session:A 負責寫程式碼,B 只負責審查 A 的 diff(不知道
A 寫程式碼時的思考過程),把 B 的意見貼回 A 讓它修正。這比同一個
session 自己寫自己審更有效,因為 B 沒有「這是我剛寫的,應該沒問題」
的心理偏誤。

### 4.4 用 Stop hook 做「不過測試就不能結束」的硬性關卡
如果希望 Claude 在無人看管的情況下執行任務,又要確保品質,可以設定
`Stop` hook(甚至用 `type: "agent"` 的 agent-based hook)在每次
Claude 要結束回合前,實際跑一次測試或驗證腳本,沒過就擋下來、把
原因回饋給 Claude 繼續修。這是把「驗證」從建議提升為強制的做法。

### 4.5 定期「體檢」CLAUDE.md 本身
- 執行 `/context` 或 `/doctor` 檢查目前 CLAUDE.md / rules / skills
  分別佔用多少 context、有沒有超出預算
- 若 Claude 一直不遵守某條規則,通常代表:(a) 檔案太長、規則被
  淹沒,或 (b) 敘述不夠具體。先精簡與具體化,而不是加更多字強調
- 若 Claude 一直問你 CLAUDE.md 裡已經寫的東西,通常代表用詞不夠明確

### 4.6 用 Debug 工具驗證設定確實生效
- `/memory`:確認哪些 CLAUDE.md / rules 檔案真的被載入
- `/hooks`:確認 hooks 是否正確註冊
- `/debug` 或啟動時加 `--debug-file`:追蹤 hook 是否真的觸發、
  skill 有沒有被載入

---

## 5. 檔案總覽

```
.
├── CLAUDE.md                          # 專案根層記憶檔(每次都載入,<200 行)
├── README-使用指南.md                  # 就是這份文件
└── .claude/
    ├── settings.json                  # 團隊共用的 hooks 設定範例
    ├── hooks/
    │   └── protect-files.sh           # 強制保護敏感檔案(PreToolUse hook)
    ├── rules/                         # 依主題/路徑載入的細節規範
    │   ├── code-style.md              # 一般程式風格(無路徑限制)
    │   ├── testing.md                 # 測試慣例(只在測試檔案時載入)
    │   ├── security.md                # 安全紅線(無路徑限制)
    │   ├── git-workflow.md            # Git/PR 慣例(無路徑限制)
    │   ├── api-design.md              # API 設計(僅 src/api/** 等路徑)
    │   └── frontend.md                # 前端規範(僅元件檔案路徑)
    ├── skills/                        # 可重用的多步驟流程(按需載入)
    │   ├── spec-interview/SKILL.md    # 需求訪談 → 產出 SPEC.md
    │   ├── review-against-spec/SKILL.md # 對照規格的對抗式審查
    │   ├── commit/SKILL.md            # 標準化 commit 流程
    │   ├── fix-issue/SKILL.md         # 修復 GitHub issue 的完整流程
    │   ├── deploy/SKILL.md            # 部署流程範本
    │   └── adr/SKILL.md               # 撰寫架構決策紀錄
    └── agents/                        # 職位型 subagents(獨立 context)
        ├── architect.md               # 系統架構師:設計決策與規劃
        ├── backend-engineer.md        # 後端工程師:API/業務邏輯實作
        ├── frontend-engineer.md       # 前端工程師:UI/互動實作
        ├── database-engineer.md       # 資料庫工程師:schema/查詢調優
        ├── code-reviewer.md           # 程式碼審查
        ├── security-reviewer.md       # 安全審查
        ├── debugger.md                # 除錯專家
        ├── test-engineer.md           # 測試補強與策略
        ├── devops-engineer.md         # CI/CD、部署、基礎設施
        └── technical-writer.md        # 文件撰寫
```

---

## 6. 常見疑問

**Q:CLAUDE.md、`.claude/rules/`、skills 到底該放哪一種?**
問自己:這是「每次都要知道的事實」→ CLAUDE.md。「只跟特定檔案類型
有關的規則」→ rules(用 `paths`)。「一段有步驟的流程,不是每次都會
用到」→ skills。「需要獨立 context、限制工具權限、或會產生大量雜訊
的任務」→ subagent。「無論如何都不能違反的紅線」→ hook。

**Q:Subagent 跟 Skill 有什麼不同?**
Skill 在**你現在這個對話的 context** 裡執行,適合你想保留完整互動、
邊做邊調整的情境。Subagent 在**全新、獨立**的 context 裡執行,只把
結果摘要帶回來,適合探索/審查這種「過程雜訊很多但結論很短」的任務。
兩者也可以互相組合:skill 可以用 `context: fork` 丟進一個 subagent
執行;subagent 也可以用 `skills:` 欄位預先載入某些 skill 當作參考資料。

**Q:這套範本需要每個專案都照抄嗎?**
不用。核心精神是「分層管理 context,把強制力用在真正重要的紅線上」,
實際要幾個 subagent、哪些 rules,依專案規模與領域調整。小型專案可能
只需要 CLAUDE.md + 一兩個 subagent 就夠了。

**參考資料**(官方文件,2026/07):
- Best practices:https://code.claude.com/docs/en/best-practices
- Memory(CLAUDE.md):https://code.claude.com/docs/en/memory
- Skills:https://code.claude.com/docs/en/skills
- Subagents:https://code.claude.com/docs/en/sub-agents
- Hooks:https://code.claude.com/docs/en/hooks-guide
- Monorepo/大型專案:https://code.claude.com/docs/en/large-codebases
