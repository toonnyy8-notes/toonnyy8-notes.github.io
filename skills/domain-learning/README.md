# domain-learning skill 組合

改寫自 Feifei〈如何利用 AI，快速進入一個完全陌生的領域？〉（https://x.com/webfeifei/status/2135359282917023927）的六階段學習法與「AI 深度學習系統 V1.0」超級提示詞。

| Skill | 對應原文 | 呼叫方式 |
|---|---|---|
| `domain-learning` | 07 超級提示詞（八階段總流程＋復盤） | 自動觸發，或輸入 `/domain-learning` |
| `domain-map` | 01 知識地圖 | `/domain-map` |
| `domain-priority` | 02 找出那 20% | `/domain-priority` |
| `domain-sources` | 03 一手資訊源 | `/domain-sources` |
| `domain-tutor` | 04 私人導師（診斷＋30 天計畫） | `/domain-tutor` |
| `domain-project` | 05 專案驅動＋四層提示 | `/domain-project` |
| `domain-exam` | 06 嚴格考官 | `/domain-exam` |

## 和原文提示詞的差異

- 只有總流程 `domain-learning` 會自動觸發。其餘六個階段只能手動呼叫，平常不佔用 context。
- 所有階段共用一份學習檔案 `learning/<領域>.md`，跨對話也能接著學。這對應原文第八階段的「可保存的學習檔案」。
- 每個階段都加上可檢查的完成條件，讓 AI 不會一個階段沒做完就跳到下一個。

## 安裝（Claude Code）

```
cp -r skills/domain-learning/domain-* ~/.claude/skills/
```

目錄結構必須維持 `~/.claude/skills/<名稱>/SKILL.md`。總流程是用 `../domain-map/SKILL.md` 這類相對路徑讀取各階段的，所以七個資料夾要放在同一層。
