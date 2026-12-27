# Round 1 合併審查清單（忠實度 F＋教學實作 P；無 P0）

## P1
1. [F1] LO11 參考答案：「two-sigma Wald 區間重疊」不能推出不顯著；獨立兩比例 Wald z≈2.06 名目上顯著，但 G.1.4 基線長度一一配對，樣本是配對的，獨立檢定不成立 → 寫「論文未做檢定；區間重疊不能推出顯著或不顯著；樣本為長度配對」，題目改成「能否下結論？」。
2. [F2] 常見錯誤 3 與 Fig. 13 矛盾：「Deletions: None」JSDm 0.100 優於 Default 0.112，§4.1 說設計空間 robust；A.2 只說 "what we think will provide a better learning target" → 刪除「錯誤」框架與「多餘的探索路徑」，改寫為「刪除是設計選擇，消融未顯示其必要（#Atoms 0.973→0.934）」；「exploratory flow paths」只出現在 F.4 BranchSegment d_r=1.1。
3. [F3] LO6：TDJ 困難是作者推測（§7 "We suspect ... two things"，第二點是把離散原子類型轉為連續向量）→ 標「作者推測」並補第二個原因。
4. [P1] C2 在 S5 卻顯示 S6 才教的 R^{Z,G}、ρ^{Z,G}、g、錨點；樹策略下拉未在 S4 正文說明；控制項過多 → 預設只顯示 t、σ、重新抽樣、值與分支欄；條件目標欄與樹策略／L0／錨點收進「進階」<details>，S6 開頭提示展開；S4 正文補一句三種合併策略。
5. [P2] S6 過密 → 拆 S6a（Eq.(1) 與三組輸出，LO8）、S6b（後驗平均與計數流，LO9），或放寬至約 900 字並把 E.3 細節收進可收合段；S3 補「n 個事件已發生 k 個為二項」；補「Poisson 損失＝Poisson NLL 去常數，BCE＝Bernoulli NLL」。
6. [P3] S3、S5 字數預算不足 → 700–800；S3 開頭銜接句「每棵樹的分裂次數是計數，先在單一計數上建立工具」。
7. [P4] C1：t>c 時底數為負，非整數 b 得 NaN → S(t)=max(0,1−t/c)^b、F=1−S，寫進 §4.0。
8. [P5] C3 觀察(2)「k≤2 約 2.3」與驗收 t=0.3、k=0 為 3.072 矛盾 → 「k=1,2 約 2.3，k=0 為 3.07」。
9. [P6＋F9] C3 TV：N=2000 的取樣雜訊約 0.02–0.03（Poisson λ=8 為 0.021、λ=15 為 0.029）；「TV<0.06」無根據 → 同時顯示「直接從先驗抽 2000 個」的 TV 作雜訊下限並與之比較，讀數旁註明；並寫明 Euler 用的是精確後驗 R_t，不是學到的。
10. [P7] C3 Euler：x 可能超過 k_max，R_t 表越界 → 表算到 N_max=60 或即時計算；兩點先驗 n1=n2、n1>n2 → 自動排序、相等併成單點；Poisson 先驗截斷到 N_max=60 後重新正規化。
11. [P8] KaTeX：SVG 內下標用 tspan baseline-shift 或 Unicode；動態表格用純文字／Unicode，只在靜態表頭用 TeX；最小字級 12px、上下標 ≥10px。
12. [P9] 390px：C2 表 7 欄 → 窄螢幕改堆疊卡片；符號表兩欄、公式放第二行；Eq.(1)、L^branch 用 \small 或再拆行；.tscroll 加 tabindex="0" role="region" aria-label。
13. [P10] LO2（Z 的組成）只有靜態 SVG → S4 SVG 加「點葉高亮祖先與 w」最小互動（或把 C2 森林小圖提前到 S4）。

## P2
14. [F4] S8 標題「接近給定長度的 oracle」→ 只限補全與抗體；正文寫出 400k 時 Default 0.112 vs Multimodal FM 0.071（Fig. 13），ADiT／TDJ 比較在 800k。
15. [F5] Step 13 La Proteina 列「常數變異數 5」只是訓練（G.1.2）；取樣時 latent 變異數由 5 線性退火到 0、Cα 用 flat annealing v0=60（G.1.5）→ 拆成訓練／取樣兩列，取樣 Cα 不寫「同 ChainStorm」。
16. [F6] 「14+14」→「至多 14+14（假設兩類不重疊；論文未報剩餘數）」。
17. [F7] Hazard 條件「若且唯若／等價」：論文只說充分（"as long as ∫h=∞"）→ 反方向標〔本頁推導〕（S(1)=exp(−∫₀¹h)）。
18. [F8] E.4「原因」→「與此一致」。
19. [F10] C3 Euler 在 t→1 時 h=b/(1−t) 發散；「在 t=1 重現先驗」只對本頁網格成立，不代表 Δt→0 時一致 → 寫明。
20. [F11] LO8／S6 的 R^θ 寫「預測剩餘分裂數」（回歸到整數計數），「後驗平均」只放 LO9。
21. [F12] Step 4 A.4 權重 bullet 註明「以葉數計（本頁解讀）」，論文寫 "number of descendants"。
22. [P11] C2 資料結構：補 {nodes:[{id,w,anchor,kids,leaf,deleted}], branches:[{node,path:[[t,x]…],t0,t1}], events:[…]}；Fig.2 下改 L0 自動切換合併策略時 live region 宣告。
23. [P12] 無障礙：roving tabindex＋上下鍵；播放中拖滑桿即暫停；reduced-motion 監聽 matchMedia change；C3 Poisson 損失曲線橫軸只標 5 個刻度或改後驗棒棒糖圖。
24. [P13] MC 一致高於閉式（1.0702 vs 1.0514 等）→ selfTest 加獨立 seed（seed 乘大質數）檢查。
25. [P14] C2「分裂累計數 vs t」疊加前 200 seed 平均細線或註明單一樣本不應貼合期望。
26. [P15] S1 標題「必須先猜長度」→「必須事先指定元素個數」；Hero 事實卡「二元樹」「分裂幾次」補定義。
