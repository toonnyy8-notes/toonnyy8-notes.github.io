# 教學與實作審查（Sonnet Goldfish，原文）
1. P1 C2 在 S5 卻顯示 S6 才教的 R^{Z,G}、ρ^{Z,G}、g、錨點；樹策略下拉選單未在 S4 正文說明；控制項 8 個以上 → 預設只顯示 t、σ、重新抽樣、值與分支欄，條件目標欄與樹策略／L0／錨點收進「進階」<details>，S6 開頭提示展開；S4 正文補一句說明三種合併策略。
2. P1 S6 過密（E.2、E.3、梯度恆等式、Eq.(1)、X1-prediction、計數流、Poisson、兩點先驗、b−a log b 最小值）→ 拆成 S6a（Eq.(1) 與三組輸出，LO8）與 S6b（後驗平均與計數流，LO9），或放寬到約 900 字並把 E.3 細節收進可收合段；S3 補「n 個事件中已發生 k 個的機率為二項」；補一句 Poisson 損失＝Poisson NLL 去常數項、BCE＝Bernoulli NLL。
3. P1 S3、S5 字數預算不足 → 改為 700–800；S3 開頭補銜接句「每棵樹的分裂次數是計數，先在單一計數上建立工具」。
4. P1 C1：t>c 時 (1−t/c)^b 底數為負，非整數 b 得 NaN → 定義 S(t)=max(0,1−t/c)^b、F=1−S，寫進 §4.0。
5. P1 C3 觀察(2)「k≤2 時約 2.3」與驗收表 t=0.3、k=0 為 3.072 矛盾 → 改為「k=1,2 約 2.3，k=0 為 3.07」。
6. P1 C3 TV：2000 次 run 的取樣噪聲約 0.02–0.03，驗收 TV 0.0214／0.0285 看似不匹配；「TV<0.06」無根據 → 同時顯示 2000 個直接從先驗抽樣的 TV 作為噪聲下限並與之比較。
7. P1 C3 Euler：x 可能超過 k_max=⌈λ+4√λ⌉，R_t 表越界 → 即時計算或表算到 N_max=60；兩點先驗 n1=n2、n1>n2 未規範 → 自動排序、相等併成單點；Poisson 先驗在 N_max=60 截斷後重新正規化。
8. P1 KaTeX 與 SVG／動態 DOM：SVG 內 a_6、x_1^{(i)}、ø、↑↓、w 的排版未定；C2 表每次 input 重建若含 $…$ 要重跑 KaTeX → SVG 用 tspan baseline-shift 或 Unicode，動態表格用純文字／Unicode，只在靜態表頭用 TeX；最小字級 12px、上下標 ≥10px。
9. P1 390px：C2 狀態表 7 欄、S2 符號表、S8/S9 表過寬；.tscroll 無 tabindex/aria-label；Eq.(1) 與 L^branch 拆行後仍可能超寬 → 窄螢幕 C2 改堆疊卡片；符號表兩欄、公式放第二行；方程式 \small 或再拆行；.tscroll 加 tabindex="0" role="region" aria-label。
10. P1 LO2（Z 的組成）只有靜態 SVG、LO10 無互動 → S4 SVG 加「點葉高亮祖先與 w」最小互動，或把 C2 森林小圖提前到 S4；S7 取樣器以 C3 一句話對應。
11. P2 C2 缺資料結構（c2Sample 回傳、forestLayout 座標、branch 路徑）；Fig.2 下改 L0 自動切換合併策略是無聲狀態變更 → 補 {nodes:[{id,w,anchor,kids,leaf,deleted}], branches:[{node,path:[[t,x]…],t0,t1}], events:[…]}，自動切換時 live region 宣告。
12. P2 無障礙：每列 tabindex=0 冗長 → roving tabindex＋上下鍵；播放中拖滑桿 → 拖動即暫停；reduced-motion 監聽 matchMedia change；C3 Poisson 損失曲線橫軸刻度可能 60 個 → 只標 5 個或改後驗棒棒糖圖。
13. P2 驗收 MC 一致高於閉式（1.0702 vs 1.0514、1.9647 vs 1.9393、0.0563 vs 0.0490），連續 seed 的 mulberry32 可能相關 → selfTest 加獨立 seed（seed 乘大質數）檢查。
14. P2 C2「分裂累計數 vs t」單一樣本與期望曲線差距大 → 疊加前 200 個 seed 平均細線，或註明單一樣本不應貼合期望。
15. P2 文案：S1 標題「必須先猜長度」→「必須事先指定元素個數」；Hero 事實卡 2「二元樹」「分裂幾次」未說明 → 補括號定義或改「每個元素最多分成兩個」。
