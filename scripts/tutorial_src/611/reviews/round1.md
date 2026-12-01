# Round 1 review（fidelity F + pedagogy P 合併、去重）

`python3 -I verify/check.py` 已重跑，all asserts passed，與 §5 表格一致（C1–C4、1.170、198.94B）。Table 2/4/5/6/7/10/11、Eq. 1–12、Prop. 1／Cor. 1／Cor. 2 敘述、LO4 的 10 與 6、Qwen 數值已對照 paper.txt，正確。

## P0（阻擋建構）
1. [P1] S1 過密：450–550 字要教 causal attention、KV cache、迴圈、loop residual、LO2，外加 15 列符號表，其中 S、D、D_cur、local KV、memory KV、F_t、P、m 到 S2–S8 才定義；MoLA、softmax、RoPE 未教。→ 拆成「attention 與 KV cache」「迴圈」兩節；符號表只留該節用到的，其餘放可收合的 glossary，從首次使用處連結。
2. [P2] S2 在 MoLA（S3）與 local KV／own KV 角色教過之前就給 Eq. 1/2，且在 450–550 字內引入 ⊔、S_X、D_cur^{<ℓ}、D_prev、S_mem、RoPE、Norm。→ 先教 C1 與來源計數（S3 內容），Eq. 1/2 先給一句白話版，完整式子放在之後；或在 S2 加「MoLA 讀哪些 KV」靜態圖。
3. [P3] LO4 答案（10 與 6）固定在 ℓ=2, t=3, L=4，但 C1 預設值對 MoLT-KV cross-layer 給 6，預設不重現 LO4。→ C1 預設改 MoLT-R cross-loop，或加「載入 LO4 範例」按鈕；正文寫明 10 對 MoLT-R cross-loop、6 對 MoLT-KV cross-layer；檢查表中「MoLT-KV 跨迴圈」（r>1）給 10 的情形要說明不是 LO 所指的 MoLT-KV。

## P1（錯誤或誤導）
4. [F1] loop residual 的對照寫成「沒有有限步穩定／沒有在有限步精確停止」：論文 B.2 只說 MoL 避免偏離 e(x_t)，沒說 loop residual 不會穩定；玩具中 tanh 收縮在數十個迴圈後會到 double 精確不動點，T=10 時 0.87 只是因為網格截在 r=T+1。→ 只說「沒有三角結構，所以沒有 t+2 的保證」。
5. [F2 + F15] C3 路徑深度：Hybrid-k 的 (Δ+1)L／(Δ+1)L_E+L_D 論文沒給（B.1 只對 MoL decoding 給 (t−j+1)L，Hybrid 只說保留由凍結 prompt 輸出 z^k_{<P} 起算的跨 token 遞迴，prompt 側深度上限為 k 個迴圈）；MoLT-KV 一般 N 的 NL、U-MoLT N≠2 的 N·L_E+L_D 論文也只在 N=2 給。→ 這些格標〔本頁推導〕；Hybrid 公式限定 j ≥ P 或改用自己的式子，或刪掉 Hybrid 路徑格。
6. [F3 + F4] own KV 的論證過強：「D_cur 必須含 own KV，否則 Table 2 (7) 比單迴圈還差」——Sec. 4.2 dense (7) 比 (1) 差，但 sparse (8)=3.310 優於 (1)=3.318；own KV 的理由是 current-token input 與 t=0 時集合非空，加入後 CE 3.322→3.308、3.310→3.296。C1 空集合訊息「softmax 沒有定義；這是論文要求 own KV 的理由之一」也過強：B.1 只說 own KV「keeps every layer's KV set nonempty」，(7)/(8) 照樣訓練了，論文未說明它們 t=0 如何處理。→ 改寫 §11 item 2、LO5 與 C1 訊息，引用 (7)(8) 兩組，訊息改「論文未說明無深度對照如何處理 t=0」。
7. [F5 + F6 + F7] 計算效率：1.17× 用的 232.8B 是未退火的 cosine 中途檢查點，A.1 明說精確等算力比較需要在該預算衰減完的專門 run → 寫「至多約 1.17×（未衰減檢查點）」。A.1/Fig. 6 另有平滑最終迴圈訓練 CE 的 1.5× token 加速，同樣 2.01× 時為 2.01/1.5≈1.34× 算力 → C4 與 LO12 兩個指標都列，或說明 CE 的選擇會改變算力結論。C4 ρ 滑桿 1.00–2.50 中 ρ=1.5 不是論文設定（論文只有 2.01，Table 11）→ 觀察項「ρ=1.5 時…」標「假設情境，非論文數值」。
8. [P4 + P6] C2 數值：相等判定用 === 很脆弱（Math.exp/tanh 跨引擎可能不同，9.8e-4 間隔只在 Python 驗）；log10|z−z*| 分級在差為 0 時是 −Inf、0/0 為 NaN。→ 穩定判定改整數規則（r ≥ t+2 且輸入已穩定），數值檢查顯示 ε=1e-12，selfTest 兩者都斷言；著色先判相等，再用閾值分級、不取 log，並寫明差 ≥1 落在哪一級。
9. [P12] C2 的 Hybrid 模式（Eq. 10、Cor. 2）在 S5，但 MoL-Hybrid 到 S8 才教。→ S8 前隱藏 Hybrid 控制，或把 C2 的 Hybrid 部分移到 S8（共用初始化）。同時處理 [F12]：「Hybrid-2 比 Hybrid-1 更接近 z*（0.20 對 0.49）」只是玩具預設的性質（論文 MoLT-KV 的 PPL 差 0.005 對 0.039 很小）→ 標為玩具性質或刪掉排序。
10. [P7 + P5] 互動與無障礙：C2 有「選取格 (r,t)」讀值，但格子不是 focus 目標 → 比照 C1 用 tabindex=0 grid + 方向鍵，寫明 cell aria-label；C4 的 12 條 bar 改 role="radio" + 方向鍵；aria-live 節流（每 500 ms 最多一次，涵蓋方向鍵連按），載入時不播報。C2 在滑桿 input 時重算需 debounce 或改用 change；C3/C4 用 rAF 合併。
11. [P8 + P9] 版面：390px 時所有 .eq（含 Eq. 5、6、8）包 overflow-x:auto；Table 2／Table 7／C3 表格用 .tscroll + sticky 首欄；C2 在 T=10 的水平捲動容器要 tabindex=0 與可見的捲動提示。動態文字（C3 表頭「NL_E + P−1 處 L_D」、readout）只用 Unicode 與 sub/sup，或每次 render 後對容器呼叫 renderMath；KaTeX CDN 失敗時動態表格不能露出原始 `$…$`。
12. [P10] 文字風格：C2 標題「穩定化的階梯」是比喻 → 改「穩定解在 r ≥ t+2 之後不再改變」，正文用「邊界」不用「階梯」；「giraffe」加引號作為名稱；檢查「嵌入重啟」「損益平衡」改字面描述。
13. [P11] C3 的 Δ 滑桿與 k 選擇器沒有對應 LO（LO7 只部分涵蓋）→ LO7 檢查題明確納入 Δ／路徑深度；Table 7「實測比與區塊比相差在 3% 以內」標〔本頁推導〕並寫依據；寫明比較的是哪一欄（是否只比 4,096），以 |ratio − block ratio| / block ratio 計算。

## P2（不精確）
14. [F8] 〔本頁推導〕 r ≥ t+1：推導本身成立（loop 1 在 t=0 讀與 F_0 相同的來源，z^1_0 = z*_0，歸納得 r ≥ t+1），但 (a) verify 腳本把 z^1_0 = F_0 寫進玩具，無法檢驗前提；前提只靠 Sec. 3.1「The first loop uses the same MoLA updates with current-loop sequence KV at j < t in place of S_mem」，而 B.1 寫「a distinct first-loop initialization」；(b) 只對 current-loop depth 變體成立，X loop 不成立。→ 寫明兩項限制；整段序列的 T+1 界相應變成 T。
15. [F9 + F10] LO6、step 6、Cor. 1 摘要補上定理假設：Prop. 1「fixed inputs and shared deterministic maps in Eq. (9) with own KV included in D_cur」；Cor. 1「deterministic shared stack and readouts」；生成等價需「greedy decoding or matched sampling draws」。LO6、LO11「等於深度 r≥t+2 的展開」改「位置 t 的輸出與分布」（前綴輸出只在 r ≥ j+2 時相等）。
16. [F11] §1.1 與 hero「S-size（約 113M）模型以 MoL-Hybrid-2 推論的總時間為 996.6 ms」：996.6 是 U-MoLT；MoLT-KV Hybrid-2 是 1,006.6 ms（Table 7），比 OLMo3 的 1,000.6 慢 → 寫明 U-MoLT，說「與基準相當」而非更快。
17. [F13] step 5「最低 CE 是 (29) 3.273」：(29) 用 X loop，不支援單次走訪解碼 → 數字旁直接寫「不支援 MoL 解碼；可部署最佳為 (23)/(26) 3.279」。
18. [F14] 推定 H_kv·h ≈ 192（3.540M = 12×2×768×H_kv·h）：補註此式只計 K、V memory projection，假設 12 層、忽略 GQA／QK-norm 參數。
19. [P13] C2 五級色階是只靠顏色的序數編碼 → 每格印差值指數（如 e-3）或加圖樣；所有色階上文字用 --ink 並在 dark mode 檢查對比；寫明「算下一個位置」沒有轉場動畫。
20. [P14] C3：數字格式不要依賴 toLocaleString('zh-TW')，用自訂格式器固定「4,096」。
21. [P15] 狀態：切換 C1 變體時 t、ℓ 是否重設要寫明；`?test` selfTest 結果除了 console 也顯示在頁尾。
