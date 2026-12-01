# 設計文件：〈Mixture-of-Loops Transformer（MoLT）〉互動教學

- 論文：Lianghui Zhu、Shijie Wang、Xinggang Wang、Jinze Bai、Bo Wang、Xiang Bai，arXiv 2611.34923（v1，2026-11-25）。資料庫編號 No. 611。程式碼：github.com/hustvl/MoLT。
- 原文：`tut/611/src/paper.txt`（`tut/611` = `scripts/tutorial_src/611`）。本文件中的「Eq. n」「Sec. n」「App. X」「Fig. n」「Table n」「Prop. n」「Cor. n」皆指論文原文編號。
- 產出：`tut/611/build/index.html`（單一 HTML 檔）。上線位置：`tutorials/molt-mixture-of-loops-transformer.html`（slug `molt-mixture-of-loops-transformer`），所有站內相對連結以上線位置為準。
- 數值驗證：`tut/611/verify/check.py`（與頁面相同的演算法；`python3 check.py` 會跑全部 assert 並印出第 5 節的表；輸出存於 `verify/out.txt`）。
- 研究筆記：`tut/611/notes/`（總覽 `molt-lineage-overview` + 7 篇主題筆記 + `timeline.json`，15 筆），上線後為 `tutorials/<slug>.html`。
- 文件慣例：本設計自行推導、論文沒有寫出的結論標「〔本頁推導〕」；為了對上論文數字而反推、論文沒有直接寫出的值標「推定」。頁面用同樣的標籤（6.4）。

---

## 1. 介紹（步驟 6-1）

### 1.1 一段話總結

迴圈 Transformer（looped Transformer）把同一組 $L$ 層重複執行 $N$ 次（每次稱為一個迴圈，loop），以不增加參數的方式加深計算。標準做法是 **loop residual**：把上一迴圈的輸出直接當成下一迴圈的輸入。作者指出這有兩個問題：資訊被反覆壓縮進單一殘差流而稀釋；每個 token 依賴自己上一迴圈的輸出，解碼時必須依序跑完所有迴圈（Sec. 1）。本文的回答是：迴圈之間傳遞**鍵與值（KV）**作為記憶。**MoLA**（Mixture-of-Loops Attention）讓每一層在同一個 softmax 中同時讀「序列 KV」（其他位置）與「深度 KV」（同一位置的其他層）（Eq. 5）。三個變體：**MoLT-R** 保留殘差回饋並額外讀前一迴圈各層的 local KV（Eq. 1），追求表達力；**MoLT-KV** 每個迴圈從 token 嵌入重新開始，只讀前一迴圈輸出在**較早位置 $j<t$** 的 memory KV（Eq. 2），消除同位置跨迴圈依賴，使每個 token 解碼時只走一次共享堆疊（MoL decoding）；**U-MoLT** 把迴圈的 MoLT-KV 當編碼器、加上只做 cross-attention 的解碼器，把「建構記憶」與「預測讀出」分開（Eq. 6–7）。訓練用 **loop forcing**（每個迴圈都有 next-token 損失、各迴圈在 token 方向平行計算，Eq. 8）。400B token 預訓練中，U-MoLT 在 700M、1.5B dense 與 3B MoE 都優於 OLMo3；700M 用 232.8B token 達到 OLMo3 400B token 的平均驗證 CE（1.7× token 效率，但每 token 訓練 FLOPs 為 2.01×，Table 11）；S-size（約 113M）的 U-MoLT 以 MoL-Hybrid-2 處理 4,096-token 提示並解碼 64 步，總時間 996.6 ms，與非迴圈 OLMo3 的 1,000.6 ms 相當；MoLT-KV 的 MoL-Hybrid-2 為 1,006.6 ms（Fig. 2b、Table 7）。

### 1.2 研究動機（Sec. 1）

1. 迴圈以重用參數換取表達力，代價是效率：$N$ 個迴圈的解碼要 $N$ 倍的區塊遍歷與 $N$ 份 KV cache。
2. 核心問題是「迴圈之間應該傳遞什麼」。loop residual 的兩個瓶頸：(a) 跨層、跨迴圈反覆壓縮進一個殘差流，造成資訊稀釋（information dilution）與表示退化；(b) 每個 token 依賴自己上一迴圈的輸出，推論必須依序執行每個迴圈。
3. 作者的方向：把已計算的 KV 當成可選擇性重用的記憶，跨深度、跨迴圈讀取。

### 1.3 貢獻（Sec. 1）

1. MoLT 架構家族：MoLT-R（loop residual）、MoLT-KV（loop KV）、U-MoLT；共同核心為 MoLA。
2. loop forcing 訓練與 MoL decoding。作者稱 MoL decoding 是第一個能在訓練迴圈數之外執行迴圈 Transformer 的單次遍歷（single-traversal）方案；相對固定 2 迴圈解碼，共享堆疊的解碼遍歷減半；MoL-Hybrid 在 4,096-token 提示、64 步解碼下讓 S-size MoLT-KV 與 U-MoLT 的延遲降低 32–50%。
3. 實驗：700M／1.5B dense、3B MoE（660M active）400B token 預訓練；Qwen3.5-0.8B-Base 100B token 持續預訓練，11 個領域 CE 全部下降、平均 1.4× token 效率。

### 1.4 從作者的角度逐步拆解

#### 符號表（本文件用的完整清單。頁面不放單一大表：每個符號在首次使用的章節正文中定義，頁尾 S13 前附可收合的 glossary（同一份內容），首次使用處以連結指向對應條目）

| 符號 | 意義 |
| --- | --- |
| $x_0,\dots,x_{T-1}$ | 輸入 token；用 $x_{\le t}$ 預測 $x_{t+1}$ |
| $t,\ j$ | 目前位置、被讀取的位置；$j<t$ 稱嚴格前綴（strict prefix） |
| $L$；$\ell\in\{0,\dots,L-1\}$ | 共享堆疊的層數；層索引。同一迴圈內各層參數不同，跨迴圈共享 |
| $N$；$r\ge1$ | 迴圈數；迴圈索引。$r>1$ 的迴圈稱回饋迴圈（feedback loop） |
| $e(x_t)$ | token 嵌入 |
| $X^{r,\ell}_t$、$\widehat X^{r,\ell}_t$ | 進入第 $\ell$ 層的殘差流；注意力更新後的殘差流 |
| $z^r=\mathrm{Norm}(X^{r,L})$ | 迴圈的正規化輸出（affine RMSNorm） |
| local KV | 由層輸入 $X^{r,\ell}_j$ 投影的 KV（Eq. 3）；層自己在位置 $t$ 的 local KV 稱 own KV |
| memory KV | 由前一迴圈輸出 $z^{r-1}_j$ 以獨立參數 $W^\ell_{K,\mathrm{mem}},W^\ell_{V,\mathrm{mem}}$ 投影的 KV（Eq. 4） |
| $S$、$D$ | 序列 KV 來源（沿位置）、深度 KV 來源（同位置 $t$ 的其他層） |
| $i$ | 深度來源中的層索引（論文用 $k$；本頁改用 $i$，避免與預填迴圈數 $k$ 混淆） |
| $D_{\mathrm{cur}}^{<\ell}$、$D_{\mathrm{cur}}$、$D_{\mathrm{prev}}$ | 目前迴圈 $i<\ell$ 層／$i\le\ell$ 層（含 own）／前一迴圈全部 $L$ 層，在位置 $t$ 的 local KV |
| $\sqcup$ | 把多個 KV 集合串接 |
| $h$、$H_q$、$H_{kv}$、$D$（寬度） | 每個 head 的維度、query head 數、KV head 數、隱藏寬度（Sec. B.3；與深度來源 $D$ 同字母，頁面寫成「寬度 $D$」以示區別） |
| $L_E$、$L_D$ | U-MoLT 編碼器層數、解碼器層數，$L_E+L_D=L$ |
| $F_t$ | loop KV 的回饋映射 $z^r_t=F_t(x_t,z^{r-1}_{<t})$（Eq. 9） |
| $P$、$m=t-P$、$k\in\{1,2\}$ | 提示長度、續寫位置索引、MoL-Hybrid 的預填迴圈數（與 KV 的 $k$ 無關，頁面寫成「預填迴圈數 $k$」） |
| 遍歷（traversal） | 執行一次整個共享堆疊（plain MoLT）或編碼器（U-MoLT） |

#### 步驟 1：基準——loop residual（Sec. 3 開頭，Fig. 1a、3a）

Loop Model 的每個迴圈把最終狀態傳給下一迴圈；中間層表示不保留給後續迴圈直接讀；每個 token 依賴自己上一迴圈的狀態。Fig. 3a：查詢只讀目前迴圈、同一層、$j\le t$ 的序列 KV。這是後面所有比較的出發點。

#### 步驟 2：MoLT-R——保留殘差，加上深度 KV（Sec. 3.1，Eq. 1）

$$X^{r,0}_t=\begin{cases}e(x_t),&r=1\\ z^{r-1}_t,&r>1\end{cases},\quad \widehat X^{r,\ell}_t=X^{r,\ell}_t+\mathrm{MoLA}_\ell\big(X^{r,\ell}_t,\ S_X,\ D^{<\ell}_{\mathrm{cur}}\sqcup D_{\mathrm{prev}}\big),$$
$$X^{r,\ell+1}_t=\widehat X^{r,\ell}_t+\mathrm{FFN}_\ell(\widehat X^{r,\ell}_t),\qquad z^r=\mathrm{Norm}(X^{r,L}).$$
$S_X$：目前迴圈第 $\ell$ 層在 $j\le t$ 的 local KV。own KV 已在 $S_X$ 中，所以不再加入 $D^{<\ell}_{\mathrm{cur}}$。$D_{\mathrm{prev}}$ 保留前一迴圈各層原本的投影，不從迴圈輸出重新投影；前一迴圈已完成，所以可以讀比目前讀者更深的層。$r=1$ 時 $D_{\mathrm{prev}}=\varnothing$。不增加參數（Table 2：ΔParams 0.000）。

#### 步驟 3：MoLT-KV——每個迴圈從嵌入重新開始，並讀嚴格前綴記憶（Sec. 3.1，Eq. 2；Sec. 3.2，Eq. 4）

回饋迴圈 $r>1$：
$$X^{r,0}_t=e(x_t),\quad \widehat X^{r,\ell}_t=X^{r,\ell}_t+\mathrm{MoLA}_\ell\big(X^{r,\ell}_t,\ S_{\mathrm{mem}},\ D_{\mathrm{cur}}\big),\quad X^{r,\ell+1}_t=\widehat X^{r,\ell}_t+\mathrm{FFN}_\ell(\widehat X^{r,\ell}_t),\quad z^r=\mathrm{Norm}(X^{r,L}).$$
$S_{\mathrm{mem}}$ 只含 $j<t$ 的 memory KV $k^{r,\ell}_{j,\mathrm{mem}}=\mathrm{RoPE}_j(\mathrm{Norm}(z^{r-1}_jW^\ell_{K,\mathrm{mem}})),\ v^{r,\ell}_{j,\mathrm{mem}}=z^{r-1}_jW^\ell_{V,\mathrm{mem}}$（Eq. 4）。$D_{\mathrm{cur}}$ 含目前迴圈 $0\le i\le\ell$ 層在 $t$ 的 local KV（含 own KV）。第 1 迴圈用目前迴圈 $j<t$ 的序列 KV 取代 $S_{\mathrm{mem}}$。兩條規則一起移除同位置跨迴圈依賴：從嵌入重新開始（論文稱 embedding restart）去掉位置 $t$ 的前一迴圈殘差狀態；嚴格前綴遮罩把位置 $t$ 排除在記憶讀取之外。own KV 補上被嚴格前綴排除的「目前 token 輸入」，並保證 $t=0$ 時每層的 KV 集合非空（Sec. 3.2、B.1）。

#### 步驟 4：MoLA 的計算（Sec. 3.2，Eq. 3、5）

local KV：$k^{r,\ell}_{j,\mathrm{loc}}=\mathrm{RoPE}_j(\mathrm{Norm}(X^{r,\ell}_jW^\ell_{K,\mathrm{loc}})),\ v^{r,\ell}_{j,\mathrm{loc}}=X^{r,\ell}_jW^\ell_{V,\mathrm{loc}}$（Eq. 3）。查詢與聯合注意力：
$$q^{r,\ell}_t=\mathrm{RoPE}_t(\mathrm{Norm}(X^{r,\ell}_tW^\ell_Q)),\qquad o^{r,\ell}_t=\frac{\sum_{(k,v)\in S^{r,\ell}_t\sqcup D^{r,\ell}_t}\exp(s(q^{r,\ell}_t,k))\,v}{\sum_{(k,v)\in S^{r,\ell}_t\sqcup D^{r,\ell}_t}\exp(s(q^{r,\ell}_t,k))},\quad s(q,k)=h^{-1/2}q^\top k.$$
要點：(1) 只有一個 softmax，沒有對迴圈的獨立學習閘門，由查詢決定各來源的比重（沿用 MoDA 的序列–深度聯合正規化 [70]）。(2) 因為共用 softmax，序列與深度來源的相對 logit 尺度會影響權重，所以每個 query／key head 各自做 affine RMS QK 正規化，再套 RoPE。(3) 寫入者（writer）產生的深度 key 保留它自己的正規化與旋轉，讀者不再正規化。(4) local KV 在寫入者注意力更新之前就可用，保留到最後一個讀者結束。〔本頁推導〕深度 KV 都在位置 $t$，查詢也在 $t$，RoPE 只取決於相對位移，位移為 0，所以深度 logit 不受 RoPE 影響。

#### 步驟 5：消融——深度來源與放置位置（Sec. 4.2，Table 2）

S-size（寬 768、GQA、QK norm、SwiGLU；12 層，或 U-MoLT 6+6；GPT-2 tokenizer、1,024 context、FineWeb 3B token；BF16、Muon、seed 11；2 迴圈損失權重 1:1）。深度來源：×（無）、cur. layer（只讀 own KV）、X layer（加目前迴圈較早層）、X loop（再加前一迴圈全部層）。dense = 每層都用 MoLA；sparse = 隔層用 MoLA、其他層為一般因果自注意力。

Table 2 部分摘錄（32 列中的 18 列；U-MoLT 只列 re-proj.，self／shared 見表下）：

| 方法 | 設定 | dense CE | sparse CE |
| --- | --- | --- | --- |
| (1) | OLMo3 1 迴圈 | 3.318 | — |
| (2) | 2 迴圈 residual | 3.299 | — |
| (3)/(4)、(5)/(6) | MoLT-R X layer、X loop | 3.293／3.295、3.284／3.286 | 同左 |
| (7)/(8) | MoLT-KV 無深度 | 3.322 | 3.310 |
| (9)/(10) | MoLT-KV cur. layer | 3.308 | 3.296 |
| (11)/(12) | MoLT-KV X layer | 3.302 | 3.291 |
| (13)/(14) | MoLT-KV X loop | 3.297 | 3.286 |
| (17)/(20)、(23)/(26)、(29)/(32) | U-MoLT re-proj. cur. layer、X layer、X loop | 3.282、3.279、3.273 | 3.282、3.279、3.276 |

結論（論文文字）：1→2 迴圈 CE 降 0.019，參數同為 112.972M，更新時間 494→942 ms。MoLT-KV 無深度時退化成「無法讀目前位置 KV 的嚴格前綴 cross-attention」，dense 版 3.322 甚至比單迴圈 3.318 差；加入 own KV 後 3.308。sparse 對 MoLT-KV 在 4 種來源下 CE 都低 0.011–0.012、少 1.770M 參數。memory 投影是額外參數：dense +3.540M、sparse +1.770M。全表最低 CE 是 (29) 3.273（1,001 ms／更新、+1.771M 參數、+0.72% FLOPs），但 (29) 用 X loop，**不支援 MoL 解碼**；支援 MoL 的最佳為 (23)／(26) 3.279。U-MoLT 的 decoder KV 來源（同一編碼器設定下 self／shared／re-proj.，dense 與 sparse 各 3 組）：本層 dense 3.300／3.297／3.282、sparse 3.298／3.293／3.282；跨層 dense 3.293／3.291／3.279、sparse 3.296／3.289／3.279；跨迴圈 dense 3.294／3.291／3.273、sparse 3.294／3.285／3.276（(15)–(32)）。re-proj. 比 self 低 0.014–0.021，shared 比 re-proj. 高 0.009–0.018。**X loop 讀前一迴圈在同一位置的 local KV，所以只有目前迴圈（cur. layer、X layer）變體支援單次遍歷 MoL 解碼**（Sec. 4.2 末段）。推定：$3.540\text{M}=12\times2\times768\times H_{kv}h$ 給出 S-size 的 $H_{kv}h\approx192$（由 Sec. B.3「每個 MoLA 層 memory 投影 $2DH_{kv}h$ 參數」反推；此式只計 K、V 的 memory 投影，假設 12 層都有、忽略 QK-norm 增益等小參數；論文未寫明 S-size 的 head 數）。

#### 步驟 6：嚴格三角遞迴與單次遍歷（Sec. B.1，Eq. 9，Prop. 1，Cor. 1）

從嵌入重新開始固定 $X^{r,0}_t=e(x_t)$，嚴格前綴使 $S_{\mathrm{mem}}$ 只用 $z^{r-1}_{<t}$，深度 KV 只來自同位置 $i\le\ell$，投影、RoPE、正規化、FFN 都是逐位置的。所以每個回饋迴圈化為
$$z^r_t=F_t(x_t,\ z^{r-1}_{<t}),\quad r\ge2\qquad\text{(Eq. 9)}$$
參數與深度來源選擇和迴圈索引無關，所以 $F_t$ 對所有 $r\ge2$ 相同。**Prop. 1**（假設：輸入固定、Eq. 9 的共享映射是確定性的、$D_{\mathrm{cur}}$ 含 own KV）：存在唯一的穩定解 $z^\star_t=F_t(x_t,z^\star_{<t})$；從任何第 1 迴圈狀態 $z^1$ 出發，位置 $t$ 在每個 $r\ge t+2$ 都等於 $z^\star_t$。證明是對 $t$ 歸納：$t=0$ 沒有記憶參數，$r\ge2$ 即穩定；若 $j<t$ 都成立，$r\ge t+2$ 時 $r-1\ge j+2$，所以 $z^{r-1}_{<t}=z^\star_{<t}$。依賴圖嚴格三角，不需要收縮（contraction）假設。**Cor. 1**（再假設共享堆疊與讀出 Eq. 2、6、7 是確定性的）：從空快取依 token 順序各評估一次 $F_0,\dots,F_{T-1}$（這就是 MoL decoding）得到 $z^\star$；位置 $t$ 的輸出與 next-token 分布等於任何深度 $r\ge t+2$ 的展開在位置 $t$ 的輸出與分布（較早位置 $j$ 只在 $r\ge j+2$ 時相等），整段序列等於深度 $r\ge T+1$ 的展開。延伸到自迴歸生成需要 greedy 解碼或相同的取樣抽籤（matched sampling draws）。loop residual 沒有這種三角結構（每一格依賴自己上一迴圈），所以沒有 $t+2$ 這類有限步保證；論文沒有主張 loop residual 不會收斂，頁面也不這樣寫。〔本頁推導〕若 $z^1$ 不是任意值而是模型自己的第 1 迴圈：$t=0$ 時第 1 迴圈與 $F_0$ 的計算完全相同（兩者的序列來源都為空、參數相同），所以 $z^1_0=z^\star_0$，歸納後界變成 $r\ge t+1$（整段序列為 $r\ge T$）；Prop. 1 的 $t+2$ 是對任意初值的界。兩項限制：(a) 前提只依據 Sec. 3.1「第 1 迴圈使用相同的 MoLA 更新，只以 $j<t$ 的目前迴圈序列 KV 取代 $S_{\mathrm{mem}}$」，而 B.1 另稱之為「a distinct first-loop initialization」；若實作的第 1 迴圈有其他差異，推導不成立；(b) 只對目前迴圈深度來源（cur. layer、X layer）成立，X loop 不成立。C2 玩具依定義滿足前提，所以不能用來檢驗前提。

**前文上的多迴圈計算**（Sec. B.1 末段、Sec. 3.5；論文只給 $N=2$ 固定迴圈與 MoL decoding 的路徑深度，一般 $N$ 的 $NL$、$NL_E+L_D$ 與 Loop Model／MoLT-R 的 $NL$ 為〔本頁推導〕；MoL-Hybrid 論文只說續寫保留由凍結提示 $z^k_{<P}$ 起算的跨 token 遞迴，提示側最多 $k$ 個迴圈，本頁不給公式）：非迴圈 $L$ 層 Transformer 的任何因果路徑最多經過 $L$ 個區塊。固定 2 迴圈下，從較早位置 $j$ 到 $t$ 的路徑最多 $2L$（MoLT-KV）或 $2L_E+L_D$（U-MoLT）；等分 $L_E=L_D=L/2$ 時 U-MoLT 為 $3L/2$。MoL decoding 下最長路徑為 $(t-j+1)L$（MoLT-KV）或 $(t-j+1)L_E+L_D$（U-MoLT）；因為 $t-j+1\ge2$，至少等於固定 2 迴圈深度。loop KV 用「跨 token 的記憶遞迴」取代「同 token 的重複迴圈」。

#### 步驟 7：loop forcing 與跨迴圈對齊（Sec. 3.4，Eq. 8；Sec. B.2；Table 3）

$$\mathcal L_r=-\frac1{|\Omega|}\sum_{t\in\Omega}\log p^r_\theta(x_{t+1}\mid x_{\le t}),\qquad \mathcal L=\sum_{r=1}^N\alpha_r\mathcal L_r,\qquad \alpha_r=\frac{w_r}{\sum_{k=1}^Nw_k}\qquad\text{(Eq. 8)}$$
$\Omega$ 是有效預測位置的集合，$p^r_\theta$ 是第 $r$ 迴圈的 next-token 分布，$w_r$ 是未正規化的迴圈權重。對 MoLT-KV 與 U-MoLT，每個迴圈權重都為正即稱 loop forcing：類比 teacher forcing，回饋迴圈以前一迴圈的嚴格前綴 memory KV（而不是依序解碼出的前綴 $z^\star$）在所有位置平行訓練，把 $T$ 個循序步驟化為 $N$ 次平行計算。跨迴圈梯度可以開放（後面迴圈的損失也修正前面迴圈）或截斷（detached）。Table 3（U-MoLT、sparse、與 (26) 同設定）：損失權重 1:1、1:2、1:4 時，迴圈 1 CE 3.306、3.315、3.322，迴圈 2 CE 3.279、3.276、3.272——加重迴圈 2 降低迴圈 2 CE、提高迴圈 1 CE。

類比 exposure bias 的落差（Sec. B.2）：$N=2$ 訓練時 $F_t$ 只看過由 $z^1$ 投影的記憶，而 $z^1$ 不是 $F_t$ 產生的；MoL 解碼時 $F_t$ 讀的是自己較早的輸出。作者列出三個幫助對齊的設計：(1) 每個迴圈都經同一個預測讀出受監督，促使 $z^1$ 與 $z^2$ 對齊；(2) 從嵌入重新開始把每個 token 的殘差流錨定在 $e(x_t)$，較早的輸出只經 softmax 注意力進入，不覆寫目前 token 的殘差流；(3) 輸出正規化與 QK 正規化讓活化與注意力 logit 在任意長的遞迴歷史中保持有界。作者也明說 2 迴圈訓練只監督一步回饋（$z^1\to z^2$），不訓練更長鏈的額外增益。

#### 步驟 8：U-MoLT——分開記憶建構與預測讀出（Sec. 3.3，Eq. 6–7；Prop. 2；Sec. 5）

編碼器：$L_E$ 層 MoLA（loop KV）。解碼器：$L_D$ 層因果 cross-attention，從**未正規化**的編碼器輸出 $Y^{r,0}=X^{r,L_E}$ 開始，讀由**正規化**輸出 $z^r$ 逐層獨立投影的 decoder KV：
$$q^{r,d}_t=\mathrm{RoPE}_t(\mathrm{Norm}(Y^{r,d}_tW^d_Q)),\quad k^{r,d}_{j,\mathrm{enc}}=\mathrm{RoPE}_j(\mathrm{Norm}(z^r_jW^d_{K,\mathrm{enc}})),\quad v^{r,d}_{j,\mathrm{enc}}=z^r_jW^d_{V,\mathrm{enc}},\ j\le t\qquad\text{(Eq. 6)}$$
$$p^r_\theta(\cdot\mid x_{\le t})=\mathrm{softmax}(\mathrm{Norm}(H^r_t)W_{\mathrm{vocab}}),\quad H^r=X^{r,L}\ (\text{plain MoLT}),\ Y^{r,L_D}\ (\text{U-MoLT})\qquad\text{(Eq. 7)}$$
解碼器不回饋到編碼器，也不讀其他位置的解碼器狀態。**Prop. 2**（解碼器省略）：固定編碼器排程，不被要求預測的迴圈可以完全省略解碼器；被要求的迴圈中，只要 $j\le t$ 的 decoder KV 存在，省略其他位置的解碼器計算不改變位置 $t$ 的 next-token 分布。所以推論時解碼器只在最後一個預填位置與每個解碼步執行。Table 2 的 decoder KV 來源：self（各層自己的隱藏狀態，即一般自注意力）、shared（共用一組投影讀 $z^r$）、re-proj.（每層獨立投影讀 $z^r$，即 Eq. 6）。6 組對照全部是 re-proj. < shared < self；re-proj. 比 self 低 0.014–0.021 CE（參數相同、更新時間差 <1%），shared 省 1.475M 參數但比 re-proj. 高 0.009–0.018。作者的解釋（Sec. 5）：一般堆疊中靠近輸出的深層同時要「塌縮到 next-token 分布」與「為未來 token 保存乾淨的 KV」；MoLT-KV 的 $z^r$ 同時餵詞彙投影與下一迴圈記憶，衝突更強；U-MoLT 的 $z^r$ 位於網路中段，解碼器狀態從不供給未來 token 的 KV，可專門做預測。

#### 步驟 9：三種解碼排程與推論成本（Sec. 3.5；Sec. B.1 Eq. 10、Cor. 2；Sec. B.3 Eq. 11–12、Table 12；Sec. 4.4 Table 6–7）

- **固定迴圈解碼**：預填跑 $N$ 次遍歷（每個迴圈內提示位置平行）；每個解碼步讓新 token 走完 $N$ 個迴圈，每個迴圈各保留自己的前綴 KV cache。所有變體都支援；MoLT-R 只能用這個（同位置來源要求依序執行）。
- **MoL decoding**：從空快取逐 token 處理，連提示也逐 token；每個位置一次遍歷，從 $e(x_t)$ 開始讀已完成的前綴 memory KV 與目前迴圈 local KV，把新輸出投影成 memory KV 附加到快取。
- **MoL-Hybrid-$k$**：$k\in\{1,2\}$ 迴圈平行預填，以 $z^k$ 投影提示的 memory KV（U-MoLT 的 decoder KV 也來自最後一個預填迴圈），之後每步一次遍歷：$z^{\mathrm{hyb}}_t=F_t(x_t,[z^k_{<P},z^{\mathrm{hyb}}_{P:t-1}]),\ t\ge P$（Eq. 10）。提示狀態固定在 $z^k_{<P}$ 而不是 $z^\star_{<P}$，用「與空快取掃描完全等價」換取平行預填。**Cor. 2**：續寫位置 $m=t-P$ 的輸出等於「凍結提示、只更新續寫」的任何深度 $s\ge m+2$ 展開。Hybrid-1 預填最快、記憶來源與 2 迴圈訓練時相同（$z^1$），但提示停在單迴圈深度、$P-1$ 的第一個預測為迴圈 1 品質；Hybrid-2 在 $P-1$ 與固定 2 迴圈預測相同並保留 2 迴圈提示深度（B.1）。Table 6 中兩種 Hybrid 的比較：Hybrid-1 延遲最低（MoLT-KV 16.786 對 16.852 s、U-MoLT 16.053 對 16.873 s），Hybrid-2 的 PPL 較低（MoLT-KV 27.68 對 27.71、U-MoLT 26.56 對 26.57）；相對固定 2 迴圈的 ΔPPL 有正有負（−0.012 到 +0.039），所以「較低」只指兩種 Hybrid 互比。頁面 S9 正文寫出這兩句。

成本（$L$ 層、$N$ 迴圈；U-MoLT 解碼器省略後，Table 12、Table 9）：

| 架構／排程 | 全提示預填區塊 | 每步解碼區塊 | 持久 KV（相對非迴圈 $L$ 層） |
| --- | --- | --- | --- |
| Loop Model、MoLT-R、MoLT-KV 固定 $N$ | $NL$ | $NL$ | $N\times$ |
| MoLT-KV MoL／MoL-Hybrid-$k$ | 循序 $P\times L$／平行 $kL$ | $L$ | $1\times$ |
| U-MoLT 固定 $N$ | $NL_E$ + 位置 $P-1$ 的 $L_D$ | $NL_E+L_D$ | $(NL_E+L_D)/L$ |
| U-MoLT MoL／MoL-Hybrid-$k$ | 循序 $P\times L_E$／平行 $kL_E$，各 + 位置 $P-1$ 的 $L_D$ | $L_E+L_D$ | $1\times$ |

KV 量（Eq. 11）：$C_{N\text{loop}}=2TH_{kv}h(NL_E+L_D)$，$C_{\mathrm{MoL}}=2TH_{kv}h(L_E+L_D)$；MoLT-KV 以 $L$ 取代 $L_E$ 並去掉 $L_D$。等分 U-MoLT 在固定 2 迴圈下持久 KV 為 $1.5\times$ 而不是 $2\times$；MoL 下為 $2TH_{kv}hL$，與非迴圈相同。深度注意力（Eq. 12）：full-history 時 $K_\ell=\ell+1$、$\sum K_\ell=L_E(L_E+1)/2$，只占序列注意力的 $O(L_E/T)$。S-size 實測（Table 7，4,096-token 提示 + 64 步）：解碼區塊從 MoLT-KV 24→12、U-MoLT 18→12；總時間 OLMo3 1.0006 s、Loop OLMo3 1.9743、MoLT-KV 固定 2 迴圈 1.9801、MoL 73.8402（逐 token 預填）、Hybrid-1 0.9895、Hybrid-2 1.0066；U-MoLT 固定 1.4675、MoL 47.1784、Hybrid-1 0.9895、Hybrid-2 0.9966。Hybrid 相對固定 2 迴圈：MoLT-KV 少 49.2–50.0%，U-MoLT 少 32.1–32.6%。品質（Table 6，與 Table 2 不同的 detached-gradient 檢查點；MoLT-KV 在 0,2,…,10 層做 memory 回饋、12 層皆有深度 KV；8 個窗、128-token 提示、每窗 896 個目標共 7,168；H20、batch 1）：ΔCE 介於 −0.0005 與 +0.0014，ΔPPL 介於 −0.012 與 +0.039；128-token、895 步時 Hybrid 總時間少 28.0–46.7%。

#### 步驟 10：規模實驗（Sec. 4.3、4.5；App. A；Table 4、5、8、10、11）

- 平均準確率（10 任務，Table 4）：700M OLMo3 56.6、MoLT-R 59.2、U-MoLT 59.1；1.5B OLMo3 61.2→U-MoLT 62.6；3B MoE OLMo3 60.1→U-MoLT 62.2（U-MoLT 相對 OLMo3：700M +2.5、1.5B +1.4、3B MoE +2.1 個百分點；700M MoLT-R +2.6）。平均 PPL（10 領域，Table 5）：700M OLMo3 15.64→MoLT-R 14.84／U-MoLT 14.86；1.5B OLMo3 13.86→U-MoLT 13.15；3B MoE OLMo3 13.99→U-MoLT 13.24（−0.75），每個領域都改善。
- token 效率（App. A、Table 10–11；與 Table 5 不同的資料切分、11 領域含 Dolma Wiki）：U-MoLT 在 232.8B token 達到 OLMo3 400B 的平均驗證 CE（1.7×、少 41.8%），各領域 1.4–2.1×；400B 時平均 CE 2.598→2.553（幾何平均 PPL −4.40%）。成本：參數 700.53M→711.02M（+1.50%）；38 層 → 19+19 層 2 迴圈；區塊執行（訓練／評估）38/38 → 76/57；理論訓練 FLOPs $2.446\times10^6$→$4.918\times10^6$ PFLOPs（2.01×）；牆鐘 110.1→219.2 h（1.99×）；峰值記憶體 43.6→58.4 GiB（1.34×）。作者明寫：U-MoLT 在 198.9B token 時用完基準的總 FLOPs，位於 400B cosine 排程中段，嚴格的等計算比較需要另一個在該預算完成衰減的實驗。另有平滑最終迴圈訓練 CE 的 1.5× token 加速（Fig. 6，最終差距 0.035）。〔本頁推導〕依這個未完成衰減的檢查點換算，達到基準最終驗證 CE 約需 $\frac{232.8}{400}\times2.0106\approx1.17$ 倍基準總 FLOPs；若改用訓練 CE 的 1.5×，約為 $2.0106/1.5\approx1.34$ 倍（1.5 是四捨五入值）。選哪個 CE 會改變計算結論；「token 加速比 > 每 token FLOPs 比」才代表同 CE 下更省計算。
- Qwen3.5-0.8B-Base 持續預訓練（Sec. 4.5、Table 8）：24 層（18 GDN + 6 full attention）切成 12+12；編碼器的 3 個 full-attention 層當 MoLA 回饋層，9 個 GDN 層在迴圈間重設狀態。CT1（解碼器 GDN 記憶來自各層自己的輸入）平均 CE 2.496→2.480，CT2（來自編碼器輸出）2.483；CT1 達到基準終點需 66.3–78.3B token（1.28–1.51×，平均 1.4×）；參數 752.39M→755.54M（+0.42%）。

#### 步驟 11：實作細節與常見錯誤（頁面 S11 照列）

1. memory KV 的遮罩必須排除對角線 $j=t$；含 $j=t$ 會重新引入同位置依賴，MoL decoding 不再等價（Sec. 3.1、B.1）。
2. $D_{\mathrm{cur}}$ 應含 own KV：嚴格前綴排除了位置 $t$，own KV 提供目前 token 的輸入，並讓 $t=0$ 時每層 KV 集合非空（Sec. B.1）。Table 2 中加入 own KV 使 CE 從 3.322→3.308（dense，(7)→(9)）、3.310→3.296（sparse，(8)→(10)）；dense (7) 比單迴圈 3.318 差，sparse (8) 則比它好。論文沒有說明無深度對照 (7)(8) 在 $t=0$ 如何處理。
3. 深度 key 重用寫入者的 Norm 與 RoPE，讀者不再正規化（Sec. 3.2）。
4. memory KV 由 $z^{r-1}$（正規化後）以獨立參數投影；U-MoLT 解碼器的殘差起點是未正規化的 $X^{r,L_E}$，KV 來自正規化的 $z^r$（Eq. 4、6）。
5. 讀前一迴圈同位置 local KV（MoLT-R，或 KV 形式的 X loop 消融）就失去 MoL decoding（Sec. 4.2）。
6. U-MoLT 訓練時每個受監督的迴圈都跑解碼器與預測頭；推論才省略（Sec. 3.4、Prop. 2）。
7. sparse 放置時，非回饋層保留一份目前迴圈序列 KV cache 取代 memory KV cache；MoL-Hybrid 凍結並重用最後一個預填迴圈的提示序列 KV（Sec. 4.4、B.1）。
8. 純 MoL decoding 逐 token 處理提示，長提示時預填極慢（4,096 token：MoLT-KV 預填 72.8810 s、含 64 步解碼的總時間 73.8402 s）；實務用 MoL-Hybrid（Table 7）。
9. token 效率不等於計算效率（步驟 10）。
10. Qwen CT2 的 GDN 有長度 4 的因果卷積，9 層累積成 28-token 的尾窗，仍保留短程跨位置解碼器依賴，不能做精確的單位置預填省略（Sec. 4.5）。

#### 步驟 12：如何選擇與限制（Sec. 5，Table 9）

MoLT-R：表達力優先、零額外參數，需固定 $N$ 迴圈解碼與 $N$ 份 KV；作者的初步觀察是有效深度越大，相對 residual 的增益越大。MoLT-KV：plain 堆疊的解碼效率，MoL-Hybrid 下 $kL$ 預填、$L$ 解碼、$1\times$ KV；Hybrid-2 仍要 $2L$ 全提示預填，適合生成為主的工作負載。U-MoLT：作者對一般純注意力語言模型的預設選擇；等分時 MoL-Hybrid-2 在全提示預填區塊深度、二次預填注意力、解碼遍歷、持久 KV 四項都與非迴圈 $L$ 層相同。限制：規模只到 700M／1.5B dense 與 3B MoE；更大規模、參數與迴圈計算如何分配仍未知。延伸：Encoder–Neck–Decoder 三段式（作者稱為「giraffe」網路），初步實驗中迴圈中段最好，留待未來。

---

## 2. 學習目標（驗收測試）

每章結尾以 `<details>` 呈現該章檢查題（題目與參考答案照搬）。**參考答案必須寫在指定章節的正文段落中**，不能只出現在元件、表格、圖或答案框裡（建構後以 `extract_page_text.py` 自檢）。章節編號見第 3 節。

| # | 學習目標 | 檢查題 | 參考答案 | 章節 |
| --- | --- | --- | --- | --- |
| LO1 | 區分兩種回饋介面 | loop residual 與 loop KV 各把什麼傳給下一個迴圈？ | loop residual：上一迴圈正規化輸出 $z^{r-1}_t$ 當作下一迴圈層 0 的輸入（MoLT-R 另保留各層 local KV 供讀取）；loop KV：每個迴圈從 $e(x_t)$ 重新開始，只經由從 $z^{r-1}$ 投影、位於 $j<t$ 的 memory KV 傳遞（Eq. 1–2） | S4 |
| LO2 | 說出 loop residual 的兩個瓶頸 | 作者認為 loop residual 限制了什麼？為什麼？ | 表達力：反覆壓縮進單一殘差流造成資訊稀釋與表示退化；效率：每個 token 依賴自己上一迴圈的輸出，推論必須依序跑每個迴圈（Sec. 1） | S2 |
| LO3 | 說明 MoLA 如何結合來源 | 序列 KV 與深度 KV 如何結合？有沒有迴圈閘門？為什麼要 QK 正規化？ | 串接後用同一個 softmax，$s(q,k)=h^{-1/2}q^\top k$（Eq. 5），沒有獨立學習的閘門；共用 softmax 使兩類來源的相對 logit 尺度影響權重，所以每個 head 做 affine RMS QK 正規化再套 RoPE；深度 key 重用寫入者的正規化與旋轉 | S3 |
| LO4 | 讀出可見來源 | Fig. 3 的查詢（層 $\ell=2$、位置 $t=3$、$r>1$、$L=4$）在 MoLT-R（含前一迴圈來源，即 X loop）與 MoLT-KV（full-history 預設，即 X layer）各讀幾個 KV？哪些？ | MoLT-R 10 個：目前迴圈第 2 層 $j\le3$ 共 4、目前迴圈第 0–1 層在 $t$ 共 2、前一迴圈 4 層在 $t$ 共 4；MoLT-KV 6 個：$z^{r-1}$ 投影的 memory KV $j<3$ 共 3、目前迴圈第 0–2 層在 $t$（含 own）共 3 | S3 |
| LO5 | 解釋 own KV 的作用 | MoLT-KV 為什麼要在深度來源中包含 own KV？Table 2 的證據是什麼？ | 嚴格前綴排除了位置 $t$，own KV 提供目前 token 的輸入，並讓 $t=0$ 時每層 KV 集合非空（Sec. B.1）；加入 own KV 使 CE 從 3.322→3.308（dense，(7)→(9)）、3.310→3.296（sparse，(8)→(10)） | S5 |
| LO6 | 說明嚴格三角遞迴與穩定化 | 為什麼 loop KV 能單次遍歷解碼？穩定界是多少？需要什麼假設？ | 從嵌入重新開始 + 嚴格前綴使 $z^r_t=F_t(x_t,z^{r-1}_{<t})$（Eq. 9）；在輸入固定、映射確定、$D_{\mathrm{cur}}$ 含 own KV 下，從任何 $z^1$ 出發，位置 $t$ 在 $r\ge t+2$ 等於唯一穩定解 $z^\star_t$，不需收縮假設（Prop. 1）；依 token 順序各評估一次 $F_t$ 即得 $z^\star$，位置 $t$ 的輸出與分布等於深度 $r\ge t+2$ 展開在位置 $t$ 的輸出與分布（Cor. 1） | S6 |
| LO7 | 說明單次遍歷不等於單迴圈深度 | MoL 解碼下從位置 $j$ 到 $t$ 的最長因果路徑多深？$L=12$、$\Delta=t-j=3$ 時 MoLT-KV 與 6+6 的 U-MoLT 各是多少？等分 U-MoLT 固定 2 迴圈呢？ | MoLT-KV $(t-j+1)L$，至少等於固定 2 迴圈的 $2L$，$\Delta=3$ 時 48；非迴圈 $L$ 層最多 $L$（S6）。U-MoLT $(t-j+1)L_E+L_D$，$\Delta=3$、6+6 時 30；等分 U-MoLT 固定 2 迴圈為 $3L/2$（S8）（Sec. B.1） | S6（MoLT-KV）、S8（U-MoLT） |
| LO8 | 描述 loop forcing 與跨迴圈對齊 | loop forcing 如何平行訓練？2 迴圈訓練與 MoL 解碼的記憶來源有何不同？作者用哪三個設計對齊？ | 每個迴圈權重為正的 Eq. 8；回饋迴圈以前一迴圈的嚴格前綴 memory KV 在所有位置平行計算，$T$ 個循序步驟化為 $N$ 次平行計算；訓練時記憶來自 $z^1$，解碼時來自自己的輸出；對齊靠共享讀出的逐迴圈監督、從嵌入重新開始、輸出與 QK 正規化（Sec. 3.4、B.2）。Table 3：1:1→1:4 迴圈 2 CE 3.279→3.272、迴圈 1 3.306→3.322 | S7 |
| LO9 | 說明 U-MoLT 的結構與證據 | U-MoLT 解碼器讀什麼？為什麼可以省略部分解碼器計算？哪種 decoder KV 最好？ | 從未正規化的 $X^{r,L_E}$ 出發，因果 cross-attention 讀由 $z^r$ 逐層獨立投影的 decoder KV（$j\le t$，Eq. 6）；解碼器不回饋、不讀其他位置的解碼器狀態，所以未被要求的迴圈與位置可省略而不改變預測（Prop. 2）；re-proj. < shared < self，re-proj. 比 self 低 0.014–0.021 CE（Table 2） | S8 |
| LO10 | 計算推論成本 | S-size（$L=12$、等分 6+6）固定 2 迴圈與 MoL 的每步解碼區塊數？U-MoLT 固定 2 迴圈的持久 KV？ | MoLT-KV 24→12、U-MoLT 18→12（Sec. 4.4）；U-MoLT 固定 2 迴圈 $(2L_E+L_D)/L=1.5\times$，MoL 為 $1\times$（Eq. 11）；U-MoLT 的 MoL-Hybrid-2 總時間 996.6 ms，與 OLMo3 的 1,000.6 ms 相當（Table 7） | S9 |
| LO11 | 區分 MoL 與 MoL-Hybrid | 純 MoL 與 MoL-Hybrid-$k$ 差在哪？各自的代價？ | 純 MoL 從空快取逐 token 處理提示（4,096 token 時 MoLT-KV 總時間 73.8402 s），結果等於穩定解；Hybrid-$k$ 以 $k$ 迴圈平行預填，之後每步一次遍歷，提示固定在 $z^k_{<P}$，續寫位置 $m$ 的輸出與分布等於凍結提示、深度 $s\ge m+2$ 的展開（Cor. 2）；Hybrid-1 延遲最低；Hybrid-2 在 $P-1$ 的預測與固定 2 迴圈相同（B.1），兩種 Hybrid 中 PPL 較低（Table 6：MoLT-KV 27.68 對 27.71、U-MoLT 26.56 對 26.57） | S9 |
| LO12 | 讀出規模結果並區分 token 與計算效率 | 700M 的「1.7×」指什麼？計算量呢？3B MoE 的改善？ | U-MoLT 在 232.8B token 達到 OLMo3 400B token 的平均驗證 CE；每 token 理論訓練 FLOPs 為 2.01×，依此未完成衰減的檢查點換算約需 1.17 倍基準總 FLOPs〔本頁推導〕，論文指出精確的等計算比較需另做實驗；3B MoE：平均準確率 OLMo3 60.1→U-MoLT 62.2（+2.1）、平均 PPL OLMo3 13.99→U-MoLT 13.24（−0.75） | S10 |

---

## 3. 頁面大綱

單欄閱讀（680–720px），圖版加寬到 1080px；章節編號 `01 · …`；標題用陳述句。視覺記號：「迴圈 × 層 × 位置」格線（Fig. 3 的版式：欄 = 位置、列 = 層、上下兩塊 = 目前迴圈／前一迴圈），在 hero、S2 靜態圖、C1、C2 重複出現。**符號規則**：每節只使用該節或更早章節定義過的符號；每個符號第一次出現時在正文中定義，並連到頁尾 glossary 的對應條目。

| # | id | 標題 | 內容（依序） | 長度 |
| --- | --- | --- | --- | --- |
| S0 | `top` | Hero：〈Mixture-of-Loops Transformer：迴圈之間傳遞 KV〉 | 副標：「這篇論文讓迴圈 Transformer 在迴圈之間傳遞鍵與值，使每個新 token 解碼時只需走一次共享層堆疊。」一句白話說明三個變體：「MoLT-KV：每個迴圈從頭開始、只讀前一迴圈在較早位置留下的記憶；U-MoLT：把 MoLT-KV 當成前半段，後半段只負責預測下一個 token；MoLT-R：保留上一迴圈的輸出並讀它各層的記憶。」三張事實卡（見下，只用字面描述，不用後文的符號）。連結：arXiv、`../index.html#paper-611`、`molt-lineage-overview.html` | 1 螢幕 |
| S1 | `attention` | 01 · 因果注意力用鍵與值讀取較早位置 | **定義**：token $x_0,\dots,x_{T-1}$ 與序列長度 $T$；位置 $t$（目前）、$j$（被讀取）；層數 $L$、層索引 $\ell$；一層 =「注意力子層 + 前饋子層 FFN」，本頁稱一層為一個**區塊**；**殘差流**（每層把子層輸出加回自己的輸入）；投影矩陣 $W_Q,W_K,W_V$ 把層輸入變成查詢 $q$、鍵 $k$、值 $v$；注意力 $=\sum_j\mathrm{softmax}_j(h^{-1/2}q_t^\top k_j)\,v_j$，$h$ 是每個注意力 head 的向量維度（多個 head 各自計算後串接）；因果遮罩只允許 $j\le t$；**預填**（一次平行處理整段提示）與**解碼步**（每步處理一個新 token）；**KV cache**（每層保留前綴的 K、V，新 token 只算自己的一列）；RMSNorm（除以均方根再乘可學增益，記作 Norm）；RoPE（依位置旋轉 $q,k$，使 $q^\top k$ 只取決於相對位移） | 400–500 字 |
| S2 | `loops` | 02 · 迴圈 Transformer 重複使用同一組層 | **定義**：迴圈（loop）= 再執行一次同一組 $L$ 層；迴圈數 $N$、迴圈索引 $r$、回饋迴圈（$r>1$）；**遍歷**（traversal）= 執行一次整個共享堆疊；token 嵌入 $e(x_t)$；$X^{r,\ell}_t$（第 $r$ 迴圈進入第 $\ell$ 層的殘差流）；$z^r=\mathrm{Norm}(X^{r,L})$；**loop residual**；論文的非迴圈基準 **OLMo3** 與其 loop residual 版本 **Loop Model**（Table 7 稱 Loop OLMo3）；**同位置跨迴圈依賴**（位置 $t$ 依賴自己上一迴圈的狀態）。**LO2 答案**。靜態 SVG：2 迴圈展開圖。延伸：`molt-weight-sharing-origins.html`、`molt-looped-lm-scaling.html` | 400–500 字 + SVG |
| S3 | `mola` | 03 · MoLA 用一個 softmax 同時讀序列與深度來源 | **定義**：第 $\ell$ 層的投影矩陣 $W^\ell_Q$、$W^\ell_{K,\mathrm{loc}}$、$W^\ell_{V,\mathrm{loc}}$（S1 的 $W_Q,W_K,W_V$ 加上層標記）；**local KV**（Eq. 3）；**own KV**；**序列來源** $S$／**深度來源** $D$；writer／reader；$\sqcup$；Eq. 5 與 $s(q,k)$；QK 正規化；〔本頁推導〕深度 logit 不受 RoPE 影響；**LO3 答案**。再以白話＋靜態小圖定義：**MoLT-R**（保留殘差、另讀前一迴圈各層在 $t$ 的 local KV）；**memory KV**（由前一迴圈輸出 $z^{r-1}_j$ 另以一組投影算出的 KV）；**嚴格前綴**（只讀 $j<t$）；**MoLT-KV**（每個迴圈從嵌入重新開始，只讀 $j<t$ 的 memory KV，加目前迴圈在 $t$ 的深度 KV）；**U-MoLT**（把迴圈的 MoLT-KV 當**編碼器**，再接一個不迴圈的**解碼器**；解碼器只讀由本迴圈輸出 $z^r$ 每層各自投影的 **decoder KV**，論文 Table 2 稱 **re-proj.**；S8 詳述）；**MoL decoding**（單次遍歷解碼：生成時每個新 token 只做一次遍歷，從快取讀前綴記憶；前提是沒有同位置跨迴圈依賴；S6 證明、S9 講排程）；C1 用到的深度來源選項 **本層（cur. layer）／跨層（X layer）／跨迴圈（X loop）** 與放置方式 **dense 放置（每層用 MoLA）／sparse 放置（隔層用 MoLA、其餘為一般因果自注意力）**；C1 讀數用到的 **CE**（驗證集上 next-token 交叉熵，越低越好；S5 再加上 PPL）。C1；C1 之後一段正文寫出 **LO4 的計數與組成**，並說明「MoLT-KV 跨迴圈」也給 10 是消融設定。延伸：`molt-attention-across-depth.html` | 650–750 字 + C1 |
| S4 | `feedback` | 04 · 兩種回饋介面的完整式子 | **定義**（白話一句再給符號；層索引用 $i$，論文用 $k$）：$S_X$、$D^{<\ell}_{\mathrm{cur}}$（$i<\ell$）、$D_{\mathrm{cur}}$（$i\le\ell$，含 own）、$D_{\mathrm{prev}}$、$S_{\mathrm{mem}}$、$W^\ell_{K,\mathrm{mem}},W^\ell_{V,\mathrm{mem}}$（memory KV 專用投影，與 S3 的 loc 投影不同）、$\mathrm{FFN}_\ell$、$\widehat X^{r,\ell}_t$（注意力更新後的殘差流）。接著 Eq. 1（MoLT-R）、Eq. 2 與 Eq. 4（MoLT-KV）；第 1 迴圈的例外；**LO1 答案**。延伸：`molt-mola-and-loop-kv.html` | 350–450 字 |
| S5 | `ablation` | 05 · 消融：own KV 讓嚴格前綴記憶可用 | **定義**：**PPL**（$=\exp(\mathrm{CE})$；CE 已在 S3 定義）；S-size（約 1.13 億參數、12 層）。Table 2 摘錄只放 (1)–(14)（OLMo3、Loop Model、MoLT-R、MoLT-KV；U-MoLT 的 (15)–(32) 移到 S8）；dense／sparse 結果；**LO5 答案**；X loop 失去 MoL；memory 投影的參數（MoLT-KV dense +3.540M、sparse +1.770M）；推定 $H_{kv}h$ 一句（$H_{kv}$ 在此先以「KV head 數」定義） | 350–450 字 + 表 |
| S6 | `recurrence` | 06 · 嚴格三角遞迴讓每個 token 只需一次遍歷 | **定義**：$F_t$、穩定解 $z^\star$、展開深度、位置距離 $\Delta=t-j$、因果路徑深度（從 $x_j$ 到位置 $t$ 輸出經過的區塊數）。Eq. 9；Prop. 1（含假設）與證明（四句）；Cor. 1；〔本頁推導〕模型自己的第 1 迴圈使界變成 $t+1$（含兩項限制）；**LO6 答案**；C2a；路徑深度（MoLT-KV 的 $(\Delta+1)L$、$L=12,\Delta=3$ 的 48、非迴圈最多 $L$；**LO7 的 MoLT-KV 部分**）；loop residual 沒有三角結構所以沒有 $t+2$ 保證。延伸：`molt-prefix-feedback-memory.html` | 550–650 字 + C2a |
| S7 | `forcing` | 07 · loop forcing 平行訓練跨 token 的遞迴 | **定義**：Eq. 8 的 $\Omega$、$p^r_\theta$、$w_r$、$\alpha_r$；**teacher forcing**（訓練時以真實前綴而非模型生成的前綴當輸入）；**exposure bias**（訓練與生成時輸入來源不同造成的落差）；開放／截斷（detached）跨迴圈梯度。Table 3（設定寫成「U-MoLT、sparse、跨層、re-proj.」，不引用 S8 才出現的列號 (26)）；記憶來源的落差與三個對齊設計；只監督一步回饋；**LO8 答案** | 400–500 字 |
| S8 | `umolt` | 08 · U-MoLT 把記憶建構與預測讀出分開 | **定義**：$L_E$、$L_D$；**cross-attention**（查詢來自解碼器，KV 來自編碼器輸出）；$Y^{r,d}$；decoder KV 的三種來源 **self／shared／re-proj.**。Eq. 6、Eq. 7；$Y^{r,0}=X^{r,L_E}$ 與 $z^r$ 的差別；Prop. 2；路徑深度的 U-MoLT 版本（MoL 下 $(\Delta+1)L_E+L_D$，$\Delta=3$、6+6 時 30；固定 2 迴圈 $2L_E+L_D$，等分時 $3L/2$；**LO7 的 U-MoLT 部分**）；Table 2 U-MoLT 摘錄 (15)–(32)（含 (29) 3.273 不支援 MoL、可部署最佳 (23)／(26) 3.279、(29) 參數 +1.771M）；作者的解耦解釋（標「作者認為」）；**LO9 答案**；靜態 SVG：U 形示意。延伸：`molt-kv-sharing-across-layers.html` | 500–600 字 + SVG + 表 |
| S9 | `decoding` | 09 · 三種解碼排程與推論成本 | **定義**：提示長度 $P$、續寫索引 $m=t-P$、預填迴圈數 $k$（只在本節以後使用）；**固定迴圈解碼**、**MoL-Hybrid-$k$**；**持久 KV**（跨解碼步保留的 KV cache）；寬度 $D$（與深度來源 $D$ 區分，寫作「寬度 $D$」）。Eq. 10、Cor. 2；**LO11 答案**（含 Table 6 中兩種 Hybrid 互比的 PPL 與延遲）；C2b；成本表與 Eq. 11；C3；C3 之後正文寫出 **LO10 答案**；Table 7 摘錄（4,096 欄：預填、解碼、總時間，11 列）與 Table 6 的 ΔCE 範圍。延伸：`molt-looped-decoding-cost.html` | 550–650 字 + C2b + C3 + 表 |
| S10 | `results` | 10 · 規模實驗：品質、token 效率與計算量 | **定義**：**MoE**（mixture of experts：每個 token 只啟用部分 FFN 專家，「660M active」是每 token 啟用的參數）；dense 模型（非 MoE 的一般模型；與 S3 的「dense 放置」是不同概念，頁面一律寫全稱「dense 模型」與「dense 放置」）；**FLOPs**（浮點運算次數）；**token 效率**（達到同一損失所需 token 數之比）；**cosine 學習率排程**；**持續預訓練**（從已訓練模型接著訓練）；GDN（Gated DeltaNet，一種線性遞迴序列層）。Table 4／5 平均值摘錄（6 列，每列寫明 U-MoLT 或 MoLT-R 對 OLMo3）；App. A 的 1.7× 與 1.5×；Table 11 成本；C4；正文寫出 **LO12 答案**；Qwen 持續預訓練（Table 8 平均列）。延伸：`molt-looped-lm-scaling.html` | 500–600 字 + C4 |
| S11 | `impl` | 11 · 實作細節與常見錯誤 | 1.4 步驟 11 的 10 條 + S-size／700M 設定小表；表中 GQA、SwiGLU、Muon、AdamW、BF16 視為元件名稱，各附一句說明（glossary） | 350–450 字 |
| S12 | `history` | 12 · 研究脈絡 | 時間線（6.5）+ 一段文字：權重共享 → 迴圈語言模型規模化 → 前綴回饋記憶 → 跨層 KV 共享 → 深度注意力 → 解碼成本 → 本文 | 時間線 + 120 字 |
| S13 | `next` | 13 · 如何選擇變體、限制與延伸閱讀 | Table 9 三列摘要；限制；作者稱為「giraffe」的三段式延伸；筆記清單（6.5）；可收合 glossary（3.1 表的全部條目） | 250 字 + 連結 |

Hero 事實卡（不用未定義術語）：
1. 「迴圈 Transformer 把同一組層重複執行。這篇論文讓迴圈之間傳遞每一層算出的鍵與值（KV），而不只傳遞上一迴圈的輸出向量。」
2. 「MoLT-KV 與 U-MoLT 的迴圈部分（U-MoLT 稱為編碼器）每個迴圈都從 token 嵌入重新開始；從前一迴圈只讀較早位置的記憶，不讀同一位置。因此生成時每個新 token 只需執行一次共享層堆疊。」
3. 「7 億參數規模：U-MoLT 用 232.8B token 達到基準 OLMo3 用 400B token 的驗證損失，但每個 token 的訓練計算量是 2.01 倍。約 1.1 億參數（S-size）：U-MoLT 以 MoL-Hybrid-2 排程處理 4,096-token 提示再生成 64 個 token，總時間 996.6 ms，與基準的 1,000.6 ms 相當。」

Hero 圖：一張縮小的 C1 靜態格線（MoLT-KV、層 2、位置 3），只用字面標籤：「查詢」「被排除：同一位置」「前一迴圈的記憶（較早位置）」「本迴圈同位置的較早層」。

### 3.1 首次定義（機械檢查用：每個詞的「定義於」必須 ≤ 每個「使用於」；S0 hero 只用字面描述，不列入）

| 詞／符號 | 定義於 | 使用於 |
| --- | --- | --- |
| token $x_t$、序列長度 $T$、位置 $t,j$ | S1 | S1–S10、C1–C3 |
| 層數 $L$、層索引 $\ell$、區塊 | S1 | S2–S10、C1–C3 |
| 殘差流、FFN（前饋子層） | S1 | S2、S4、LO2 |
| $q,k,v$、$W_Q,W_K,W_V$、$h$、head、softmax、因果遮罩 | S1 | S3、S8 |
| 預填、解碼步、KV cache | S1 | S2、S3、S6、S9、C3 |
| RMSNorm（Norm）、RoPE | S1 | S2–S4、S8 |
| 迴圈、$N$、$r$、回饋迴圈、遍歷 | S2 | S3–S9、S13、C1–C3 |
| $e(x_t)$、$X^{r,\ell}_t$、$z^r$ | S2 | S3–S9、C1、C2 |
| loop residual、OLMo3、Loop Model（Loop OLMo3） | S2 | S3–S10、C1–C3 |
| 同位置跨迴圈依賴 | S2 | S3、S5、S6、C1 |
| $W^\ell_Q$、$W^\ell_{K,\mathrm{loc}}$、$W^\ell_{V,\mathrm{loc}}$、local KV、own KV | S3 | S4–S6、S11、C1 |
| 序列來源 $S$、深度來源 $D$、writer／reader、$\sqcup$、$s(q,k)$、QK 正規化 | S3 | S4、S6、S9 |
| MoLA | S3 | S4–S13 |
| MoLT-R、MoLT-KV、U-MoLT、編碼器、解碼器 | S3 | S4–S13、C1–C3 |
| memory KV、嚴格前綴 | S3 | S4–S9、C1、C2 |
| decoder KV、re-proj.（只在 S3 定義一次；S8 引用並與 self／shared 對照） | S3 | S8、C1 |
| MoL decoding（單次遍歷解碼） | S3（白話；S6 證明） | S5、S6、S9、C1、C3 |
| 本層／跨層／跨迴圈（cur. layer／X layer／X loop） | S3 | S5、S8、C1 |
| dense 放置／sparse 放置 | S3 | S5、S8、C1 |
| CE | S3 | S5–S10、C1、C4 |
| loop KV（每個迴圈從嵌入重新開始、只經 $j<t$ 的 memory KV 傳遞的回饋形式） | S3（白話）、S4（式子） | S6、S7 |
| $S_X$、$D^{<\ell}_{\mathrm{cur}}$、$D_{\mathrm{cur}}$、$D_{\mathrm{prev}}$、$S_{\mathrm{mem}}$、層索引 $i$ | S4 | S5、S6 |
| $W^\ell_{K,\mathrm{mem}},W^\ell_{V,\mathrm{mem}}$、$\mathrm{FFN}_\ell$、$\widehat X^{r,\ell}_t$ | S4 | S5、S8 |
| 從嵌入重新開始（embedding restart） | S3（白話）、S4（Eq. 2） | S6、S7 |
| PPL、S-size、$H_{kv}$ | S5 | S9、S10、C3 |
| $F_t$、$z^\star$、展開深度、Prop. 1、Cor. 1、收縮（contraction：映射把差距縮小的性質；本結果不需要）、matched sampling（兩種排程使用相同的取樣隨機數） | S6 | S7、S9、C2 |
| C2 玩具常數 $e$（純量嵌入）、$G$、$\beta$、$\lambda$；差距 $d$；容許誤差 $\varepsilon=10^{-12}$ | S6（C2a 圖版說明） | S9（C2b） |
| $\Delta=t-j$、因果路徑深度 | S6 | S8、C3 |
| $\Omega$、$p^r_\theta$、$w_r$、$\alpha_r$、teacher forcing、exposure bias、截斷梯度 | S7 | S9（Table 6 檢查點說明） |
| $L_E$、$L_D$、cross-attention、$Y^{r,d}$、self／shared／re-proj.、Prop. 2 | S8 | S9、S10、C3 |
| $P$、$m$、預填迴圈數 $k$、固定迴圈解碼、MoL-Hybrid、持久 KV、寬度 $D$、Eq. 10–11、Cor. 2 | S9 | S10、S13、C2b、C3 |
| MoE、dense 模型、FLOPs、token 效率、cosine 排程、持續預訓練、GDN、Match tokens $M$（U-MoLT 達到 OLMo3 最終 CE 時的 token 數）、$\rho$（每 token FLOPs 比） | S10 | C4 |
| GQA、SwiGLU、Muon、AdamW、BF16 | S11（名稱＋一句） | — |

---

## 4. 互動元件規格

### 4.0 共用規則

- 所有元件在頁面上即時計算；不讀外部資料。數值顯示用 JetBrains Mono。
- 動態文字（表格、讀數、標籤）只用 Unicode 與 `<sub>`／`<sup>`，不放 TeX；KaTeX 載入失敗時也不會露出 `$…$`。
- 每個元件一個 `aria-live="polite"` 讀數區，透過共用的節流宣告：每 500 ms 最多一次、保留最後一次（涵蓋滑桿拖動與方向鍵連按）；頁面載入與初次繪製不宣告。
- 重繪以 `requestAnimationFrame` 合併（同一影格內多次 input 只畫一次）。C2 每次重算最多約 $T^3=1000$ 次運算，可在 `input` 時重算。
- 所有分類以「形狀或文字 + 顏色」雙重編碼；觸控：所有 hover 資訊都有點選替代，讀數固定在圖版讀數框，不用跟隨游標的 tooltip。
- 格線圖（C1、C2a、C2b）：SVG 外包一個 `tabindex=0` 的容器（不使用 `role="grid"`）；容器 `aria-label` 說明「方向鍵移動選取格」，方向鍵移動選取，選取格以 `--accent` 粗框標示，選取變更時經節流宣告「第 r 迴圈、位置 t：值 …，等於 z*／差 …」。分段按鈕為 `role="radiogroup"`、方向鍵切換。
- 數字格式：自訂 `fmtInt(n)`（`String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',')`），不依賴 `toLocaleString`。
- 不使用轉場動畫（C2 的「算下一個位置」直接填入）。

### C1 · 一個查詢看得到哪些 KV（S3；Fig. 3、Table 2）

- **教的概念**：各設定在一個查詢位置讀到的 KV 來源；嚴格前綴與 own KV；哪些設定有同位置跨迴圈依賴、因而不支援 MoL decoding。
- **輸入**：變體分段 [Loop Model｜MoLT-R｜MoLT-KV｜U-MoLT 解碼器]，**預設 MoLT-R**；深度來源分段 [無｜本層（cur. layer）｜跨層（X layer）｜跨迴圈（X loop）]：Loop Model 只能「無」（其他停用），MoLT-R 只能「跨層／跨迴圈」（預設跨迴圈），MoLT-KV 四者皆可（預設跨層），U-MoLT 解碼器時此控制項改標「編碼器深度來源」且只能「本層／跨層／跨迴圈」（預設跨層）。迴圈分段 [$r=1$｜$r>1$]，預設 $r>1$。查詢層 $\ell$ 滑桿 0–3（預設 2）、查詢位置 $t$ 滑桿 0–5（預設 3）；點目前迴圈面板的格子或在格線容器上用方向鍵也可設定查詢。兩個預設按鈕「LO4 範例：MoLT-R（10）」「LO4 範例：MoLT-KV（6）」把狀態設成（MoLT-R、跨迴圈、$r>1$、$\ell=2$、$t=3$）與（MoLT-KV、跨層、$r>1$、$\ell=2$、$t=3$）。**狀態規則**：切換變體時 $\ell$、$t$、$r$ 不變；深度來源若不被新變體允許，改成該變體預設，否則保留。固定 $L=4$、$T=6$（與 Fig. 3 相同）。
- **計算**（`visible(variant, depth, r1, l, t)`，與 `check.py` 相同）：回傳 (面板, 列, 位置, 種類) 清單。
  - Loop Model：目前迴圈第 $\ell$ 層 $j\le t$（序列）。
  - MoLT-R：同上；跨層或跨迴圈加目前迴圈 $i<\ell$ 在 $t$（深度）；跨迴圈且 $r>1$ 再加前一迴圈 $i=0..3$ 在 $t$（前一迴圈深度）。
  - MoLT-KV：$r=1$ 時目前迴圈第 $\ell$ 層 $j<t$（序列）；$r>1$ 時前一迴圈的「$z^{r-1}$」列 $j<t$（memory）。深度：本層 = 目前迴圈第 $\ell$ 層在 $t$；跨層 = $i\le\ell$ 在 $t$；跨迴圈 = 跨層 + （$r>1$ 時）前一迴圈 $i=0..3$ 在 $t$。
  - U-MoLT 解碼器：不論編碼器深度來源為何，可見集合都是目前迴圈「$z^r$」列 $j\le t$（decoder KV），因為解碼器只讀 decoder KV（Eq. 6）。編碼器深度來源只影響兩個徽章與 Table 2 對照列：本層、跨層 → 無同位置依賴、支援 MoL；跨迴圈 → 有同位置依賴、不支援 MoL。圖上另以一行文字標「編碼器設定：○○（影響 MoL 資格，不影響解碼器查詢的可見來源）」。
  - 徽章（對 $r>1$ 判定，與 $r$ 開關無關）：同位置跨迴圈依賴 = Loop Model、MoLT-R，或深度為跨迴圈；支援 MoL 單次遍歷 = (MoLT-KV 或 U-MoLT) 且深度 ≠ 跨迴圈。
  - **空集合**：MoLT-KV、深度「無」、$r>1$、$t=0$ 時清單為空：讀數顯示「此查詢沒有任何可讀的 KV。論文的設計把 own KV 放進深度來源，使每層的 KV 集合在 $t=0$ 也非空（Sec. B.1）；論文沒有說明無深度對照 (7)(8) 在 $t=0$ 如何處理。」不畫任何可見格。
- **顯示**：SVG（viewBox 寬 720），上塊「目前迴圈 $r$」、下塊「前一迴圈 $r-1$」，各 4 列（層 0–3，0 在下）× 6 欄（位置 0–5），每塊頂端多一列「$z$（迴圈輸出）」；$r=1$ 時下塊淡化並標「第 1 迴圈沒有前一迴圈」。標記形狀：查詢 = `--accent` 外框方塊內含「Q」；序列 KV = 實心方塊；目前迴圈深度 KV = 實心圓；前一迴圈深度 KV = 實心菱形；memory KV = 實心三角形；decoder KV = 空心圓環；不可見 = 小灰點；MoLT-KV／U-MoLT 編碼器在 $r>1$ 時於 $z^{r-1}$ 列的 $j=t$ 畫「×」（被排除的對角線）。Loop Model、MoLT-R 在 $r>1$ 時從下塊 $z^{r-1}_t$ 畫一條虛線箭頭到上塊層 0 位置 $t$，標「殘差回饋」。圖例列出六種形狀與名稱。
- **讀數**：「可讀 KV：共 N 個（序列 a、目前迴圈深度 b、前一迴圈深度 c、memory d、decoder e）」；兩個徽章（是／否，附 ✓／✗ 與文字）；Table 2 對照列：Loop Model→(2) 3.299；MoLT-R 跨層 (3) 3.293／(4) 3.295、跨迴圈 (5) 3.284／(6) 3.286；MoLT-KV 無 (7) 3.322／(8) 3.310、本層 (9) 3.308／(10) 3.296、跨層 (11) 3.302／(12) 3.291、跨迴圈 (13) 3.297／(14) 3.286；U-MoLT（re-proj.）本層 (17) 3.282／(20) 3.282、跨層 (23) 3.279／(26) 3.279、跨迴圈 (29) 3.273／(32) 3.276。格式「Table 2 dense ○ / sparse ○（單迴圈基準 3.318）」。
- **讀者應觀察到**：(1) 預設（LO4 範例 MoLT-R）讀 10 個，其中前一迴圈深度讀取全在位置 $t$（同位置依賴）；(2) MoLT-KV 跨層讀 6 個，memory 只在 $j<t$，位置 $t$ 的資訊只從目前迴圈深度 KV（含 own）進來；(3) 跨迴圈消融讓 MoLT-KV 也讀 10 個並失去 MoL 資格；(4) $t=0$、無深度時集合為空。
- **無障礙**：SVG `role="img"`，`aria-label` 由讀數字串組成。

### C2 · 嚴格三角遞迴：穩定解在 r ≥ t + 2 之後不再改變（C2a 在 S6；C2b 在 S9；共用函式）

- **教的概念**：loop KV 把迴圈變成 $z^r_t=F_t(x_t,z^{r-1}_{<t})$；格子 $(r,t)$ 從 $r=t+2$ 起等於 $z^\star_t$；MoL 每個 token 只評估一次 $F_t$ 就得到 $z^\star$（C2a）。MoL-Hybrid 在續寫位置有同樣形式的邊界 $s=m+2$，但不等於 $z^\star$（C2b）。
- **玩具模型**（頁面明寫「純量玩具，不是論文的模型；只保留從嵌入重新開始、嚴格前綴與 own KV 三個結構；沒有訓練」，〔本頁推導〕）：純量嵌入 $e=[0.27,-0.12,0.09,0.36,-0.24,0.15,-0.33,0.06,0.21,-0.18]$（取前 $T$ 個）；常數 $G=1.5$、$\beta=1$、$\lambda=1$。一次「遍歷」：
  $$\mathrm{step}(e_t,t,p,o)=\tanh\!\Big(e_t+G\cdot\frac{\sum_{j<t}\exp(e_tp_j-\lambda(t-1-j))\,p_j+\exp(e_to-\beta)\,o}{\sum_{j<t}\exp(e_tp_j-\lambda(t-1-j))+\exp(e_to-\beta)}\Big)$$
  查詢 $=e_t$，key＝value＝來源值，$-\lambda(t-1-j)$ 是代替 RoPE 的近期偏置，$-\beta$ 是 own KV 的 logit 偏移，tanh 代替正規化讓值有界。softmax 先減最大 logit。
  - loop KV：$F_t(e,z^{r-1})=\mathrm{step}(e_t,t,z^{r-1},e_t)$。模型自己的第 1 迴圈：$z^1_t=\mathrm{step}(e_t,t,e,e_t)$。
  - Loop Model（loop residual）$r>1$：$z^r_t=\tanh(z^{r-1}_t+G\cdot\mathrm{attn})$，查詢 $z^{r-1}_t$，來源 $z^{r-1}_{j<t}$（偏置 $-\lambda(t-1-j)$）與 $z^{r-1}_t$（偏置 $-\beta$）；第 1 迴圈 $z^1_t=\mathrm{step}(e_t,t,e,e_t)$，與 loop KV 的「模型自己的第 1 迴圈」相同（loop residual 沒有初值開關）。
  - MoL：`for t in 0..T-1: zs[t] = F_t(e, zs)`。
  - MoL-Hybrid-$k$：提示 $z^k_{<P}$ = 只對前 $P$ 個 token 跑模型第 1 迴圈再跑 $k-1$ 次 $F$；續寫依 Eq. 10 逐 token。對照展開：提示凍結、續寫初值 $\tilde z^1=0$，$\tilde z^s_t=F_t(e,[z^k_{<P},\tilde z^{s-1}_{P:}])$。
- **「✓」與著色（數值判定，不取 log）**：$d=|z^r_t-z^\star_t|$（C2b 中為 $|\tilde z^s_t-z^{\mathrm{hyb}}_t|$）。$d\le\varepsilon=10^{-12}$ → 「✓」、白底粗框；否則依閾值分 5 級：$d\ge10^{-1}$（含 $d\ge1$）第 1 級、$[10^{-2},10^{-1})$ 第 2 級、$[10^{-3},10^{-2})$ 第 3 級、$[10^{-4},10^{-3})$ 第 4 級、$(\varepsilon,10^{-4})$ 第 5 級。每格除了 3 位小數的值，另印差值的冪次標籤（「e−1」…「e−4」「<e−4」），所以不靠顏色也能讀出級別；格內文字一律 `--ink`。✓ 是容許誤差判定（$d\le\varepsilon$），頁面不宣稱差值在位元上為 0。$\varepsilon$ 的理由：`check.py` 確認 $T\le10$、兩種初值與所有 $(P,k)$ 中未穩定格的最小 $d=9.83\times10^{-4}$，與 $\varepsilon$ 相隔 8 個數量級，跨引擎 `Math.exp`／`Math.tanh` 的末位差異不會改變判定。selfTest 同時斷言：數值 ✓ 集合等於定理給的集合（任意初值 $r\ge t+2$、模型第 1 迴圈 $r\ge t+1$、Hybrid $s\ge m+2$）。
- **C2a 輸入**（S6）：架構分段 [loop KV（MoLT-KV）｜loop residual（Loop Model）]，預設 loop KV；$T$ 滑桿 3–10，預設 8；第 1 迴圈分段 [任意初值 $z^1=0$｜模型自己的第 1 迴圈]，預設任意初值（只在 loop KV 顯示）；按鈕「MoL：算下一個位置」「全部」「重設」（逐格填入底部 $z^\star$ 列，每按一次評估一次 $F_t$）。
- **C2a 顯示**：欄 = 位置 $t$，列 = 迴圈 $r=1..T+1$；loop KV 時畫虛線邊界 $r=t+2$（模型第 1 迴圈時 $r=t+1$，旁註「本頁推導」），標「Prop. 1 的界」；底部列「$z^\star$（MoL，逐 token 各一次）」。loop residual 時格子改顯示 $|z^r_t-z^{r-1}_t|$（列 $r=2..T+1$，著色用同一組閾值、無 ✓），不畫邊界與 $z^\star$ 列，圖下一行：「loop residual 沒有嚴格三角結構（每一格依賴自己上一迴圈），所以沒有 $r\ge t+2$ 這類保證。」不對玩具 loop residual 的數值做其他解讀。
- **C2a 讀數**：選取格的 $z^r_t$、$z^\star_t$、$d$（科學記號 2 位）、「等於 $z^\star$：是／否」；計數：「MoL：$T$ 次 $F$ 評估；展開到 $r=T+1$：第 1 迴圈之後 $T$ 個迴圈 × $T$ 個位置 $=T^2$ 次」；loop residual：各迴圈最大 $|z^r-z^{r-1}|$ 一列。
- **C2b 輸入與顯示**（S9）：預填迴圈數 $k$ 分段 1／2（預設 2）；$T$ 滑桿 4–10（預設 8）；$P$ 滑桿 1 至 $T-1$（預設 3；$T$ 變小時夾到 $T-1$）。欄 = 位置；提示欄以斜線底紋標「凍結 $z^k$」並顯示數值；列 = 續寫展開 $s=1..T-P+1$；虛線邊界 $s=m+2$ 標「Cor. 2 的界」；底部兩列「$z^{\mathrm{hyb}}$（Eq. 10）」「$z^\star$（空快取 MoL）」。提示狀態 $z^k_{<P}$ 一律由模型自己的第 1 迴圈出發（$k=1$ 即 `loop1`，$k=2$ 再套一次 $F$），因為實際預填就是這樣計算；C2b 沒有初值開關。讀數：選取格同 C2a（目標改為 $z^{\mathrm{hyb}}$）；兩個數：「提示位置 $\max_{t<P}|z^k_t-z^\star_t|$」與「續寫位置 $\max_{t\ge P}|z^{\mathrm{hyb}}_t-z^\star_t|$」，附一行「這個差距的大小是未訓練玩具的性質：$z^1$、$z^2$ 沒有經過 loop forcing 對齊；論文訓練後 MoL-Hybrid 相對固定 2 迴圈的 ΔCE 在 −0.0005 到 +0.0014（Table 6）」。頁面不比較 Hybrid-1 與 Hybrid-2 的玩具差距。
- **讀者應觀察到**：C2a (1) 任意初值時第一個 ✓ 出現在 $r=t+2$，位置每往右一格晚一個迴圈；(2) 改用模型第 1 迴圈，邊界提早一列；(3) $z^\star$ 列逐 token 填入的值與 $r\ge t+2$ 的格子相同；(4) loop residual 模式沒有邊界。C2b (5) 續寫位置的 ✓ 從 $s=m+2$ 開始；(6) $z^{\mathrm{hyb}}$ 不等於 $z^\star$。
- **鍵盤與觸控**：見 4.0；$T=10$ 時格線放在 `tabindex=0` 的水平捲動容器中，右側漸層 + 文字提示「可左右捲動」。

### C3 · 推論成本計算器（S9；Table 9、12，Eq. 11，Table 7）

- **教的概念**：固定迴圈、MoL、MoL-Hybrid 在預填區塊、每步解碼區塊、持久 KV、前文路徑深度上的差別；U-MoLT 的解碼器省略；區塊數與實測解碼時間比的對照。
- **輸入**：預設組分段 [S-size（$L=12$，6+6）｜700M（$L=38$，19+19）｜自訂]；自訂時 $L$ 滑桿 4–48（步長 2）、$L_E$ 滑桿 1 至 $L-1$（$L$ 改變時重設為 $\lfloor L/2\rfloor$）；$N$ 分段 2／3／4（預設 2）；預填迴圈數 $k$ 分段 1／2（預設 2）；提示長度 $P$ 分段 128／4,096（預設 4,096）；位置距離 $\Delta=t-j$（較早位置 $j$ 到目前位置 $t$ 的距離）滑桿 1–16（預設 1）。
- **計算**（`costs(L, LE, N, k, P, dlt)`，$L_D=L-L_E$）：9 列（下列 7 組；「Loop Model／MoLT-R／MoLT-KV 固定 $N$」一組含 3 列），每列 =（名稱、預填、每步解碼區塊、KV 倍數、路徑深度）：OLMo3 非迴圈（$L$、$L$、1、$L$）；Loop Model／MoLT-R／MoLT-KV 固定 $N$（$NL$、$NL$、$N$、$NL$）；MoLT-KV MoL（「$P\times L$ 循序」、$L$、1、$(\Delta+1)L$）；MoLT-KV Hybrid-$k$（$kL$、$L$、1、—）；U-MoLT 固定 $N$（「$NL_E$ + 位置 $P-1$ 的 $L_D$」、$NL_E+L_D$、$(NL_E+L_D)/L$、$NL_E+L_D$）；U-MoLT MoL（「$P\times L_E$ 循序 + 位置 $P-1$ 的 $L_D$」、$L_E+L_D$、1、$(\Delta+1)L_E+L_D$）；U-MoLT Hybrid-$k$（「$kL_E$ + 位置 $P-1$ 的 $L_D$」、$L_E+L_D$、1、—）。路徑深度欄的〔本頁推導〕標記：Loop Model／MoLT-R 的 $NL$、MoLT-KV 在 $N\ne2$ 的 $NL$、U-MoLT 在 $N\ne2$ 的 $NL_E+L_D$；Hybrid 列顯示「—」並註「論文只說續寫保留由凍結提示起算的跨 token 遞迴，未給公式」。實測欄只在 $L=12,L_E=6,N=2$ 時顯示：「實測解碼時間比 = Table 7 該列解碼時間 ÷ OLMo3 解碼時間」，$P$ 選哪欄就用哪欄；Hybrid 列依 $k$ 取 Hybrid-1 或 Hybrid-2。Table 7 解碼欄（秒）：128：OLMo3 0.9776、Loop OLMo3 1.9617、MoLT-R 1.8707、MoLT-KV 固定 1.8290／MoL 0.9370／H1 0.9542／H2 0.9650、U-MoLT 固定 1.4291／MoL 0.9509／H1 0.9674／H2 0.9675；4,096：0.9825、1.9396、1.9412、1.9439／0.9592／0.9702／0.9688、1.4430／0.9633／0.9712／0.9701。圖版底部〔本頁推導〕一行：「相對偏差 = |實測比 − 區塊比| ÷ 區塊比；11 列中最大值在 4,096 欄為 2.4%，128 欄為 6.5%（MoLT-KV 固定 2 迴圈）。」
- **數值保護**：$L_E$ 夾在 $[1,L-1]$；循序預填的大數用 `fmtInt`；KV 倍數顯示 3 位小數。
- **顯示**：表格（`<caption>`、`.tscroll` 容器、首欄 sticky）+ 水平條圖「每步解碼區塊」（條內標數值，條右側文字「KV ×1.500」；非迴圈基準畫垂直參考虛線並標「非迴圈 L」）。
- **讀者應觀察到**：(1) S-size：MoLT-KV 24→12、U-MoLT 18→12；(2) U-MoLT 固定 2 迴圈 KV ×1.5；(3) 所有 MoL／Hybrid 列解碼區塊 = $L$、KV ×1；(4) 實測比與區塊比的相對偏差在 4,096 欄 ≤ 2.4%；(5) 700M 預設下 U-MoLT 固定 2 迴圈每步 57 區塊（= Table 11 評估時的 57）；(6) $\Delta$ 增加時只有 MoL 列的路徑深度增加；$L=12$、$\Delta=3$ 時 MoLT-KV MoL 為 48、U-MoLT MoL 為 30。

### C4 · token 效率與計算效率（S10；Table 10、11，Fig. 6）

- **教的概念**：「用較少 token 達到同一損失」與「用較少計算達到同一損失」是不同的量；兩者以每 token FLOPs 比 $\rho$ 換算；計算比等於 1 時的 $\rho$ 就是 token 加速比；選用哪個 CE 會改變結論。
- **資料**（Table 10 的 Match tokens，B）：C4 240.4、Books 277.1、Common Crawl 242.6、peS2o 239.2、Reddit 240.0、Stack 249.9、Wiki 250.5、ICE 187.9、M2D2-S2ORC 217.1、Pile 236.5、WikiText-103 201.6、平均 232.8。另一條「平滑訓練 CE（Fig. 6）」只有 token 加速比 1.5×（四捨五入值），計算比 $=\rho/1.5$。
- **輸入**：$\rho$ 滑桿 1.00–2.50（步長 0.01），預設 $4.918/2.446=2.0106$（按鈕「Table 11 值」重設為此精確值；滑桿旁標「論文只有 2.0106 這一個值，其他位置是假設情境」）；領域選擇：13 條 bar 為 `role="radio"`（同一 `radiogroup`），點選或方向鍵選取，預設「平均」。
- **計算**〔本頁推導〕：token 加速比 $=400/M$；達到基準最終 CE 所需計算（相對基準 400B 總 FLOPs）$=M\rho/400$；計算比為 1 的 $\rho=400/M$；等計算 token 點 $=400/\rho$（B）。前提：訓練 FLOPs 與 token 數成正比。
- **顯示**：13 條水平條（計算比；訓練 CE 那條用虛線外框並放在最下方、與 12 條驗證 CE（Table 10 的 11 個領域 + 平均）以分隔線隔開），垂直參考線 1.0 標「基準總計算」；計算比 < 1 的條加斜線底紋並在條尾寫「計算較少」；驗證領域的條另畫一個菱形標記在 $M/400$（token 比）。讀數：選定項目的 $M$（訓練 CE 顯示「—」）、token 加速比、計算比、計算比為 1 的 $\rho$；全域：等計算 token 點。固定顯示一行注意事項：「Match tokens 是 400B cosine 排程中段、尚未衰減的檢查點；論文指出精確的等計算比較需要另一個在 198.9B 完成衰減的實驗（App. A.1），這裡的計算比只是依本次訓練曲線的換算。」
- **讀者應觀察到**：預設 $\rho$ 下驗證 CE 只有 ICE（0.944）低於 1，WikiText-103 1.013，平均 1.170，訓練 CE 1.340；假設情境 $\rho=1.5$（非論文數值）時驗證 CE 除 Books（1.039）外都低於 1；計算比為 1 的 $\rho$ 等於該項目的 token 加速比。

---

## 5. 驗收數值表（`verify/check.py`，與頁面相同演算法；`verify/out.txt` 為完整輸出）

**論文算術**（頁面正文數字的來源檢查，容許 ±0.001）：$400/232.8=1.7182$；$4.918/2.446=2.0106$；$232.8/400\times2.0106=1.1702$；$2.0106/1.5=1.340$；$400/2.0106=198.94$（論文 198.9）；Table 2 U-MoLT：re-proj. 比 self 低 0.014–0.021、shared 比 re-proj. 高 0.009–0.018（逐組差：0.018、0.016、0.014、0.017、0.021、0.018；0.015、0.011、0.012、0.010、0.018、0.009）；Table 6 時間減少 46.73%、46.52%、31.49%、27.99%；Table 7（4,096）減少 50.03%、49.16%、32.57%、32.09%；推定 $H_{kv}h=192.06\approx192$；Qwen 參數 +0.42%。

**C1**（$L=4,T=6$，$r>1$；欄為 $(\ell,t)=(2,3)$、$(0,0)$、$(3,5)$ 的可讀 KV 數；最後兩欄為徽章；精確相等）：

| 設定 | (2,3) | (0,0) | (3,5) | $r=1$ 時 (2,3) | 同位置依賴 | MoL |
| --- | --- | --- | --- | --- | --- | --- |
| Loop Model | 4 | 1 | 6 | 4 | 是 | 否 |
| MoLT-R 跨層 | 6 | 1 | 9 | 6 | 是 | 否 |
| MoLT-R 跨迴圈（預設、LO4） | 10 | 5 | 13 | 6 | 是 | 否 |
| MoLT-KV 無 | 3 | 0（空集合訊息） | 5 | 3 | 否 | 是 |
| MoLT-KV 本層 | 4 | 1 | 6 | 4 | 否 | 是 |
| MoLT-KV 跨層（LO4） | 6 | 1 | 9 | 6 | 否 | 是 |
| MoLT-KV 跨迴圈（消融） | 10 | 5 | 13 | 6 | 是 | 否 |
| U-MoLT 解碼器（編碼器本層） | 4 | 1 | 6 | 4 | 否 | 是 |
| U-MoLT 解碼器（編碼器跨層） | 4 | 1 | 6 | 4 | 否 | 是 |
| U-MoLT 解碼器（編碼器跨迴圈） | 4 | 1 | 6 | 4 | 是 | 否 |

**C2a**（$T=8$；值容許 ±0.001，✓ 位置精確）：
- $z^\star$ = 0.588, 0.429, 0.592, 0.813, 0.465, 0.707, 0.277, 0.527。
- 任意初值：各位置第一個 ✓ 的迴圈 = 2, 3, 4, 5, 6, 7, 8, 9；$z^2$ = 0.588, −0.167, 0.118, 0.444, −0.302, 0.191, −0.407, 0.077；$z^3$ = 0.588, 0.429, 0.171, 0.536, 0.047, 0.120, −0.333, −0.186。
- 模型第 1 迴圈：第一個 ✓ = 1, 2, …, 8；$z^1$ = 0.588, 0.122, 0.104, 0.497, −0.025, 0.131, −0.347, −0.139。
- Loop Model：$z^r_3$（$r=1..9$）= 0.497, 0.693, 0.914, 0.980, 0.985, 0.986, 0.986, 0.986, 0.986；各迴圈最大 $|z^r-z^{r-1}|$（$r=2..9$）= 0.56, 0.48, 0.74, 0.67, 0.70, 0.081, 0.0033, 0.00012（容許相對 1%）。
- $T=10$：任意初值第一個 ✓ = 2…11；$z^\star_{8,9}$ = 0.701, 0.458。
- 全部 $T\in[3,10]$、兩種初值與所有 $(P,k)$ 的 C2b 展開中，未穩定格的最小 $d=9.83\times10^{-4}$。

**C2b**（$T=8$、$P=3$；值容許 ±0.001，max 差容許 ±0.01，✓ 位置精確）：$k=1$ 續寫 $z^{\mathrm{hyb}}_{3..7}$ = 0.579, 0.168, 0.476, 0.008, 0.258，提示位置 max 差 0.488、續寫位置 max 差 0.298；$k=2$（預設）= 0.750, 0.385, 0.652, 0.211, 0.467，提示 0.198、續寫 0.081；兩者續寫第一個 ✓ 的 $s$ = 2, 3, 4, 5, 6。

**C3**（精確整數；實測比容許 ±0.001）：

| 列（S-size，$N=2$，$k=2$，$P=4096$，$\Delta=1$） | 預填 | 解碼 | KV | 路徑 | 實測比 |
| --- | --- | --- | --- | --- | --- |
| OLMo3 | 12 | 12 | 1.000 | 12 | 1.000 |
| Loop Model／MoLT-R／MoLT-KV 固定 | 24 | 24 | 2.000 | 24 | 1.974／1.976／1.979 |
| MoLT-KV MoL | 4,096×12 循序 | 12 | 1.000 | 24 | 0.976 |
| MoLT-KV Hybrid-2 | 24 | 12 | 1.000 | — | 0.986 |
| U-MoLT 固定 | 12 + 位置 P−1 的 6 | 18 | 1.500 | 18 | 1.469 |
| U-MoLT MoL | 4,096×6 循序 + 位置 P−1 的 6 | 12 | 1.000 | 18 | 0.980 |
| U-MoLT Hybrid-2 | 12 + 位置 P−1 的 6 | 12 | 1.000 | — | 0.987 |

$P=128$、$k=1$ 的實測比：2.007、1.914、1.871、0.958、0.976（MoLT-KV H1）、1.462、0.973、0.990（U-MoLT H1）。最大相對偏差：4,096 欄 0.024、128 欄 0.065。700M（$L=38$，19+19）：固定 2 迴圈解碼 76，U-MoLT 固定 57、KV 1.500；MoL 列 38。自訂 $L=12,L_E=6,N=3,k=1,P=128,\Delta=4$：固定 36、KV 3.000；U-MoLT 固定 24、KV 2.000；MoLT-KV MoL 路徑 60；U-MoLT MoL 路徑 36。LO7：$L=12,\Delta=3$ → 48、30。

**C4**（容許 ±0.001）：$\rho=2.0106$ 時計算比：C4 1.208、Books 1.393、CC 1.219、peS2o 1.202、Reddit 1.206、Stack 1.256、Wiki 1.259、ICE 0.944、M2D2 1.091、Pile 1.189、WikiText-103 1.013、平均 1.170、訓練 CE 1.340；token 加速比：1.664、1.444、1.649、1.672、1.667、1.601、1.597、2.129、1.842、1.691、1.984、1.718；等計算點 198.9B。假設情境 $\rho=1.5$：平均 0.873、Books 1.039、ICE 0.705、訓練 CE 1.000。

**selfTest**（`?test`）：C1 計數表全部；C2a $z^\star$、兩種初值的數值 ✓ 集合等於定理集合；C2b 的 $s$ 邊界；C3 S-size 與 700M 的解碼區塊與 KV、Hybrid 路徑為「—」；C4 平均列、ICE、訓練 CE。結果輸出到 console 一行 `selfTest: N passed, M failed`，並在頁尾顯示同一行（只在 `?test` 時）。

---

## 6. 實作計畫

### 6.1 沿用（不重做）

單一檔案 `tut/611/build/index.html`。從 `tutorials/prediction-targets-k-diff.html` 複製版面外殼：`<head>` 的 Google Fonts 與 KaTeX 0.16.9（cdnjs、`defer`、auto-render、`$…$`／`$$…$$`、載入失敗保留原文）、全部 CSS tokens（含深色模式與 `pm-theme`）、appbar、章節目錄（桌機 sticky 左欄／窄螢幕橫列）、`.plate`／`.plate-h`／`.plate-f`／`.ctl`／`.seg`／`.chip`／`.readout`／`.legend`／`.eq`+`.eq-n`／`.check` details／`.tscroll` 表格容器、`#pm-bar`、`el()`、`announce()`、`renderTimeline()`、`selfTest()` 骨架、`renderMath()`、reduced-motion 規則。版面外殼不改；新元件與整頁仍跑 `.claude/skills/paper-tutorial/prompts/build.md` 第 3 項的 award-tier 視覺迴圈。

### 6.2 新增

- 圖表色：沿用參考頁的 `--c-par`、`--c-perp` 值，在本頁以別名 `--c-cur: var(--c-par)`（目前迴圈）、`--c-prev: var(--c-perp)`（前一迴圈、memory）使用；decoder KV 用 `--ink-2`；查詢與 $z^\star$ 用 `--accent`。C2 的 5 級差距底色以 `color-mix(in oklab, var(--accent) X%, var(--surface))`，X = 70／50／32／18／8；格內文字一律 `--ink`，實作時在淺色與深色主題下逐級檢查對比 ≥ 4.5:1，不足就降低該級 X（級別另有冪次文字標籤，見 C2）。
- SVG 斜線底紋 `<pattern id="hatch">`（C2b 凍結提示、C4「計算較少」）。
- 共用：`announceThrottled(id, s)`（每 500 ms 最多一次、保留最後一次、載入時不呼叫；取代參考頁的 `announce`）、`fmtInt()`、`rafRender(fn)`。
- 函式（各元件一個 init，只碰自己的容器）：`visible()`、`samePosDep()`、`molOk()`、`T2`（Table 2 對照表常數）、`initC1()`；`E`、`G/BETA/LAM`、`EPS`、`attn()`、`step()`、`F()`、`loop1()`、`resid()`、`mol()`、`unroll()`、`hybrid()`、`contUnroll()`、`diffLevel(d)`、`initC2a()`、`initC2b()`；`costs()`、`T7`（128／4,096 兩欄常數）、`initC3()`；`T10`、`initC4()`。全部與 `check.py` 同名同式。
- 靜態 SVG 三張：S2 的 2 迴圈展開圖、S3 的三種讀取規則小圖、S8 的 U-MoLT 示意。
- 頁尾 glossary：`<details id="glossary">`，每個條目有 `id`（例 `g-memory-kv`），各節首次使用該符號處以小連結指向它。
- `?test` 時頁尾多一行 `<p id="selftest-result">` 顯示 selfTest 結果。
- 連結：arXiv `https://arxiv.org/abs/2611.34923`；`../index.html#paper-611`（關聯圖以 hash 定位論文、由頁面腳本處理，建置時實際點擊確認會選中 No. 611）；筆記 `<slug>.html`；程式碼 `https://github.com/hustvl/MoLT`。

### 6.3 數學排版

公式旁以 `.eq-n` 標論文編號。所有 `.eq`（含 Eq. 1、2、5、6、8）都包在 `overflow-x:auto` 容器中；Eq. 1、Eq. 2 在 < 600px 時再拆成兩行（初始化一行、層更新一行）。Table 2 摘錄、Table 7 摘錄、C3 表格用 `.tscroll` 並讓首欄 `position:sticky; left:0`。SVG、讀數與動態表格用 Unicode 與 `<sub>`／`<sup>`（「z*」「r ≥ t + 2」「×1.500」「NL<sub>E</sub>」），不用 TeX。

### 6.4 引用與標籤

每個論文數字後註明出處；元件圖版底部一行「讀數由本頁依 Eq. ○ 即時計算」。〔本頁推導〕用參考頁的「本頁推導」pill，並附一行依據；「推定」用同樣樣式、文字為「推定」。本頁的〔本頁推導〕共 6 項：深度 logit 不受 RoPE 影響；模型自己的第 1 迴圈使界為 $t+1$（含兩項限制）；論文未給的路徑深度（Loop Model／MoLT-R 的 $NL$、一般 $N$ 的 $NL$ 與 $NL_E+L_D$）；C2 玩具模型；區塊比對實測比的相對偏差；token 與計算效率的換算（1.17×、1.34×、計算比為 1 的 $\rho$）。推定 1 項：S-size $H_{kv}h\approx192$。區分「論文結果」「作者認為」「本頁推導」三種陳述。

### 6.5 研究脈絡（`notes/timeline.json`）

- 建置時把檔案原樣貼進 `<script type="application/json" id="timeline-data">`。目前 15 筆；**`year` 是字串**（例 `"2018"`），排序與顯示前以 `Number()` 轉換。
- 分類常數 `TL_GROUP`（arXiv → 類別、卡片連到的筆記）：

  | 類別 | arXiv | 筆記 |
  | --- | --- | --- |
  | 權重共享起點 | 1807.03819、1909.11942、1909.01377 | `molt-weight-sharing-origins.html` |
  | 前綴回饋記憶 | 1901.02860、2002.09402 | `molt-prefix-feedback-memory.html` |
  | 跨層 KV 共享 | 2405.12981、2405.05254、2604.01220 | `molt-kv-sharing-across-layers.html` |
  | 迴圈語言模型 | 2502.17416、2502.05171、2507.10524、2510.25741 | `molt-looped-lm-scaling.html` |
  | 解碼成本 | 2510.24824 | `molt-looped-decoding-cost.html` |
  | 深度注意力 | 2603.15619 | `molt-attention-across-depth.html` |
  | 本文 | 2611.34923 | `molt-mola-and-loop-kv.html` |

  不在表中的條目歸「其他」，連到總覽 `molt-lineage-overview.html`。
- 呈現沿用參考頁時間線（卡片列、類別 chip、本文卡片 `--accent` 外框、缺欄位與解析失敗的處理）。
- S13 延伸閱讀依總覽的 `related` 順序：`molt-lineage-overview`（總覽）、`molt-weight-sharing-origins`、`molt-looped-lm-scaling`、`molt-prefix-feedback-memory`、`molt-kv-sharing-across-layers`、`molt-attention-across-depth`、`molt-looped-decoding-cost`、`molt-mola-and-loop-kv`；站內既有：`weight-sharing-recursive-overview.html`、`looped-transformers-reasoning.html`、`recurrent-memory-segment-transformers.html`。

### 6.6 文案

繁體中文、台灣用語、字面學術語氣；不用反問句、比喻、宣傳形容詞。用詞固定：迴圈（loop）、遍歷（traversal）、回饋迴圈、從嵌入重新開始（embedding restart）、嚴格前綴（strict prefix）、序列 KV／深度 KV／memory KV／decoder KV、預填（prefill）、解碼步、持久 KV（persistent KV）、穩定解。專有名詞第一次出現附英文。

### 6.7 建置後自我檢查

`?test` 全數通過；`extract_page_text.py` 後逐條確認 12 個 LO 的參考答案出現在正文；截圖 390／768／1024／1440 + 深色 + 鍵盤 focus + reduced-motion；C1、C2 格線在 390px 寬時格子 ≥ 32px（C2 在 $T=10$ 時改為 `tabindex=0` 的橫向捲動容器並顯示捲動提示，不縮字）；KaTeX 封鎖時確認動態區塊沒有 `$`；award-tier 迴圈直到沒有可見改進。

---

## 7. 風險與未決事項

| # | 項目 | 說明 | 處理 |
| --- | --- | --- | --- |
| R1 | 〔本頁推導〕$r\ge t+1$ | 依據 Sec. 3.1「第 1 迴圈使用相同的 MoLA 更新，只以 $j<t$ 的目前迴圈序列 KV 取代 $S_{\mathrm{mem}}$」（$t=0$ 時兩者序列來源皆空）；B.1 則稱「a distinct first-loop initialization」。只對目前迴圈深度來源成立；C2 玩具依定義滿足前提，不能檢驗前提。 | 頁面標本頁推導、寫出依據與兩項限制，以 Prop. 1 的 $t+2$ 為主要結論；不寫進 LO。 |
| R2 | C2 玩具與論文模型的差距 | 純量、單層、tanh 代替 RMSNorm、近期偏置代替 RoPE、未訓練。Hybrid 與 $z^\star$ 差距大（0.49、0.20），與論文訓練後 ΔCE 很小相反。 | 頁面明寫玩具只保留三個結構，並把差距解釋為「沒有 loop forcing 對齊」，引 Table 6 對照。 |
| R3 | 浮點判定 | C2 以 $d\le10^{-12}$ 判定 ✓；若 $T$ 上限提高，未穩定格的差距可能小於捨入誤差。 | $T\le10$ 已驗證最小差距 $9.83\times10^{-4}$；selfTest 斷言數值 ✓ 集合等於定理集合；不放寬上限。 |
| R4 | Table 6 與 Table 2 是不同檢查點 | Table 6 用 detached 梯度與特定 sparse 設定；Table 7 是另一個計時研究；Fig. 2b 的 9 個數值等於 Table 7 的 4,096 欄。 | S9 分別標出處，不混用。 |
| R5 | token 效率的資料切分 | App. A 的 1.7× 來自與 Table 5 不同的切分、11 領域；Table 5 為 10 領域 PPL。 | S10 分開寫；C4 的驗證領域只用 Table 10，另加 Fig. 6 訓練 CE 一條並標四捨五入。 |
| R6 | 計算比的解讀 | C4 的換算假設每 token FLOPs 固定，Match tokens 是未衰減的檢查點；驗證 CE（1.7×）與訓練 CE（1.5×）給出 1.17× 與 1.34×；論文不下等計算結論。 | C4 兩種 CE 都列並固定顯示注意事項；LO12 寫「依此未完成衰減的檢查點換算」。 |
| R7 | 論文未給的路徑深度 | 論文只給 $N=2$ 固定迴圈（MoLT-KV、U-MoLT）與 MoL decoding 的路徑深度；Hybrid 沒有公式。 | 其他格標本頁推導；Hybrid 顯示「—」；LO7 只用論文給的式子。 |
| R8 | S-size head 數 | 論文未寫 S-size 的 $H_{kv}$、$h$；192 由 Table 2 參數差反推，只計 K、V memory 投影。 | 只在 S5 以「推定」一句帶過並寫明假設，不用於任何元件。 |
| R9 | 「1.7×」與「2.6／2.5 個百分點」的版本 | Sec. 1 寫 700M MoLT-R、U-MoLT 準確率 +2.6、+2.5；Table 4 為 59.2−56.6、59.1−56.6，一致。 | 照 Table 4。 |
| R10 | 符號撞名 | 深度來源 $D$ 與寬度 $D$；KV 的 $k$ 與預填迴圈數 $k$；論文原文即如此。 | 頁面寫「寬度 $D$」「預填迴圈數 $k$」。 |
| R11 | 筆記可能更新 | 建置前 notes 若增減，`TL_GROUP` 與延伸閱讀需同步。 | 建置時重讀 `notes/`；新 arXiv ID 歸「其他」並在建置回報列出。 |
| R12 | 相對連結 | 建置位置與上線位置不同，預覽時站內連結失效。 | 接受；預覽只檢查外部連結與頁內錨點。 |

---

## 8. 修訂紀錄（round 1，對應 `reviews/round1.md`；修訂前版本存於 `verify/design.round0.md`）

| 項目 | 變更 |
| --- | --- |
| 1 | 舊 S1 拆成 S1（因果注意力、KV cache、RMSNorm、RoPE）與 S2（迴圈、loop residual、LO2）；頁面不放單一符號表，改為逐節定義 + 頁尾 glossary 連結（3 節符號規則、6.2）。 |
| 2 | MoLA 與來源（S3）移到完整式子之前；S3 先以白話與靜態小圖講三種讀取規則與 memory KV，Eq. 1／2／4 移到 S4，LO1 隨之移到 S4。 |
| 3 | C1 預設改為 MoLT-R 跨迴圈（重現 10），加兩個「LO4 範例」按鈕；LO4 題目寫明兩個設定；S3 正文說明「MoLT-KV 跨迴圈」的 10 是消融。 |
| 4 | 刪除「loop residual 沒有有限步穩定」的說法，改為「沒有三角結構，所以沒有 $t+2$ 保證」（1.4 步驟 6、C2a）。 |
| 5 | C3 Hybrid 路徑改「—」；論文未給的路徑格標本頁推導（1.4 步驟 6、C3、R7）；`check.py` 同步。 |
| 6 | own KV 論證改為「目前 token 輸入 + $t=0$ 非空」，引用 (7)→(9) 與 (8)→(10) 兩組；C1 空集合訊息改寫（步驟 11-2、LO5、C1）。 |
| 7 | 計算效率改為「依未完成衰減的檢查點換算約 1.17×」，並加訓練 CE 1.5× → 1.34×；C4 加訓練 CE 條；$\rho=1.5$ 標假設情境（步驟 10、LO12、C4、§5）。 |
| 8 | C2 改為 $d\le10^{-12}$ 的數值 ✓，著色用閾值不取 log（含 $d\ge1$ 歸第 1 級），selfTest 另斷言數值 ✓ 集合等於定理集合。**未完全採納**：沒有把 ✓ 改成整數規則直接畫出——那樣元件只是把定理畫出來，不再顯示計算結果；改由 selfTest 對照整數規則，達到同樣的防錯目的。 |
| 9 | C2 拆成 C2a（S6，MoL）與 C2b（S9，Hybrid，在 MoL-Hybrid 教過之後）；刪除 Hybrid-1／2 玩具差距的排序。 |
| 10 | 4.0 新增：格線容器 `tabindex=0` + 方向鍵選格 + 節流宣告；C4 bar 為 `role="radio"`；節流涵蓋方向鍵、載入不宣告；rAF 合併重繪。 |
| 11 | 6.3：所有 `.eq` 可橫向捲動；表格 `.tscroll` + sticky 首欄；C2 捲動容器可 focus 並有提示；動態文字不用 TeX。 |
| 12 | C2 標題改「穩定解在 r ≥ t + 2 之後不再改變」，「階梯」改「邊界」；「giraffe」改為「作者稱為『giraffe』的三段式」；「嵌入重啟」改「從嵌入重新開始」；「損益平衡」改「計算比為 1 的 ρ」。 |
| 13 | LO7 加 $\Delta=3$ 的數值題（48、30）；C3 的實測比對照標本頁推導，寫明公式與兩欄的最大偏差（2.4%、6.5%）。 |
| 14 | 〔本頁推導〕$r\ge t+1$ 補兩項限制與「整段序列為 $T$」。 |
| 15 | Prop. 1／Cor. 1 補假設與 matched sampling；LO6、LO11 改為「位置 $t$ 的輸出與分布」。 |
| 16 | 1.1、hero、LO10 的 996.6 ms 寫明 U-MoLT，改「相當」，補 MoLT-KV 1,006.6 ms。 |
| 17 | (29) 旁註明不支援 MoL，可部署最佳 (23)／(26) 3.279。 |
| 18 | 推定 192 補註假設。 |
| 19 | C2 每格印冪次標籤、格內文字 `--ink`、深色對比逐級檢查、無轉場動畫。 |
| 20 | `fmtInt()` 自訂千分位。 |
| 21 | C1 切換變體時 $\ell,t,r$ 保留、深度不合法才重設；selfTest 結果也顯示在頁尾。 |

## 9. 修訂紀錄（readiness round）

| 項目 | 變更 |
| --- | --- |
| 1 | S4 大綱列先以白話再以符號定義 $S_X$、$D^{<\ell}_{\mathrm{cur}}$、$D_{\mathrm{cur}}$、$D_{\mathrm{prev}}$、$S_{\mathrm{mem}}$、$W_{K/V,\mathrm{mem}}$、FFN、$\widehat X$，然後才給 Eq. 1/2/4。 |
| 2 | §5 C2b 加容許誤差。 |
| a–e | Table 2 U-MoLT self／shared／re-proj. 全 18 值與兩個差距範圍寫進 1.4 步驟 5 與 §5（±0.001）；C4「12 條 = 11 領域 + 平均」；步驟 5 表標為部分摘錄；build prompt 完整路徑；`#paper-611` 建置時點擊確認。 |

## 10. 修訂紀錄（readiness round 2；逐項對照 paper.txt）

| 項目 | 判定 | 變更 |
| --- | --- | --- |
| 1 | 成立 | LO7 拆成兩處教：MoLT-KV 部分在 S6，U-MoLT 部分（30、$3L/2$）在 S8（$L_E,L_D$ 定義之後）；S6、S8 大綱列同步。 |
| 2 | 部分成立 | 原句對 U-MoLT 編碼器正確（Sec. 3.3），但沒說解碼器讀目前迴圈 $z^r_{j\le t}$（Eq. 6），易誤解。hero 卡 2 改為只描述迴圈部分（編碼器）「從前一迴圈只讀較早位置」。 |
| 3 | 部分誤判 | 「Hybrid-2 在 $P-1$ 與固定 2 迴圈相同」見 B.1 Cor. 2 後段；「PPL 較低」見 Sec. 4.4「MoL-Hybrid-2 gives the lower PPL of the two variants」，指兩種 Hybrid 互比。答案改寫成互比並附 Table 6 數字；1.4 步驟 9 補上這兩句與 ΔPPL 有正有負的說明，S9 正文照寫。 |
| 4 | 成立（規格不清） | 解碼器查詢的可見集合與編碼器深度來源無關，只影響徽章；C1 規格寫明，§5 拆成三列；`check.py` 加 UD 本層並重跑。 |
| 5 | 成立 | 原 0.49／0.20 含提示位置。C2b 讀數改為提示、續寫分開（$k=1$：0.488／0.298；$k=2$：0.198／0.081），並寫明提示一律由模型自己的第 1 迴圈出發。 |
| 非阻擋 | — | Eq. 8 定義 $\Omega$、$p^r_\theta$、$w_r$；S6 與 C3 定義 $\Delta=t-j$；S1 正文定義 $h$。 |

## 11. 修訂紀錄（readiness round 3：系統性定義檢查）

| 項目 | 變更 |
| --- | --- |
| 全面 | 逐節（S0→S13）重寫 §3 大綱，每列以「**定義**」開頭列出該節新定義的詞；新增 3.1「首次定義」表（詞 → 定義於 → 使用於）供機械檢查；hero 圖改用字面標籤。 |
| 1 | $W^\ell_Q$、$W^\ell_{K/V,\mathrm{loc}}$ 在 S3 定義（S1 先定義不帶層標記的 $W_Q,W_K,W_V$）。 |
| 2 | MoL decoding 在 S3 以白話定義（S6 證明、S9 排程）；「遍歷」移到 S2 定義；「區塊」「預填」「解碼步」在 S1 定義。 |
| 3 | dense／sparse、本層／跨層／跨迴圈在 S3（C1 之前）定義；S5 的 Table 2 摘錄只放 (1)–(14)，U-MoLT 的 (15)–(32) 與 (29) 的說明移到 S8（self／shared／re-proj. 定義處）。 |
| 非阻擋 | 深度來源層索引改為 $i$（論文為 $k$）；S10／LO12 數字附變體名稱；C3「9 列 = 7 組」；C2a Loop Model 第 1 迴圈寫出公式；+1.770M（MoLT-KV sparse，S5）與 +1.771M（U-MoLT (29)，S8）分屬不同列、各標所屬；72.8810 s 標預填、73.8402 s 標總時間；✓ 改述為容許誤差判定，不宣稱位元為 0。另補：CE／PPL（S5）、OLMo3／Loop Model（S2）、teacher forcing／exposure bias（S7）、cross-attention（S8）、MoE／FLOPs／cosine／GDN（S10）、$T$（S1）。 |

## 12. 修訂紀錄（readiness round 4，GO 前的兩項與非阻擋項）

| 項目 | 變更 |
| --- | --- |
| 1 | CE 移到 S3 定義（C1 讀數需要），S5 只加 PPL；3.1 表更新。 |
| 2 | U-MoLT 預填一律寫「$NL_E$ + 位置 $P-1$ 的 $L_D$」（1.4 步驟 9、C3、§5）。 |
| 非阻擋 | hero 事實卡標明規模、變體與排程，副標下加三個變體的白話句；3.1 加 $\varepsilon$、$d$、玩具常數、$M$、收縮、matched sampling、loop KV；dense 放置／dense 模型一律寫全稱；re-proj. 只定義一次；刪減過寬的「使用於」。 |


## 13. 建置紀錄（build round）

| 項目 | 結果 |
| --- | --- |
| 產出 | `build/index.html`（約 128 KB），由 `build/assemble.py` 把參考頁 CSS 外殼 + `build/src/{head.html,extra.css,body.html,app.js}` + `notes/timeline.json` 組成；改內容改 `src/` 再跑 `python3 assemble.py`。 |
| selfTest | 33 passed, 0 failed（1440 與 390 寬各跑一次，含 390px 無水平捲動）。本機 headless Chrome 載入 Google Fonts 會卡住，所以 `?test` 與截圖用去掉 Fonts、KaTeX 改本機檔的暫存副本執行；頁面本身未改。 |
| LO 自檢 | `extract_page_text.py` 後 12 個 LO 的關鍵詞與數字全部出現在 `accept/page.txt`。 |
| impeccable | 0 anti-pattern；13 則 numbered-section-label 建議（允許）。 |
| 視覺迴圈 | 3 輪。typography：長段粗體 44→16、Eq. 5 拆兩行、SVG 內改 Unicode；whitespace：C1 讀數移到圖下；visual_hierarchy：同上＋hero 圖例；color：C4 斜線改 SVG 紋理、深色模式檢查；motion：無差距（不加動畫）；micro_interaction：無差距；responsive：C1 手機順序圖→控制→讀數、表格不換行＋sticky 首欄、−0.00 修正；originality：迴圈×層×位置格線貫穿 hero／小圖／C1／C2，S2、S8 圖重畫。 |
| 未決 | `../index.html#paper-611` 未實際點擊驗證（index.html 內未找到 hash 處理）；設計文件 3.1 已列的 `S1` 無檢查題（無對應 LO）。 |
