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

迴圈 Transformer（looped Transformer）把同一組 $L$ 層重複執行 $N$ 次（每次稱為一個迴圈，loop），以不增加參數的方式加深計算。標準做法是 **loop residual**：把上一迴圈的輸出直接當成下一迴圈的輸入。作者指出這有兩個問題：資訊被反覆壓縮進單一殘差流而稀釋；每個 token 依賴自己上一迴圈的輸出，解碼時必須依序跑完所有迴圈（Sec. 1）。本文的回答是：迴圈之間傳遞**鍵與值（KV）**作為記憶。**MoLA**（Mixture-of-Loops Attention）讓每一層在同一個 softmax 中同時讀「序列 KV」（其他位置）與「深度 KV」（同一位置的其他層）（Eq. 5）。三個變體：**MoLT-R** 保留殘差回饋並額外讀前一迴圈各層的 local KV（Eq. 1），追求表達力；**MoLT-KV** 每個迴圈從 token 嵌入重新開始，只讀前一迴圈輸出在**較早位置 $j<t$** 的 memory KV（Eq. 2），消除同位置跨迴圈依賴，使每個 token 解碼時只走一次共享堆疊（MoL decoding）；**U-MoLT** 把迴圈的 MoLT-KV 當編碼器、加上只做 cross-attention 的解碼器，把「建構記憶」與「預測讀出」分開（Eq. 6–7）。訓練用 **loop forcing**（每個迴圈都有 next-token 損失、各迴圈在 token 方向平行計算，Eq. 8）。400B token 預訓練中，U-MoLT 在 700M、1.5B dense 與 3B MoE 都優於 OLMo3；700M 用 232.8B token 達到 OLMo3 400B token 的平均驗證 CE（1.7× token 效率，但每 token 訓練 FLOPs 為 2.01×，Table 11）；S-size（約 113M）模型以 MoL-Hybrid-2 推論的總時間為 996.6 ms，非迴圈 OLMo3 為 1,000.6 ms（Fig. 2b、Table 7）。

### 1.2 研究動機（Sec. 1）

1. 迴圈以重用參數換取表達力，代價是效率：$N$ 個迴圈的解碼要 $N$ 倍的區塊遍歷與 $N$ 份 KV cache。
2. 核心問題是「迴圈之間應該傳遞什麼」。loop residual 的兩個瓶頸：(a) 跨層、跨迴圈反覆壓縮進一個殘差流，造成資訊稀釋（information dilution）與表示退化；(b) 每個 token 依賴自己上一迴圈的輸出，推論必須依序執行每個迴圈。
3. 作者的方向：把已計算的 KV 當成可選擇性重用的記憶，跨深度、跨迴圈讀取。

### 1.3 貢獻（Sec. 1）

1. MoLT 架構家族：MoLT-R（loop residual）、MoLT-KV（loop KV）、U-MoLT；共同核心為 MoLA。
2. loop forcing 訓練與 MoL decoding。作者稱 MoL decoding 是第一個能在訓練迴圈數之外執行迴圈 Transformer 的單次遍歷（single-traversal）方案；相對固定 2 迴圈解碼，共享堆疊的解碼遍歷減半；MoL-Hybrid 在 4,096-token 提示、64 步解碼下讓 S-size MoLT-KV 與 U-MoLT 的延遲降低 32–50%。
3. 實驗：700M／1.5B dense、3B MoE（660M active）400B token 預訓練；Qwen3.5-0.8B-Base 100B token 持續預訓練，11 個領域 CE 全部下降、平均 1.4× token 效率。

### 1.4 從作者的角度逐步拆解

#### 符號表（頁面 S1 末尾以可收合表格提供同一份內容）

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
| $D_{\mathrm{cur}}^{<\ell}$、$D_{\mathrm{cur}}$、$D_{\mathrm{prev}}$ | 目前迴圈 $k<\ell$ 層／$k\le\ell$ 層（含 own）／前一迴圈全部 $L$ 層，在位置 $t$ 的 local KV |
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

#### 步驟 3：MoLT-KV——嵌入重啟與嚴格前綴記憶（Sec. 3.1，Eq. 2；Sec. 3.2，Eq. 4）

回饋迴圈 $r>1$：
$$X^{r,0}_t=e(x_t),\quad \widehat X^{r,\ell}_t=X^{r,\ell}_t+\mathrm{MoLA}_\ell\big(X^{r,\ell}_t,\ S_{\mathrm{mem}},\ D_{\mathrm{cur}}\big),\quad X^{r,\ell+1}_t=\widehat X^{r,\ell}_t+\mathrm{FFN}_\ell(\widehat X^{r,\ell}_t),\quad z^r=\mathrm{Norm}(X^{r,L}).$$
$S_{\mathrm{mem}}$ 只含 $j<t$ 的 memory KV $k^{r,\ell}_{j,\mathrm{mem}}=\mathrm{RoPE}_j(\mathrm{Norm}(z^{r-1}_jW^\ell_{K,\mathrm{mem}})),\ v^{r,\ell}_{j,\mathrm{mem}}=z^{r-1}_jW^\ell_{V,\mathrm{mem}}$（Eq. 4）。$D_{\mathrm{cur}}$ 含目前迴圈 $0\le k\le\ell$ 層在 $t$ 的 local KV（含 own KV）。第 1 迴圈用目前迴圈 $j<t$ 的序列 KV 取代 $S_{\mathrm{mem}}$。兩條規則一起移除同位置跨迴圈依賴：嵌入重啟去掉位置 $t$ 的前一迴圈殘差狀態；嚴格前綴遮罩把位置 $t$ 排除在記憶讀取之外。own KV 補上被嚴格前綴排除的「目前 token 輸入」，並保證 $t=0$ 時每層的 KV 集合非空（Sec. 3.2、B.1）。

#### 步驟 4：MoLA 的計算（Sec. 3.2，Eq. 3、5）

local KV：$k^{r,\ell}_{j,\mathrm{loc}}=\mathrm{RoPE}_j(\mathrm{Norm}(X^{r,\ell}_jW^\ell_{K,\mathrm{loc}})),\ v^{r,\ell}_{j,\mathrm{loc}}=X^{r,\ell}_jW^\ell_{V,\mathrm{loc}}$（Eq. 3）。查詢與聯合注意力：
$$q^{r,\ell}_t=\mathrm{RoPE}_t(\mathrm{Norm}(X^{r,\ell}_tW^\ell_Q)),\qquad o^{r,\ell}_t=\frac{\sum_{(k,v)\in S^{r,\ell}_t\sqcup D^{r,\ell}_t}\exp(s(q^{r,\ell}_t,k))\,v}{\sum_{(k,v)\in S^{r,\ell}_t\sqcup D^{r,\ell}_t}\exp(s(q^{r,\ell}_t,k))},\quad s(q,k)=h^{-1/2}q^\top k.$$
要點：(1) 只有一個 softmax，沒有對迴圈的獨立學習閘門，由查詢決定各來源的比重（沿用 MoDA 的序列–深度聯合正規化 [70]）。(2) 因為共用 softmax，序列與深度來源的相對 logit 尺度會影響權重，所以每個 query／key head 各自做 affine RMS QK 正規化，再套 RoPE。(3) 寫入者（writer）產生的深度 key 保留它自己的正規化與旋轉，讀者不再正規化。(4) local KV 在寫入者注意力更新之前就可用，保留到最後一個讀者結束。〔本頁推導〕深度 KV 都在位置 $t$，查詢也在 $t$，RoPE 只取決於相對位移，位移為 0，所以深度 logit 不受 RoPE 影響。

#### 步驟 5：消融——深度來源與放置位置（Sec. 4.2，Table 2）

S-size（寬 768、GQA、QK norm、SwiGLU；12 層，或 U-MoLT 6+6；GPT-2 tokenizer、1,024 context、FineWeb 3B token；BF16、Muon、seed 11；2 迴圈損失權重 1:1）。深度來源：×（無）、cur. layer（只讀 own KV）、X layer（加目前迴圈較早層）、X loop（再加前一迴圈全部層）。dense = 每層都用 MoLA；sparse = 隔層用 MoLA、其他層為一般因果自注意力。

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

結論（論文文字）：1→2 迴圈 CE 降 0.019，參數同為 112.972M，更新時間 494→942 ms。MoLT-KV 無深度時退化成「無法讀目前位置 KV 的嚴格前綴 cross-attention」，dense 版 3.322 甚至比單迴圈 3.318 差；加入 own KV 後 3.308。sparse 對 MoLT-KV 在 4 種來源下 CE 都低 0.011–0.012、少 1.770M 參數。memory 投影是額外參數：dense +3.540M、sparse +1.770M。最低 CE 是 (29) 3.273（1,001 ms／更新、+1.771M 參數、+0.72% FLOPs）。**X loop 讀前一迴圈在同一位置的 local KV，所以只有目前迴圈（cur. layer、X layer）變體支援單次遍歷 MoL 解碼**（Sec. 4.2 末段）。推定：$3.540\text{M}=12\times2\times768\times H_{kv}h$ 給出 S-size 的 $H_{kv}h\approx192$（Sec. B.3「每個 MoLA 層 $2DH_{kv}h$ 參數」反推，論文未寫明 head 數）。

#### 步驟 6：嚴格三角遞迴與單次遍歷（Sec. B.1，Eq. 9，Prop. 1，Cor. 1）

嵌入重啟固定 $X^{r,0}_t=e(x_t)$，嚴格前綴使 $S_{\mathrm{mem}}$ 只用 $z^{r-1}_{<t}$，深度 KV 只來自同位置 $k\le\ell$，投影、RoPE、正規化、FFN 都是逐位置的。所以每個回饋迴圈化為
$$z^r_t=F_t(x_t,\ z^{r-1}_{<t}),\quad r\ge2\qquad\text{(Eq. 9)}$$
參數與深度來源選擇和迴圈索引無關，所以 $F_t$ 對所有 $r\ge2$ 相同。**Prop. 1**：存在唯一的穩定解 $z^\star_t=F_t(x_t,z^\star_{<t})$；從任何第 1 迴圈狀態 $z^1$ 出發，位置 $t$ 在每個 $r\ge t+2$ 都等於 $z^\star_t$。證明是對 $t$ 歸納：$t=0$ 沒有記憶參數，$r\ge2$ 即穩定；若 $j<t$ 都成立，$r\ge t+2$ 時 $r-1\ge j+2$，所以 $z^{r-1}_{<t}=z^\star_{<t}$。依賴圖嚴格三角，不需要收縮（contraction）假設。**Cor. 1**：從空快取依 token 順序各評估一次 $F_0,\dots,F_{T-1}$（這就是 MoL decoding）得到 $z^\star$；每個位置的輸出與 next-token 分布等於任何深度 $r\ge t+2$ 的展開，整段序列等於深度 $r\ge T+1$ 的展開。〔本頁推導〕若 $z^1$ 不是任意值而是模型自己的第 1 迴圈：$t=0$ 時第 1 迴圈與 $F_0$ 的計算完全相同（兩者的序列來源都為空、參數相同），所以 $z^1_0=z^\star_0$，歸納後界變成 $r\ge t+1$；Prop. 1 的 $t+2$ 是對任意初值的界。

**前文上的多迴圈計算**（Sec. B.1 末段、Sec. 3.5）：非迴圈 $L$ 層 Transformer 的任何因果路徑最多經過 $L$ 個區塊。固定 2 迴圈下，從較早位置 $j$ 到 $t$ 的路徑最多 $2L$（MoLT-KV）或 $2L_E+L_D$（U-MoLT）；等分 $L_E=L_D=L/2$ 時 U-MoLT 為 $3L/2$。MoL decoding 下最長路徑為 $(t-j+1)L$（MoLT-KV）或 $(t-j+1)L_E+L_D$（U-MoLT）；因為 $t-j+1\ge2$，至少等於固定 2 迴圈深度。loop KV 用「跨 token 的記憶遞迴」取代「同 token 的重複迴圈」。

#### 步驟 7：loop forcing 與跨迴圈對齊（Sec. 3.4，Eq. 8；Sec. B.2；Table 3）

$$\mathcal L_r=-\frac1{|\Omega|}\sum_{t\in\Omega}\log p^r_\theta(x_{t+1}\mid x_{\le t}),\qquad \mathcal L=\sum_{r=1}^N\alpha_r\mathcal L_r,\qquad \alpha_r=\frac{w_r}{\sum_{k=1}^Nw_k}\qquad\text{(Eq. 8)}$$
對 MoLT-KV 與 U-MoLT，每個迴圈權重都為正即稱 loop forcing：類比 teacher forcing，回饋迴圈以前一迴圈的嚴格前綴 memory KV（而不是依序解碼出的前綴 $z^\star$）在所有位置平行訓練，把 $T$ 個循序步驟化為 $N$ 次平行計算。跨迴圈梯度可以開放（後面迴圈的損失也修正前面迴圈）或截斷（detached）。Table 3（U-MoLT、sparse、與 (26) 同設定）：損失權重 1:1、1:2、1:4 時，迴圈 1 CE 3.306、3.315、3.322，迴圈 2 CE 3.279、3.276、3.272——加重迴圈 2 降低迴圈 2 CE、提高迴圈 1 CE。

類比 exposure bias 的落差（Sec. B.2）：$N=2$ 訓練時 $F_t$ 只看過由 $z^1$ 投影的記憶，而 $z^1$ 不是 $F_t$ 產生的；MoL 解碼時 $F_t$ 讀的是自己較早的輸出。作者列出三個幫助對齊的設計：(1) 每個迴圈都經同一個預測讀出受監督，促使 $z^1$ 與 $z^2$ 對齊；(2) 嵌入重啟把每個 token 的殘差流錨定在 $e(x_t)$，較早的輸出只經 softmax 注意力進入，不覆寫目前 token 的殘差流；(3) 輸出正規化與 QK 正規化讓活化與注意力 logit 在任意長的遞迴歷史中保持有界。作者也明說 2 迴圈訓練只監督一步回饋（$z^1\to z^2$），不訓練更長鏈的額外增益。

#### 步驟 8：U-MoLT——分開記憶建構與預測讀出（Sec. 3.3，Eq. 6–7；Prop. 2；Sec. 5）

編碼器：$L_E$ 層 MoLA（loop KV）。解碼器：$L_D$ 層因果 cross-attention，從**未正規化**的編碼器輸出 $Y^{r,0}=X^{r,L_E}$ 開始，讀由**正規化**輸出 $z^r$ 逐層獨立投影的 decoder KV：
$$q^{r,d}_t=\mathrm{RoPE}_t(\mathrm{Norm}(Y^{r,d}_tW^d_Q)),\quad k^{r,d}_{j,\mathrm{enc}}=\mathrm{RoPE}_j(\mathrm{Norm}(z^r_jW^d_{K,\mathrm{enc}})),\quad v^{r,d}_{j,\mathrm{enc}}=z^r_jW^d_{V,\mathrm{enc}},\ j\le t\qquad\text{(Eq. 6)}$$
$$p^r_\theta(\cdot\mid x_{\le t})=\mathrm{softmax}(\mathrm{Norm}(H^r_t)W_{\mathrm{vocab}}),\quad H^r=X^{r,L}\ (\text{plain MoLT}),\ Y^{r,L_D}\ (\text{U-MoLT})\qquad\text{(Eq. 7)}$$
解碼器不回饋到編碼器，也不讀其他位置的解碼器狀態。**Prop. 2**（解碼器省略）：固定編碼器排程，不被要求預測的迴圈可以完全省略解碼器；被要求的迴圈中，只要 $j\le t$ 的 decoder KV 存在，省略其他位置的解碼器計算不改變位置 $t$ 的 next-token 分布。所以推論時解碼器只在最後一個預填位置與每個解碼步執行。Table 2 的 decoder KV 來源：self（各層自己的隱藏狀態，即一般自注意力）、shared（共用一組投影讀 $z^r$）、re-proj.（每層獨立投影讀 $z^r$，即 Eq. 6）。6 組對照全部是 re-proj. < shared < self；re-proj. 比 self 低 0.014–0.021 CE（參數相同、更新時間差 <1%），shared 省 1.475M 參數但比 re-proj. 高 0.009–0.018。作者的解釋（Sec. 5）：一般堆疊中靠近輸出的深層同時要「塌縮到 next-token 分布」與「為未來 token 保存乾淨的 KV」；MoLT-KV 的 $z^r$ 同時餵詞彙投影與下一迴圈記憶，衝突更強；U-MoLT 的 $z^r$ 位於網路中段，解碼器狀態從不供給未來 token 的 KV，可專門做預測。

#### 步驟 9：三種解碼排程與推論成本（Sec. 3.5；Sec. B.1 Eq. 10、Cor. 2；Sec. B.3 Eq. 11–12、Table 12；Sec. 4.4 Table 6–7）

- **固定迴圈解碼**：預填跑 $N$ 次遍歷（每個迴圈內提示位置平行）；每個解碼步讓新 token 走完 $N$ 個迴圈，每個迴圈各保留自己的前綴 KV cache。所有變體都支援；MoLT-R 只能用這個（同位置來源要求依序執行）。
- **MoL decoding**：從空快取逐 token 處理，連提示也逐 token；每個位置一次遍歷，從 $e(x_t)$ 開始讀已完成的前綴 memory KV 與目前迴圈 local KV，把新輸出投影成 memory KV 附加到快取。
- **MoL-Hybrid-$k$**：$k\in\{1,2\}$ 迴圈平行預填，以 $z^k$ 投影提示的 memory KV（U-MoLT 的 decoder KV 也來自最後一個預填迴圈），之後每步一次遍歷：$z^{\mathrm{hyb}}_t=F_t(x_t,[z^k_{<P},z^{\mathrm{hyb}}_{P:t-1}]),\ t\ge P$（Eq. 10）。提示狀態固定在 $z^k_{<P}$ 而不是 $z^\star_{<P}$，用「與空快取掃描完全等價」換取平行預填。**Cor. 2**：續寫位置 $m=t-P$ 的輸出等於「凍結提示、只更新續寫」的任何深度 $s\ge m+2$ 展開。Hybrid-1 預填最快、記憶來源與 2 迴圈訓練時相同（$z^1$），但提示停在單迴圈深度、$P-1$ 的第一個預測為迴圈 1 品質；Hybrid-2 在 $P-1$ 與固定 2 迴圈預測相同並保留 2 迴圈提示深度。

成本（$L$ 層、$N$ 迴圈；U-MoLT 解碼器省略後，Table 12、Table 9）：

| 架構／排程 | 全提示預填區塊 | 每步解碼區塊 | 持久 KV（相對非迴圈 $L$ 層） |
| --- | --- | --- | --- |
| Loop Model、MoLT-R、MoLT-KV 固定 $N$ | $NL$ | $NL$ | $N\times$ |
| MoLT-KV MoL／MoL-Hybrid-$k$ | 循序 $P\times L$／平行 $kL$ | $L$ | $1\times$ |
| U-MoLT 固定 $N$ | $NL_E$（+ $P-1$ 處 $L_D$ 個單位置區塊） | $NL_E+L_D$ | $(NL_E+L_D)/L$ |
| U-MoLT MoL／MoL-Hybrid-$k$ | 循序 $P\times L_E$／平行 $kL_E$（+ $L_D$ 單位置） | $L_E+L_D$ | $1\times$ |

KV 量（Eq. 11）：$C_{N\text{loop}}=2TH_{kv}h(NL_E+L_D)$，$C_{\mathrm{MoL}}=2TH_{kv}h(L_E+L_D)$；MoLT-KV 以 $L$ 取代 $L_E$ 並去掉 $L_D$。等分 U-MoLT 在固定 2 迴圈下持久 KV 為 $1.5\times$ 而不是 $2\times$；MoL 下為 $2TH_{kv}hL$，與非迴圈相同。深度注意力（Eq. 12）：full-history 時 $K_\ell=\ell+1$、$\sum K_\ell=L_E(L_E+1)/2$，只占序列注意力的 $O(L_E/T)$。S-size 實測（Table 7，4,096-token 提示 + 64 步）：解碼區塊從 MoLT-KV 24→12、U-MoLT 18→12；總時間 OLMo3 1.0006 s、Loop OLMo3 1.9743、MoLT-KV 固定 2 迴圈 1.9801、MoL 73.8402（逐 token 預填）、Hybrid-1 0.9895、Hybrid-2 1.0066；U-MoLT 固定 1.4675、MoL 47.1784、Hybrid-1 0.9895、Hybrid-2 0.9966。Hybrid 相對固定 2 迴圈：MoLT-KV 少 49.2–50.0%，U-MoLT 少 32.1–32.6%。品質（Table 6，與 Table 2 不同的 detached-gradient 檢查點；MoLT-KV 在 0,2,…,10 層做 memory 回饋、12 層皆有深度 KV；8 個窗、128-token 提示、每窗 896 個目標共 7,168；H20、batch 1）：ΔCE 介於 −0.0005 與 +0.0014，ΔPPL 介於 −0.012 與 +0.039；128-token、895 步時 Hybrid 總時間少 28.0–46.7%。

#### 步驟 10：規模實驗（Sec. 4.3、4.5；App. A；Table 4、5、8、10、11）

- 平均準確率（10 任務，Table 4）：700M OLMo3 56.6、MoLT-R 59.2、U-MoLT 59.1；1.5B 61.2→62.6；3B MoE 60.1→62.2（+2.5、+1.4、+2.1 個百分點）。平均 PPL（10 領域，Table 5）：700M 15.64→14.84（MoLT-R）／14.86（U-MoLT）；1.5B 13.86→13.15；3B MoE 13.99→13.24（−0.75），每個領域都改善。
- token 效率（App. A、Table 10–11；與 Table 5 不同的資料切分、11 領域含 Dolma Wiki）：U-MoLT 在 232.8B token 達到 OLMo3 400B 的平均驗證 CE（1.7×、少 41.8%），各領域 1.4–2.1×；400B 時平均 CE 2.598→2.553（幾何平均 PPL −4.40%）。成本：參數 700.53M→711.02M（+1.50%）；38 層 → 19+19 層 2 迴圈；區塊執行（訓練／評估）38/38 → 76/57；理論訓練 FLOPs $2.446\times10^6$→$4.918\times10^6$ PFLOPs（2.01×）；牆鐘 110.1→219.2 h（1.99×）；峰值記憶體 43.6→58.4 GiB（1.34×）。作者明寫：U-MoLT 在 198.9B token 時用完基準的總 FLOPs，位於 400B cosine 排程中段，嚴格的等計算比較需要另一個在該預算完成衰減的實驗。〔本頁推導〕達到基準最終 CE 所需計算 ≈ $\frac{232.8}{400}\times2.01\approx1.17$ 倍基準總 FLOPs；「token 效率 > 每 token FLOPs 比」才代表同 CE 下更省計算。
- Qwen3.5-0.8B-Base 持續預訓練（Sec. 4.5、Table 8）：24 層（18 GDN + 6 full attention）切成 12+12；編碼器的 3 個 full-attention 層當 MoLA 回饋層，9 個 GDN 層在迴圈間重設狀態。CT1（解碼器 GDN 記憶來自各層自己的輸入）平均 CE 2.496→2.480，CT2（來自編碼器輸出）2.483；CT1 達到基準終點需 66.3–78.3B token（1.28–1.51×，平均 1.4×）；參數 752.39M→755.54M（+0.42%）。

#### 步驟 11：實作細節與常見錯誤（頁面 S10 照列）

1. memory KV 的遮罩必須排除對角線 $j=t$；含 $j=t$ 會重新引入同位置依賴，MoL decoding 不再等價（Sec. 3.1、B.1）。
2. $D_{\mathrm{cur}}$ 必須含 own KV：否則 $t=0$ 的 KV 集合為空，且 Table 2 (7) 比單迴圈還差。
3. 深度 key 重用寫入者的 Norm 與 RoPE，讀者不再正規化（Sec. 3.2）。
4. memory KV 由 $z^{r-1}$（正規化後）以獨立參數投影；U-MoLT 解碼器的殘差起點是未正規化的 $X^{r,L_E}$，KV 來自正規化的 $z^r$（Eq. 4、6）。
5. 讀前一迴圈同位置 local KV（MoLT-R，或 KV 形式的 X loop 消融）就失去 MoL decoding（Sec. 4.2）。
6. U-MoLT 訓練時每個受監督的迴圈都跑解碼器與預測頭；推論才省略（Sec. 3.4、Prop. 2）。
7. sparse 放置時，非回饋層保留一份目前迴圈序列 KV cache 取代 memory KV cache；MoL-Hybrid 凍結並重用最後一個預填迴圈的提示序列 KV（Sec. 4.4、B.1）。
8. 純 MoL decoding 逐 token 處理提示，長提示時預填極慢（4,096 token：MoLT-KV 72.8810 s）；實務用 MoL-Hybrid（Table 7）。
9. token 效率不等於計算效率（步驟 10）。
10. Qwen CT2 的 GDN 有長度 4 的因果卷積，9 層累積成 28-token 的尾窗，仍保留短程跨位置解碼器依賴，不能做精確的單位置預填省略（Sec. 4.5）。

#### 步驟 12：如何選擇與限制（Sec. 5，Table 9）

MoLT-R：表達力優先、零額外參數，需固定 $N$ 迴圈解碼與 $N$ 份 KV；作者的初步觀察是有效深度越大，相對 residual 的增益越大。MoLT-KV：plain 堆疊的解碼效率，MoL-Hybrid 下 $kL$ 預填、$L$ 解碼、$1\times$ KV；Hybrid-2 仍要 $2L$ 全提示預填，適合生成為主的工作負載。U-MoLT：作者對一般純注意力語言模型的預設選擇；等分時 MoL-Hybrid-2 在全提示預填區塊深度、二次預填注意力、解碼遍歷、持久 KV 四項都與非迴圈 $L$ 層相同。限制：規模只到 700M／1.5B dense 與 3B MoE；更大規模、參數與迴圈計算如何分配仍未知。延伸：Encoder–Neck–Decoder（「giraffe」）三段式，初步實驗中迴圈中段最好，留待未來。

---

## 2. 學習目標（驗收測試）

每章結尾以 `<details>` 呈現該章檢查題（題目與參考答案照搬）。**參考答案必須寫在指定章節的正文段落中**，不能只出現在元件、表格、圖或答案框裡（建構後以 `extract_page_text.py` 自檢）。

| # | 學習目標 | 檢查題 | 參考答案 | 章節 |
| --- | --- | --- | --- | --- |
| LO1 | 區分兩種回饋介面 | loop residual 與 loop KV 各把什麼傳給下一個迴圈？ | loop residual：上一迴圈正規化輸出 $z^{r-1}_t$ 當作下一迴圈層 0 的輸入（MoLT-R 另保留各層 local KV 供讀取）；loop KV：每個迴圈從 $e(x_t)$ 重新開始，只經由從 $z^{r-1}$ 投影、位於 $j<t$ 的 memory KV 傳遞（Eq. 1–2） | S2 |
| LO2 | 說出 loop residual 的兩個瓶頸 | 作者認為 loop residual 限制了什麼？為什麼？ | 表達力：反覆壓縮進單一殘差流造成資訊稀釋與表示退化；效率：每個 token 依賴自己上一迴圈的輸出，推論必須依序跑每個迴圈（Sec. 1） | S1 |
| LO3 | 說明 MoLA 如何結合來源 | 序列 KV 與深度 KV 如何結合？有沒有迴圈閘門？為什麼要 QK 正規化？ | 串接後用同一個 softmax，$s(q,k)=h^{-1/2}q^\top k$（Eq. 5），沒有獨立學習的閘門；共用 softmax 使兩類來源的相對 logit 尺度影響權重，所以每個 head 做 affine RMS QK 正規化再套 RoPE；深度 key 重用寫入者的正規化與旋轉 | S3 |
| LO4 | 讀出可見來源 | Fig. 3 的查詢（層 $\ell=2$、位置 $t=3$、$r>1$、$L=4$）在 MoLT-R 與 MoLT-KV（full-history）各讀幾個 KV？哪些？ | MoLT-R 10 個：目前迴圈第 2 層 $j\le3$ 共 4、目前迴圈第 0–1 層在 $t$ 共 2、前一迴圈 4 層在 $t$ 共 4；MoLT-KV 6 個：$z^{r-1}$ 投影的 memory KV $j<3$ 共 3、目前迴圈第 0–2 層在 $t$（含 own）共 3 | S3 |
| LO5 | 解釋 own KV 的必要性 | MoLT-KV 為什麼要在深度來源中包含 own KV？證據是什麼？ | 嚴格前綴排除了位置 $t$，own KV 補上目前 token 的輸入，並讓 $t=0$ 時 KV 集合非空；Table 2 無深度的 (7) CE 3.322 比單迴圈 3.318 還差，加 own KV 的 (9) 為 3.308 | S4 |
| LO6 | 說明嚴格三角遞迴與穩定化 | 為什麼 loop KV 能單次遍歷解碼？穩定界是多少？ | 嵌入重啟 + 嚴格前綴使 $z^r_t=F_t(x_t,z^{r-1}_{<t})$（Eq. 9）；從任何 $z^1$ 出發，位置 $t$ 在 $r\ge t+2$ 等於唯一穩定解 $z^\star_t$，不需收縮假設（Prop. 1）；依 token 順序各評估一次 $F_t$ 即得 $z^\star$，等於深度 $r\ge t+2$ 的展開（Cor. 1） | S5 |
| LO7 | 說明單次遍歷不等於單迴圈深度 | MoL 解碼下從位置 $j$ 到 $t$ 的最長因果路徑多深？等分 U-MoLT 固定 2 迴圈呢？ | MoLT-KV $(t-j+1)L$、U-MoLT $(t-j+1)L_E+L_D$，至少等於固定 2 迴圈深度；等分 U-MoLT 固定 2 迴圈為 $3L/2$，非迴圈 $L$ 層最多 $L$（Sec. B.1） | S5 |
| LO8 | 描述 loop forcing 與跨迴圈對齊 | loop forcing 如何平行訓練？2 迴圈訓練與 MoL 解碼的記憶來源有何不同？作者用哪三個設計對齊？ | 每個迴圈權重為正的 Eq. 8；回饋迴圈以前一迴圈的嚴格前綴 memory KV 在所有位置平行計算，$T$ 個循序步驟化為 $N$ 次平行計算；訓練時記憶來自 $z^1$，解碼時來自自己的輸出；對齊靠共享讀出的逐迴圈監督、嵌入重啟、輸出與 QK 正規化（Sec. 3.4、B.2）。Table 3：1:1→1:4 迴圈 2 CE 3.279→3.272、迴圈 1 3.306→3.322 | S6 |
| LO9 | 說明 U-MoLT 的結構與證據 | U-MoLT 解碼器讀什麼？為什麼可以省略部分解碼器計算？哪種 decoder KV 最好？ | 從未正規化的 $X^{r,L_E}$ 出發，因果 cross-attention 讀由 $z^r$ 逐層獨立投影的 decoder KV（$j\le t$，Eq. 6）；解碼器不回饋、不讀其他位置的解碼器狀態，所以未被要求的迴圈與位置可省略而不改變預測（Prop. 2）；re-proj. < shared < self，re-proj. 比 self 低 0.014–0.021 CE（Table 2） | S7 |
| LO10 | 計算推論成本 | S-size（$L=12$、等分 6+6）固定 2 迴圈與 MoL 的每步解碼區塊數？U-MoLT 固定 2 迴圈的持久 KV？ | MoLT-KV 24→12、U-MoLT 18→12（Table 7 段落）；U-MoLT 固定 2 迴圈 $(2L_E+L_D)/L=1.5\times$，MoL 為 $1\times$（Eq. 11）；U-MoLT MoL-Hybrid-2 總時間 996.6 ms 對 OLMo3 1,000.6 ms | S8 |
| LO11 | 區分 MoL 與 MoL-Hybrid | 純 MoL 與 MoL-Hybrid-$k$ 差在哪？各自的代價？ | 純 MoL 從空快取逐 token 處理提示（4,096 token 時 MoLT-KV 總時間 73.8402 s），結果等於穩定解；Hybrid-$k$ 以 $k$ 迴圈平行預填，之後每步一次遍歷，提示固定在 $z^k_{<P}$，續寫位置等於凍結提示的深度 $s\ge m+2$ 展開（Cor. 2）；Hybrid-1 最快，Hybrid-2 在 $P-1$ 與固定 2 迴圈相同、PPL 較低 | S8 |
| LO12 | 讀出規模結果並區分 token 與計算效率 | 700M 的「1.7×」指什麼？計算量呢？3B MoE 的改善？ | U-MoLT 在 232.8B token 達到 OLMo3 400B token 的平均驗證 CE；每 token 理論訓練 FLOPs 為 2.01×，所以達到同 CE 約需 1.17 倍基準總 FLOPs〔本頁推導〕，等計算點 198.9B 位於排程中段，論文不下結論；3B MoE 平均準確率 60.1→62.2（+2.1）、平均 PPL 13.99→13.24（−0.75） | S9 |

---

## 3. 頁面大綱

單欄閱讀（680–720px），圖版加寬到 1080px；章節編號 `01 · …`；標題用陳述句。視覺記號：「迴圈 × 層 × 位置」格線（Fig. 3 的版式：欄 = 位置、列 = 層、上下兩塊 = 目前迴圈／前一迴圈），在 hero、S1 靜態圖、C1、C2 重複出現。

| # | id | 標題 | 內容（依序；先定義符號再使用） | 長度 |
| --- | --- | --- | --- | --- |
| S0 | `top` | Hero：〈Mixture-of-Loops Transformer：迴圈之間傳遞 KV〉 | 副標：「這篇論文讓迴圈 Transformer 在迴圈之間傳遞鍵與值，使每個新 token 解碼時只需走一次共享層堆疊。」三張事實卡（見下）。連結：arXiv、`../index.html#paper-611`、`molt-lineage-overview.html` | 1 螢幕 |
| S1 | `loops` | 01 · 迴圈 Transformer 重複使用同一組層 | 給初學者：因果注意力與 KV cache（解碼時每層保留前綴的 K、V，新 token 只算自己一列）；迴圈 = 同一組 $L$ 層執行 $N$ 次；loop residual；**LO2 答案**（兩個瓶頸）。靜態 SVG：2 迴圈展開圖（同色＝共享參數，箭頭標 $z^{r-1}_t\to X^{r,0}_t$）。符號表（可收合）。延伸：`molt-weight-sharing-origins.html`、`molt-looped-lm-scaling.html` | 450–550 字 + SVG |
| S2 | `feedback` | 02 · 兩種回饋介面：loop residual 與 loop KV | 先寫 $\mathrm{MoLA}_\ell(X,S,D)$ 的介面（查詢由 $X$ 投影、讀 $S\sqcup D$，細節下一節）；Eq. 1（MoLT-R）、Eq. 2 與 Eq. 4（MoLT-KV）；嵌入重啟與嚴格前綴；第 1 迴圈的例外；**LO1 答案** | 450–550 字 |
| S3 | `mola` | 03 · MoLA 用一個 softmax 同時讀序列與深度來源 | Eq. 3、Eq. 5；writer／reader；QK 正規化與 RoPE、〔本頁推導〕深度 logit 不受 RoPE 影響；**LO3 答案**；C1；C1 之後一段正文寫出 **LO4 的計數與組成**。延伸：`molt-attention-across-depth.html`、`molt-mola-and-loop-kv.html` | 450–550 字 + C1 |
| S4 | `ablation` | 04 · 消融：own KV 讓嚴格前綴記憶可用 | Table 2 摘錄（1.4 步驟 5 的表）；dense／sparse；**LO5 答案**；X loop 失去 MoL；memory 投影的參數 | 350–450 字 + 表 |
| S5 | `recurrence` | 05 · 嚴格三角遞迴讓每個 token 只需一次遍歷 | Eq. 9；Prop. 1 與證明（四句）；Cor. 1；〔本頁推導〕模型自己的第 1 迴圈使界變成 $t+1$；**LO6 答案**；C2；路徑深度與 **LO7 答案**；與 Loop Model 對照（沒有有限步穩定）。延伸：`molt-prefix-feedback-memory.html` | 550–650 字 + C2 |
| S6 | `forcing` | 06 · loop forcing 平行訓練跨 token 的遞迴 | Eq. 8；teacher forcing 類比；開放／截斷梯度；Table 3；exposure-bias 式落差與三個對齊設計；只監督一步回饋；**LO8 答案** | 400–500 字 |
| S7 | `umolt` | 07 · U-MoLT 把記憶建構與預測讀出分開 | Eq. 6、Eq. 7；$Y^{r,0}=X^{r,L_E}$ 與 $z^r$ 的差別；Prop. 2；self／shared／re-proj.；作者的解耦解釋（標「作者認為」）；**LO9 答案**；靜態 SVG：U 形示意（左下行編碼器、右上行解碼器、$z^r$ 往右進解碼器、往下一迴圈進記憶）。延伸：`molt-kv-sharing-across-layers.html` | 450–550 字 + SVG |
| S8 | `decoding` | 08 · 三種解碼排程與推論成本 | 固定迴圈／MoL／MoL-Hybrid（Eq. 10、Cor. 2）；**LO11 答案**；成本表與 Eq. 11；C3；C3 之後正文寫出 **LO10 答案**；Table 7 摘錄（4,096 欄：預填、解碼、總時間，11 列）與 Table 6 的 ΔCE 範圍。延伸：`molt-looped-decoding-cost.html` | 500–600 字 + C3 + 表 |
| S9 | `results` | 09 · 規模實驗：品質、token 效率與計算量 | Table 4／5 平均值摘錄（6 列）；App. A 的 1.7× 與 Table 11 成本；C4；正文寫出 **LO12 答案**；Qwen 持續預訓練（Table 8 平均列）。延伸：`molt-looped-lm-scaling.html` | 450–550 字 + C4 |
| S10 | `impl` | 10 · 實作細節與常見錯誤 | 1.4 步驟 11 的 10 條 + S-size／700M 設定小表（1.4 步驟 5、10） | 350–450 字 |
| S11 | `history` | 11 · 研究脈絡 | 時間線（6.5）+ 一段文字：權重共享（Universal Transformers、ALBERT、DEQ）→ 迴圈語言模型規模化 → 前綴回饋記憶（Transformer-XL、Feedback Transformer）→ 跨層 KV 共享（CLA、YOCO、Universal YOCO）→ 深度注意力（MoDA）→ 解碼成本（PLT）→ 本文 | 時間線 + 120 字 |
| S12 | `next` | 12 · 如何選擇變體、限制與延伸閱讀 | Table 9 三列摘要；限制；giraffe；筆記清單（6.5 閱讀順序） | 250 字 + 連結 |

Hero 事實卡（不用未定義術語）：
1. 「迴圈 Transformer 把同一組層重複執行。這篇論文讓迴圈之間傳遞每一層算出的鍵與值（KV），而不只傳遞上一迴圈的輸出向量。」
2. 「MoLT-KV 與 U-MoLT 的每個迴圈都從 token 嵌入重新開始，而且只讀前一迴圈在較早位置的記憶。因此生成時每個新 token 只需執行一次共享層堆疊。」
3. 「700M 模型用 232.8B token 達到基準 400B token 的驗證損失，但每個 token 的訓練計算量是 2.01 倍。約 1.1 億參數的小模型處理 4,096-token 提示再生成 64 個 token，總時間 996.6 ms，基準 1,000.6 ms。」

Hero 圖：一張縮小的 C1 靜態格線（MoLT-KV、$\ell=2,t=3$），標出 Q、×（被排除的對角線）、memory 列 $j<t$。

---

## 4. 互動元件規格

### 4.0 共用規則

- 所有元件在頁面上即時計算；不讀外部資料。數值顯示用 JetBrains Mono。
- 每個元件一個 `aria-live="polite"` 讀數區，沿用參考頁的 `announce(id, s)`（500ms debounce）；滑桿拖動中不宣告，`change` 或停止 500ms 後宣告一次。
- 所有分類以「形狀 + 文字標籤」區分，顏色只是第二層編碼。觸控：所有 hover 資訊都有點選替代（點格子選取、讀數固定在圖版讀數框，不用跟隨游標的 tooltip）。
- 鍵盤：格線圖 `tabindex=0`，方向鍵移動選取格；所有分段按鈕為 `role="radiogroup"`。

### C1 · 一個查詢看得到哪些 KV（S3；Fig. 3、Table 2）

- **教的概念**：四種設定在一個查詢位置讀到的 KV 來源；嚴格前綴與 own KV；哪些設定有同位置跨迴圈依賴、因而不支援 MoL decoding。
- **輸入**：變體分段 [Loop Model｜MoLT-R｜MoLT-KV｜U-MoLT 解碼器]，預設 MoLT-KV；深度來源分段 [無｜本層（cur. layer）｜跨層（X layer）｜跨迴圈（X loop）]：Loop Model 只能「無」（其他停用），MoLT-R 只能「跨層／跨迴圈」（預設跨迴圈），MoLT-KV 四者皆可（預設跨層），U-MoLT 解碼器時此控制項改標「編碼器深度來源」且只能「本層／跨層／跨迴圈」（預設跨層）；切換變體時若目前值不允許，改成該變體預設。迴圈分段 [$r=1$｜$r>1$]，預設 $r>1$。查詢層 $\ell$ 滑桿 0–3（預設 2）、查詢位置 $t$ 滑桿 0–5（預設 3）；點目前迴圈面板的格子也可設定查詢。固定 $L=4$、$T=6$（與 Fig. 3 相同）。
- **計算**（`visible(variant, depth, r1, l, t)`，與 `check.py` 相同）：回傳 (面板, 列, 位置, 種類) 清單。
  - Loop Model：目前迴圈第 $\ell$ 層 $j\le t$（序列）。
  - MoLT-R：同上；跨層或跨迴圈加目前迴圈 $k<\ell$ 在 $t$（深度）；跨迴圈且 $r>1$ 再加前一迴圈 $k=0..3$ 在 $t$（前一迴圈深度）。
  - MoLT-KV：$r=1$ 時目前迴圈第 $\ell$ 層 $j<t$（序列）；$r>1$ 時前一迴圈的「$z^{r-1}$」列 $j<t$（memory）。深度：本層 = 目前迴圈第 $\ell$ 層在 $t$；跨層 = $k\le\ell$ 在 $t$；跨迴圈 = 跨層 + （$r>1$ 時）前一迴圈 $k=0..3$ 在 $t$。
  - U-MoLT 解碼器：目前迴圈「$z^r$」列 $j\le t$（decoder KV）。
  - 徽章（對 $r>1$ 判定，與 $r$ 開關無關）：同位置跨迴圈依賴 = Loop Model、MoLT-R，或深度為跨迴圈；支援 MoL 單次遍歷 = (MoLT-KV 或 U-MoLT) 且深度 ≠ 跨迴圈。
  - **空集合保護**：MoLT-KV、深度「無」、$r>1$、$t=0$ 時清單為空：讀數顯示「KV 集合為空，softmax 沒有定義；這是論文要求 own KV 的理由之一（Sec. B.1）」，不畫任何可見格。
- **顯示**：SVG（viewBox 寬 720），上塊「目前迴圈 $r$」、下塊「前一迴圈 $r-1$」，各 4 列（層 0–3，0 在下）× 6 欄（位置 0–5），每塊頂端多一列「$z$（迴圈輸出）」；$r=1$ 時下塊淡化並標「第 1 迴圈沒有前一迴圈」。標記形狀：查詢 = `--accent` 外框方塊內含「Q」；序列 KV = 實心方塊；目前迴圈深度 KV = 實心圓；前一迴圈深度 KV = 實心菱形；memory KV = 實心三角形；decoder KV = 空心圓環；不可見 = 小灰點；MoLT-KV／U-MoLT 編碼器在 $r>1$ 時於 $z^{r-1}$ 列的 $j=t$ 畫「×」（被排除的對角線）。Loop Model、MoLT-R 在 $r>1$ 時從下塊 $z^{r-1}_t$ 畫一條虛線箭頭到上塊層 0 位置 $t$，標「殘差回饋」。圖例列出六種形狀與名稱。
- **讀數**：「可讀 KV：共 N 個（序列 a、目前迴圈深度 b、前一迴圈深度 c、memory d、decoder e）」；兩個徽章（是／否，附圖示 ✓／✗ 與文字）；Table 2 對照列：Loop Model→(2) 3.299；MoLT-R 跨層 (3) 3.293／(4) 3.295、跨迴圈 (5) 3.284／(6) 3.286；MoLT-KV 無 (7) 3.322／(8) 3.310、本層 (9) 3.308／(10) 3.296、跨層 (11) 3.302／(12) 3.291、跨迴圈 (13) 3.297／(14) 3.286；U-MoLT（re-proj.）本層 (17) 3.282／(20) 3.282、跨層 (23) 3.279／(26) 3.279、跨迴圈 (29) 3.273／(32) 3.276。格式「Table 2 dense ○ / sparse ○（單迴圈基準 3.318）」。
- **讀者應觀察到**：(1) MoLT-R 的前一迴圈深度讀取全在位置 $t$（同位置依賴）；(2) MoLT-KV 的 memory 只在 $j<t$，位置 $t$ 的資訊只能從 own KV／目前迴圈深度 KV 進來；(3) 跨迴圈消融讓 MoLT-KV 失去 MoL 資格；(4) $t=0$、無深度時集合為空。
- **無障礙**：SVG `role="img"`，`aria-label` 由讀數字串組成；格子本身不是 focus 目標，鍵盤在 SVG 上用方向鍵改 $\ell$、$t$。

### C2 · 嚴格三角遞迴：穩定化的階梯（S5；Eq. 9–10、Prop. 1、Cor. 1–2）

- **教的概念**：loop KV 把迴圈變成 $z^r_t=F_t(x_t,z^{r-1}_{<t})$；格子 $(r,t)$ 在 $r\ge t+2$ 起精確等於 $z^\star_t$；MoL 每個 token 只評估一次 $F_t$ 就得到 $z^\star$；loop residual 沒有這個性質；MoL-Hybrid 在續寫上保留同樣的階梯但不等於 $z^\star$。
- **玩具模型**（頁面明寫「純量玩具，不是論文的模型；只保留嵌入重啟、嚴格前綴與 own KV 三個結構」，〔本頁推導〕）：純量嵌入 $e=[0.27,-0.12,0.09,0.36,-0.24,0.15,-0.33,0.06,0.21,-0.18]$（長度 10，取前 $T$ 個）；常數 $G=1.5$、$\beta=1$、$\lambda=1$。一次「遍歷」：
  $$\mathrm{step}(e_t,t,p,o)=\tanh\!\Big(e_t+G\cdot\frac{\sum_{j<t}\exp(e_tp_j-\lambda(t-1-j))\,p_j+\exp(e_to-\beta)\,o}{\sum_{j<t}\exp(e_tp_j-\lambda(t-1-j))+\exp(e_to-\beta)}\Big)$$
  查詢 $=e_t$，key＝value＝來源值，$-\lambda(t-1-j)$ 是代替 RoPE 的近期偏置，$-\beta$ 是 own KV 的 logit 偏移，tanh 代替正規化讓值有界。
  - loop KV：$F_t(e,z^{r-1})=\mathrm{step}(e_t,t,z^{r-1},e_t)$（記憶 $j<t$ + own KV $e_t$）。
  - 模型自己的第 1 迴圈：$z^1_t=\mathrm{step}(e_t,t,e,e_t)$（目前迴圈序列 $e_{j<t}$ + own）。
  - Loop Model（loop residual）$r>1$：$z^r_t=\tanh(z^{r-1}_t+G\cdot\mathrm{attn})$，查詢 $z^{r-1}_t$，來源 $z^{r-1}_{j<t}$（偏置 $-\lambda(t-1-j)$）與 $z^{r-1}_t$（偏置 $-\beta$）；第 1 迴圈同上。
  - MoL：`for t in 0..T-1: zs[t] = F_t(e, zs)`。
  - MoL-Hybrid-$k$：提示 $z^k_{<P}$ = 只對前 $P$ 個 token 跑模型第 1 迴圈再跑 $k-1$ 次 $F$；續寫依 Eq. 10 逐 token。對照展開：提示凍結、續寫初值 $\tilde z^1=0$，$\tilde z^s_t=F_t(e,[z^k_{<P},\tilde z^{s-1}_{P:}])$。
  - softmax 先減最大 logit。相等判定用 `===`：同一函式、同一輸入在同一 JS 引擎必得相同的 double；`check.py` 已確認 $T\le10$ 時穩定前的最小差距為 $9.8\times10^{-4}$（遠大於 $10^{-12}$），不會因捨入提早相等。
- **輸入**：架構分段 [loop KV（MoLT-KV）｜loop residual（Loop Model）]，預設 loop KV；$T$ 滑桿 3–10，預設 8；第 1 迴圈分段 [任意初值 $z^1=0$｜模型自己的第 1 迴圈]，預設任意初值（只在 loop KV、MoL 時顯示）；排程分段 [MoL（空快取）｜MoL-Hybrid-1｜MoL-Hybrid-2]，預設 MoL（只在 loop KV 顯示）；提示長度 $P$ 滑桿 1 至 $T-1$，預設 3（只在 Hybrid 顯示；$T$ 變小時夾到 $T-1$）；按鈕「MoL：算下一個位置」「全部」「重設」（逐步填入底部 $z^\star$ 列，每按一次評估一次 $F_t$）。
- **顯示**：格線 SVG，欄 = 位置 $t$，列 = 迴圈 $r=1..T+1$（Hybrid 時列 = 續寫展開 $s=1..T-P+1$，提示欄以斜線底紋標「凍結 $z^k$」並顯示數值）。每格顯示 3 位小數。格子填色依 $\log_{10}|z^r_t-z^\star_t|$ 分 5 級（$\ge10^{-1}$、$10^{-2}$、$10^{-3}$、$10^{-4}$、更小），等於 $z^\star$ 的格子改為白底 + 粗框 + 「✓」。loop KV 時畫虛線階梯界 $r=t+2$（模型第 1 迴圈時 $r=t+1$；Hybrid 時 $s=m+2$），標「Prop. 1 的界」（或「Cor. 2 的界」）。底部兩列：「$z^\star$（MoL，逐 token 各一次）」與（Hybrid 時）「$z^{\mathrm{hyb}}$（Eq. 10）」。loop residual 時格子改顯示 $|z^r_t-z^{r-1}_t|$（列 $r=2..T+1$），不畫階梯與 $z^\star$ 列，標「沒有 $z^\star$：每一格都依賴自己上一迴圈」。
- **讀數**：選取格 $(r,t)$：$z^r_t$、$z^\star_t$、差距（科學記號 2 位）、「等於 $z^\star$：是／否」；計數：「MoL：$T$ 次 $F$ 評估；展開到 $r=T+1$：第 1 迴圈之後 $T$ 個迴圈 × $T$ 個位置 $=T^2$ 次」；loop residual：「各迴圈最大 $|z^r-z^{r-1}|$」一列；Hybrid：「$\max_t|z^{\mathrm{hyb}}_t-z^\star_t|$」並附一行「玩具沒有經過 loop forcing 訓練，$z^1$、$z^2$ 沒有對齊，所以差距大；論文訓練後 ΔCE 在 −0.0005 到 +0.0014（Table 6）」。
- **讀者應觀察到**：(1) 任意初值時第一個 ✓ 出現在 $r=t+2$，每往右一格晚一個迴圈；(2) 改用模型第 1 迴圈，整條階梯提早一列；(3) $z^\star$ 列逐 token 填入的值與 $r\ge t+2$ 的格子相同；(4) loop residual 到 $r=T+1$ 時各迴圈最大差距仍不為 0（$T=8$：$1.2\times10^{-4}$；$T=10$：0.87），沒有在有限步精確停止；頁面不解讀玩具 loop residual 的其他行為（繼續迴圈時所有位置趨向同一值 0.986，是這個未訓練玩具的性質）；(5) 預設 $P=3$ 時 Hybrid-2 比 Hybrid-1 更接近 $z^\star$（max 差 0.20 對 0.49），但兩者都不等於 $z^\star$，續寫的階梯仍是 $s=m+2$。

### C3 · 推論成本計算器（S8；Table 9、12，Eq. 11，Table 7）

- **教的概念**：固定迴圈、MoL、MoL-Hybrid 在預填區塊、每步解碼區塊、持久 KV、前文路徑深度上的差別；U-MoLT 的解碼器省略；區塊數能預測實測解碼時間比。
- **輸入**：預設組分段 [S-size（$L=12$，6+6）｜700M（$L=38$，19+19）｜自訂]；自訂時 $L$ 滑桿 4–48（步長 2）、$L_E$ 滑桿 1 至 $L-1$（$L$ 改變時重設為 $\lfloor L/2\rfloor$）；$N$ 分段 2／3／4（預設 2）；預填迴圈數 $k$ 分段 1／2（預設 2）；提示長度 $P$ 分段 128／4,096（預設 4,096）；位置距離 $\Delta=t-j$ 滑桿 1–16（預設 1）。
- **計算**（`costs(L, LE, N, k, P, dlt)`，$L_D=L-L_E$）：9 列 =（名稱、預填、每步解碼區塊、KV 倍數、路徑深度）：OLMo3 非迴圈（$L$、$L$、1、$L$）；Loop Model／MoLT-R／MoLT-KV 固定 $N$（$NL$、$NL$、$N$、$NL$）；MoLT-KV MoL（「$P\times L$ 循序」、$L$、1、$(\Delta+1)L$）；MoLT-KV Hybrid-$k$（$kL$、$L$、1、$(\Delta+1)L$）；U-MoLT 固定 $N$（「$NL_E$ + $P-1$ 處 $L_D$」、$NL_E+L_D$、$(NL_E+L_D)/L$、$NL_E+L_D$）；U-MoLT MoL（「$P\times L_E$ 循序 + $L_D$」、$L_E+L_D$、1、$(\Delta+1)L_E+L_D$）；U-MoLT Hybrid-$k$（「$kL_E$ + $L_D$」、$L_E+L_D$、1、$(\Delta+1)L_E+L_D$）。Loop Model／MoLT-R 固定 $N$ 的路徑深度 $NL$ 標〔本頁推導〕（論文只寫 MoLT-KV 的 $2L$）。實測欄只在 $L=12,L_E=6,N=2$ 時顯示：「實測解碼時間比 = Table 7 該列解碼時間 ÷ OLMo3 解碼時間」，$P$ 選哪欄就用哪欄；Hybrid 列依 $k$ 取 Hybrid-1 或 Hybrid-2。Table 7 解碼欄（秒）：128：OLMo3 0.9776、Loop OLMo3 1.9617、MoLT-R 1.8707、MoLT-KV 固定 1.8290／MoL 0.9370／H1 0.9542／H2 0.9650、U-MoLT 固定 1.4291／MoL 0.9509／H1 0.9674／H2 0.9675；4,096：0.9825、1.9396、1.9412、1.9439／0.9592／0.9702／0.9688、1.4430／0.9633／0.9712／0.9701。
- **數值保護**：$L_E$ 夾在 $[1,L-1]$；循序預填的大數用 `toLocaleString('zh-TW')`；KV 倍數顯示 3 位小數。
- **顯示**：表格（`<caption>`、列標頭為架構／排程）+ 水平條圖「每步解碼區塊」（條內文字標數值，KV 倍數以條右側文字「KV ×1.500」表示；非迴圈基準畫垂直參考虛線並標「非迴圈 $L$」）。
- **讀者應觀察到**：(1) S-size：MoLT-KV 24→12、U-MoLT 18→12；(2) U-MoLT 固定 2 迴圈 KV ×1.5；(3) 所有 MoL／Hybrid 列解碼區塊 = $L$、KV ×1；(4) 實測比與區塊比相差在 3% 以內（4,096 欄）〔本頁推導的比較〕；(5) 700M 預設下 U-MoLT 固定 2 迴圈每步 57 區塊（= Table 11 評估時的 57）；(6) $\Delta$ 增加時只有 MoL 列的路徑深度增加。

### C4 · token 效率與計算效率（S9；Table 10、11）

- **教的概念**：「用較少 token 達到同一損失」與「用較少計算達到同一損失」是不同的量；兩者的換算是每 token FLOPs 比 $\rho$；損益平衡點是 token 加速比 $=\rho$。
- **資料**（Table 10 的 Match tokens，B）：C4 240.4、Books 277.1、Common Crawl 242.6、peS2o 239.2、Reddit 240.0、Stack 249.9、Wiki 250.5、ICE 187.9、M2D2-S2ORC 217.1、Pile 236.5、WikiText-103 201.6、平均 232.8。
- **輸入**：$\rho$ 滑桿 1.00–2.50（步長 0.01），預設 $4.918/2.446=2.0106$（按鈕「Table 11 值」重設為此精確值）；領域選擇（點條、或鍵盤在 radiogroup 中選），預設「平均」。
- **計算**〔本頁推導〕：token 加速比 $=400/M$；達到基準最終 CE 所需計算（相對基準 400B 總 FLOPs）$=M\rho/400$；損益平衡 $\rho=400/M$；等計算 token 點 $=400/\rho$（B）。訓練 FLOPs 與 token 數成正比（每 token 固定）。
- **顯示**：12 條水平條（計算比），垂直參考線 1.0 標「基準總計算」；計算比 < 1 的條加斜線底紋並在條尾寫「較省」；每條另畫一個菱形標記在 $M/400$（token 比）。讀數：選定領域的 $M$、token 加速比、計算比、損益平衡 $\rho$；全域：等計算 token 點。固定顯示一行注意事項：「Match tokens 落在 400B cosine 排程中段；論文指出嚴格的等計算比較需要另一個在 198.9B 完成衰減的實驗（App. A.1），這裡的計算比只是依本次訓練曲線的換算。」
- **讀者應觀察到**：預設 $\rho$ 下只有 ICE（0.944）低於 1，WikiText-103 1.013 接近 1，平均 1.170；$\rho=1.5$ 時除 Books（1.039）外都低於 1；損益平衡 $\rho$ 等於該領域的 token 加速比。

---

## 5. 驗收數值表（`verify/check.py`，與頁面相同演算法；`verify/out.txt` 為完整輸出）

**論文算術**（頁面正文數字的來源檢查，容許 ±0.001）：$400/232.8=1.7182$；$4.918/2.446=2.0106$；$232.8/400\times2.0106=1.1702$；$400/2.0106=198.94$（論文 198.9）；Table 6 時間減少 46.73%、46.52%、31.49%、27.99%；Table 7（4,096）減少 50.03%、49.16%、32.57%、32.09%；推定 $H_{kv}h=192.06\approx192$；Qwen 參數 +0.42%。

**C1**（$L=4,T=6$，$r>1$；欄為 $(\ell,t)=(2,3)$、$(0,0)$、$(3,5)$ 的可讀 KV 數；最後兩欄為徽章；精確相等）：

| 設定 | (2,3) | (0,0) | (3,5) | $r=1$ 時 (2,3) | 同位置依賴 | MoL |
| --- | --- | --- | --- | --- | --- | --- |
| Loop Model | 4 | 1 | 6 | 4 | 是 | 否 |
| MoLT-R 跨層 | 6 | 1 | 9 | 6 | 是 | 否 |
| MoLT-R 跨迴圈 | 10 | 5 | 13 | 6 | 是 | 否 |
| MoLT-KV 無 | 3 | 0（空集合訊息） | 5 | 3 | 否 | 是 |
| MoLT-KV 本層 | 4 | 1 | 6 | 4 | 否 | 是 |
| MoLT-KV 跨層 | 6 | 1 | 9 | 6 | 否 | 是 |
| MoLT-KV 跨迴圈 | 10 | 5 | 13 | 6 | 是 | 否 |
| U-MoLT 解碼器（編碼器跨層／跨迴圈） | 4 | 1 | 6 | 4 | 否／是 | 是／否 |

**C2**（$T=8$；值容許 ±0.001，穩定列為精確整數）：
- $z^\star$ = 0.588, 0.429, 0.592, 0.813, 0.465, 0.707, 0.277, 0.527。
- 任意初值：各位置第一個 ✓ 的迴圈 = 2, 3, 4, 5, 6, 7, 8, 9；$z^2$ = 0.588, −0.167, 0.118, 0.444, −0.302, 0.191, −0.407, 0.077；$z^3$ = 0.588, 0.429, 0.171, 0.536, 0.047, 0.120, −0.333, −0.186。
- 模型第 1 迴圈：第一個 ✓ = 1, 2, …, 8；$z^1$ = 0.588, 0.122, 0.104, 0.497, −0.025, 0.131, −0.347, −0.139。
- Loop Model：$z^r_3$（$r=1..9$）= 0.497, 0.693, 0.914, 0.980, 0.985, 0.986, 0.986, 0.986, 0.986；各迴圈最大 $|z^r-z^{r-1}|$（$r=2..9$）= 0.56, 0.48, 0.74, 0.67, 0.70, 0.081, 0.0033, 0.00012（容許相對 1%）。
- Hybrid（$P=3$）：$k=1$ 續寫 $z^{\mathrm{hyb}}_{3..7}$ = 0.579, 0.168, 0.476, 0.008, 0.258，$\max|z^{\mathrm{hyb}}-z^\star|=0.49$；$k=2$ = 0.750, 0.385, 0.652, 0.211, 0.467，max 差 0.20；兩者續寫第一個 ✓ 的 $s$ = 2, 3, 4, 5, 6。
- $T=10$：任意初值第一個 ✓ = 2…11；$z^\star_{8,9}$ = 0.701, 0.458；Loop Model 在 $r=11$ 的最大 $|z^r-z^{r-1}|=0.87$。
- 全部 $T\in[3,10]$、兩種初值與所有 $(P,k)$ 的 Hybrid 展開中，未穩定格與目標的最小差距 $=9.83\times10^{-4}$。

**C3**（精確整數；實測比容許 ±0.001）：

| 列（S-size，$N=2$，$k=2$，$P=4096$，$\Delta=1$） | 預填 | 解碼 | KV | 路徑 | 實測比 |
| --- | --- | --- | --- | --- | --- |
| OLMo3 | 12 | 12 | 1.000 | 12 | 1.000 |
| Loop Model／MoLT-R／MoLT-KV 固定 | 24 | 24 | 2.000 | 24 | 1.974／1.976／1.979 |
| MoLT-KV MoL | 4,096×12 循序 | 12 | 1.000 | 24 | 0.976 |
| MoLT-KV Hybrid-2 | 24 | 12 | 1.000 | 24 | 0.986 |
| U-MoLT 固定 | 12 + 6 | 18 | 1.500 | 18 | 1.469 |
| U-MoLT MoL | 4,096×6 循序 + 6 | 12 | 1.000 | 18 | 0.980 |
| U-MoLT Hybrid-2 | 12 + 6 | 12 | 1.000 | 18 | 0.987 |

700M（$L=38$，19+19）：固定 2 迴圈解碼 76，U-MoLT 固定 57、KV 1.500；MoL 列 38。自訂 $L=12,L_E=6,N=3,k=1,P=128,\Delta=4$：固定 36、KV 3.000；U-MoLT 固定 24、KV 2.000；MoLT-KV MoL 路徑 60；U-MoLT MoL 路徑 36。

**C4**（容許 ±0.001）：$\rho=2.0106$ 時計算比：C4 1.208、Books 1.393、CC 1.219、peS2o 1.202、Reddit 1.206、Stack 1.256、Wiki 1.259、ICE 0.944、M2D2 1.091、Pile 1.189、WikiText-103 1.013、平均 1.170；token 加速比：1.664、1.444、1.649、1.672、1.667、1.601、1.597、2.129、1.842、1.691、1.984、1.718；等計算點 198.9B。$\rho=1.5$：平均 0.873、Books 1.039、ICE 0.705。

**selfTest**（`?test`）：C1 計數表全部；C2 $z^\star$ 與兩種初值的穩定列、Hybrid $s$ 階梯；C3 S-size 與 700M 的解碼區塊與 KV；C4 平均列與 ICE；結果一行 `selfTest: N passed, M failed`。

---

## 6. 實作計畫

### 6.1 沿用（不重做）

單一檔案 `tut/611/build/index.html`。從 `tutorials/prediction-targets-k-diff.html` 複製版面外殼：`<head>` 的 Google Fonts 與 KaTeX 0.16.9（cdnjs、`defer`、auto-render、`$…$`／`$$…$$`、載入失敗保留原文）、全部 CSS tokens（含深色模式與 `pm-theme`）、appbar、章節目錄（桌機 sticky 左欄／窄螢幕橫列）、`.plate`／`.plate-h`／`.plate-f`／`.ctl`／`.seg`／`.chip`／`.readout`／`.legend`／`.eq`+`.eq-n`／`.check` details／`.tscroll` 表格容器、`#pm-bar`、`el()`、`announce()`、`renderTimeline()`、`selfTest()` 骨架、`renderMath()`、reduced-motion 規則。版面外殼不改；新元件與整頁仍跑 `prompts/build.md` 第 3 項的 award-tier 視覺迴圈。

### 6.2 新增

- 圖表色：沿用參考頁的 `--c-par`、`--c-perp` 值，在本頁以別名 `--c-cur: var(--c-par)`（目前迴圈）、`--c-prev: var(--c-perp)`（前一迴圈、memory）使用；decoder KV 用 `--ink-2`；查詢與 $z^\star$ 用 `--accent`。C2 的 5 級差距底色以 `color-mix(in oklab, var(--accent) X%, var(--surface))`，X = 70／50／32／18／8，文字對比在兩種主題下 ≥ 4.5:1（實作時檢查，不足就把該級文字改為 `--ink`）。
- SVG 斜線底紋 `<pattern id="hatch">`（C2 凍結提示、C4「較省」）。
- 函式（各元件一個 init，只碰自己的容器）：`visible()`、`samePosDep()`、`molOk()`、`T2`（Table 2 對照表常數）、`initC1()`；`E`、`G/BETA/LAM`、`attn()`、`step()`、`F()`、`loop1()`、`resid()`、`mol()`、`unroll()`、`hybrid()`、`contUnroll()`、`initC2()`；`costs()`、`T7`（兩欄常數）、`initC3()`；`T10`、`initC4()`。全部與 `check.py` 同名同式。
- 靜態 SVG 兩張：S1 的 2 迴圈展開圖、S7 的 U-MoLT 示意。
- 連結：arXiv `https://arxiv.org/abs/2611.34923`；`../index.html#paper-611`；筆記 `<slug>.html`；程式碼 `https://github.com/hustvl/MoLT`。

### 6.3 數學排版

公式旁以 `.eq-n` 標論文編號。Eq. 1、Eq. 2 在 < 600px 時拆成兩行（初始化一行、層更新一行）。SVG 與讀數用 Unicode（「z*」「r ≥ t + 2」「×1.500」），不用 TeX。

### 6.4 引用與標籤

每個論文數字後註明出處；元件圖版底部一行「讀數由本頁依 Eq. ○ 即時計算」。〔本頁推導〕用參考頁的「本頁推導」pill，並附一行依據；「推定」用同樣樣式、文字為「推定」。本頁的〔本頁推導〕共 6 項：深度 logit 不受 RoPE 影響；模型自己的第 1 迴圈使界為 $t+1$；Loop Model／MoLT-R 固定 $N$ 的路徑深度 $NL$；C2 玩具模型；區塊比對實測比的比較；token 與計算效率的換算（1.17×、損益平衡）。推定 1 項：S-size $H_{kv}h\approx192$。區分「論文結果」「作者認為」「本頁推導」三種陳述。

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
- S12 延伸閱讀依總覽的 `related` 順序：`molt-lineage-overview`（總覽）、`molt-weight-sharing-origins`、`molt-looped-lm-scaling`、`molt-prefix-feedback-memory`、`molt-kv-sharing-across-layers`、`molt-attention-across-depth`、`molt-looped-decoding-cost`、`molt-mola-and-loop-kv`；站內既有：`weight-sharing-recursive-overview.html`、`looped-transformers-reasoning.html`、`recurrent-memory-segment-transformers.html`。

### 6.6 文案

繁體中文、台灣用語、字面學術語氣；不用反問句、比喻、宣傳形容詞。用詞固定：迴圈（loop）、遍歷（traversal）、回饋迴圈、嵌入重啟（embedding restart）、嚴格前綴（strict prefix）、序列 KV／深度 KV／memory KV／decoder KV、預填（prefill）、解碼步、持久 KV（persistent KV）、穩定解。專有名詞第一次出現附英文。

### 6.7 建置後自我檢查

`?test` 全數通過；`extract_page_text.py` 後逐條確認 12 個 LO 的參考答案出現在正文；截圖 390／768／1024／1440 + 深色 + 鍵盤 focus + reduced-motion；C1、C2 格線在 390px 寬時格子 ≥ 32px（C2 在 $T=10$ 時改為橫向捲動容器，不縮字）；award-tier 迴圈直到沒有可見改進。

---

## 7. 風險與未決事項

| # | 項目 | 說明 | 處理 |
| --- | --- | --- | --- |
| R1 | 〔本頁推導〕$r\ge t+1$ | 推論依據：Sec. 3.1「第 1 迴圈使用相同的 MoLA 更新，只以 $j<t$ 的目前迴圈序列 KV 取代 $S_{\mathrm{mem}}$」，$t=0$ 時兩者的序列來源皆空。若實作的第 1 迴圈有其他差異（例如迴圈嵌入），此推導不成立；論文寫明參數與迴圈索引無關。 | 頁面標本頁推導、寫出依據，並以 Prop. 1 的 $t+2$ 為主要結論；請審查者核對。 |
| R2 | C2 玩具與論文模型的差距 | 純量、單層、tanh 代替 RMSNorm、近期偏置代替 RoPE、未訓練。Hybrid 與 $z^\star$ 差距大（0.49、0.20），與論文訓練後 ΔCE 很小相反。 | 頁面明寫玩具只保留三個結構，並把差距解釋為「沒有 loop forcing 對齊」，引 Table 6 對照。 |
| R3 | 浮點相等 | C2 以 `===` 判定穩定；若 $T$ 上限提高，差距可能小於捨入誤差而提早相等。 | $T\le10$ 已驗證最小差距 $9.8\times10^{-4}$；不放寬上限。 |
| R4 | Table 6 與 Table 2 是不同檢查點 | Table 6 用 detached 梯度與特定 sparse 設定；Table 7 是另一個計時研究；Fig. 2b 的 9 個數值等於 Table 7 的 4,096 欄。 | S8 分別標出處，不混用。 |
| R5 | token 效率的資料切分 | App. A 的 1.7× 來自與 Table 5 不同的切分、11 領域；Table 5 為 10 領域 PPL。 | S9 分開寫，C4 只用 Table 10。 |
| R6 | 計算比的解讀 | C4 的換算假設每 token FLOPs 固定，且 Match tokens 位於排程中段；論文明確不下等計算結論。 | C4 固定顯示注意事項；LO12 答案寫「論文不下結論」。 |
| R7 | 路徑深度 $NL$（Loop Model、MoLT-R） | 論文只給 MoLT-KV 與 U-MoLT 的路徑深度。 | 標本頁推導；不寫進 LO。 |
| R8 | S-size head 數 | 論文未寫 S-size 的 $H_{kv}$、$h$；192 由 Table 2 參數差反推。 | 只在 S4 以「推定」一句帶過，不用於任何元件。 |
| R9 | 「1.7×」與「2.6／2.5 個百分點」的版本 | Sec. 1 寫 700M MoLT-R、U-MoLT 準確率 +2.6、+2.5；Table 4 為 59.2−56.6、59.1−56.6，一致。 | 照 Table 4。 |
| R10 | 符號撞名 | 深度來源 $D$ 與寬度 $D$；KV 的 $k$ 與預填迴圈數 $k$；論文原文即如此。 | 頁面寫「寬度 $D$」「預填迴圈數 $k$」。 |
| R11 | 筆記可能更新 | 建置前 notes 若增減，`TL_GROUP` 與延伸閱讀需同步。 | 建置時重讀 `notes/`；新 arXiv ID 歸「其他」並在建置回報列出。 |
| R12 | 相對連結 | 建置位置與上線位置不同，預覽時站內連結失效。 | 接受；預覽只檢查外部連結與頁內錨點。 |
