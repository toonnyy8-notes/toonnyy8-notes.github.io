# 設計文件：〈Branching Flows: Discrete, Continuous, and Manifold Flow Matching with Splits and Deletions〉互動教學

- 論文：Lukas Billera、Hedwig Nora Nordlinder（共同第一作者）、Jack Collier Ryder、Anton Oresten、Aron Stålmarck、Theodor Mosetti Björk、Ben Murrell（Karolinska Institutet），arXiv 2511.09465（v4，2026-06-14；內文日期 2025-11-12）。資料庫編號 No. 699。
- 原文：`699/src/paper.txt`。本文件中的「§n」「Eq. (n)」「App. X」「Fig. n」「Table n」「Lemma/Thm/Cor/Remark」皆指論文原文編號。論文只有 5 個編號方程式：Eq. (1) CBF 損失、Eq. (2) Poisson 型 Bregman、Eq. (3)–(5) OU 過程。
- 產出：`699/build/index.html`（單一 HTML）。上線位置 `tutorials/branching-flows.html`（slug `branching-flows`）；站內連結一律以上線位置撰寫。
- 驗算：`699/verify/core.js`（頁面數學核心，頁面逐字複製）與 `699/verify/check.js`（`node check.js` 印出第 5 節所有驗收值並自帶 assert；輸出存於 `verify/out.txt`，最後一行須為 `all asserts passed`）。
- 研究筆記：`699/notes/`（總覽 `bf-lineage-overview` + 5 篇主題筆記 + `timeline.json`）；另引用站內既有筆記 `flow-matching-velocity-target`、`psi-ctmc-discrete-diffusion-samplers`、`mdlm-masked-diffusion-objective`、`discrete-diffusion-foundations-d3pm`（皆已確認存在於 `scripts/notes_split/`）。
- 標記慣例：本設計自行推導、論文沒有寫出的結論標「〔本頁推導〕」；元件中為了示範而選的數值標「〔本頁設定〕」（例如一維玩具的 $x_1$ 值）。本頁**沒有**用論文數字反推校準的推定值；若建置時新增，必須標「推定」。

---

## 1. 介紹（步驟 6-1）

### 1.1 一段話總結

Diffusion 與 flow matching 在「狀態元素數事先固定」的領域（例如影像）表現良好，但分子的原子數、蛋白質的胺基酸數、序列長度事先未知時需要臨時解法。Branching Flows 在 Generator Matching（GM）框架中，讓狀態裡的元素沿著一片二元樹森林演化：元素在分叉處**原地複製**（split），在通往「待刪除」葉的分支上**被刪除**（deletion），兩種事件的速率由模型學習，所以模型在生成時自行決定元素個數（Abstract、§1）。訓練時以輔助變數 $Z=(X_1^{+ø},X_0,\mathcal T,A)$ 指定每個起點元素經由哪些分叉與刪除對應到資料元素（§3.1）；給定 $Z$，條件路徑以機率 1 從 $x_0$ 走到 $x_1$（§3.2）。模型只看 $X_t$，學三組逐元素輸出：剩餘分裂數 $R^\theta$、刪除機率 $\rho^\theta$、base 過程的參數 $F^{\theta,\text{base}}$；損失是三個 Bregman divergence 之和（Eq. (1)）。App. E.3 證明樹與分支指標可以被邊際化：以 $(Z,G_t)$ 為條件的損失與邊際損失對 $\theta$ 的梯度相同（Thm E.3.4、Remark E.3.5）。base 過程可以是離散、歐氏、流形或其乘積上的任何 flow matching；論文在 QM9 小分子、抗體重鏈序列、蛋白質骨架（ChainStorm 微調）與 La Proteina 微調上示範（§4）。

### 1.2 研究動機（§1）

1. 自回歸（AR）模型以停止 token 控制長度，但主要用於離散 token、且由左到右；連續 AR 模型存在但少有研究（§1）。
2. diffusion／flow matching 不需要由左到右，擅長格點與固定長度序列，但無法自然處理長度變化（§1）。
3. **未知長度的中段取樣（unknown-length infix sampling）**：兩側區段已知，中間要插入一段長度未知的片段。例：已知抗體 framework 與結合姿勢，設計 CDR 時固定長度模型必須先指定 CDR 長度，作者稱之為「absurd」（§1）。另有「軟」版本：固定長度模型在生成途中兩側區段先成形，模型無法控制夾在中間的元素數（§1）。
4. 既有變長方法：Edit Flows 只適用離散序列（插入／刪除）；連續域的 Transdimensional Jump Diffusion 對新增元素用近似，作者認為不清楚能否擴展到複雜情形（§1、§5）。

### 1.3 貢獻

1. Branching Flows：在 GM 中以分支與刪除構造變長條件路徑，可與任何逐元素 base 過程組合（離散、歐氏、黎曼流形、乘積空間）（§3）。
2. 計數流（Counting Flows）與刪除流（Deletion Flows）：以 hazard 分布定義、保證在 $t=1$ 前用完所有事件的 CTMC，並給出下一事件等待時間的閉式 quantile（App. B）。
3. 條件路徑的高效抽樣：遞迴抽「下一事件時間 → 該時刻元素值」，複雜度 $O(L_1^{+ø})$（§3.3）。
4. 把 Edit Flows 對「時間相依輔助過程」邊際化的結果，由純離散推廣到 GM 允許的任何過程（drift、diffusion、jump）（App. E.3）。
5. 四個實驗領域，以及 QM9 上的設計空間掃描（樹、錨點、$X_0$ 長度、刪除、排序、置換等變）（§4、App. F.2、Fig. 13）。

### 1.4 從作者的角度逐步拆解

#### 符號表（頁面 S2 末尾以可收合表格提供同一份內容；每個符號在表中標出首次定義的章節）

| 符號 | 意義 | 首次定義 |
| --- | --- | --- |
| $t\in[0,1]$ | 生成時間；$t=0$ 為簡單分布、$t=1$ 為資料（flow matching 慣例） | S2 |
| $X_t=(X_t^{(1)},\dots,X_t^{(L_t)})$、$L_t$ | 從 S2 起一律指整個狀態：時間 $t$ 的有序元素列表與其長度（S4 再說明元素可變長）；單一元素寫 $X_t^{(i)}$ | S2 |
| $G_t$、$\tilde X_t=(X_t,G_t)$ | 輔助過程（本文為分支指標）、擴充狀態 | S2（Auxiliary GM）；S5 具體化 |
| $\mathcal L^z_t$ | 給定 $Z=z$ 的條件 generator | S2 |
| $K$、$\langle\cdot,\cdot\rangle$ | 線性參數化中作用在測試函數上的線性算子、內積（$\mathcal L_tf=\langle Kf,F_t\rangle$）；E.2 的 $\langle\cdot,\cdot\rangle^{\text{split}}_{t,n}=h_{\text{split}}(t)\langle\cdot,\cdot\rangle_{\mathbb R^n}$ | S6 |
| $R_t(x)$、$\rho_t(x)$、$F^{\text{base}}_t(x)$ | E.2 的一般參數（任意給定的分裂數、刪除機率、base 參數）；條件版加上標 $Z,G_t$，模型版加上標 $\theta$ | S6 |
| $E$ | 單一元素的空間 | S4 |
| $\sigma$ | C2 布朗橋的擴散係數（變異數 $\sigma^2$）〔本頁設定〕 | S5 |
| $p$、$q$ | 起點分布（易抽樣）、資料分布；$p_0=p$、$p_1=q$ | S2 |
| $Z$、$p_Z$、$p_{t\mid Z}$ | 輔助變數、其分布、給定 $Z$ 的條件路徑 | S2 |
| $\mathcal L_t$、$\mathcal L^\theta_t$ | 過程的 generator（$\mathcal L_tf(x)=\frac{d}{ds}\mathbb E[f(X_s)\mid X_t=x]\big|_{s=t}$）、模型的 generator | S2 |
| $D(a,b)$ | Bregman divergence；第一槽為條件目標，第二槽為模型輸出 | S2 |
| $H$、$F_H$、$S_H=1-F_H$、$h=f_H/(1-F_H)$ | hazard 分布、CDF、survival function、hazard rate | S3 |
| $T_1,\dots,T_n$ | i.i.d. 事件時間（**不是**森林 $\mathcal T$） | S3 |
| $R$、$V_t$、$W_t=V_t-t$ | 剩餘事件數、下一事件時刻、等待時間 | S3 |
| $N_t$、$n_t$ | 單一計數過程（計數流）到時間 $t$ 已發生的事件數及其值；**不是**元素列表 $X_t$（論文 App. B 寫 $X_t$，本頁改名） | S3 |
| $z_c$、$Z_c$、$p_{Z_c}$ | 計數流的總事件數（觀測值、隨機變數、其分布） | S3 |
| $\bar R_t(n_t)$ | 計數流的邊際剩餘數 $\mu_{z_c\mid n_t}-n_t$（論文寫 $R_t(x_t)$；本頁加橫線與條件剩餘數 $R$ 區分） | S7 |
| $h_{\text{inc}}$ | 計數流「加 1」事件的 hazard rate（樹上對應 $h_{\text{split}}$） | S3 |
| $\mu_{z_c\mid n_t}$ | $\mathbb E[Z_c\mid N_t=n_t]$，總計數的後驗平均 | S7 |
| $\ell_0,\ell_1$ | $x_0$、$x_1$ 的長度，不必相等 | S4 |
| ø、$X_1^{+ø}$、$L_1^{+ø}$、$\psi_ø$ | 待刪除元素、插入後的 $t=1$ 序列與其長度、丟掉待刪除元素的映射（$X_1=\psi_ø(X_1^{+ø})$） | S4 |
| $\mathcal T=(\mathcal T_1,\dots,\mathcal T_{L_0})$ | 有序的帶標籤二元有根平面樹森林 | S4 |
| $w_i$ | 節點 $n_i$ 子樹的葉數（葉自身算 1；論文措辭見 R2） | S4 |
| $A$、$a_i$ | 錨點；節點 $n_i$ 的錨點 | S4 |
| $g_t=(\tau_t,b_t)$、↑、↓ | 分支指標：樹編號、由根往下的子節點序列（↑ 第一個子節點、↓ 第二個） | S5 |
| $H_{\text{split}}$、$F_{\text{split}}$、$h_{\text{split}}$；$H_{\text{del}}$、$h_{\text{del}}$ | 分裂 hazard 分布、其 CDF、其 hazard rate；刪除 hazard 分布與 hazard rate（S3 的 $H,F_H,h$ 分別套在分裂與刪除上） | S5 |
| $\mathrm{split}_i$、$\mathrm{del}_i$ | 原地複製第 $i$ 個元素、刪除第 $i$ 個元素的運算（App. C） | S5 |
| $R^{Z,G_t}_{t,i}$、$\rho^{Z,G_t}_{t,i}$、$F^{Z,G_t,\text{base}}_{t,i}$ | 條件目標：第 $i$ 個元素前方的剩餘分裂數、是否將被刪除（0/1）、base generator 參數 | S6 |
| $R^\theta_{t,i}\in(0,\infty)$、$\rho^\theta_{t,i}\in(0,1)$、$F^{\theta,\text{base}}_{t,i}$ | 模型輸出 | S6 |
| $D^{\text{base}}_{t,X_t,i}$ | 第 $i$ 個元素 base 項的 Bregman divergence；隨 base 過程而定（例：連續狀態可用平方誤差，離散狀態可用交叉熵），論文只寫「該 base process 自己的 Bregman」且假設可逐元素分離（E.4） | S6 |
| $\theta_{\text{OU}}$、$v_t$ | OU 過程的均值回復率與瞬時變異數（論文寫 $\theta$；頁面加下標以免與網路參數混淆） | S8 |

頁面章節以第 3 節的 S0–S12 為準；以下「步驟 1–14」只是論文推導順序，與頁面章節號無關。以下依論文推導順序排列，每步寫明作者要回答的問題、假設、結論與下一步為何需要它。

#### 步驟 1：問題設定（§1）

見 1.2。這一步沒有證明，只確立目標：一個像 diffusion／flow matching 一樣把簡單分布運到資料分布、但能在生成中改變元素數的框架。

#### 步驟 2：Generator Matching 底座（§2.1）

$$Z\sim p_Z,\quad X_t\mid(Z=z)\sim p_{t\mid Z}(dx\mid z)\ \Rightarrow\ X_t\sim p_t(dx)\tag{§2.1}$$

- 選條件族使邊際化後 $p_0=p$、$p_1=q$；常見做法是抽 $X_0\sim p$、$X_1\sim q$，讓條件過程從 $X_0$ 出發、在 $X_1$ 結束。
- 以神經網路 $\mathcal L^\theta_t$ 對條件 generator $\mathcal L^z_t$ 做「conditional generator matching」（一個 Bregman divergence）；梯度下降使 $\mathcal L^\theta_t$ 學到條件 generator 的期望，而該期望生成邊際路徑 $p_t$（§2.1，引 Holderrieth et al. 2024）。
- **Auxiliary GM**：再加一個隨時間變化的輔助過程 $G_t$，得聯合條件路徑 $(X_t,G_t)\mid Z$，但訓練一個對 $G_t$ 與 $Z$ 都邊際化、只作用在 $X_t$ 上的模型。Edit Flows 已在離散情形使用；本文的推廣在 App. E.3（§2.1）。
- 頁面 S2 只講到「條件目標的回歸學到後驗期望」這一句的程度，並以平方誤差例子說明：$\arg\min_b\mathbb E(a-b)^2=\mathbb E[a]$。

#### 步驟 3：計數流與刪除流（App. B）——分裂與刪除的時間規則

作者先在單一計數上建立工具，再用到樹上（App. B 開頭：「which we will use to construct Branching Flows」）。

- hazard 分布 $H$ 支撐在 $[0,1]$、在 1 無 atom，即 $S_H(1)=0$；$h(t)=f_H(t)/(1-F_H(t))$。由 $\int_0^th(s)ds=-\log(1-F_H(t))$，論文寫：非負 $h$ 只要 $\int_0^1h(t)dt=\infty$ 就給出支撐在 $[0,1]$、在 1 無 atom 的 hazard 分布（App. B.1.1，充分條件）。〔本頁推導〕反方向：$S_H(1)=\exp(-\int_0^1h)$，所以 $S_H(1)=0$ 也蘊含 $\int_0^1h=\infty$；頁面把兩個方向分開寫，反方向標本頁推導。
- 〔本頁推導〕$n$ 個 i.i.d. 事件到時間 $t$ 已發生的個數 $\sim\mathrm{Binomial}(n,F_H(t))$（每個事件獨立地以機率 $F_H(t)$ 已發生）。頁面 S3 在 Lemma B.1.1 之前先寫這一句。
- S3 開頭的銜接句：「一棵樹在生成過程中要發生的分裂次數是一個計數；論文先在單一計數上建立工具，再把它放到樹的每條分支上（App. B 開頭）。」
- 記號：本步驟與 C3 的計數一律寫 $N_t$（隨機變數）與 $n_t$（其值），以免與 S4 的元素列表 $X_t$ 混淆（論文 App. B 寫 $X_t$、$x_t$）。$h_{\text{inc}}$ 是計數「加 1」（increment）事件的 hazard rate，即上面的 $h$ 套在 $H_{\text{inc}}$ 上；之後套到樹上時改名為 $h_{\text{split}}$。
- 給定觀測計數 $z_c$，條件 CTMC：$Q^{z_c}_t(n_t+1\mid n_t)=(z_c-n_t)\,h_{\text{inc}}(t)\,\mathbb 1\{n_t<z_c\}$（App. B.1.1）。速率正比於剩餘次數，故幾乎必然在 $t=1$ 終止於 $z_c$。
- **Lemma B.1.1**：$T_1,\dots,T_n\overset{\text{iid}}\sim H$，$N_t=\sum_i\mathbb 1\{T_i\le t\}$，$R=n-n_t$，則 $P[N_{t+\delta}=n_t+1\mid N_t=n_t]=Rh(t)\delta+o(\delta)$。證明：單一尚未發生者 $p_\delta=1-S(t+\delta)/S(t)=h(t)\delta+o(\delta)$（用 $S'=-hS$），$R$ 個中恰一個發生的機率 $Rp_\delta(1-p_\delta)^{R-1}$。**Cor. B.1.2**：i.i.d. 事件時間的計數就是上述 CTMC。
- **Thm B.1.3 / Cor. B.1.4**：已知 $t$ 時剩 $R$ 個事件，$P(V_t\ge y)=(S_H(y)/S_H(t))^R$，
  $$F_{V_t}^{-1}(u)=F_H^{-1}\big(1-S_H(t)(1-u)^{1/R}\big),\qquad W_t\overset d=F_H^{-1}\big(1-S_H(t)(1-U)^{1/R}\big)-t,\ U\sim\mathrm{Unif}(0,1).$$
  （證明中間一行 $P(V_t\ge y)=P(T_i\ge y\mid T_i>t)$ 漏了 $R$ 次方，結論正確；見 R3。）
- 〔本頁推導〕Beta$(1,b)$ 縮放到 $[0,c]$（$c=1$ 為一般情形；La Proteina 用 $c=0.95$）：$S(t)=(1-t/c)^b$，$h(t)=b/(c-t)$，$F^{-1}(u)=c\big(1-(1-u)^{1/b}\big)$，代入得 $V_t=c-(c-t)(1-U)^{1/(bR)}$，$\mathbb E[V_t]=t+\frac{c-t}{bR+1}$，中位數 $c-(c-t)2^{-1/(bR)}$。QM9 分裂 hazard Beta$(1,3/2)$：$h=1.5/(1-t)$；$U(0,1)$：$h=1/(1-t)$；兩者在 $t\to1$ 發散，符合 $\int_0^1h=\infty$。例：$b=1.5,R=3,t=0.5$：$h=3$，$\mathbb E[V]=0.5+0.5/5.5=0.5909$，中位數 0.5714。
- 以下四點（Eq. (2)、邊際 generator、兩個可算例子、$D_R$ 的來源）屬於 App. B，但頁面延到 S7 才教（S3 只教 hazard、計數 CTMC 與等待時間），以免在 S6 的損失之前出現損失；S3 不出現 $D_R$、$\mu_{z_c\mid n_t}$、$\bar R_t$。$\bar R_t$ 是邊際剩餘數，與條件剩餘數 $R=z_c-n_t$ 區分。
- **損失（Eq. (2)，頁面 S7）**：$D_R(R^{z_c}_t,R^\theta_t)=R^\theta_t-R^{z_c}_t\log R^\theta_t$，$R^{z_c}_t=z_c-n_t$；在「適當縮放的時間相依線性參數化」下有效（引 Billera et al. 2025）。
- **邊際 generator（App. B.1.3，頁面 S7）**：$Z_c\sim p_{Z_c}$，最小化者為 $\bar R_t(n_t)=\mathbb E_{Z_c\mid n_t}[R^{Z_c}_t(n_t)]=\mu_{z_c\mid n_t}-n_t$，其中 $\mu_{z_c\mid n_t}:=\mathbb E_{Z_c\sim p(dz_c\mid n_t)}[Z_c]$ 是給定 $N_t=n_t$ 時總計數 $Z_c$ 的後驗平均（App. B.1.3 的定義）；模型 jump kernel $Q_t(dy\mid n_t)=h(t)R^\theta_t(n_t)\delta_{n_t+1}(dy)$；抽樣：以機率 $\Delta t\cdot h(t)R^\theta_t(n_t)$ 加 1，$F^\theta_t=F_t$ 時 $\Delta t\to0$ 給出 $X_t\sim p_t$。
- 〔本頁推導〕兩個可算例子（C3 使用）：(i) $Z_c\sim\mathrm{Poisson}(\lambda)$：Poisson thinning 使已發生數 $\sim\mathrm{Poisson}(\lambda F)$ 與剩餘數 $\sim\mathrm{Poisson}(\lambda S)$ 獨立，所以 $\bar R_t(n_t)=\lambda S(t)$ 與狀態無關，邊際速率 $h\lambda S=\lambda f$。(ii) 一般先驗：$P(Z_c=n\mid N_t=k)\propto p_n\binom nkF(t)^kS(t)^{n-k}$（$n\ge k$），$\bar R_t(k)=\sum_nP(n\mid k)\,n-k$，依賴狀態。
- 〔本頁推導〕$D_R$ 的來源：取 $\varphi(r)=r\log r-r$，$D_\varphi(a,b)=a\log\frac ab-a+b$，去掉不含 $b$ 的項得 $b-a\log b$；對 $b$ 微分 $1-\mathbb E[a]/b=0\Rightarrow b^*=\mathbb E[a]$。$a\equiv0$ 時損失為 $b$，下確界在 $b\to0$ 取不到；這與 App. E.4 說需要「只在定義域子集上可微的凸函數」的 Bregman 一致（論文沒有把兩者連起來）。另外 $b-a\log b$ 等於 Poisson($b$) 分布對觀測 $a$ 的負對數概似去掉常數 $\log a!$；刪除項的交叉熵等於 Bernoulli($\rho^\theta$) 的負對數概似。頁面以這兩句幫讀者認出兩個損失。
- **刪除流（App. B.2；等待時間在 S3 教，$D_\rho$ 在 S6 與 Eq. (1) 一起教）**：狀態 $\{0,1\}$（0 存在、1 已刪除），$Q^{Z_d}_t(1\mid0)=Z_dh_{\text{del}}(t)$；$D_\rho(\rho^{z_d}_t,\rho^\theta_t)=-[z_d\log\rho^\theta_t+(1-z_d)\log(1-\rho^\theta_t)]$。**Remark B.2.1**：刪除的 generator 與等待時間等於計數流剩 1 或 0 個事件的情形。〔本頁推導〕$U(0,1)$ 刪除 hazard 下 $V=t+(1-t)U$，即 $V\sim U(t,1)$。
- 下一步：把「剩餘事件數」放到樹的每個分支上。

#### 步驟 4：$Z$ 的構造（§3.1、Fig. 2、App. A）

- 狀態是可變長度的有序列表 $X_t$；$x_1\sim q$ 長度 $\ell_1$，$x_0\sim p$ 長度 $\ell_0$，$\ell_0$ 不必等於 $\ell_1$。
- 在 $X_1$ 中插入待刪除元素 ø 得 $X_1^{+ø}$，要求 $L_1^{+ø}>L_0$（**條件 1**）。
- 森林 $\mathcal T=(\mathcal T_1,\dots,\mathcal T_{L_0})$：樹 $\mathcal T_i$ 的根對應 $X_0^{(i)}$；$X_1^{+ø}$ 每個元素對應一片葉，平面樹的葉序與 $X_1^{+ø}$ 順序一致；待刪除元素的葉標「deleted」，其餘節點標「surviving」。
- 錨點 $A$：每個節點一個 $E$ 中的值；surviving 葉的錨點等於對應的 $X_1^{+ø}$ 元素（**條件 2**），內部錨點無約束，例如取子孫元素的重心。
- 抽樣順序（Fig. 2）：$X_1\sim q\to X_0\mid X_1\to X_1^{+ø}\mid X_1,X_0\to\mathcal T\mid X_1^{+ø},X_0\to A\mid X_1^{+ø},X_0,\mathcal T$；$Z:=(X_1^{+ø},X_0,\mathcal T,A)$。因 $\mathcal T$ 標記了刪除葉，$X_1$ 可由 $Z$ 還原。
- Fig. 2 範例（C2 預設樹）：$x_1$ 4 個元素、$x_0$ 2 個元素、1 個待刪除元素 $x_1^{+(2)ø}$；$\mathcal T=((x_1^{+(1)},x_1^{+(2)ø}),(x_1^{+(3)},(x_1^{+(4)},x_1^{+(5)})))$；$a_7=m(x_1^{+(4)},x_1^{+(5)})$、$a_8=m(x_1^{+(3)},a_7)$、$a_6=m(x_1^{+(1)},x_1^{+(2)ø})$；$m(\cdot,\cdot)$ 對連續狀態可為中點，對離散狀態為 mask token。
- App. A 的具體方案：
  - A.1：$X_0$ 每個元素獨立抽自 base 分布（離散用 mask token、連續用標準等向高斯、旋轉用 SO(3) 均勻），長度 $\ell_0^{\text{group}}\sim1+\mathrm{Poisson}(\lambda^{\text{group}})$，多數情形 $\lambda=0$（從單一元素開始）。
  - A.2：待刪除元素為 $X_1$ 元素的複本（繼承狀態），插在模板元素任一側；方案一：刪除率 $d_r\ge1$，$\mathrm{del}^{\text{group}}=\mathrm{Poisson}\big(\max(\ell_0,\ell_1)d_r-\ell_1\big)$，從同組 $X_1$ 元素均勻有放回抽模板；方案二（只在 $\ell_0=1$）：每個 $X_1$ 元素都複製一份。A.2 寫「$\ell_1^{\text{group}}\ge\ell_0^{\text{group}}$」，與 §3.1 的嚴格不等式不同（R1）。
  - A.3：反向合併（backward coalescence）：從 $X_1^{+ø}$ 開始，均勻選同組的相鄰一對合併成一個節點，直到剩 $\ell_0$ 個，依序成為各樹的根。F.2 另有兩種合併策略：Rich-get-richer（相鄰對 $(i,i+1)$ 以正比於 $(w_i+w_{i+1})^\alpha$ 的機率被選，$\alpha=1$）與 Proximity-weighted（選節點特徵距離最小的相鄰對，平手時在小容差帶內隨機；內部節點用錨點）。頁面 S4 正文寫出這三種策略（C2 進階選項會用到）。
  - A.4：連續 $\mathbb R^n$：兩子錨點依子孫數加權平均（論文寫「number of descendants」；本頁解讀為子樹葉數，理由同 $w_i$，見 R2）；流形：依子孫數加權的測地線內插；離散：所有內部錨點設為 mask token。另一個探索過、但未用於主實驗的選擇：依子孫數加權隨機複製一個子節點的錨點（Fig. 13 消融「Anchor: Random child」）。
  - 分組：有組別（例如蛋白質鏈）時，不同組不可合併；被固定元素隔開的元素屬於不同組（App. A、F.4）。
- 〔本頁推導〕$w_i$ 必須是子樹葉數：§3.2 用 $w_i-1$ 當剩餘分裂數；子樹有 $w$ 片葉恰有 $w-1$ 個內部節點（每個內部節點對應一次分裂）。若照 §3.1 字面「descendants」數節點，$a_8$ 會得 4 而非 3（R2）。

#### 步驟 5：條件路徑（§3.2、App. C）

給定 $Z$ 要指定四件事（§3.2）：
1. **沿分支演化**：兩次事件之間，每個元素依 base generator 獨立演化，被 steer 到「前方節點」的錨點 $a_i$（若到達 $t=1$ 就會停在 $a_i$）。base generator 可為 GM 中任何逐元素條件過程（drift、diffusion、jump）。
2. **分裂**：元素被兩個相鄰複本取代，各自進入一個子分支。
3. **分裂速率**：分裂 hazard 分布 $H_{\text{split}}$（支撐在 $[0,1]$、在 1 無 atom）的 CDF 記為 $F_{\text{split}}$、hazard rate $h_{\text{split}}=f_{H_{\text{split}}}/(1-F_{\text{split}})$（§3.2；即 S3 的 $h_{\text{inc}}$ 搬到樹上）。分支前方節點的子樹有 $w_i$ 片葉時，剩餘 $w_i-1$ 次分裂，單一元素的瞬時分裂速率 $(w_i-1)\,h_{\text{split}}(t)$；$w_i>1$ 時所有剩餘分裂在 $t=1$ 前用完。
4. **刪除速率**：刪除 hazard 分布 $H_{\text{del}}$ 同樣定義 $h_{\text{del}}$；通往 deleted 葉的分支上為 $h_{\text{del}}(t)$，通往內部節點與 surviving 葉的分支上為 0。

- 因 hazard 保證事件用完、surviving 葉的錨點等於 $x_1$ 元素，條件路徑以機率 1 從 $x_0$ 走到 $x_1$（§3.2）。
- 〔本頁推導〕分裂後兩子分支的剩餘數 $(w_L-1)+(w_R-1)=w_i-2$，總數恰少 1；整片森林的總分裂速率 $=h_{\text{split}}(t)\times$（尚未發生的分裂數），所以由 Lemma B.1.1，到時間 $t$ 已發生的分裂數 $\sim\mathrm{Binomial}(L_1^{+ø}-L_0,F_{\text{split}}(t))$，$\mathbb E=(L_1^{+ø}-L_0)F_{\text{split}}(t)$。
- **分支指標（App. C）**：只看狀態無法知道元素在哪一條分支上，條件過程對狀態不是 Markov；因此擴充 $\tilde X_t=(X_t,G_t)$，$g^{(i)}_t=(\tau^{(i)}_t,b^{(i)}_t)$，以「前方節點」識別分支。$(\tau=k,b=\langle\rangle)$ 為第 $k$ 棵樹的根，$\langle\uparrow\uparrow\downarrow\rangle$ 為根的第一子的第一子的第二子。$\mathrm{split}_i(\tilde x)=(\dots,\tilde x^{(i)}\triangleright\uparrow,\tilde x^{(i)}\triangleright\downarrow,\dots)$，$\mathrm{del}_i$ 移除第 $i$ 個元素。

#### 步驟 6：條件路徑的抽樣（§3.3）

- 困難：給定 $Z$ 各元素沿分支獨立演化，但因分支結構，時間 $t$ 的元素值彼此不獨立，不能像一般 flow matching 逐元素獨立抽樣。
- 解法：可高效抽下一次分裂或刪除的等待時間（Cor. B.1.4、Remark B.2.1）；若再有逐元素抽樣器 $p(\tilde x^{(k)}_v\mid\tilde x^{(k)}_s,a_k)$（$s<v$，$a_k$ 為前方節點錨點），就遞迴「抽等待時間 → 抽下一事件時刻（或 $t$）的值 → 複製 → 遞迴」。複雜度與一般 GM 的逐元素分解相同，為 $O(L_1^{+ø})$。
- C2 以布朗橋實作這個遞迴〔本頁設定：base 用常數變異數的布朗橋，對應 Fig. 13 消融「Process: Brownian Motion」（變異數 1）的精神，不是論文預設的 OU〕。布朗橋轉移（標準結果，〔本頁推導〕的套用）：從 $(\tau,x)$ 朝 $t=1$ 的錨點 $a$，$x_u\mid x_\tau\sim\mathcal N\big(x+\frac{u-\tau}{1-\tau}(a-x),\ \sigma^2\frac{(u-\tau)(1-u)}{1-\tau}\big)$。

#### 步驟 7：base 過程（§3.3、App. D）

- 連續（單一元素，頁面寫 $X^{(i)}_t$；論文寫 $X_t$）：時間非齊次 OU，$dX^{(i)}_t=\theta(\mu-X^{(i)}_t)dt+\sqrt{v_t}\,dW_t$（Eq. (3)）；條件化到錨點的橋以 $dX^{(i)}_t=\theta(x_1-X^{(i)}_t)dt+\sqrt{v_t}\,dW_t$（Eq. (4)）為無條件過程，轉移密度取自 Albano & Giorno (2020) 的更一般形式 Eq. (5)，仍為高斯。$v_t$ 的函數形式與橋密度論文未寫出（R6）。
- 離散：DFM（Gat et al. 2024）的 equation 10 實例，含 unmasking 與 uniform noise（§3.3）。App. D.2 推廣到區間 $[t_0,1]$：$\kappa^1=F_1$、$\kappa^2=\omega_u(1-F_1)F_2$、$\kappa^3=1-\kappa^1-\kappa^2$，$\omega_u\in[0,1)$；內插 $p_t(x\mid x_{t_0},x_1)=(\kappa^1_t-\kappa^1_{t_0}\frac{\kappa^3_t}{\kappa^3_{t_0}})\delta_{x_1}+(\kappa^2_t-\kappa^2_{t_0}\frac{\kappa^3_t}{\kappa^3_{t_0}})p_u+\frac{\kappa^3_t}{\kappa^3_{t_0}}\delta_{x_{t_0}}$，速率 $u_t=(\dot\kappa^1_t-\kappa^1_t\frac{\dot\kappa^3_t}{\kappa^3_t})\delta_{x_1}+(\dot\kappa^2_t-\kappa^2_t\frac{\dot\kappa^3_t}{\kappa^3_t})p_u+\frac{\dot\kappa^3_t}{\kappa^3_t}\delta_z$。
- 〔本頁推導〕上式速率不含 $t_0$：條件速率只依賴現在時刻與目標，不依賴上次分裂何時發生；每遇分裂換一次錨點的分段構造因此仍可由只看 $(t,X_t)$ 的模型學習。內部分支上的「$x_1$」是錨點，離散內部錨點一律是 mask token（App. A.4）。
- 流形（SO(3)）：OU 的流形版本，參數與歐氏相同（App. F.4）。頁面只寫一句，不做元件。

#### 步驟 8：分支 generator 的線性參數化（App. E.1–E.2）

- jump generator：$\mathcal L_tf(x)=\int(f(y)-f(x))\,Q_t(dy;x)$；原子 kernel $Q_t(dy;x)=\sum_i\lambda_i(t,x)\delta_{\Gamma_i(t,x)}(dy)$（App. E.1）。
- 狀態空間 $S=\bigsqcup_{n\ge1}E^n$。分裂與刪除的 kernel：$Q_t(dy;x)=\sum_ih_{\text{split}}(t)R_{t,i}(x)\delta_{\mathrm{split}_i(x)}(dy)+\sum_ih_{\text{del}}(t)\rho_{t,i}(x)\delta_{\mathrm{del}_i(x)}(dy)$；$n=1$ 時刪除機率須為 0，避免空序列（App. E.2）。
- 定義 $\langle v,w\rangle^{\text{split}}_{t,n}:=h_{\text{split}}(t)\langle v,w\rangle_{\mathbb R^n}$、$\langle v,w\rangle^{\text{del}}_{t,n}:=h_{\text{del}}(t)\langle v,w\rangle_{\mathbb R^n}$，得
  $$\mathcal L^{\text{branch}}_tf(x)=\langle K^{\text{split}}_{t,n}f(x),R_t(x)\rangle^{\text{split}}_{t,n}+\langle K^{\text{del}}_{t,n}f(x),\rho_t(x)\rangle^{\text{del}}_{t,n}+\langle K^{\text{base}}_{t,n}f(x),F^{\text{base}}_t(x)\rangle^{\text{base}}_{t,x}$$
  其中 $K^{\text{split}}f=(f(\mathrm{split}_i(x))-f(x))_{i=1}^n$、$K^{\text{del}}f=(f(\mathrm{del}_i(x))-f(x))_{i=1}^n$。意義：generator 對 $(R,\rho,F^{\text{base}})$ 線性，可做 Bregman 回歸。只考慮 $h_{\text{split}}(t)>0$、$h_{\text{del}}(t)>0$ 的時刻（hazard 為 0 時速率已知為 0，沒有東西要學）。

#### 步驟 9：邊際化 $G_t$ 與 $Z$（App. E.3）——全文的理論核心

假設：$G$ 離散且 $|G|<\infty$；GM 的正則條件對邊際過程、$(X_t,G_t)$ 聯合邊際與聯合條件都成立。令 $\mathcal L^g_tf(x):=W_t\tilde f(x,g)$，$\tilde f(x,g)=f(x)$；$\mu^g_{X_t}(A):=p_{X_t,G_t}(A\times\{g\})$。
- **Lemma E.3.1**：$\partial_t\sum_g\int f\,d\mu^g_{X_t}=\sum_g\int\mathcal L^g_tf\,d\mu^g_{X_t}$（由聯合過程的 KFE）。
- **Thm E.3.2**：$\mathcal L_tf(x):=\sum_g\mathcal L^g_tf(x)\,p_{G_t\mid X_t}(g\mid x)$ 解 $p_t$ 的 KFE；若 $\mathcal L^g_tf=\langle Kf,F^g_t\rangle_V$，則 $F_t(x)=\mathbb E_{G_t\mid X_t=x}[F^{G_t}_t(x)]$ 線性參數化 $\mathcal L_t$。
- **Thm E.3.4**：$\nabla_\theta\mathbb E_{t,X_t,G_t}D(F^{G_t}_t(X_t),F^\theta_t(X_t))=\nabla_\theta\mathbb E_{t,X_t}D(F_t(X_t),F^\theta_t(X_t))$，理由是期望在梯度下可與 Bregman 的左槽交換。〔本頁推導，補論文引用的理由〕$D(a,b)=\varphi(a)-\varphi(b)-\langle a-b,\nabla\varphi(b)\rangle$ 除 $\varphi(a)$ 外對 $a$ 仿射，而 $\varphi(a)$ 不含 $\theta$。
- **Remark E.3.5**：同時對 $Z$ 與 $G_t$ 邊際化，梯度仍不變。
- 教學後果：模型學到的分裂速率是 $h_{\text{split}}(t)\cdot\mathbb E[R^{Z,G_t}_{t,i}\mid X_t]$，刪除速率是 $h_{\text{del}}(t)\cdot P(\text{第 }i\text{ 個元素將被刪}\mid X_t)$。這就是「樹被邊際化掉」的確切意思。C3（S7）以計數流（App. B.1.3）把這件事算給讀者看。

#### 步驟 10：損失與參數化（§3.4、Eq. (1)、App. E.4）

$$\mathcal L_{\text{CBF}}(\theta)=\mathbb E_{t,Z,(X_t,G_t)}\Big[\sum_{i=1}^{L_t}\big(R^\theta_{t,i}-R^{Z,G_t}_{t,i}\log R^\theta_{t,i}\big)+\sum_{i=1}^{L_t}-\big[\rho^{Z,G_t}_{t,i}\log\rho^\theta_{t,i}+(1-\rho^{Z,G_t}_{t,i})\log(1-\rho^\theta_{t,i})\big]+\sum_{i=1}^{L_t}D^{\text{base}}_{t,X_t,i}\big(F^{Z,G_t,\text{base}}_{t,i},F^{\theta,\text{base}}_{t,i}\big)\Big]\tag{1}$$

- $D^{\text{base}}_{t,X_t,i}$：第 $i$ 個元素 base 項的 Bregman divergence，由所選的 base 過程決定（論文：「one for the base process」，E.4 並假設它可逐元素分離）；頁面舉例：連續狀態的速度／端點回歸可用平方誤差，離散狀態可用交叉熵〔本頁設定：舉例，不是論文對各實驗的陳述〕。
- Eq. (1) 不做互動元件；頁面在式下註明它省略了兩件論文未指明的事：E.2 內積中的 $h(t)$ 權重是否乘上，以及訓練時 $t\sim D$ 的分布（R5）。
- 「X1-prediction」參數化：$R^{Z,G_t}_{t,i}$ = 第 $i$ 個元素前方的剩餘分裂數（論文：number of split increments ahead）；$\rho^{Z,G_t}_{t,i}\in\{0,1\}$；模型 $R^\theta_{t,i}\in(0,\infty)$ 預測到 $t=1$ 前的剩餘分裂數（訓練時回歸到整數目標；最小化者為其後驗平均，這一點留到 S7 才講），$\rho^\theta_{t,i}\in(0,1)$ 預測到 $t=1$ 前被刪除的機率（§3.4；App. B.2 寫「by time t」，R4）。
- base 的條件目標是「該元素所在分支的前方節點錨點」$a(i,Z,G_t)$（§3.4），內部分支上不是 $x_1$。
- 模型輸入只有 $X_t$，不含 $G_t$（§3.4）。
- QM9 模型實際輸出：端點位置、端點離散狀態 logits、「每元素到 $t=1$ 前預期分裂數的 log」、一個刪除 binary logit（App. F.1.3）。
- E.2 的內積帶 $h(t)$ 權重，Eq. (1) 未顯示；論文只說「appropriately scaled」並引 Billera et al. 2025（R5）。

#### 步驟 11：訓練與取樣（§3.5）

- 訓練：抽 $t\sim D$、$X_1\sim q$、$Z\sim p_{Z\mid X_1}$、$\tilde X_t\sim p_{t\mid Z}$；由 $Z,X_t,G_t$ 讀出三組條件目標；對 Eq. (1) 做梯度步。$D$ 未指明（R5）。
- 取樣：每步 $\Delta t$ 先依模型的期望 generator 逐元素走一步 base 過程；再以強度 $h_{\text{split}}(t)R^\theta_{t,i}$、$h_{\text{del}}(t)\rho^\theta_{t,i}$ 抽哪些元素分裂或刪除；刪除的元素移除、分裂的元素原地複製。樹與分支指標不出現。
- 時間格點：$t=1-(\cos(\pi s)+1)/2$，QM9 $s\in\{0,\frac1{1000},\dots,1\}$（F.1.3）；ChainStorm 400 步（F.4）；La Proteina 500 步（G.1.5）；抗體為 1,000 個等距步（F.3.4）。
- 一步內的事件細節（機率超過 1、同步多次分裂、$t=1$ 處 $h$ 發散）論文未說明（R5）。C3 採用 App. B.1.3 字面的「機率 $\Delta t\cdot h\cdot R$」並截斷到 1，記錄截斷次數〔本頁設定〕。

#### 步驟 12：實驗（§4、App. F–G；數字照原文，引用時一律註明表與列）

- **QM9 無條件（Fig. 5 上 7 列，800k，ADiT 除外）**，JSDm（越低越好）：Multimodal FM*（給真實長度）0.063、BF Proximity Weighted Tree 0.069、BF $X_0$ 1+Poisson(17) 0.070、BF Default 0.080、ADiT 0.086、BF Permutation Equivariant 0.092、Transdimensional Jumps 0.120。#Atoms（1−KS）：BF Default 0.990、TDJ 0.870。這組比較是 800k；同樣 400k 訓練時 Default 0.112 對 Multimodal FM 0.071（Fig. 13），差距較大。論文對補全與抗體任務的措辭是接近 oracle（§4.1、§4.2），不是勝過所有基線；ADiT 的 Mol. weight 0.944 高於 BF Default 0.902，TDJ 的 Unique 0.986 高於 BF Default 0.973。作者推測 BF 優於 TDJ 的兩個原因（§7「We suspect」）：(a) TDJ 新增元素的位置在條件過程中耦合到某個資料元素，推論時的邊際分布是可能無限多個高斯的混合，難以近似，而分裂在給定 $X_t$ 下與 $X_1$ 無關；(b) TDJ 把離散原子類型轉成連續向量，其他情境中這不如離散字元擴散模型。
- **QM9 completion（Fig. 5 下 3 列，400k）**：MFM Length-conditional 0.191、MFM Oracle length 0.064、BF Default 0.079。
- **QM9 消融（Fig. 13，400k）**JSDm：Multimodal FM 0.071；Default 0.112；Brownian Motion 0.111；Deletions 2x 0.102；Deletions None 0.100；Deletion only 0.084；$X_0$ 1+Poisson(17) 0.081；Proximity-weighted 0.089；Rich-get-richer 0.110；Anchor Random child 0.116；Discrete random child 0.113；Branching Hazard Uniform 0.126；Ordering Hierarchical 0.162、Random 0.193、Equivariant 0.134。「Deletions: None」的 #Atoms 0.934 低於 Default 0.973，JSDm 卻較低，結論不單向。
- **抗體（Table 1，1−KS）**無條件：Oracle length 0.995／0.899／0.903／0.984／0.943；Branching Flows 0.986／0.894／0.888／0.989／0.931；Edit Flows 0.989／0.713／0.770／0.983／0.769（欄：Length、Diversity、Novelty、CDR3 length、AbNatiV）。條件：Oracle 0.986／0.972／0.956／0.987／0.988；BF 0.976／0.942／0.917／0.978／0.981；Edit Flows 0.931／0.885／0.869／0.968／0.886。Edit Flows 為作者自行實作（§7）。
- **蛋白質（§4.3.1）**：無條件抽 20 monomer 與 20 dimer，丟掉斷鏈（1 monomer、5 dimer）與過短（最長鏈 < 25 殘基：5 monomer、1 dimer），〔本頁推導〕若兩類丟棄不重疊則剩 14 + 14 個（論文未報剩餘數，頁面寫「至多 14 + 14」），以 pseudoMSA refolding（ProteinMPNN 100 序列、Boltz2）評 scTM；無基線。BranchSegment（9IQP 奈米抗體–RBD）只遮 CDR3，各抽 20 個：CDR3 長度 7–29（結合）、7–40（未結合），結合樣本 20 個中 15 個與 RBD 側鏈無原子衝突；論文明言不做定量評估。微調 ChainStorm 在單張 RTX 6000 Ada 上 3 天（§7、F.4.1）。
- **La Proteina（Table 2，N = 500，two-sigma Wald）**：Branching Flows LD3 MPNN1 designability 0.990 ± 0.009、co-designability 0.966 ± 0.016、Div. str 128、Div. str+seq 215；La Proteina LD3 0.972 ± 0.015、0.952 ± 0.019、110、173（Table 3 另有 (0.1, 0.1) 設定：0.964 ± 0.017、0.950 ± 0.019、96、147）。論文沒有做顯著性檢定。two-sigma 區間重疊本身不能推出顯著或不顯著；基線長度一對一配到 BF 樣本（G.1.4），兩組樣本是配對的，獨立兩比例檢定不適用；且 base 由 ODE 換成 OU。頁面只寫「論文未檢定，不能由表下結論」。〔本頁推導〕$2\sqrt{\hat p(1-\hat p)/500}$ 重算得 0.0089、0.0148、0.0162、0.0191，與表一致。

#### 步驟 13：實作細節（App. F–G）

| 項目 | QM9（F.1.2–F.1.3） | 抗體（F.3.2–F.3.3） | ChainStorm（F.4） | La Proteina（G.1） |
| --- | --- | --- | --- | --- |
| base（連續，訓練） | OU，$\theta_{\text{OU}}=5$，變異數 10 → 0.001 | — | OU，均值回復 100，變異數 150 → 0；SO(3) 同參數 | Cα 同 ChainStorm；latent $\theta_{\text{OU}}=5$、常數變異數 5（G.1.2） |
| base（連續，取樣） | 同訓練 | — | 同訓練 | Cα：flat annealing $v_0=60$、$v_1=10^{-9}$；latent：$\theta_{\text{OU}}=5$、$\beta=-0.001$、變異數由 5 線性退火到 0（G.1.5） |
| base（離散） | DFM，$D_1=D_2=$ Beta(2,2)，$\omega_u=0.2$ | DFM，Beta(1.5,1.5)、Beta(2,2)，$\omega_u=0.2$ | DFM，Beta(3.0,1.5)、Beta(2,2)，$\omega_u=0.2$ | — |
| 分裂 hazard | Beta(1, 3/2) | Beta(1, 2) | 未另寫 | Beta(1, 2) 縮放到 [0, 0.95] |
| 刪除 hazard | U(0,1) | U(0,1) | 未另寫 | 未另寫 |
| 待刪除 | Poisson，平均為 $x_1$ 長度的 20% | $d_r=1.2$ | $d_r=1.2$（Chain）／1.1（Segment） | Poisson，平均 10% |
| $x_0$ 長度 | 恆為 1 | 均勻 110–140 | 每鏈 1+Poisson(20)（Chain）；每段 1（Segment） | — |
| 網路 | 12 層 transformer，12 頭 × 64，嵌入 384，RFF、RoPE、成對空間 bias | DiT 類，嵌入 768，12 頭，8 層，adaLN-Zero | IPA；分裂／刪除頭由最後三層輸出串接 | LD3 160M，14 層；indel 頭 768 → 768 → 1（SiLU） |
| 訓練 | Muon lr 0.005，500k batch × 128，最後 50k 線性降溫（F.2：Fig. 5 無條件 800k、條件與消融 400k） | Muon，2000 步 warmup，cosine 1e-3 → 1e-7，batch 64，234,375 步 | 約 3 天（RTX 6000 Ada） | 1,000,000 步，batch 8（梯度累積），約 1 天 |
| 取樣步數 | 1000（cosine） | 1000（等距） | 400（cosine） | 500（cosine） |

常見錯誤（頁面 S10 逐條列出，每條附出處）：
1. 把 base 的目標當成 $x_1$：內部分支的目標是錨點（連續＝子孫加權平均，離散＝mask）（§3.4、A.4）。
2. 把 $w_i$ 數成子孫節點數：應為子樹葉數（R2）。
3. 把待刪除元素當成只為了縮短序列：$\ell_0=1$ 時 QM9 預設仍加入平均 20% 的複本（F.1.2）；它是設計選擇，作者寫「what we think will provide a better learning target」（A.2，推測語氣）。消融未顯示其必要：「Deletions: None」JSDm 0.100 低於 Default 0.112，但 #Atoms 0.934 低於 0.973（Fig. 13）。（「exploratory flow paths」一詞只出現在 F.4 解釋 BranchSegment 用 $d_r=1.1$。）
4. 讓分裂集中在 $t\to1$：晚期分裂需要很大的流速；Sec. 6 說多數情形應避免，La Proteina 把 hazard 縮放到 [0, 0.95]（G.1.2），QM9 重排氫原子使序列相鄰者空間相近（F.1.1），Ordering: Random 的 JSDm 0.193（Fig. 13）。
5. 把 $G_t$ 餵給模型：模型只吃 $X_t$（§3.4、E.3）。
6. 長度為 1 時允許刪除：會產生空序列，$n=1$ 時刪除機率須為 0（E.2）。
7. 有序資料用非相鄰合併：序列必須用平面樹（只合併相鄰元素）；跨組或跨固定元素不可合併（§6、App. A、F.4）。
8. 取樣時忽略 $\Delta t\cdot h\cdot R>1$ 的情形：論文未說明處理方式（R5）。

#### 步驟 14：限制（§6–§7）

作者只示範在多個領域可行，不做大規模基準比較（§7）；Edit Flows 比較為自行實作；蛋白質結果樣本少、無基線；設計空間（hazard、樹、錨點、$X_0$ 長度、刪除量、純刪除模型）尚待在其他領域系統探索；增加 $X_0$ 長度或刪除量會使 $X_t$ 變長，transformer 計算量隨長度平方增加（§6）。

---

## 2. 學習目標（驗收測試）

每個參考答案必須以文字寫在指定章節的正文段落中（不能只出現在元件、表格、圖或檢查題答案框）。每章末尾以 `<details>` 呈現該章檢查題（題目與參考答案照搬）。

| # | 學習目標 | 檢查題 | 參考答案 | 章節 |
| --- | --- | --- | --- | --- |
| LO1 | 說明本文要解決的問題 | 什麼是「未知長度的中段取樣」？AR 與固定長度 diffusion／flow 各缺什麼？ | 兩側區段已知、要插入一段長度未知的片段（例：設計抗體 CDR 時須先指定長度）。AR 以停止 token 控制長度，但由左到右且主要適用離散；固定長度 diffusion／flow 必須事先指定元素數（§1） | S1 |
| LO2 | 列出 $Z$ 的組成與兩個條件 | $Z$ 由哪四項組成？條件 1、2 是什麼？為何 $X_1$ 可由 $Z$ 還原？ | $Z=(X_1^{+ø},X_0,\mathcal T,A)$；條件 1：$L_1^{+ø}>L_0$；條件 2：surviving 葉的錨點等於對應的 $X_1^{+ø}$ 元素；$\mathcal T$ 標記了哪些葉是 deleted（§3.1） | S4 |
| LO3 | 定義 hazard rate 與「事件在 $t=1$ 前必然發生」的條件 | $h(t)$ 的定義？什麼條件保證所有事件在 $t=1$ 前發生？Beta(1, 3/2) 的 $h$？ | $h=f_H/(1-F_H)$；論文：只要 $\int_0^1h\,dt=\infty$，$H$ 就在 1 無 atom，所有事件在 $t=1$ 前發生（App. B.1）；反方向由 $S_H(1)=\exp(-\int_0^1h)$ 得到〔本頁推導〕；Beta(1, 3/2)：$h=1.5/(1-t)$〔本頁推導〕 | S3 |
| LO4 | 連結 i.i.d. 事件時間、計數 CTMC 與下一事件時間 | 剩 $R$ 個事件時，增加 1 的速率與下一事件時刻的 quantile？ | 速率 $Rh(t)$，即 $Q(n+1\mid n)=(z_c-n)h(t)$（Lemma B.1.1、Cor. B.1.2）；$V_t=F_H^{-1}(1-S_H(t)(1-U)^{1/R})$（Thm B.1.3）；例 $b=1.5,R=3,t=0.5$：$\mathbb E[V]=0.591$〔本頁推導〕 | S3 |
| LO5 | 寫出條件路徑的分裂與刪除速率 | 分支前方節點子樹有 $w$ 片葉時元素的分裂速率？分裂後兩子分支剩幾次？刪除速率在哪些分支非零？ | $(w-1)h_{\text{split}}(t)$；$(w_L-1)+(w_R-1)=w-2$〔本頁推導〕；只在通往 deleted 葉的分支上為 $h_{\text{del}}(t)$，其餘為 0（§3.2） | S5 |
| LO6 | 說明分裂時發生什麼、與前作的差別 | 分裂時新元素的值從哪裡來？作者推測 BF 在 QM9 優於 Transdimensional Jumps 的兩個原因？ | 原地精確複製成兩個相鄰複本，各走一條子分支並被引導到子節點錨點；沒有要學的插入分布（§3.2）。作者推測（§7「We suspect」）：(a) TDJ 新增元素的推論邊際是高斯混合、難以近似，而分裂在給定 $X_t$ 下與 $X_1$ 無關；(b) TDJ 把離散原子類型轉成連續向量 | S5 |
| LO7 | 說明條件路徑的抽樣法 | 為何不能逐元素獨立抽 $X_t$？論文怎麼抽？複雜度？ | 分支結構使元素值互相相依；遞迴地抽下一事件等待時間、再抽該時刻的元素值（逐元素橋抽樣器 $p(x_v\mid x_s,a_k)$），在分裂處複製後遞迴；$O(L_1^{+ø})$（§3.3） | S5 |
| LO8 | 說出模型輸出與損失 | 模型輸出哪三組量？各用什麼損失？輸入含 $G_t$ 嗎？ | $R^\theta\in(0,\infty)$ 預測到 $t=1$ 前的剩餘分裂數，用 Poisson 型 $R^\theta-R\log R^\theta$；$\rho^\theta\in(0,1)$ 預測到 $t=1$ 前被刪除的機率，用二元交叉熵；$F^{\theta,\text{base}}$ 用 base 過程的 Bregman，目標是前方節點的錨點；輸入只有 $X_t$（Eq. (1)、§3.4） | S6 |
| LO9 | 解釋邊際化：模型學到什麼 | 最小化 Eq. (1) 的 $R^\theta$ 等於什麼？計數流在 Poisson 先驗下的 $\bar R_t$？ | 條件目標的後驗平均：$R_t(x)=\mathbb E[R^{Z,G_t}\mid X_t=x]$；計數流 $\bar R_t(n_t)=\mu_{z_c\mid n_t}-n_t$（App. B.1.3、Thm E.3.2、E.3.4）；$b-a\log b$ 的最小值在 $b=\mathbb E[a]$〔本頁推導〕；Poisson($\lambda$) 先驗下 $\bar R_t=\lambda S(t)$，與狀態無關〔本頁推導〕 | S7 |
| LO10 | 描述生成程序 | 生成時每一步做什麼？用到樹嗎？QM9 的時間格點？ | 先逐元素走一步 base；再以強度 $h_{\text{split}}(t)R^\theta_{t,i}$、$h_{\text{del}}(t)\rho^\theta_{t,i}$ 抽分裂與刪除，刪除者移除、分裂者原地複製；不用樹與分支指標；QM9 用 $t=1-(\cos(\pi s)+1)/2$、1000 步（§3.5、F.1.3） | S8 |
| LO11 | 讀出實驗結果並附正確限定 | QM9 無條件 JSDm 中 BF Default、Multimodal FM*、TDJ 各是多少？能否由 Table 2 斷定 BF 的 designability 較高？ | Fig. 5（800k）：BF Default 0.080、Multimodal FM*（給真實長度）0.063、TDJ 0.120；400k 時 Default 0.112 對 Multimodal FM 0.071（Fig. 13）。Table 2：0.990 ± 0.009 對 0.972 ± 0.015；論文未做檢定，區間重疊不能推出顯著或不顯著，且兩組樣本長度一一配對（G.1.4），不能下結論 | S9 |
| LO12 | 列出設計選擇與常見錯誤 | 為何要避免 $t\to1$ 附近的分裂？內部分支的離散錨點是什麼？QM9 在 $\ell_0=1$ 時仍加入多少待刪除元素？ | 晚期分裂需要很大流速（§6、F.1.1）；La Proteina 因此把 Beta(1, 2) 縮放到 [0, 0.95]（G.1.2）；離散內部錨點為 mask token（A.4）；QM9 加入平均為 $x_1$ 長度 20% 的複本（F.1.2），這是設計選擇，消融未顯示其必要（Fig. 13） | S10 |

---

## 3. 頁面大綱

全頁單欄閱讀（文字欄 680–720px），元件放在加寬圖版（最大 1080px）。章節編號以 JetBrains Mono 顯示（`03 · 分裂與刪除的時間規則`）。視覺記號：一條 0 → 1 的水平時間軸，元素在軸上分叉成樹（Fig. 1 的形式），在 hero、C2、S7 重複出現。章節標題一律用陳述句。

| # | id | 標題 | 內容與順序 | 長度 |
| --- | --- | --- | --- | --- |
| S0 | `top` | Hero：〈Branching Flows：讓元素分裂與刪除的 flow matching〉 | 副標：「元素沿著二元樹分裂與刪除，因此生成時元素個數可以改變；模型只學每個元素的分裂率與刪除率。」三張事實卡（下）；靜態樹狀軌跡（C2 渲染器，seed 7、σ = 0.3、無控制項，`aria-hidden`，下方一行文字替代）；連結 arXiv、`../index.html#paper-699`、`bf-lineage-overview.html` | 1 螢幕 |
| S1 | `problem` | 01 · 元素個數事先未知時，固定長度模型必須事先指定元素個數 | 1.2 四點；未知長度中段取樣的定義與 CDR 例（LO1 答案寫入正文）；「軟」版本；Fig. 9 文字描述（CDR3 長度 7–29／7–40）。延伸：`bf-lineage-overview.html`、`bf-variable-length-prior-work.html` | 350–450 字 |
| S2 | `gm` | 02 · Generator Matching 以條件路徑訓練邊際過程 | $p,q,Z,p_{t\mid Z}$（§2.1 式）；generator 的定義一句（$\frac{d}{ds}\mathbb E[f(X_s)\mid X_t=x]$）與 jump generator $\int(f(y)-f(x))Q(dy;x)$；Bregman divergence 定義與「回歸條件目標學到後驗平均」（平方誤差例）；Auxiliary GM 一段。末尾可收合符號表。延伸：`bf-flow-matching-to-generator-matching.html`、`flow-matching-velocity-target.html` | 450–550 字 |
| S3 | `hazard` | 03 · Hazard 分布決定分裂與刪除在何時發生 | 開頭銜接句（步驟 3）；$H,F,S,h$；$\int_0^1h=\infty$ 的兩個方向（LO3）；$n$ 個 i.i.d. 事件已發生數為二項；Lemma B.1.1 的兩行推導與 Cor. B.1.2；Thm B.1.3 的 quantile（LO4，含數例 0.591）；Beta(1,b) 閉式〔本頁推導〕；刪除為 $R=1$ 特例。C1。延伸：`psi-ctmc-discrete-diffusion-samplers.html` | 700–800 字 + C1 |
| S4 | `z` | 04 · 輔助變數 Z 用一片二元樹森林連接 x₀ 與 x₁ | $X_t,E,\ell_0,\ell_1$；ø、$X_1^{+ø}$、條件 1；平面樹、$w_i$（葉數）、條件 2、錨點；抽樣順序；$X_1$ 可還原（LO2 答案）；三種合併策略（A.3、F.2）；A.1–A.4 的實際方案（小表）；Fig. 2 森林圖（可點葉，見 4.5） | 550–650 字 + Fig. 2 森林圖 |
| S5 | `path` | 05 · 條件路徑沿樹演化，在分叉處原地複製 | §3.2 四件事（LO5、LO6 答案，含作者推測的兩個原因）；分支指標 $g_t$ 與 split/del 運算；為何需要 $g_t$；§3.3 遞迴抽樣與 $O(L_1^{+ø})$（LO7）；布朗橋轉移式（〔本頁設定〕＋〔本頁推導〕）；〔本頁推導〕分裂數 Binomial。C2（基本模式）。延伸：`bf-forest-z-and-conditional-path.html` | 700–800 字 + C2 |
| S6 | `loss` | 06 · 模型輸出三組逐元素的量，損失是三個 Bregman divergence 之和 | E.2 線性參數化（文字＋一式）；Eq. (1)（窄螢幕拆三行）；X1-prediction 的意義、兩個損失即 Poisson／Bernoulli 負對數概似（LO8）；base 目標是錨點；結尾一句「回到 C2 展開『條件目標』，可以看到每個元素的 $R^{Z,G}$、$\rho^{Z,G}$、錨點」並附錨點連結 `#c2`。延伸：`bf-loss-and-design-space.html` | 450–550 字 |
| S7 | `marginal` | 07 · 模型只看 Xₜ，學到的是條件目標的後驗平均 | Lemma E.3.1、Thm E.3.2、Thm E.3.4、Remark E.3.5（敘述在正文，證明步驟收進 `<details>`）與梯度恆等式（含〔本頁推導〕仿射理由）；計數流（App. B.1）的損失 Eq. (2) $D_R=R^\theta-R^{z_c}\log R^\theta$ 與邊際 generator（App. B.1.3）：在此首次定義 $\mu_{z_c\mid n_t}:=\mathbb E[Z_c\mid N_t=n_t]$ 與邊際剩餘數 $\bar R_t(n_t)=\mu_{z_c\mid n_t}-n_t$；Poisson 與兩點先驗〔本頁推導〕、$b-a\log b$ 的最小值（LO9）；R12 玩具與論文模型的差距一段。C3 | 550–650 字 + C3 |
| S8 | `sampling` | 08 · 生成時逐步抽分裂與刪除，不需要樹 | §3.5 訓練與取樣兩個演算法框（≥ 768px 兩欄：左步驟、右說明）；時間格點（LO10）；未指明之處；base 過程：OU（Eq. (3)–(4)）、DFM 區間版本與 $t_0$ 消去〔本頁推導〕、SO(3) 一句。延伸：`bf-discrete-flow-matching-ctmc.html`、`mdlm-masked-diffusion-objective.html`、`discrete-diffusion-foundations-d3pm.html` | 450–550 字 |
| S9 | `results` | 09 · 實驗結果：補全與抗體任務接近給定長度的 oracle | QM9 Fig. 5 摘錄表（7 列 × JSDm、#Atoms、Mol. weight、Unique）、completion 3 列、400k 對照（Default 0.112 vs Multimodal FM 0.071）、抗體 Table 1、La Proteina Table 2（附 Wald 重算〔本頁推導〕與「論文未檢定」）、蛋白質文字（至多 14 + 14〔本頁推導〕、15/20）；LO11 答案寫入正文；每個數字註明表、列與訓練長度；誤讀提醒（ADiT Mol. weight、TDJ Unique、Edit Flows 為自行實作、TDJ 原因為作者推測） | 500–600 字 + 3 表 |
| S10 | `design` | 10 · 設計空間、實作設定與常見錯誤 | §6 三類選擇；Fig. 13 消融摘錄表（15 列 JSDm、#Atoms）；步驟 13 實作表（< 640px 改堆疊卡片）；8 條常見錯誤；LO12 答案寫入正文 | 450–550 字 + 2 表 |
| S11 | `history` | 11 · 研究脈絡 | 時間線（6.6）＋一段：flow matching → Generator Matching → 離散 DFM → 變長前作（TDJ、Edit Flows、DrugFlow、OneFlow）→ 本文 | 時間線 + 120 字 |
| S12 | `next` | 12 · 限制與延伸閱讀 | 步驟 14；筆記清單（6.6）；arXiv | 200 字 + 清單 |
| — | — | 頁尾 | 引用格式、arXiv；固定導覽列 `#pm-bar` | — |

Hero 事實卡（不使用未定義術語）：
1. 「生成過程中，元素可以原地複製成兩個（稱為分裂），或被刪除；所以起點與終點的元素個數可以不同。」
2. 「訓練時用一片二元樹（每個節點至多分成兩支的樹）把起點元素連到資料元素；模型不學樹，只學每個元素在生成結束前還會分裂幾次、會不會被刪除。」
3. 「同一框架可搭配離散、連續與旋轉等狀態；論文在小分子、抗體序列與蛋白質結構上示範。」

桌機（≥ 1024px）左側 sticky 章節目錄；< 1024px 頂部橫向章節列（沿用參考頁 `initToc`）。

---

## 4. 互動元件規格

### 4.0 共用

- 數學核心全部來自 `verify/core.js`（逐字複製；`module.exports` 那行刪除）。PRNG：`mulberry32(seed)`；`gauss(r)` 為 Box–Muller，每次取兩個均勻數，只用 cos 分支；`hashSeed(s)=Math.imul(s,2654435761)>>>0` 產生去相關的 seed（平均線、雜訊下限、selfTest 的獨立 seed 檢查用）。
- hazard 預設組（C1、C2、C3 共用 `hazard(b,c)`）：`U(0,1)`＝(1,1)；`Beta(1,3/2)`＝(1.5,1)（QM9 分裂）；`Beta(1,2)`＝(2,1)（抗體分裂）；`Beta(1,2) 縮放到 [0,0.95]`＝(2,0.95)（La Proteina，只在 C1）。實作 $S(t)=\max(0,1-t/c)^b$、$F=1-S$、$h=b/(c-t)$（$t\ge c$ 時為 ∞）；`max(0,·)` 防止 $t>c$ 時負底數配非整數 $b$ 得 NaN。所有預設 $b\ge1$，故 $V_t$ 密度在 $y\to c$ 有界。
- 每個圖版底部一行來源說明（例：「讀數由本頁依 Thm B.1.3 即時計算；Beta(1, b) 閉式為本頁推導」）。
- 數值顯示：機率與時間 3–4 位小數；不可能狀態顯示「—」（不顯示 NaN）。
- **SVG 與動態 DOM 不用 TeX**：圖上標籤、讀數、C2 狀態表、C3 讀數一律用純文字與 Unicode（例：「x₁⁽²⁾」「R^{Z,G}」寫成「R（條件目標）」、「ρ」「λS(t)」「a₆」）；需要上下標時用 `<tspan baseline-shift="sub|super" font-size="10">`。只有靜態正文與靜態表頭用 KaTeX。SVG 文字最小 12px，上下標 ≥ 10px。

### C1 · 分裂等待時間：i.i.d. 事件時間與閉式 quantile（S3）

- **教的概念**：hazard rate 的形狀；剩 $R$ 個事件時下一事件時刻 $V_t$ 的分布；「$R$ 個 i.i.d. 時間取最小」與 Thm B.1.3 的 quantile 公式給出相同分布；刪除是 $R=1$。
- **輸入**：分段按鈕 hazard（4 個預設，預設 Beta(1,3/2)）；滑桿 $R\in\{1,\dots,20\}$，預設 3；滑桿 $t\in[0,0.9]$，步長 0.01，預設 0.5；按鈕「重新抽樣」（seed 由 1 起每次 +1）。
- **計算**（`c1Stats`、`c1MC`）：$h(t)=b/(c-t)$；$S(t)=\max(0,1-t/c)^b$；$\mathbb E[V]=t+\frac{c-t}{bR+1}$；中位數 $c-(c-t)2^{-1/(bR)}$；密度 $f_V(y)=\frac{bR}{c-t}\big(\frac{c-y}{c-t}\big)^{bR-1}$，$y\in[t,c)$。MC：$N=2000$；先抽 $N$ 個 quantile 樣本 $c-(c-t)(1-U)^{1/(bR)}$，再抽 $N\times R$ 個條件時間 $c-(c-t)(1-U)^{1/b}$ 逐組取最小（抽樣順序固定，驗收依此）。
- **顯示**：左上 $S(t)$（實線）與 $F(t)$（虛線）於 $[0,1]$；左下 $h(t)$，縱軸固定 [0, 20]，超出部分截斷並在右端標「→ ∞（t → c）」；兩圖以垂直細線標目前 $t$；$c=0.95$ 時在 0.95 畫垂直虛線標「支撐終點」。右圖：橫軸 $[t,c]$，40 等寬 bin；quantile 樣本畫實心長條，min-of-R 樣本畫空心階梯線（線型區分，不只靠顏色）；閉式密度畫 `--accent` 粗線；縱軸自動到 $1.1\times\max(f_V(t),\text{最高 bin})$。讀數：$h(t)$、$S(t)$、$\mathbb E[V]$、中位數、兩組 MC 平均（MC 平均與閉式相差約 0.002，屬 2000 樣本的取樣誤差，讀數旁一行註明）。
- **數值保護**：$t$ 上限 0.9 < $c$，分母 $c-t\ge0.05$；$S$ 以 `max(0,·)` 夾住；$bR\ge1$ 所以 $f_V$ 有限；$U\in[0,1)$ 使 $1-U>0$。
- **讀者應觀察到**：(1) $R$ 越大，下一事件越早；(2) 兩組直方圖與閉式密度重合（Thm B.1.3）；(3) $t$ 接近支撐終點時等待時間縮短，$h$ 發散；(4) U(0,1)、$R=1$ 時 $V$ 在 $[t,1]$ 均勻（刪除的情形）。

### C2 · Fig. 2 森林上的條件路徑（S5；條件目標欄在 S6 才請讀者展開）

- **教的概念**：給定 $Z$ 的條件路徑；分裂是原地複製；分裂速率 $(w-1)h_{\text{split}}$；刪除只在 deleted 分支；§3.3 的遞迴抽樣。進階區另外顯示時間 $t$ 的分支指標與三組條件目標（Eq. (1) 的訓練資料，S6 教）。
- **〔本頁設定〕**：一維連續元素；$x_1=(-1.4,-0.4,0.6,1.5)$；$X_1^{+ø}$ 共 5 片葉，第 2 片為待刪除元素，值複製 $x_1^{(2)}=-0.4$（插在模板左側，A.2）；$x_0^{(k)}\sim\mathcal N(0,1)$；base 為變異數 $\sigma^2$ 的布朗橋（頁面寫明不是論文預設 OU）；刪除 hazard 固定 U(0,1)（QM9 預設）；時間格點 200（$j/200$）。
- **基本輸入（預設可見，S5 只用到這些）**：滑桿 $t\in[0,1]$，步長 0.005，預設 0.5；按鈕「播放」（4 秒由 0 到 1；播放中拖動 $t$ 滑桿立即暫停；reduced-motion 時隱藏，改為「−0.05／+0.05」兩鈕）；滑桿 $\sigma\in[0,1.5]$，步長 0.05，預設 0.5；分段按鈕分裂 hazard：Beta(1,3/2)（預設）／U(0,1)；按鈕「重新抽樣」（seed 由 7 起每次 +1）。
- **進階輸入（`<details id="c2-adv">`「進階：樹的選擇與條件目標」，預設收合；S6 結尾以連結請讀者展開）**：下拉選單樹：「Fig. 2 的樹」（預設）／「均勻相鄰合併（A.3）」／「Rich-get-richer（α = 1）」／「Proximity weighted」；分段按鈕 $L_0\in\{1,2,3,4\}$，預設 2（選 Fig. 2 時鎖定 2；在 Fig. 2 下改 $L_0$ 自動切到均勻相鄰合併，並在 live region 宣告「Fig. 2 的樹只有 2 棵，已改用均勻相鄰合併」）；分段按鈕錨點：加權平均（預設）／隨機子節點；勾選「顯示條件目標欄」（展開進階區時自動勾選）。
- **計算**（`c2Sample`、`c2State`、`buildForest`、`c2MeanSplits`）：
  - 抽樣順序（驗收依此）：(1) $L_0$ 個 `gauss` 作為 $x_0$；(2) 建森林：Fig. 2 依序建 $n_6=(1,2)$、$n_7=(4,5)$、$n_8=(3,n_7)$；其他策略反覆合併相鄰對直到剩 $L_0$ 個：均勻 `i = floor(r()*(m-1))`；rich-get-richer 依 $(w_i+w_{i+1})^1$ 比例抽；proximity 取 $|a_i-a_{i+1}|$ 最小者（差距 < 1e-9 視為平手取最左；論文為容差帶內隨機，頁面註明簡化）；新節點編號 6、7、…；(3) 合併時立即算錨點：加權平均 $\frac{w_La_L+w_Ra_R}{w_L+w_R}$，或隨機子節點（以機率 $w_L/(w_L+w_R)$ 取左，消耗一個 `r()`）；deleted 葉的錨點＝其值；(4) 依樹序、深度優先（先 ↑ 後 ↓）模擬每條分支。
  - 一條分支（起點 $(s,x_s)$，前方節點 $n$）：內部節點 $V=1-(1-s)(1-U)^{1/(b(w_n-1))}$；deleted 葉 $V=1-(1-s)(1-U)$；surviving 葉 $V=1$。路徑：對格點 $u=j/200$，$s<u<V$ 依序以布朗橋轉移走一步（每步消耗一次 `gauss`，$\sigma=0$ 時也消耗，所以改 $\sigma$ 不改事件時間）；內部／刪除分支最後走到 $V$；surviving 葉最後一點設為 $(1,a_n)$（不抽樣，終點精確）。分裂則以 $(V,x_V)$ 遞迴兩子分支，分支指標附加 ↑、↓。
  - 資料結構（`c2Sample` 回傳）：`{x0:number[], roots:Node[], segs:Seg[], events:Ev[]}`；`Node={label:string, lo:int, hi:int, w:int, a:number, del:bool, left:Node|null, right:Node|null}`（`lo..hi` 為子樹葉的索引範圍，葉的 `left=right=null`）；`Seg={node:Node, tree:int(1起), path:string(↑↓), t0, t1, type:'split'|'del'|'leaf', pts:[[t,x],…]}`；`Ev={type:'split'|'del', label, t, x}`（DFS 順序）。`c2State(sample,t)` 回傳依平面序排序的 `[{x, lo, g:'(k, <…>)', R, rho, a, label}]`。
  - 狀態 $t$：存活條件 $t_0\le t<t_1$（surviving 葉在 $t=1$ 亦存活）；值取該分支上時間等於 $t$ 的格點；依節點最左葉序排序（平面序）。每個元素的條件目標：$R=w_n-1$（葉為 0）、$\rho=\mathbb 1[n\text{ 為 deleted 葉}]$、錨點 $a_n$、$g=(\text{樹},\langle\text{路徑}\rangle)$。
  - 期望分裂數〔本頁推導〕：$(5-L_0)\,F_{\text{split}}(t)$；另以 `c2MeanSplits`（200 個 `hashSeed(1..200)` 樣本、$\sigma=0$）算平均分裂數曲線（在 $t=j/50$ 取 51 點），快取 key 為（樹策略、$L_0$、錨點、hazard）。
- **顯示**：
  - 主圖：橫軸 $t\in[0,1]$、縱軸 $[-3,3]$（clipPath 裁切）。每棵樹一個系列色＋線型（樹 1 實線、樹 2 長虛線、樹 3 點線、樹 4 點虛線），根處直接標「樹 k」；deleted 葉的分支末段為細虛線並以 × 標刪除點；分裂點畫實心圓；$t=0$ 的 $x_0$ 為方塊；$t=1$ 的 $x_1$ 為圓並標「x₁⁽ⁱ⁾」；待刪除值在右邊界畫空心圓標「ø」；內部錨點在右側欄（$t$ 軸外 48px）畫空心菱形並標「a₆」「a₇」…。目前 $t$ 以垂直線標示，存活元素畫大點。選取一個元素時畫點虛線連到其錨點。
  - 右（≥ 900px）或下：森林小圖（與 S4 森林圖同一個 `forestLayout`；目前 $t$ 時被元素佔據的分支加粗）。
  - 下方小圖：分裂累計數 vs $t$：本次樣本（階梯線）、200 個樣本的平均（細點線）、期望 $(5-L_0)F(t)$（`--accent` 實線）；圖下一行：「單一樣本是一條隨機階梯，不會貼合期望；200 個樣本的平均才會接近期望曲線。」
  - 元素表（caption「時間 t 的元素」）：基本欄 $i$、值 $x$；勾選「顯示條件目標欄」後加欄：分支 $g$、前方節點、R（$=w-1$）、ρ、錨點 $a$。< 640px 時改為每個元素一張堆疊卡片（同欄位，一列一項）。讀數：$L_t$、已分裂數、已刪除數；條件目標欄開啟時加 $\sum_iR_i$（＝剩餘分裂數）。
- **數值保護**：布朗橋分母 $1-\tau>0$（只在 $\tau<1$ 時走步）；變異數取 $\max(0,\cdot)$；$U=0$ 時 $V=s$（長度 0 的分支，可接受）；$L_0<5$ 恆成立（條件 1）。
- **讀者應觀察到**：(1) 每次分裂都是同一值的兩個複本，之後各自走向不同錨點；(2) 無論 seed，$t=1$ 時恰為 4 個元素且等於 $x_1$；(3) 待刪除元素的分支在其隨機刪除時刻 $V\sim U(s,1)$（$s$ 為父節點分裂時刻）結束，該時刻嚴格早於 $t=1$；(4) Beta(1, 3/2) 的分裂比 U(0,1) 早（$F$ 較大）；(5) $\sigma=0$ 時路徑是朝錨點的折線，加大 $\sigma$ 只改變值、不改事件時間；(6)（進階，S6 後）表中 $\sum R$ 等於尚未發生的分裂數。

### C3 · 邊際化的可算例子：計數流（S7）

- **教的概念**：模型不知道 $z_c$；最小化 Poisson 型 Bregman 得到的是後驗平均剩餘數 $\bar R_t(k)=\mathbb E[Z_c\mid N_t=k]-k$（App. B.1.3）；以 $h(t)\bar R_t$ 為速率的 Euler 抽樣在 $t=1$ 重現先驗分布。這是 Branching Flows「樹被邊際化」的一維版本：一棵樹的分裂總數就是一個計數。圖版明寫：這裡的 $R_t$ 是精確貝氏後驗（模型完美學到時的值），不是訓練出的網路。
- **輸入**：分段按鈕先驗：兩點（預設）／Poisson；兩點：$n_1\in\{0..20\}$ 預設 3、$n_2\in\{0..30\}$ 預設 12、$\pi=P(Z_c=n_2)\in[0.05,0.95]$ 步長 0.05 預設 0.5（$n_1=n_2$ 時自動成為單點先驗並在讀數註明；$n_1>n_2$ 允許，圖上依數值排序顯示）；Poisson：$\lambda\in[1,15]$ 步長 0.5 預設 8（截斷到 $N_{\max}=60$ 後重新正規化，尾部 < 1e-16）；hazard 分段：Beta(1,3/2)（預設）／U(0,1)／Beta(1,2)；滑桿 $t\in[0,0.99]$ 步長 0.01 預設 0.3；滑桿 $k\in\{0..k_{\max}\}$ 預設 2（$k_{\max}$ 只決定圖 A 的顯示範圍：兩點取 $\max(n_1,n_2)$，Poisson 取 $\lceil\lambda+4\sqrt\lambda\rceil$），也可點長條；按鈕「重新模擬」（seed 由 1 起每次 +1）。
- **計算**（`prior`、`posterior`、`c3Euler`、`priorTV`、`bregLoss`；$N_{\max}=60$）：
  - 後驗以對數計算：$\log w_n=\log p_n+\log\binom nk+k\log F+(n-k)\log S$（$n\ge k$、$p_n>0$；$k=0$ 時 $k\log F$ 項記 0，$n=k$ 時 $(n-k)\log S$ 記 0），減最大值後指數化正規化；邊際 $P(N_t=k)=e^{m}\sum e^{\log w_n-m}$。無有效 $n$ 時為不可能狀態。$\log n!$ 預先累加成表。
  - $\bar R_t(k)=\sum_nw_nn-k$。
  - 損失曲線 $L(b)=\sum_nw_n\big(b-(n-k)\log b\big)$，$b\in[0.05,\max(4,2\bar R_t+2)]$，200 點。
  - Euler：$t_j=1-(\cos(\pi j/N)+1)/2$，$N=1000$；預先算 $\bar R_t$ 表，$j<N$（涵蓋所有 cosine 格點，最後一點 $t_{N-1}=1-(1-\cos(\pi/N))/2\approx1-2.5\times10^{-6}$，$S>0$ 仍成立；滑桿上限 0.99 只限制圖 A、B 的顯示）、$k=0..N_{\max}$（整個範圍，$x$ 不會越界；不可能狀態記 0）；每次 run 從 $x=0$，$p=\min(1,\Delta t_j\,h(t_j)\,\bar R_{t_j}(x))$，`r() < p` 則 $x{+}1$；2000 次 run，記錄截斷（$\Delta t\,hR>1$）次數；另存前 20 次 run 的跳躍時刻畫軌跡。TV $=\frac12\sum_n|\hat p_n-p_n|$。
  - 雜訊下限：`priorTV(p, seed)` 以 `mulberry32(hashSeed(seed))` 用反 CDF 直接從先驗抽 2000 個，算其 TV。Euler 的 TV 與它並列；兩者同量級表示 Euler 的誤差小於 2000 樣本的取樣誤差。
- **顯示**：
  - 圖 A「$\bar R_t(k)$ 對 $k$」：長條；不可能狀態以「—」小刻度；下方細條帶畫邊際 $P(N_t=k)$（另一張小圖，不用雙縱軸）；選取的 $k$ 以 `--accent` 外框。Poisson 時另畫水平虛線 $\lambda S(t)$ 標「λS(t)」。
  - 圖 B「給定 $N_t=k$」：上半後驗 $P(Z_c=n\mid k)$（棒棒糖，橫軸只標非零 $n$，最多標 5 個刻度，其餘以短刻度）；下半損失曲線 $L(b)$，$b=\bar R_t(k)$ 處 `--accent` 點與垂直線，橫軸最多 5 個數字刻度。$\bar R_t(k)<10^{-9}$ 時改顯示「下確界在 b → 0，取不到（與 App. E.4 一致）」。
  - 圖 C「不知道 $z_c$ 的抽樣器」：左為 20 條階梯軌跡（橫軸 $t$）；右為 2000 次終值直方圖（長條）與先驗 $p_n$（空心圓點）。讀數：先驗平均、樣本平均、Euler TV、雜訊下限 TV（直接從先驗抽 2000 個）、截斷步數。圖下兩行：「兩個 TV 同量級：差異來自有限樣本。」「本頁用 1000 步 cosine 格點；$h=b/(1-t)$ 在 $t\to1$ 發散，最後幾步的 $\Delta t\,h$ 約為 $2b/(N-j)$，結果只對此格點驗證，不代表任意格點都成立。」
- **數值保護**：$t\le0.99$ 所以 $S>0$；$t=0$ 時 $F=0$ 只允許 $k=0$；log-sum-exp 防下溢；Euler 截斷到 1 並計數；狀態只會走到可能狀態（$p>0$ 需 $R>0$），仍以 $R=0$ 防護；$\bar R_t$ 表涵蓋 $0..N_{\max}$。
- **效能**：$\bar R_t$ 表 $1000\times61$ 次後驗、每次 $O(N_{\max})$（約 370 萬次運算）；Euler 2000 × 1000 步。只在先驗或 hazard 改變時重算（250ms debounce）；$t$、$k$ 只重畫 A、B。
- **讀者應觀察到**：(1) Poisson 先驗下長條全等高 $\lambda S(t)$：剩餘數與已發生數無關；(2) 兩點 {3, 12}、$t=0.3$：$k\ge4$ 時 $R=12-k$（只可能是 12），$k=3$ 時 5.767（兩者皆可能），$k=1,2$ 時約 2.3（偏向 3），$k=0$ 時 3.07；(3) 損失最小值恰在 $\bar R_t(k)$；(4) 抽樣器不知道 $z_c$，終值直方圖仍與先驗重合（TV 0.004，雜訊下限 0.006）；(5) $t=0$ 時只有 $k=0$ 可能，$R_0(0)=\mathbb E[Z_c]$。

### 4.4 無障礙（所有元件共用）

- 滑桿有 `<label>` 與 `aria-valuetext`；分段按鈕用 `aria-pressed`；下拉用原生 `<select>`。
- 讀數區 `aria-live="polite"`，只在 `change` 事件或輸入停止 500ms 後更新；C2 播放中不更新，停止後宣告一次「t = 0.50，4 個元素」。
- 系列一律以線型、標記形狀與直接文字標籤區分（樹的線型、刪除 ×、分裂實心圓、錨點菱形、MC 實心長條／空心階梯、先驗空心圓、平均細點線）。
- 不依賴 hover：C2 元素表與 S4 森林圖的葉用 roving tabindex（整組一個 tab 停駐點，上下／左右鍵移動，Enter 選取），點擊與觸控同效；C3 選 $k$ 可用滑桿或點長條。
- SVG `role="img"`＋描述目前狀態的 `aria-label`（同樣 debounce）；靜態 hero 圖 `aria-hidden` 並有文字替代。
- reduced-motion：以 `matchMedia('(prefers-reduced-motion: reduce)')` 判斷並監聽 `change`（執行中切換也生效）；取消 transition 與播放；深色模式所有系列色另有 dark 值（6.2）。

### 4.5 S4 森林圖（最小互動，不列為元件）

- Fig. 2 的森林（葉 1–5 在底、根 6、8 在上；節點標編號與 $w$；deleted 葉標 ×；左側標 $x_0^{(1)},x_0^{(2)}$ 對應兩個根）。
- 點擊或以鍵盤選一片葉：高亮其到根的路徑，並在圖下一行列出路徑上每個節點的 $w$ 與剩餘分裂數 $w-1$、該葉是 surviving 或 deleted、對應的 $X_1^{+ø}$ 元素（例：「葉 5：節點 8（w = 3）→ 節點 7（w = 2）→ 葉 5；surviving，對應 x₁⁽⁴⁾」）。live region 同樣 debounce。
- 與 C2 森林小圖共用 `forestLayout(roots, W, H)`（在 `verify/core.js`，頁面逐字複製）；S4 版本固定為 Fig. 2 的樹。
- **`forestLayout` 契約**：輸入 `roots`（`buildForest` 回傳的 Node 陣列）、SVG 實際寬 `W`、高 `H`、可選 `pad={l:24,r:24,t:36,b:40}`。演算法：葉依平面序等距，第 $i$ 片葉 $x=\text{pad.l}+(i+0.5)(W-\text{pad.l}-\text{pad.r})/n_{\text{leaves}}$；內部節點 $x$＝兩子節點 $x$ 的中點；高度 $\mathrm{ht}$（葉 0，父＝1＋子的最大值），$y=H-\text{pad.b}-\mathrm{ht}\cdot(H-\text{pad.t}-\text{pad.b})/\max\mathrm{ht}$，所以葉都在底線、最高的根在頂線（$y$ 是樹高，不是時間）。回傳 `{nodes:[{node,tree,path,depth,x,y}], edges:[{parent,child}], stems:[{root,tree,x,y0,y1}], W, H}`；`edges` 是父子節點物件對，直線連接；`stems` 是從 $x_0^{(k)}$ 標籤（$y_0=\text{pad.t}-24$）到根的垂直線。
- **繪製**：節點畫半徑 11 的圓，圓內標節點編號；內部節點右側標「w=3」；葉下方標「x₁⁺⁽ⁱ⁾」，deleted 葉改畫 × 並標「ø」；stem 上端標「x₀⁽ᵏ⁾」。高亮路徑：選取葉到根的 edges 與 stem 加粗為 3px 並用 `--accent`，其餘線 1.5px `--line`。
- **尺寸**：S4 圖 `H=260`、C2 小圖 `H=180`；`W` 一律取容器實際寬（下限 300），視窗寬度改變時重算版面，文字維持 12–13px，不用 viewBox 縮放。$W<480$ 時隱藏「w=」標籤（點葉後的說明行仍列出 $w$），葉標籤改為只寫 $i$。
- 驗收：Fig. 2、$W=640$、$H=260$ 時節點座標為 1 (83.2, 220.0)、2 (201.6, 220.0)、6 (142.4, 128.0)、3 (320.0, 220.0)、4 (438.4, 220.0)、5 (556.8, 220.0)、7 (497.6, 128.0)、8 (408.8, 36.0)；stem 1：$x=142.4$，$y$ 12 → 128；stem 2：$x=408.8$，$y$ 12 → 36；共 6 條 edge（±0.1）。

---

## 5. 驗收數值表

全部由 `node verify/check.js` 產生（與頁面同一份 `core.js`）。同一 PRNG 與算法，容許誤差只涵蓋浮點加總順序與 `Math.pow`／`Math.cos` 末位差異。

**C1**（seed 1，$N=2000$）：

| hazard（b, c） | R | t | h(t) | S(t) | E[V] | 中位數 | MC quantile 平均 | MC min-of-R 平均 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Beta(1,3/2)（1.5, 1） | 3 | 0.5 | 3.0000 | 0.3536 | 0.5909 | 0.5714 | 0.5887 | 0.5922 |
| Beta(1,3/2)（1.5, 1） | 1 | 0 | 1.5000 | 1.0000 | 0.4000 | 0.3700 | 0.3932 | 0.3984 |
| U(0,1)（1, 1） | 1 | 0.5 | 2.0000 | 0.5000 | 0.7500 | 0.7500 | 0.7466 | 0.7492 |
| Beta(1,2)（2, 1） | 5 | 0.2 | 2.5000 | 0.6400 | 0.2727 | 0.2536 | 0.2708 | 0.2712 |
| Beta(1,2) [0,0.95]（2, 0.95） | 3 | 0.5 | 4.4444 | 0.2244 | 0.5643 | 0.5491 | 0.5627 | 0.5653 |
| Beta(1,3/2)（1.5, 1） | 20 | 0.9 | 15.0000 | 0.0316 | 0.9032 | 0.9023 | 0.9031 | 0.9033 |

容許：閉式 ±1e-4；MC 平均 ±5e-4 是對上表「記錄的 MC 值」的重現誤差（同 PRNG、同抽樣順序），不是對閉式的誤差（MC 與閉式本來就差約 0.002）；另檢查 $f_V$ 在 $[t,c]$ 的積分 = 1 ± 1e-3。夾住檢查：$(b,c)=(2,0.95)$ 與 $(1.5,0.95)$ 在 $t=0.97$ 時 $S=0$、$F=1$（不得為 NaN）。

**C2**（Fig. 2 樹、加權平均錨點）：錨點 $a_6=-0.9000$、$a_7=1.0500$、$a_8=0.5667$；$w_6=2$、$w_7=2$、$w_8=3$。seed 7、Beta(1,3/2)、$\sigma=0.5$：$x_0=(0.1420,-0.8643)$；事件（DFS 順序）：節點 6 分裂 $t=0.3882$、$x=-0.6668$；節點 2 刪除 $t=0.8300$、$x=-0.3140$；節點 8 分裂 $t=0.1732$、$x=-0.4717$；節點 7 分裂 $t=0.8476$、$x=0.8943$。$\sigma=0$ 同 seed 事件時間完全相同。狀態：

| t | $L_t$ | 元素（g, x, R, ρ, a） |
| --- | --- | --- |
| 0.25 | 3 | (1,⟨⟩) −0.558, 1, 0, −0.900；(2,⟨↑⟩) −0.319, 0, 0, −0.400；(2,⟨↓⟩) −0.474, 1, 0, 1.050 |
| 0.5 | 4 | (1,⟨↑⟩) −1.002, 0, 0, −1.400；(1,⟨↓⟩) −0.705, 0, 1, −0.400；(2,⟨↑⟩) −0.411, 0, 0, −0.400；(2,⟨↓⟩) 0.024, 1, 0, 1.050 |
| 1 | 4 | −1.400、−0.400、0.600、1.500（g = (1,⟨↑⟩)、(2,⟨↑⟩)、(2,⟨↓↑⟩)、(2,⟨↓↓⟩)） |

容許：值 ±1e-3、時間 ±1e-4。統計檢查（seed 1–4000，Fig. 2 樹）：

| hazard | t | E[分裂數]（閉式） | MC | P(已刪除)（閉式〔本頁推導〕$\int_0^tf_{\text{split}}(s)\frac{t-s}{1-s}ds$） | MC | E[$L_t$] | MC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Beta(1,3/2) | 0.25 | 1.0514 | 1.0702 | 0.0490 | 0.0563 | 3.0024 | 3.0140 |
| Beta(1,3/2) | 0.5 | 1.9393 | 1.9647 | 0.2071 | 0.2100 | 3.7322 | 3.7548 |
| Beta(1,3/2) | 0.75 | 2.6250 | 2.6265 | 0.5000 | 0.4945 | 4.1250 | 4.1320 |
| U(0,1) | 0.5 | 1.5000 | 1.5083 | 0.1534 | 0.1520 | 3.3466 | 3.3563 |

容許（MC 對閉式）：分裂 ±0.04、刪除 ±0.02、$L_t$ ±0.05。上表 MC 在 $t=0.25$ 略高於閉式，屬取樣誤差（分裂數標準誤約 0.0125）：以去相關 seed `hashSeed(1..K)` 重做：

| K | t | 分裂數 MC | 閉式 | 已刪除 MC | 閉式 |
| --- | --- | --- | --- | --- | --- |
| 4000 | 0.25 | 1.0790 | 1.0514 | 0.0500 | 0.0490 |
| 4000 | 0.5 | 1.9455 | 1.9393 | 0.2155 | 0.2071 |
| 40000 | 0.25 | 1.0548 | 1.0514 | 0.0485 | 0.0490 |

K = 40000 時差距縮到 0.003，確認閉式與抽樣器一致。C2 平均線 `c2MeanSplits`（200 個 hashSeed、Fig. 2、Beta(1,3/2)）：$t=0.25$ 為 1.0850、$t=0.5$ 為 1.9350（±1e-9，同 PRNG）。不變量（3 種策略 × $L_0\in\{1..4\}$ × 2 種錨點 × 50 seeds 全部通過）：根數 $=L_0$；$t=1$ 恰 4 元素且等於 $x_1$（±1e-12）；分裂總數 $=5-L_0$；任一 $t$ 的 $\sum R=$ 剩餘分裂數。參考樹：proximity、$L_0=2$ → 葉 1–3｜4–5；proximity、$L_0=1$ 根錨點 −0.0200。

**C3**（兩點 {3, 12}、π = 0.5、Beta(1,3/2)）：

| t | k = 0 | 1 | 2 | 3 | 4 | 5 | 8 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 7.500 | — | — | — | — | — | — | — | — |
| 0.3 | 3.072 | 2.283 | 2.362 | 5.767 | 8.000 | 7.000 | 4.000 | 1.000 | 0.000 |
| 0.7 | 3.000 | 2.000 | 1.000 | 0.000 | 8.000 | 7.000 | 4.000 | 1.000 | 0.000 |

$t=0.3$、$k=2$：$P(Z_c=3\mid k)=0.8487$、$P(Z_c=12\mid k)=0.1513$、$P(N_t=2)=0.17771$；損失 $\arg\min_b$（網格 0.001）$=2.362$。Poisson λ = 8、Beta(1,3/2)：$t=0.3$ 時任何可能 $k$ 的 $\bar R=4.6853$，$t=0.7$ 時 1.3145（$=\lambda S(t)$）。容許：上方主表與本段所有 $\bar R$、後驗與邊際機率皆 ±1e-3（同一算法，只差浮點）；「—」必須完全一致（不可能狀態）。

Euler（seed 1、2000 runs、N = 1000）：

| 先驗、hazard | 先驗平均 | 樣本平均 | Euler TV | 雜訊下限 TV（直接抽 2000 個） | 截斷步數 |
| --- | --- | --- | --- | --- | --- |
| 兩點 {3,12}、π=0.5、Beta(1,3/2) | 7.500 | 7.536 | 0.0040 | 0.0055 | 0 |
| 兩點 {3,12}、π=0.5、U(0,1) | 7.500 | 7.446 | 0.0060 | 0.0055 | 0 |
| 兩點 {0,20}、π=0.3、Beta(1,2) | 6.000 | 6.110 | 0.0055 | 0.0025 | 0 |
| Poisson λ=8、Beta(1,3/2) | 8.000 | 8.028 | 0.0214 | 0.0292 | 0 |
| Poisson λ=15、U(0,1) | 15.000 | 14.990 | 0.0285 | 0.0380 | 0 |

容許：樣本平均 ±0.01、兩個 TV 各 ±0.005（同 PRNG；末位差可能翻轉極少數比較）。判準：Euler TV < 雜訊下限 TV + 0.02（取代舊的固定 0.06 上限；Poisson 先驗的 TV 較大是因為支撐格數多，2000 樣本本身就有約 0.03 的 TV）。其他檢查：$n_1>n_2$ 與交換後的先驗相同；$n_1=n_2=7$ 時 $p_7=1$；Poisson λ = 15 截斷後總和 = 1 ± 1e-12；兩點 {0, 30}、U(0,1) 的 Euler 終值最大為 30（不越界），TV 0.0020。

---

## 6. 實作計畫（只列新增；其餘沿用 `tutorials/prediction-targets-k-diff.html` 的外殼）

### 6.1 沿用

單檔 HTML；CSS tokens、appbar、主題切換（`pm-theme`）、`initToc` 章節目錄、`.plate`／`.plate-h`／`.plate-f`／`.ctl`／`.seg`／`.chip`／`.readout`／`.tscroll`／`.qa`／`.check`（`<details>` 檢查題）、`.eq`＋`.eq-n` 方程式列、`#pm-bar`、KaTeX 0.16.9（cdnjs，defer，auto-render，`$…$`／`$$…$$`，SVG 內不用 TeX）、Google Fonts、`renderMath()`、`?test` 的 `selfTest()` 架構與 `#selftest` 輸出、resize 時重畫、reduced-motion 與深色模式規則、「本頁推導」pill 標籤。

### 6.2 新增 tokens

圖表系列色（只用在 SVG 資料系列）：`--c-t1` #3F6E8C／dark #8DB4D3、`--c-t2` #6B7A3A／#A9BC7C、`--c-t3` #7A4E8C／#C3A3D6、`--c-t4` #8C6A3F／#D2B48A。實作時確認在 `--surface` 上圖形對比 ≥ 3:1、作為文字 ≥ 4.5:1，不足就調明度並回寫本表。不新增介面強調色。

### 6.3 頁面結構與函式

```
<header class="appbar"> <nav class="toc"> <main> section#top … section#next </main> <footer> <nav id="pm-bar">
<script type="application/json" id="timeline-data">（notes/timeline.json 原樣貼入）</script>
<script>（core.js 原樣 → SVG 輔助 → initC1/C2/C3 → renderTimeline → selfTest → boot）</script>
```

- SVG 輔助（只寫用到的）：`el`、`scaleLin`、`linePath`、`stepPath`、`axis`。
- C1：`initC1()`，`state={preset,R,t,seed}`，`renderC1()`；MC 結果依 `(preset,R,t,seed)` 快取。
- C2：`initC2()`，`state={seed,policy,L0,anchorMode,b,sigma,t,sel,showTargets,playing}`；參數變動才重跑 `c2Sample`，$t$／`sel` 變動只呼叫 `c2State` 重畫；`renderC2(container, sample, t, opts)` 同時供 hero（`opts.static=true`）使用；播放用 `requestAnimationFrame`。
- C3：`initC3()`，`state={kind,n1,n2,pi,lam,hz,t,k,seed}`（`kind`＝先驗種類，`hz`＝hazard 預設）；`euler` 結果快取（key 為先驗＋hazard＋seed）；先驗／hazard 變動 debounce 250ms 後重算。
- S4 森林圖（4.5）：`initForest()`，以 `forestLayout(buildForest('fig2',2,'mean',null), W, 260)` 產生座標（契約見 4.5）；與 C2 森林小圖共用。
- **建置交接**：PRNG 的串流順序（`x0` → 建樹 → 錨點 → 各分支「先事件時間、再路徑」；C1 先 quantile 再 min-of-R；C3 Euler 與雜訊下限各用自己的串流）與 `mulberry32`、`gauss()`（Box–Muller、只取 cos 分支）一律以 `verify/core.js` 為準；頁面逐字複製該檔，不改寫，否則 §5 的同 seed 驗收值會失效。
- 窄螢幕（390px）：Eq. (1) 與 E.2 的 $\mathcal L^{\text{branch}}$ 在 < 640px 改為每項一行（`aligned`，三行），仍超寬時該 `.eq` 加 `\small`；`.katex-display` 可橫捲；四欄以上表格包 `.tscroll`，且 `.tscroll` 加 `tabindex="0" role="region" aria-label="<表名>（可橫向捲動）"`；符號表 < 640px 改兩欄（符號｜意義＋首次定義），長公式放在意義欄第二行；實作表與 C2 元素表 < 640px 改為堆疊卡片；C2 森林小圖 < 900px 移到主圖下方。

### 6.4 selfTest（`?test`）

以 `console.assert` 比對第 5 節（容許誤差同表）：C1 六列閉式與 MC 平均；C2 Fig. 2 錨點、seed 7 四個事件與 $t=0.5$ 狀態、$\sigma$ 不改事件時間、不變量（3 策略 × 4 個 $L_0$ × 2 錨點 × 10 seeds）、seed 1–1000 的 $t=0.5$ 平均分裂數 = 1.966 ± 0.002（同 PRNG 的實測值），且與閉式 1.939 相差 < 0.08；獨立 seed 檢查：`hashSeed(1..4000)` 的 $t=0.5$ 平均分裂數與閉式 1.939 相差 < 0.04；`c2MeanSplits` 在 $t=0.5$ 為 1.9350；C1 夾住檢查；`forestLayout` 的 Fig. 2 座標（4.5）；C3 表中 $t=0.3$ 的 9 個 $R$、Poisson $\lambda S(t)$、兩點 Beta(1,3/2) Euler 的平均與 TV、雜訊下限 TV 0.0055、Euler TV < 下限 + 0.02；`scrollWidth <= innerWidth`。輸出一行 `selfTest: N passed, M failed`。

### 6.5 文案與引用

- 繁體中文、台灣用語、字面學術語氣；不用比喻、反問、宣傳形容詞；章節標題用陳述句。用詞固定：「分裂」（split）、「刪除」（deletion）、「待刪除元素」、「錨點」（anchor）、「分支指標」（branch indicator）、「森林」、「平面樹」、「條件路徑／邊際路徑」、「常見錯誤」。專有名詞首次出現附英文。
- 「樹的分支與分叉」是字面的資料結構描述；正文不使用演化樹以外的類比（論文自身的 Felsenstein 類比可引用一句並註明出處）。
- 每個論文數字後註明出處；區分論文結果、作者解釋（「作者認為」）、〔本頁推導〕、〔本頁設定〕。第 1 節以外不得新增論文數字。

### 6.6 研究脈絡與延伸閱讀

- `timeline.json` 原樣嵌入（11 筆：2210.02747、2302.00482、2305.16261、2406.07524、2407.15595、2410.20587、2412.06264、2506.09018、2508.17815、2510.03506、2511.09465）。卡片呈現、排序、篩選 chip、左右捲動鈕、缺欄位與解析失敗的處理，全部沿用參考頁 `renderTimeline`。
- `TL_GROUP`（以 arXiv ID 為 key；不在表中歸「其他」）：

  | 類別 | arXiv ID | 卡片連到的筆記 |
  | --- | --- | --- |
  | 框架 | 2210.02747、2302.00482、2410.20587、2412.06264 | `bf-flow-matching-to-generator-matching.html` |
  | 離散 | 2407.15595、2406.07524 | `bf-discrete-flow-matching-ctmc.html` |
  | 變長前作 | 2305.16261、2506.09018、2508.17815、2510.03506 | `bf-variable-length-prior-work.html` |
  | 本文 | 2511.09465 | `bf-forest-z-and-conditional-path.html` |

- S12 延伸閱讀依總覽順序：`bf-lineage-overview.html`（總覽）、`bf-flow-matching-to-generator-matching.html`、`bf-discrete-flow-matching-ctmc.html`、`bf-variable-length-prior-work.html`、`bf-forest-z-and-conditional-path.html`、`bf-loss-and-design-space.html`；站內既有 `flow-matching-velocity-target.html`、`psi-ctmc-discrete-diffusion-samplers.html`、`mdlm-masked-diffusion-objective.html`、`discrete-diffusion-foundations-d3pm.html`。每項附筆記 frontmatter 的 `title`。
- 站內連結：在關聯圖中查看 → `../index.html#paper-699`；arXiv → `https://arxiv.org/abs/2511.09465`。

### 6.7 建置後自我檢查

截圖 390／768／1024／1440，加深色、鍵盤 focus、reduced-motion；依字體、留白、視覺層級、色彩、動態、微互動、響應式、原創性逐項評分並修正至無可見改進；`?test` 全數通過；以 `extract_page_text.py` 抽出正文，逐條確認 12 個 LO 的參考答案出現在指定章節的正文段落。

---

## 7. 風險與未決事項

| # | 項目 | 說明 | 處理 |
| --- | --- | --- | --- |
| R1 | 條件 1 的不等式 | §3.1 為 $L_1^{+ø}>L_0$（嚴格）；A.2 為 $\ell_1^{\text{group}}\ge\ell_0^{\text{group}}$（非嚴格、上標漏 $+ø$）。〔本頁推導〕A.2 的 Poisson 刪除數是隨機數，$\ell_0>\ell_1$ 時可能抽到小於 $\ell_0-\ell_1$，論文寫「To ensure this」但未說明是否重抽。 | 頁面以 §3.1 為準，S4 加一行註明 A.2 的寫法。 |
| R2 | $w_i$ 的定義 | §3.1 寫「number of descendants (including surviving and deleted)」，但 §3.2 的 $w_i-1$ 只在 $w_i$ = 子樹葉數時正確。 | 頁面定義為葉數並註明原文措辭；常見錯誤第 2 條。 |
| R3 | Thm B.1.3 證明排版 | 中間項漏 $R$ 次方，結論正確。 | S3 用結論式，註腳一句。 |
| R4 | $\rho^\theta$ 的時間 | B.2 寫「by time t」，§3.4 寫「by t = 1」；後者與損失一致。 | 頁面用「到 $t=1$ 前」。 |
| R5 | 論文未指明 | 訓練 $t$ 的分布 $D$；三項損失的相對權重；Eq. (1) 是否乘 $h(t)$（E.2 內積含 $h$）；一步內事件的抽法（機率 > 1、同步多次分裂、$t=1$ 收尾）。 | 頁面明寫未指明；C3 用 App. B.1.3 字面機率並截斷、顯示截斷次數〔本頁設定〕；不自行補論文數字。 |
| R6 | OU 細節 | $v_t$ 形式、橋密度未寫出（只說取自 Albano & Giorno）；G.1.5 的 $\beta=-0.001$ 未定義。 | C2 改用布朗橋並明寫；S8 只列論文給的參數。 |
| R7 | 訓練長度與同名列 | F.1.3 寫 500k batch；F.2 寫 Fig. 5 無條件 800k、條件與消融 400k；Fig. 13 圖說寫「400 iterations」（應為 400k）；「BF Default」在 Fig. 5（0.080、0.079）與 Fig. 13（0.112）數字不同；Multimodal FM 800k 0.063（帶未解釋星號）vs 400k 0.071。 | 每個數字標表、列與訓練長度；S9 註明 800k／400k。 |
| R8 | 圖表交叉引用錯誤 | §4.1「As shown … in Figure 4」實為 Fig. 5；Fig. 5 圖說「columns 2 to 10」但屬性欄有 10 個；Table 1 圖說指向 Fig. 6，與 Edit Flows 的比較圖其實在 Fig. 16。 | 頁面引用正確的圖號，不重述錯誤圖說。 |
| R9 | 「Deletions: 2x」 | 內容是 padding 由 20% 增為 100%（$X_1$ 平均長度變兩倍），不是刪除量兩倍。 | S10 消融表照論文描述寫明。 |
| R10 | 邊際化定理的有限 $G$ 假設 | E.3 假設 $|G|<\infty$；分支指標是任意長的 ↑/↓ 序列，論文未說明如何落入此假設〔本頁觀察〕。 | S7 照錄假設，加一句「論文未討論此點」。 |
| R11 | 結果的強度 | La Proteina 論文未檢定、基線長度配對且換了 base；蛋白質至多 14 + 14 個樣本、無基線；BranchSegment 不做定量評估；Edit Flows 為自行實作；「first」皆帶 to our knowledge。 | S9 逐項寫出限定，不寫「顯著優於」或「不顯著」。 |
| R12 | 玩具與論文模型的差距 | C2 是給定 $Z$ 的條件路徑（布朗橋、一維）；C3 是精確貝氏後驗，不是訓練出的網路；真正的邊際 Branching Flows（含連續座標）沒有閉式。 | 兩個圖版底部明寫；R12 內容寫進 S7 一段。 |
| R13 | 〔本頁推導〕的數量 | 共 15 項（hazard 條件的反方向、$n$ 個事件已發生數為二項、Beta 閉式、刪除 $V\sim U(t,1)$、Poisson Bregman 來源、兩個損失即負對數概似、Poisson thinning、兩點後驗、梯度仿射理由、子分支剩餘數、分裂數 Binomial、Fig. 2 刪除機率、布朗橋套用、$t_0$ 消去、至多 14 + 14 與 Wald 重算）。 | 一律加「本頁推導」pill 與一行依據。 |
| R16 | La Proteina 的統計解讀 | 獨立兩比例（不合併變異數）z = (0.990 − 0.972)/√(0.99·0.01/500 + 0.972·0.028/500) ≈ 2.09〔本頁推導〕，但 G.1.4 的基線長度一一配對，樣本不獨立；論文沒有做檢定。 | 頁面不寫「顯著」也不寫「不顯著」，只寫「論文未檢定，區間重疊不能推出任一結論」（LO11）。 |
| R17 | C3 的 Euler 收斂只在本頁格點驗證 | $h=b/(1-t)$ 在 $t\to1$ 發散；cosine 格點最後幾步 $\Delta t\,h\approx2b/(N-j)$，各測試設定截斷步數皆為 0，但這不是 $\Delta t\to0$ 的一致性證明。 | 圖版明寫只對 1000 步 cosine 格點驗證；以雜訊下限 TV 判斷誤差量級。 |
| R18 | C2 控制項數量與教學順序 | S5 只需要 $t$、σ、hazard、重新抽樣；條件目標與樹策略到 S6、S4 才有定義。 | 進階控制收進 `<details>`，S6 結尾連回 C2 請讀者展開；樹策略在 S4 正文先介紹。 |
| R14 | 筆記與時間線更新 | 建置前若 notes 有增減，`TL_GROUP` 與延伸閱讀需同步。 | 建置時重讀 `notes/`；未列入的 arXiv ID 歸「其他」並回報。 |
| R15 | 相對連結 | 建置位置與上線位置不同，站內連結在預覽時失效。 | 接受；預覽只檢查外部連結與頁內錨點。 |

---

## 8. 修訂紀錄（round 1，對應 `reviews/round1.md`）

| 項目 | 處理 |
| --- | --- |
| 1 [F1] | LO11 題目改為「能否斷定」，答案寫「論文未檢定；區間重疊不能推出顯著或不顯著；樣本長度配對（G.1.4）」；步驟 12、R11、R16 同步。 |
| 2 [F2] | 常見錯誤 3 改寫為「刪除是設計選擇，消融未顯示其必要」，引 A.2 推測語氣與 Fig. 13（0.100 vs 0.112；#Atoms 0.934 vs 0.973）；刪除「多餘的探索路徑」；註明「exploratory flow paths」只在 F.4。 |
| 3 [F3] | LO6 改問作者推測的兩個原因並標 §7「We suspect」；步驟 12 補第二個原因（離散原子類型轉連續向量）。 |
| 4 [P1] | C2 分成基本／進階（`<details id="c2-adv">`）；條件目標欄預設隱藏，S6 結尾連回；S4 正文與步驟 4 補三種合併策略。 |
| 5 [P2] | 原 S6 拆為 S6 `loss`（Eq. (1)、LO8）與 S7 `marginal`（E.3、計數流、C3、LO9），E.3 證明收進 `<details>`；之後章節順延為 S8–S12；S3 補二項分布一句；步驟 3 補兩個損失即 Poisson／Bernoulli 負對數概似。 |
| 6 [P3] | S3、S5 字數改 700–800；S3 加開頭銜接句。 |
| 7 [P4] | `hazard()` 改 $S=\max(0,1-t/c)^b$、$F=1-S$；4.0 寫明；check.js 加 $t=0.97,c=0.95$ 檢查。 |
| 8 [P5] | C3 觀察 (2) 改為「$k=1,2$ 約 2.3，$k=0$ 為 3.07」。 |
| 9 [P6+F9] | 新增 `priorTV` 雜訊下限並與 Euler TV 並列；判準改為「< 下限 + 0.02」；圖版明寫 $R_t$ 是精確後驗、不是學到的。 |
| 10 [P7] | Euler 的 $\bar R_t$ 表涵蓋 $k=0..60$；$k_{\max}$ 只管顯示；`prior()` 正規化（Poisson 截斷）、$n_1=n_2$ 合併、$n_1>n_2$ 依數值排序顯示（π 仍定義為 $P(Z_c=n_2)$，未改語意）。 |
| 11 [P8] | 4.0 新增「SVG 與動態 DOM 不用 TeX」規則、tspan 上下標、字級下限。 |
| 12 [P9] | C2 元素表 < 640px 改堆疊卡片；符號表兩欄；Eq. (1)、$\mathcal L^{\text{branch}}$ 窄螢幕每項一行並可加 `\small`；`.tscroll` 加 `tabindex`、`role`、`aria-label`（6.3）。 |
| 13 [P10] | S4 森林圖改為可點葉的最小互動（4.5），高亮祖先路徑並列出 $w$。 |
| 14 [F4] | S9 標題改為「補全與抗體任務接近給定長度的 oracle」；正文加 400k 對照 0.112 vs 0.071。 |
| 15 [F5] | 步驟 13 表拆成「訓練／取樣」兩列，La Proteina 取樣列照 G.1.5。 |
| 16 [F6] | 「14 + 14」改「至多 14 + 14（論文未報剩餘數）」。 |
| 17 [F7] | hazard 條件改為論文的充分條件，反方向標〔本頁推導〕；LO3 同步。 |
| 18 [F8] | E.4 的「原因」改為「與此一致（論文沒有把兩者連起來）」。 |
| 19 [F10] | C3 圖版與 R17 寫明 Euler 結果只對本頁格點驗證。 |
| 20 [F11] | 步驟 10 與 LO8 的 $R^\theta$ 改為「預測剩餘分裂數」；後驗平均只在 LO9／S7。 |
| 21 [F12] | 步驟 4 A.4 註明「以葉數計（本頁解讀）」。 |
| 22 [P11] | C2 寫出 `c2Sample` 回傳的資料結構（沿用 core.js 的欄位名）；Fig. 2 下改 $L_0$ 時 live region 宣告。 |
| 23 [P12] | 4.4：roving tabindex＋方向鍵；播放中拖滑桿暫停；reduced-motion 監聽 `change`；C3 圖 B 橫軸最多 5 個數字刻度。 |
| 24 [P13] | check.js 與 selfTest 加 `hashSeed` 獨立 seed 檢查（K = 4000 與 40000），確認 MC 偏高為取樣誤差；§5 加表。 |
| 25 [P14] | C2 分裂數小圖疊加 200 個樣本的平均線，並加一行說明單一樣本不應貼合期望。 |
| 26 [P15] | S1 標題改「必須事先指定元素個數」；Hero 卡片補「分裂」「二元樹」「在生成結束前」的定義。 |

沒有拒絕的項目。第 10 項只部分採納：$n_1,n_2$ 不在輸入端自動交換，以免改變讀者設定的 π 所指的值；顯示依數值排序，計算結果與交換無關（check.js 已驗證）。

## 9. 修訂紀錄（readiness NO-GO 後）

| 項目 | 處理 |
| --- | --- |
| 1 記號衝突 | 計數流的計數改寫為 $N_t$／$n_t$（步驟 3、LO4、LO9、C3、§5），$X_t$ 只保留給元素列表；符號表新增 $N_t,n_t$ 列並註明論文 App. B 寫 $X_t$；$X_t$ 列註明 S2 的一般過程即此列表、S8 的 OU 式另有註記。 |
| 2 未定義符號 | $h_{\text{inc}}$、$z_c/Z_c/p_{Z_c}$（步驟 3＋符號表）；$\mu_{z_c\mid n_t}$ 寫出定義式（步驟 3＋符號表）；$D^{\text{base}}_{t,X_t,i}$（步驟 10＋符號表）；$H_{\text{split}},F_{\text{split}},H_{\text{del}}$（步驟 5＋符號表）。 |
| 3 `forestLayout` | 移入 `verify/core.js`，4.5 寫出演算法、回傳結構、繪製與 390px 行為；check.js 輸出 Fig. 2 的座標，§5／4.5 列為驗收值，selfTest 檢查。 |
| a | §5 註明 MC ±5e-4 是對記錄值的重現誤差，不是對閉式。 |
| b | 6.3 新增「建置交接」：PRNG 串流順序與 `gauss()` 以 core.js 為準，逐字複製。 |
| c | 步驟 10 註明 Eq. (1) 不做元件，並說明省略 $h(t)$ 權重與 $t$ 的分布（R5）。 |
| 二次 readiness 1 | §3 S7 列改為 $\bar R_t(n_t)=\mu_{z_c\mid n_t}-n_t$。 |
| 二次 readiness 2 | Eq. (2)、$\mu_{z_c\mid n_t}$、邊際剩餘數統一在 S7 首次教（§3 S7 列寫明）；步驟 3 標註這三點延到 S7、S3 不出現；符號表 $\mu$、$\bar R_t$ 標 S7。 |
| 非阻擋 | 註明 §3 章節號優先於步驟 1–14；邊際剩餘數改名 $\bar R_t$（C3、LO9、步驟 3）；C3 表涵蓋全部 cosine 格點並註明；§6.3 C3 state 改為 `kind`（先驗）＋`hz`（hazard）。 |
| 三次 readiness 1 | $X_t$ 列移到 S2，註明從 S2 起指整個狀態列表；S8 的 OU 式改用 $X^{(i)}_t$。 |
| 三次 readiness 2 | 符號表加入 $G_t$、$\tilde X_t$、$\mathcal L^z_t$、$K$、$\langle\cdot,\cdot\rangle$、E.2 的 $R_t(x)/\rho_t(x)/F^{\text{base}}_t(x)$、$\sigma$。 |
| 三次 readiness 3–7 | $R^{Z,G_t}$ 改稱「剩餘分裂數」；S7 列寫出 Lemma E.3.1、Thm E.3.2、E.3.4、Remark E.3.5；R16 的 z 重算為 2.09；C3 主表容許 ±1e-3；C2 觀察 (3) 改為刪除分支在隨機刪除時刻結束。 |
