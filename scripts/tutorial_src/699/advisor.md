# Advisor notes — Branching Flows (arXiv 2511.09465v4)

對象：教學設計者（不是讀者）。凡標 〔顧問推導〕 者為我自己推的，論文沒有寫出；其餘數字與式子皆取自論文，附節號。
記號：`x1+ø` = 論文的 X1^{+ø}（插入「待刪除」元素後的 t=1 序列）；`h(t)=f(t)/(1−F(t))` 為 hazard rate；`S=1−F`。

---

## 1. 論證骨架（9 步）

**步 1 — 問題設定（§1）。** 假設：diffusion/flow matching 的狀態元素數固定；AR 用 stop token 控長度但只自然適用於離散、且由左到右。主張：兩者都不處理「unknown-length infix sampling」（兩側已知、中段長度未知）。這一步沒有證明任何東西，只是動機。

**步 2 — Generator Matching 底座（§2.1）。** 假設 GM（Holderrieth et al. 2024）成立：取輔助變數 Z∼pZ 與條件路徑 pt|Z，邊際 pt 滿足 p0=p、p1=q；用 Bregman divergence 的 conditional generator matching loss 訓練 L^θ_t，學到的是條件 generator 的後驗期望，而它生成邊際路徑。論文直接引用，不重證。「Auxiliary GM」= 再多加一個隨時間變的輔助過程 Gt，訓練時連同 Z 一起邊際化掉（證明在 App. E.3）。

**步 3 — Z 的構造（§3.1, Fig. 2, App. A）。** Z := (X1+ø, X0, T, A)。抽樣順序：X1∼q → X0 | X1 → X1+ø | X1,X0（插入待刪除元素）→ 森林 T（L0 棵有標記的 binary rooted plane tree，根對應 X0 元素，葉依序對應 X1+ø 元素）→ 內部 anchors A。兩個條件：(1) L1+ø > L0；(2) 存活葉的 anchor = 對應的 x1 元素。內部 anchor 無約束。保證的事：X1 可由 Z 還原（T 帶有「deleted」標籤）。

**步 4 — 條件路徑（§3.2, App. B, C）。** 給定 Z：元素在分支上各自獨立地依「base generator」演化，被 steer 到「前方節點」的 anchor；split 時原地複製成兩個相鄰副本、各走一個子分支；每元素 split 速率 = (w_i − 1)·h_split(t)，刪除速率 = h_del(t)（僅在通往 deleted 葉的分支上，其餘為 0）。假設：H_split、H_del 支撐在 [0,1] 且在 1 無 atom（等價於 ∫₀¹ h = ∞）。結論：所有 split 與刪除在 t=1 前 a.s. 用完，故條件路徑以機率 1 從 x0 走到 x1。為了讓條件過程對狀態是 Markov，狀態擴充分支指標 g_t=(τ, b)（App. C）。

**步 5 — 條件路徑可高效抽樣（§3.3, Thm B.1.3, Cor. B.1.4, Remark B.2.1）。** 困難：因為分支結構，時間 t 的各元素值並不獨立，不能像一般 flow matching 逐元素獨立抽。解法：下一個事件的等待時間有閉式 quantile；只要 base process 有 p(x_v | x_s, a_k) 的逐元素抽樣器，就能遞迴地「抽下一次 split 時間 → 抽該時刻的值 → 複製 → 遞迴」。複雜度 O(L1+ø)。

**步 6 — 分支 generator 的線性參數化（App. E.1–E.2）。** 把 split/刪除寫成 atomic jump kernel
Q_t(dy;x) = Σ_i h_split(t) R_{t,i}(x) δ_{split_i(x)}(dy) + Σ_i h_del(t) ρ_{t,i}(x) δ_{del_i(x)}(dy)，
得 L^branch = ⟨K^split f, R_t⟩^split + ⟨K^del f, ρ_t⟩^del + ⟨K^base f, F^base⟩^base，其中內積帶 h(t) 權重。意義：generator 對 (R, ρ, F^base) 是線性的，所以可以做 Bregman 回歸。假設：h_split(t)>0、h_del(t)>0 的時刻；n=1 時刪除機率須為 0（不產生空序列）。

**步 7 — 邊際化 Gt 與 Z（App. E.3：Lemma E.3.1, Thm E.3.2, Thm E.3.4, Remark E.3.5）。** 假設：G 離散且 |G|<∞；GM regularity 對邊際過程、(Xt,Gt) 聯合邊際、聯合條件都成立。證明：L_t f(x) := Σ_g L^g_t f(x) p(g|x) 解 pt 的 KFE；若 L^g 有線性參數化 F^g，則 F_t(x)=E[F^{G_t}_t(x) | X_t=x] 線性參數化 L_t；「以 (Z,G) 為條件的 loss」與「邊際 loss」對 θ 的梯度相同。這是 Edit Flows 離散結果向任意 GM 過程（drift/diffusion/jump）的推廣，是全文的理論核心。

**步 8 — Loss 與訓練/抽樣（§3.4–3.5, 式 (1), App. E.4）。** CBF loss = 三個 Bregman 之和：split 用 Poisson 型 `R^θ − R^{Z,G} log R^θ`，刪除用 binary cross-entropy，base 用該 base process 自己的 Bregman。模型只吃 X_t（不吃 G_t）。參數化為「X1-prediction」：R^θ_{t,i}∈(0,∞) 預測 t=1 前剩餘 split 次數，ρ^θ_{t,i}∈(0,1) 預測 t=1 前被刪除的機率。抽樣：每步先做 base step，再以強度 h_split(t)·R^θ_{t,i}、h_del(t)·ρ^θ_{t,i} 抽 split/刪除；樹與分支指標不出現。

**步 9 — 實驗證據（§4, App. F, G）。** QM9（連續座標+離散原子類型）、抗體重鏈序列（純離散）、ChainStorm 微調（歐氏+SO(3)+離散）、La Proteina LD3 微調（Cα+8 維 latent）。證據性質：分佈匹配「接近」給定真實長度的 oracle 模型、優於 Transdimensional Jumps 與自家重寫的 Edit Flows；蛋白質部分樣本數很小且以示範為主（見 §3 誤讀清單）。

---

## 2. 必須講對的推導（5 個）

### D1. 「i.i.d. 事件時間」⇔「速率 = 剩餘數 × hazard」的 CTMC（Lemma B.1.1, Cor. B.1.2）
條件：T_1..T_n i.i.d. ∼ H，H 支撐在 [0,1]、在 1 無 atom。X_t := Σ I{T_i ≤ t}，R := n − x_t。
- ∫₀ᵗ h(s)ds = −log(1−F(t))，故 S(t)=exp(−∫₀ᵗ h)；S(1)=0 ⇔ ∫₀¹ h = ∞。
- 單一尚未發生的事件：p_δ = P(t<T_i≤t+δ | T_i>t) = 1 − S(t+δ)/S(t) = h(t)δ + o(δ)（用 S′=−hS）。
- R 個獨立者中恰一個發生：R p_δ (1−p_δ)^{R−1} = R h(t) δ + o(δ)。
- 故 Q^{zc}_t(x+1|x) = (zc − x) h(t) I{x<zc}。
對 Branching Flows 的翻譯：一個位在「前方節點有 w_i 個葉」的分支上的元素，下方還有 w_i−1 次 split，下一次 split 的速率是 (w_i−1)h_split(t)。split 後兩子分支的剩餘數為 (w_L−1)+(w_R−1) = w_i−2 〔顧問推導：由 w_L+w_R=w_i〕，總數恰少 1，與計數過程一致。
〔顧問推導〕Beta(1,b) 的閉式：F=1−(1−t)^b，S=(1−t)^b，h(t)=b/(1−t)。QM9 預設 Beta(1,3/2) → h=1.5/(1−t)；U(0,1) → h=1/(1−t)。兩者在 t→1 都發散（必須如此）。

### D2. 下一事件等待時間的 quantile（Thm B.1.3, Cor. B.1.4）
條件同 D1，已知時間 t 有 R 個事件未發生。
- 單一事件：P(T_i ≥ y | T_i > t) = S(y)/S(t)，y ≥ t。
- 最小值 V_t：P(V_t ≥ y) = (S(y)/S(t))^R。
- 令 F_V(y)=u：1 − (S(y)/S(t))^R = u ⇔ F_H(y) = 1 − S(t)(1−u)^{1/R}。
- 故 V_t = F_H^{-1}(1 − S(t)(1−U)^{1/R})，W_t = V_t − t，U∼Unif(0,1)。
- 刪除是 R=1 的特例（Remark B.2.1）。
注意：論文證明中間一行寫 `P(Vt ≥ y) = P(Ti ≥ y | Ti > t) = (S(y)/S(t))^R`，中間項漏了 R 次方，是排版錯誤，結論正確。
〔顧問推導〕Beta(1,b)：F^{-1}(u)=1−(1−u)^{1/b}，代入得 V_t = 1 − (1−t)(1−U)^{1/(bR)}。恆 < 1，R 越大越早。

### D3. 邊際化定理與梯度恆等式（Lemma E.3.1, Thm E.3.2, Thm E.3.4）
條件：G 離散有限；W_t 生成 (X_t,G_t) 的聯合路徑；測試函數取 f̃(x,g)=f(x)（不看 g）；L^g_t f(x) := W_t f̃(x,g)；μ^g_{X_t}(A) := p_{X_t,G_t}(A×{g})。
- ∂_t ∫ f(x) p_t(dx) = ∂_t Σ_g ∫ f(x) μ^g(dx) = ∂_t ∫_{S×G} f̃ p_t(dx,dg) = ∫ W_t f̃ p_t(dx,dg)（聯合的 KFE）= Σ_g ∫ L^g_t f(x) μ^g(dx)。
- μ^g(dx) = p(g|x) p_t(dx) ⇒ = ∫ [Σ_g L^g_t f(x) p(g|x)] p_t(dx)，故 L_t := Σ_g L^g_t p(g|x) 解邊際 KFE。
- 若 L^g_t f = ⟨Kf, F^g_t⟩_V，由內積對第二槽線性：L_t f = ⟨Kf, E_{G|x}[F^G_t]⟩。所以邊際參數 = 條件參數的後驗平均。
- 梯度：∇_θ E_{G|x} D(F^G, F^θ) = ∇_θ D(E_{G|x}[F^G], F^θ)。〔顧問推導，補上論文引用的理由〕D(a,b)=φ(a)−φ(b)−⟨a−b,∇φ(b)⟩ 對 a 除了 φ(a) 外是仿射的，而 φ(a) 不含 θ，故期望可搬進左槽。
- Remark E.3.5：再對 Z 做同樣的事，Z 與 G 同時邊際化不改變梯度。
教學後果：模型學到的 split 速率 = h_split(t)·E[R^{Z,G}_{t,i} | X_t]，刪除速率 = h_del(t)·P(第 i 個元素將被刪 | X_t)。這才是「樹被邊際化掉」的確切意思。

### D4. Poisson 型 Bregman 與其最小值（式 (2), App. B.1.3, E.4）
- 論文給的 loss：D_R(R^z, R^θ) = R^θ − R^z log R^θ。
- 〔顧問推導〕取 φ(r)=r log r − r：D_φ(a,b)=a log(a/b) − a + b；丟掉不含 b 的項即得 b − a log b。對 b 微分：1 − a/b = 0 ⇒ b* = E[a]。所以最小化者正是後驗平均剩餘 split 數（與 D3 相符）。
- 當 a=0（葉分支，無剩餘 split）loss = R^θ，下確界在 R^θ→0 但取不到（R^θ∈(0,∞)）；這就是 E.4 說「需要只在定義域子集上可微的凸函數之 Bregman」的原因。
- 計數流的邊際參數（App. B.1.3）：R_t(x_t) = μ_{zc|x_t} − x_t，模型 jump kernel 為 h(t) R^θ_t(x_t) δ_{x_t+1}，Euler 抽樣：以機率 Δt·h(t)·R^θ 加 1。
- 刪除：D_ρ = −[z_d log ρ^θ + (1−z_d) log(1−ρ^θ)]，最小值為後驗刪除機率。
- QM9 模型實際輸出「log of expected number of future bifurcations」與一個 deletion binary logit（F.1.3）。

### D5. 區間 [t0,1] 上的離散流速率與 t0 無關（App. D.2）
條件：F1,F2 為 [0,1] 上連續分佈的 CDF，ω_u∈[0,1)；κ1=F1(t)，κ2=ω_u(1−F1(t))F2(t)，κ3=1−κ1−κ2。
- 內插：p_t(x | x_{t0}, x1) = (κ1_t − κ1_{t0} κ3_t/κ3_{t0}) δ_{x1} + (κ2_t − κ2_{t0} κ3_t/κ3_{t0}) p_u + (κ3_t/κ3_{t0}) δ_{x_{t0}}。
- 令 α1,α2,α3 為上述三個係數，α3=κ3_t/κ3_{t0}。套 DFM Theorem 3：
  α̇1 − α1 α̇3/α3 = (κ̇1 − κ1_{t0} κ̇3/κ3_{t0}) − (κ1 − κ1_{t0} κ3/κ3_{t0}) κ̇3/κ3 = κ̇1 − κ1 κ̇3/κ3，α2 同理。
- 速率：u_t = (κ̇1 − κ1 κ̇3/κ3) δ_{x1} + (κ̇2 − κ2 κ̇3/κ3) p_u + (κ̇3/κ3) δ_z。
- 〔顧問推導〕係數和為 1：(κ1+κ2) − (κ1_{t0}+κ2_{t0}) r + r = 1 − κ3 + κ3_{t0} r = 1，r=κ3_t/κ3_{t0}。另 κ3=(1−F1)(1−ω_u F2)，t=0 時為 1，t=1 時為 0。
- 〔顧問觀察〕重點在 t0 消掉了：條件速率只依賴現在時刻與目標，不依賴「上次 split 發生在何時」。這是分段（每遇 split 換一次 anchor）構造仍可被只看 (t, X_t) 的模型學習的必要性質。OU 那邊對應的性質是 Markov 性。
- 此處「x1」在內部分支上是 anchor（離散內部 anchor 一律是 mask token，App. A.4），不是資料元素。

---

## 3. 常見誤讀、內部不一致、未指明之處

### 3.1 看起來對、其實不是論文所示
1. **「模型學會一棵樹」** — 錯。樹只存在於訓練時的 Z；抽樣時「trees and branch indicators have been marginalized out」（§3.5）。模型只輸出逐元素的 R^θ、ρ^θ、F^{θ,base}。
2. **「模型預測 x1」** — 不精確。base 的條件目標是該元素所在分支「前方節點的 anchor」a(i,Z,G_t)（§3.4）。內部分支上：連續 = 子孫的加權平均；離散 = mask token。Fig. 8 把模型輸出稱為 x̂1，但依構造它是 anchor 的後驗期望。
3. **「新元素由模型生成位置」** — 錯。split 是原地精確複製，沒有可學的插入分佈；這正是論文與 Transdimensional Jumps / Edit Flows 的區別（§5.2, §7：「conditioned on Xt is independent of X1」）。
4. **「split 速率是學出來的任意函數」** — 不精確。時間形狀 h_split(t) 是固定超參數，模型只學乘數 R^θ（期望剩餘 split 數）。
5. **「刪除是為了縮短序列」** — 只對一半。X0 長度為 1 時（QM9 預設）仍加約 20% 待刪除元素；它們是 X1 元素的複製（A.2），用途是給流程多餘的探索路徑。消融「Deletions: None」JSDm 0.100、#Atoms 0.934，對照同為 400k 的 Default 0.112、0.973（Fig. 13）——JSDm 反而較好、#Atoms 較差，結論不單向。
6. **「Branching Flows 勝過所有基線」** — 錯。Fig. 5 無條件：Multimodal FM*（給真實長度）JSDm 0.063 < BF Default 0.080；ADiT 0.086，但 ADiT 的 Mol. weight 0.944 > BF Default 0.902。論文措辭是「close to oracle」。Table 1 無條件：Length 欄 Edit Flows 0.989 > BF 0.986；BF 的 CDR3 length 0.989 > Oracle 0.984。
7. **「對 Transdimensional Jumps 的優勢很大」** — 取決於訓練長度。800k 的 BF Default JSDm 0.080 vs TDJ 0.120（Fig. 5）；但 400k 的 BF Default 是 0.112（Fig. 13）。TDJ 的 Unique 0.986 高於 BF Default 0.973，Int. energy 0.951 高於 0.946（Fig. 5, 10）。
8. **「Edit Flows 比較是對官方實作」** — 錯，是作者自己的重寫（§7 明說）。
9. **「La Proteina 微調顯著更好」** — Table 2 區間重疊：0.990±0.009 vs 0.972±0.015；0.966±0.016 vs 0.952±0.019（N=500，two-sigma Wald）。且基線長度是一對一配到 BF 樣本的長度（G.1.4），並換了 base process（OU 取代 ODE）與退火設定。
10. **「蛋白質結果是基準測試」** — 不是。BranchChain：20 monomer + 20 dimer，丟掉斷鏈（1 monomer、5 dimer）與過短（5 monomer、1 dimer），〔顧問推導〕剩 14 + 14 個被評估；無基線。BranchSegment 明言不做定量評估；只報 CDR3 長度範圍（bound 7–29、unbound 7–40）與 15/20 無原子衝突。
11. **「first method」** — 都帶「to our knowledge」。
12. **「順序無關也一樣好」** — Ordering: Random 的 JSDm 0.193、Atoms con. 0.882（Fig. 13）；Permutation Equivariant 在 800k 是 0.092（Fig. 5），400k 是 0.134（Fig. 13）。論文說的是「初期訓練較慢、最終相近」。QM9 還特地重排氫原子使序列相鄰者空間相近（F.1.1）。

### 3.2 內部不一致
- **條件 1**：§3.1 寫 L1+ø > L0（嚴格）；App. A.2 寫 ℓ1^group ≥ ℓ0^group（非嚴格，且上標漏了 +ø）。
- **A.2 的刪除數公式不保證條件 1**〔顧問推導〕：del = Poisson(max(ℓ0,ℓ1)·dr − ℓ1) 是隨機數；當 ℓ0 > ℓ1 時抽到的值可能小於 ℓ0−ℓ1。論文寫「To ensure this」但未說明是否拒絕重抽。
- **QM9 訓練長度**：F.1.3 寫 500k batches、最後 50k 線性 cooldown；F.2 寫 Fig. 5 無條件 800k、條件 400k、消融 400k；Fig. 13 圖說寫「400 iterations」（應為 400k）。
- **同名不同數**：「BF Default」在 Fig. 5 出現兩次（無條件 800k：JSDm 0.080；completion 400k：0.079），Fig. 13 又有 400k 無條件的 0.112。「Multimodal FM」800k 0.063（Fig. 5，帶未解釋的星號）vs 400k 0.071（Fig. 13）。引用數字時必須註明哪張表哪一列。
- **Fig. 5 圖說**說 1−KS 用於「columns 2 to 10」，但屬性欄有 10 個（#Atoms…#F）。正文 §4.1 說「As shown for a subset of models in Figure 4」，實際是 Figure 5。
- **Table 1 圖說**指向 Figure 6 的直方圖；與 Edit Flows 的比較圖其實在 Fig. 16。
- **ρ^θ 的定義**：B.2 寫「probability of deletion by time t」；§3.4 寫「by t = 1」。後者才與 loss 一致。
- **D.2 記號**：開頭說推廣到區間 [t0,t1]，內插寫 x1 與 [t0,1]，速率寫成 u_t(x,z | x_{t0}, x_{t1}) 與 δ_{x_{t1}}。
- **w_i 的定義**：§3.1 說「number of descendants of node n_i (including surviving and deleted)」，但 §3.2 用 w_i−1 當剩餘 split 數，這只有在 w_i = 子樹葉數（葉自身算 1）時成立〔顧問推導〕。
- **日期**：內文 Date: November 12, 2025；arXiv 標頭 v4, 14 Jun 2026。
- **「Deletions: 2x」**：內容是 padding 由 20% 增為 100%（X1 平均長度變兩倍），不是刪除量兩倍。
- **E.3 假設 |G|<∞**，但分支指標是任意長的 ↑/↓ 序列且每個元素各有一個；論文未說明如何落入有限 G 的假設〔顧問觀察〕。

### 3.3 未指明（設計者不要自行補數字）
- 訓練時 t∼D 的分佈 D；三個 loss 項的相對權重；式 (1) 是否乘 h(t)（E.2 的內積含 h(t)，式 (1) 沒顯示；論文只說「appropriately scaled」並引 Billera et al. 2025）。
- 抽樣一步內事件怎麼抽：機率 Δt·h·R^θ 超過 1 時如何處理、同一步可否多次 split、base step 與 split 的先後細節、t=1 處 h 發散如何收尾。只給了時間格點 t = 1 − (cos(πs)+1)/2（QM9 1000 步；蛋白質 400 步；La Proteina 500 步；抗體是 1000 個等距步）。
- OU：v_t 的函數形式（只說 QM9 從 10 衰減到 0.001、θ=5；ChainStorm θ=100、150→0）；bridge 密度沒有寫出（只說由 Albano & Giorno 的轉移密度推得）；G.1.5 的 β=−0.001 未定義。
- A.2 第二種刪除方案（每個 X1 元素都複製一份）用在哪個實驗未說明。
- 抗體 Edit Flows 重寫的細節；「MFM Length-conditional」的長度啟發式細節。
- La Proteina：1,000,000 steps、batch 8（gradient accumulation）卻約一天（G.1.3, G.1.7），step 與 optimizer update 的換算未說明。

---

## 4. 可否在瀏覽器即時示範

### 可以（閉式或極小模擬）
1. **Hazard 與等待時間**：Beta(1,b) 下 h=b/(1−t)、V = 1−(1−t)(1−U)^{1/(bR)} 〔顧問推導，見 D1/D2〕。滑桿：b、R、t；畫下一次 split 時間的分佈，並與「R 個 i.i.d. 時間取最小」的直方圖對照。
2. **單棵樹的元素數隨時間的分佈**〔顧問推導〕：無刪除、葉數 w 的樹，時間 t 的元素數 = 1 + Binomial(w−1, F(t))。例：w=18、Beta(1,3/2)、t=0.5：F=1−0.5^{1.5}≈0.6464，期望 ≈ 11.99；Uniform 則為 9.5。可直接比較兩種 hazard（論文消融：Uniform 的 JSDm 0.126 vs Default 0.112，Fig. 13）。
3. **條件路徑抽樣器（§3.3 的遞迴）**：1D 連續值、小樹（直接用 Fig. 2 的例子：x0 兩個元素、x1 四個元素、一個刪除、anchors a6,a7,a8），畫出分叉軌跡。base 用簡單可抽的 bridge（例如常數方差 OU 或 Brownian bridge）即可，但要標明這不是論文的 v_t。
4. **邊際化的玩具版：Counting Flow**〔顧問推導〕：若 Zc∼Poisson(λ)，由 Poisson thinning，已發生數 x_t∼Poisson(λF(t)) 與剩餘數 ∼Poisson(λS(t)) 獨立，故邊際 R_t(x_t)=λS(t)，邊際速率 = h(t)λS(t) = λ f(t)，與狀態無關。不知道 zc 的模擬器用此速率跑到 t=1 得到 Poisson(λ)。再換成兩點分佈 Zc∈{n1,n2}：後驗權重 ∝ p_n·C(n,k)F^k S^{n−k}，R_t = E[Zc|x_t] − x_t 變成依賴狀態。這是「模型學後驗平均剩餘 split 數」最乾淨的可算例子（對應 App. B.1.3 的 R_t = μ_{zc|x_t} − x_t）。
5. **Poisson Bregman 的最小值**：對一組 R^z 樣本畫 b ↦ mean(b − R^z log b)，最小值落在樣本平均（D4）。
6. **D.2 的 κ 排程**：畫 κ1,κ2,κ3 與區間內插係數，展示速率係數與 t0 無關。
7. **樹抽樣策略**（A.3, F.2）：uniform adjacent coalescence vs rich-get-richer（機率 ∝ (w_i+w_{i+1})^α，α=1）vs proximity-weighted，小序列上畫樹。
8. **Wald 區間**：p̂ ± 2√(p̂(1−p̂)/N)，可重算 Table 2 的 ±0.009、±0.015、±0.016（N=500）並顯示重疊。

### 不可以
- 任何 Fig. 5 / 10 / 13、Table 1–3 的數字：需要訓練 12 層 transformer（QM9 400k 步約一天、800k 約兩天，RTX 6000 Ada）、抗體模型約 3.5 天（A6000）、以及 OpenBabel/RDKit/PoseBusters/AbNatiV/ESMFold/Boltz2 等外部管線。只能轉述，並註明出處列。
- 真正的「邊際」Branching Flows 抽樣（含連續座標）：邊際 R、ρ、F^base 是對 (Z,G) 的後驗平均，除了第 4 項那種只追蹤長度的玩具，沒有閉式。若示範玩具邊際抽樣，必須標明是玩具而非論文模型。
- OU bridge 的精確論文版本：v_t 形式未給（見 3.3）。
- 蛋白質、SO(3) 流形部分：無閉式玩具能忠實代表。

---

## 5. 先備知識（教學順序）

1. 機率基礎：CDF、密度、survival function、條件機率、期望；quantile 與 inverse-CDF 抽樣。
2. Hazard rate：h=f/(1−F)、S=exp(−∫h)、「在 1 無 atom ⇔ ∫₀¹h=∞」；i.i.d. 取最小值的分佈。
3. 連續時間 Markov chain：速率、Euler 步「以機率 Δt·λ 跳」、Poisson 過程與 thinning。
4. Flow matching 的最小版本：p0→p1、條件路徑、條件目標的回歸得到邊際（「學到的是後驗期望」這一句話）。
5. Bregman divergence：定義、為何最小值是期望、平方誤差/交叉熵/Poisson 型三個例子。
6. Generator 的直覺：L_t f(x) = d/dt E[f(X_t)]；jump 的 generator ∫(f(y)−f(x))Q(dy;x)；KFE 的弱形式 ∂_t∫f p_t = ∫L_t f p_t。只需到能讀 D3 的程度。
7. 二元有根平面樹：根、葉、內部節點、w 個葉恰有 w−1 個內部節點；「planar = 只合併相鄰元素」。
8. 可選：OU 過程與 Gaussian bridge（讀 D.1）；mask/uniform 噪聲的離散 flow matching（讀 D.2）；SO(3) 只需知道「是流形、用測地線內插」。
9. 領域名詞（只在講實驗時）：QM9、SMILES、JSD、KS 統計量、CDR3、scTM、designability / co-designability。
