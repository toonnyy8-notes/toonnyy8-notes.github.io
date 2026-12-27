---
slug: bf-flow-matching-to-generator-matching
title: 從 flow matching 到 Generator Matching 與 Auxiliary Generator Matching
cluster: Diffusion & Generative Models
kind: topic
tags: [flow-matching, generator-matching, minibatch-ot, bregman-divergence]
arxiv: ["2511.09465", "2210.02747", "2302.00482", "2410.20587", "2412.06264"]
sources: [2511.09465 section 2.1, 2511.09465 section 3, 2511.09465 reference list titles]
related: ["bf-lineage-overview", "bf-discrete-flow-matching-ctmc", "bf-forest-z-and-conditional-path", "flow-matching-velocity-target", "bf-variable-length-prior-work"]
---
# 從 flow matching 到 Generator Matching

回到[總覽](bf-lineage-overview.html)。

## 前置工作

- Flow Matching for Generative Modeling（Lipman 等，2022，arXiv:2210.02747）：以條件路徑訓練連續時間生成模型。速度目標的說明見 [Flow matching 的速度目標與 rectified flow 的大規模使用](flow-matching-velocity-target.html)。
- Improving and generalizing flow-based generative models with minibatch optimal transport（Tong 等，2023，arXiv:2302.00482）：本論文引用它作為「從耦合的 X0 與 X1 聯合取樣」的例子，說明輔助變數 Z 可用來控制條件路徑。
- Generator Matching: Generative modeling with arbitrary Markov processes（Holderrieth 等，2024，arXiv:2410.20587）：本論文的形式化框架。
- Flow Matching Guide and Code（Lipman 等，2024，arXiv:2412.06264）：本論文與 Generator Matching 並列引用。

## 本論文的描述（Section 2.1）

目標是找出機率路徑 p_t，從容易取樣的 p 連到資料分布 q。作法是引入輔助變數 Z，使 Z ~ p_Z、X_t | Z=z ~ p_{t|Z}(dx | z)，邊際為 p_t。條件路徑的邊界條件選成 p_0 = p、p_1 = q：取 X_0 ~ p、X_1 ~ q，讓過程從 X_0 開始、在 X_1 結束。

神經網路參數化 generator L_t^θ，對條件路徑的 generator L_t^z 做「conditional generator matching」損失（Bregman divergence）。論文說明，此損失使 L_t^θ 學到條件 generator 的期望，這個期望經由梯度恆等式生成邊際路徑。

## Auxiliary Generator Matching

論文把過程加上輔助路徑 G_t，聯合條件路徑為 (X_t, G_t) | Z；訓練的模型對 G_t 與 Z 邊際化，只學習 X_t 上的 generator。論文指出這個作法已用於 Edit Flows 的離散情形；Branching Flows 的設定見其 Appendix E.3。[Edit Flows 的內容](bf-variable-length-prior-work.html)。
