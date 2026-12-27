---
slug: bf-variable-length-prior-work
title: 可變長度生成的前作：Edit Flows、Transdimensional Jump Diffusion、DrugFlow
cluster: Diffusion & Generative Models
kind: topic
tags: [edit-flows, jump-diffusion, variable-length, trans-dimensional]
arxiv: ["2511.09465", "2506.09018", "2510.03506", "2305.16261", "2508.17815"]
sources: [2511.09465 introduction, 2511.09465 section 5 related work]
related: ["bf-lineage-overview", "bf-flow-matching-to-generator-matching", "bf-forest-z-and-conditional-path", "bf-discrete-flow-matching-ctmc"]
---
# 可變長度生成的前作

回到[總覽](bf-lineage-overview.html)。以下為本論文 Section 5 對各前作的描述。

## Edit Flows（Havasi 等，2025，arXiv:2506.09018）
- 對象：可變長度的離散序列。
- 作法：參數化插入、刪除、替換三種編輯操作的速率。訓練時加入輔助對齊過程：字母表加上空 token ε，使 X_0 與 X_1 長度相同；在此擴充空間中，ε 換成 token 是插入，token 換成 ε 是刪除，兩個 token 互換是替換。模型只看到 t 與 X，在 X 上的 CTMC 邊際速率由 X × Z 上的 CTMC 訓練得到。
- 本論文的評價：主要貢獻是證明離散情形可對時間相依的潛在過程邊際化。Branching Flows 改為取樣不隨時間變化的潛在變數 Z，因此能擴展到非離散狀態；若要把 Edit Flows 擴展到連續空間，須學習連續空間上的插入分布，論文認為實務上困難。
- 論文也比較兩者：在抗體序列與缺失片段填補任務上與 Edit Flows 比較，並指出 Edit Flows 是作者自行實作（Section 6）。

## OneFlow（Nguyen 等，2025，arXiv:2510.03506）
論文描述它沿用 Edit Flows 的作法，插入「影像 token」以交錯生成影像與文字。

## Transdimensional Jump Diffusion（Campbell 等，2023，arXiv:2305.16261）
- 對象：連續值、元素個數可變的狀態。
- 作法：跳躍之間以 SDE 演化連續座標，跳躍時維度加減一。前向（加噪）每次刪除一個分量；時間反轉後是插入分量，由神經網路參數化插入的狀態與插入後的分布。
- 本論文指出的限制：插入分布沒有簡單形式，實務上的可處理近似（例如高斯）會使條件過程與邊際過程不一致。Branching Flows 的「分裂」機制沒有這個問題。論文在小分子實驗中與其比較。

## DrugFlow（Schneuing 等，2025，arXiv:2508.17815，論文引用標題為 Multi-domain Distribution Learning for De Novo Drug Design）
引入座標位於配體質心的虛擬原子類型，訓練時加入 n_virt ~ U{0,…,N_max} 個虛擬節點，使模型學會把部分原子設為虛擬類型。論文指出它只有刪除、須事先指定 N_max，且虛擬元素仍參與計算。
