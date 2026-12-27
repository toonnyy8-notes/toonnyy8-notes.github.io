---
slug: bf-loss-and-design-space
title: Branching Flows 的損失、設計空間與實驗任務
cluster: Diffusion & Generative Models
kind: topic
tags: [branching-flows, bregman-divergence, protein, small-molecule, antibody]
arxiv: ["2511.09465", "2506.09018", "2305.16261"]
sources: [2511.09465 section 3.4, 2511.09465 section 4, 2511.09465 section 6]
related: ["bf-lineage-overview", "bf-forest-z-and-conditional-path", "bf-variable-length-prior-work", "bf-flow-matching-to-generator-matching"]
---
# 損失、設計空間與實驗任務

回到[總覽](bf-lineage-overview.html)。

## Conditional Branching Flows（CBF）損失（Section 3.4）
損失是三個 Bregman divergence 之和：base process、分裂強度、刪除強度。實作上逐元素參數化：
- 分裂：預測 t=1 前的分裂次數 R（領先該元素的分裂增量數）。
- 刪除：預測 t=1 前被刪除的機率 ρ ∈ {0,1}（論文稱為 X_1-prediction）。
- 取樣時，強度分別為 h_split(t)·R^θ 與 h_del(t)·ρ^θ，依此抽樣哪些元素分裂或刪除；刪除的元素被移除，分裂的元素就地複製。樹與分支指示已被邊際化，取樣時不使用。

## 設計空間（Section 6）
固定長度、逐元素的 Generator Matching 設計空間已很大；Branching Flows 在其上加入分裂與刪除，設計空間進一步擴大（樹的形狀、錨點、hazard 分布等）。論文在此節討論各選擇。

## 實驗任務（Section 4）
1. 小分子：原子位置（連續）與類型（離散），與 Transdimensional Jump Diffusion（[前作說明](bf-variable-length-prior-work.html)）比較。
2. 抗體重鏈：僅離散序列，與 Edit Flows 及「已知長度」的 oracle 比較。
3. 蛋白質骨架：框架含歐氏位置、SO(3) 朝向與離散胺基酸標籤。
4. 部分潛在變數的全原子蛋白質結構與序列共設計。

此外論文提出「未知長度的中間片段取樣」問題，例如抗體 CDR 區域的設計，並報告在填補缺失片段上優於 Edit Flows。
