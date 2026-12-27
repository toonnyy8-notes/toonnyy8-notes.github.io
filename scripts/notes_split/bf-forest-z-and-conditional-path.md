---
slug: bf-forest-z-and-conditional-path
title: Branching Flows 的核心構造：森林 Z、錨點與條件路徑
cluster: Diffusion & Generative Models
kind: topic
tags: [branching-flows, binary-tree, anchors, hazard-rate, conditional-path]
arxiv: ["2511.09465"]
sources: [2511.09465 section 1, 2511.09465 section 3.1-3.3]
related: ["bf-lineage-overview", "bf-flow-matching-to-generator-matching", "bf-variable-length-prior-work", "bf-loss-and-design-space", "bf-discrete-flow-matching-ctmc"]
---
# 森林 Z、錨點與條件路徑

回到[總覽](bf-lineage-overview.html)。以下依論文 Section 3 整理。

## 輔助變數 Z = (X_1+ø, X_0, T, A)
- 狀態是長度 L_t 可變的有序元素列表，元素在空間 E 中。X_0 ~ p 的長度 ℓ_0 不必等於 X_1 ~ q 的長度 ℓ_1。
- X_1+ø：在 X_1 中插入「待刪除」元素，條件 1 要求其長度 L_1+ø > L_0。
- T：有序的帶標籤二元根平面樹森林，每棵樹的根對應 X_0 的一個元素，每個葉對應 X_1+ø 的一個元素且順序一致；對應待刪除元素的葉標為 deleted，其餘 surviving。
- A：每個節點的錨點；surviving 葉的錨點須等於對應的 X_1+ø 元素（條件 2），內部錨點可用來引導內部分支，例如朝子孫元素的重心。
- 論文以「演化樹」類比（Felsenstein, 1981）：元素沿分支獨立演化，在分叉處複製並分離。

## 條件路徑
1. 分支之間：每個元素依 base generator（Generator Matching 中任何逐元素的條件過程）獨立演化，並被錨點引導。
2. 分裂：元素被兩個相鄰的複製取代，各接一條子分支。
3. 分裂速率：給定分裂 hazard 分布 H_split，節點剩餘 w_i - 1 次分裂時，單元素速率為 (w_i - 1)·h_split(t)，使所有分裂在 t=1 前完成。
4. 刪除速率：deleted 分支上為 h_del(t)，其餘為 0。

因此條件路徑從 x_0 出發，以機率 1 終止於 x_1。為使過程對狀態具馬可夫性，狀態加上分支指示 g_t。

## 取樣
元素值的分布因分支結構而互相相依，不能像一般 flow matching 逐元素獨立取樣。論文改為遞迴取樣下一次分裂或刪除事件的等待時間，再取樣該時刻的元素值，複雜度為 O(L_1+ø)。Z 的取樣方案在其 Appendix A。
