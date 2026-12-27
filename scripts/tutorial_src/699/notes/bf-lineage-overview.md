---
slug: bf-lineage-overview
title: Branching Flows 的研究脈絡總覽：從 flow matching 到可變長度生成
cluster: Diffusion & Generative Models
kind: hub
tags: [branching-flows, flow-matching, generator-matching, variable-length]
arxiv: ["2511.09465", "2210.02747", "2410.20587", "2407.15595", "2506.09018", "2305.16261"]
sources: [2511.09465 introduction, 2511.09465 section 5 related work]
related: ["bf-flow-matching-to-generator-matching", "bf-discrete-flow-matching-ctmc", "bf-variable-length-prior-work", "bf-forest-z-and-conditional-path", "bf-loss-and-design-space", "flow-matching-velocity-target"]
---
# Branching Flows 的研究脈絡總覽

Branching Flows（arXiv:2511.09465）處理的問題是：狀態中的元素個數事先未知時，如何用 diffusion／flow matching 生成。論文 Introduction 指出，離散序列的自回歸模型以停止 token 控制長度，diffusion 與 flow matching 擅長固定長度的結構，但不容易處理長度變化。

閱讀順序如下。

1. [從 flow matching 到 Generator Matching](bf-flow-matching-to-generator-matching.html)：條件路徑、邊際路徑與 generator 的訓練方式，是本論文的形式化基礎。
2. [Discrete Flow Matching 與 CTMC 基礎](bf-discrete-flow-matching-ctmc.html)：離散元素在本論文中採用的 base process。
3. [可變長度生成的前作：Edit Flows、Transdimensional Jump Diffusion、DrugFlow](bf-variable-length-prior-work.html)：現有作法及其限制。
4. [森林 Z 與條件路徑](bf-forest-z-and-conditional-path.html)：Branching Flows 的核心構造。
5. [損失函數、設計空間與實驗任務](bf-loss-and-design-space.html)：如何訓練，以及在分子、抗體、蛋白質上的驗證。

連續空間上的 flow matching 與速度目標已有筆記：[Flow matching 的速度目標與 rectified flow 的大規模使用](flow-matching-velocity-target.html)。

時間順序的文獻清單見同資料夾的 timeline.json。
