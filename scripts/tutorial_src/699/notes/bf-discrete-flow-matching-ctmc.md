---
slug: bf-discrete-flow-matching-ctmc
title: Discrete Flow Matching 與離散元素的 base process
cluster: Diffusion & Generative Models
kind: topic
tags: [discrete-flow-matching, ctmc, masked-diffusion]
arxiv: ["2511.09465", "2407.15595", "2406.07524"]
sources: [2511.09465 section 3.3, 2511.09465 section 6 discussion, 2511.09465 reference list titles]
related: ["bf-lineage-overview", "bf-flow-matching-to-generator-matching", "psi-ctmc-discrete-diffusion-samplers", "mdlm-masked-diffusion-objective", "discrete-diffusion-foundations-d3pm"]
---
# Discrete Flow Matching 與離散元素的 base process

回到[總覽](bf-lineage-overview.html)。

## 論文使用的方式

- Discrete Flow Matching（Gat 等，2024，arXiv:2407.15595）：Branching Flows 在離散狀態使用其中對應 equation 10 的一個實例，包含 unmasking 與 uniform noise（Section 3.3）。論文 Appendix 並說明將 DFM 擴充為允許時間區間的版本。
- 在 Generator Matching 的框架下，離散狀態的 base generator 是連續時間馬可夫鏈（CTMC）的轉移率。連續時間離散擴散的取樣器見 [連續時間離散擴散（CTMC）與其採樣器](psi-ctmc-discrete-diffusion-samplers.html)。
- Simple and Effective Masked Diffusion Language Models（Sahoo 等，2024，arXiv:2406.07524）：論文在抗體序列實驗中提到，Branching Flows 的結果與離散字元層級 diffusion 模型相比的表現（Section 6）。遮罩式擴散的目標見 [MDLM：遮罩式擴散的訓練目標](mdlm-masked-diffusion-objective.html)；更早的離散擴散基礎見 [離散擴散的基礎：D3PM、Diffusion-LM 與 DiffusionBERT](discrete-diffusion-foundations-d3pm.html)。

## 在本論文中的角色

Branching Flows 對元素空間的 base process 不加限制：連續空間用類 Ornstein–Uhlenbeck 過程（朝錨點均值回歸），離散空間用 DFM，流形（如 SO(3)）用對應的 flow matching。各元素在分支之間獨立沿 base process 演化，因此離散、連續、流形可以放進同一個乘積空間。
