---
slug: molt-attention-across-depth
title: 沿深度方向的注意力：MoDA 與 Attention Residuals
cluster: Architectures & Efficiency
kind: topic
tags: [depth-attention, residual, moda]
sources: [abstract:2603.15619, abstract:2603.15031, paper:2611.34923 Related Work]
arxiv: ["2603.15619", "2603.15031", "2611.34923"]
related: ["molt-mola-and-loop-kv"]
---
# 沿深度方向的注意力

標準 residual 連接把前一層輸出直接傳給下一層。MoLT 論文指出，把計算反覆壓進單一 residual stream 會造成跨層與跨 loop 的資訊稀釋（Introduction）。Related Work 列出以不同方式讓層讀取較早表示的工作。

- **Mixture-of-Depths Attention（MoDA）**（Zhu 等，2026，arXiv:2603.15619；與本論文共同作者 Lianghui Zhu、Shijie Wang、Xinggang Wang）：論文描述為在單次 forward 中同時讀取序列 KV 與同 token 的深度 KV，權重依輸入而定。
- **Attention Residuals**（Kimi Team，2026，arXiv:2603.15031）：論文描述為使用依輸入決定的權重聚合先前層的輸出。
- DenseFormer 以靜態權重聚合較早層輸出（論文 [42]），本筆記未查證其 arXiv 編號，故不展開。

MoLA 的位置（依論文）：把跨 loop 的 KV 重用與同 token 的深度注意力放進同一個注意力分布。在 loop residual 下，MoLT-R 讓每層除了目前 loop 的 local KV，還讀取前一 loop 同一 token 位置的 local KV。細節見 [MoLT 的核心設計](molt-mola-and-loop-kv.html)。
