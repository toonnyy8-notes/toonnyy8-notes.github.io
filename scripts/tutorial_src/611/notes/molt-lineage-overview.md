---
slug: molt-lineage-overview
title: MoLT 的研究脈絡總覽
cluster: Architectures & Efficiency
kind: hub
tags: [molt, looped-transformer, overview]
sources: [paper:2611.34923 Related Work]
arxiv: ["2611.34923", "1807.03819", "1909.11942", "1909.01377", "2502.17416", "2502.05171", "2507.10524", "2510.25741", "2002.09402", "1901.02860", "2405.12981", "2405.05254", "2604.01220", "2510.24824", "2603.15619"]
related: ["molt-weight-sharing-origins", "molt-looped-lm-scaling", "molt-prefix-feedback-memory", "molt-kv-sharing-across-layers", "molt-attention-across-depth", "molt-looped-decoding-cost", "molt-mola-and-loop-kv", "weight-sharing-recursive-overview"]
---
# MoLT 的研究脈絡總覽

Mixture-of-Loops Transformer（MoLT，arXiv:2611.34923）屬於 looped Transformer：同一組層重複執行多次（loop），以重複計算換取表達力。論文的問題是相鄰 loop 之間應傳遞什麼；常見做法是傳遞 residual stream，MoLT 改為傳遞已計算的 key / value（KV）作為記憶。要理解這個設計，需要以下六條脈絡，依閱讀順序列出。

1. [跨層權重共享的起點](molt-weight-sharing-origins.html)：Universal Transformer、ALBERT、Deep Equilibrium Models 提出「重複使用同一組參數」。層間權重共享的整體比較見既有筆記 [層間權重共享總覽](weight-sharing-recursive-overview.html)。
2. [Looped 語言模型的規模化](molt-looped-lm-scaling.html)：Saunshi 等人、Geiping 等人、Mixture-of-Recursions、Ouro 把 looped 結構用在語言模型與 test-time compute。
3. [前綴回饋與記憶](molt-prefix-feedback-memory.html)：Transformer-XL 與 Feedback Transformer 把先前計算出的隱藏狀態當記憶讀取，是「傳遞 KV」的前身。
4. [跨層 KV 共享](molt-kv-sharing-across-layers.html)：Cross-Layer Attention、Layer-Condensed KV、YOCO、Universal YOCO 降低 KV cache，並提供 U-shaped MoLT 的 encoder-decoder 分工來源。
5. [沿深度方向的注意力](molt-attention-across-depth.html)：Mixture-of-Depths Attention 與 Attention Residuals 讓同一 token 的各層可讀取較早層的表示，對應 MoLA 的「同 token 深度 KV」。
6. [Looped 模型的解碼成本](molt-looped-decoding-cost.html)：每個 token 必須依序執行所有 loop，使推論延遲隨 loop 數增加；Parallel Loop Transformer 等工作針對此問題。

讀完以上六項後，再讀 [MoLT 的核心設計](molt-mola-and-loop-kv.html)，內容為 MoLA、loop residual 與 loop KV、loop forcing、MoL decoding。年代順序的完整列表見 timeline.json。
