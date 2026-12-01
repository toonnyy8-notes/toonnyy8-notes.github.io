---
slug: molt-mola-and-loop-kv
title: MoLT 的核心設計：MoLA、loop KV 與 MoL 解碼
cluster: Architectures & Efficiency
kind: topic
tags: [molt, mola, loop-forcing, mol-decoding]
sources: [paper:2611.34923 Abstract, Introduction]
arxiv: ["2611.34923", "2512.13961"]
related: ["molt-prefix-feedback-memory", "molt-kv-sharing-across-layers", "molt-attention-across-depth", "molt-looped-decoding-cost"]
---
# MoLT 的核心設計

以下為論文自述，用於對照前面各條脈絡。

- **問題**：相鄰 loop 之間應傳遞什麼。標準答案是 loop residual，論文認為它同時限制表達力（資訊稀釋）與效率（依序執行所有 loop）。
- **MoLA（Mixture-of-Loops Attention）**：每層同時對來自不同深度與不同 loop 的 KV 做注意力，把 KV 當記憶選擇性重用。對應脈絡：[沿深度方向的注意力](molt-attention-across-depth.html)。
- **MoLT-R（loop residual）**：保留 residual stream，並讀取前一 loop 同位置的 local KV，著重表達力。
- **MoLT-KV（loop KV）**：每個 loop 從 embedding 重新開始，讀取前一 loop 輸出在更早位置的記憶 KV 與目前 loop 的 local KV。因不依賴同位置的前一 loop 輸出，可做單次走訪解碼。對應脈絡：[前綴回饋與記憶](molt-prefix-feedback-memory.html)。
- **Loop forcing**：每個 loop 都受監督，並以前一 loop 的記憶 KV 平行訓練各回饋 loop，而非使用逐步解碼的前綴。
- **MoL decoding / MoL-Hybrid**：新 token 跳過前面的 loop，只走訪共享層一次，可超出訓練時的 loop 範圍；MoL-Hybrid 以平行的固定 loop prefill 搭配 MoL 解碼。對應脈絡：[解碼成本](molt-looped-decoding-cost.html)。
- **U-MoLT**：encoder 建立記憶、cross-only decoder 做預測讀出。對應脈絡：[跨層 KV 共享與 YOCO](molt-kv-sharing-across-layers.html)。
- **實驗**：以 OLMo 3（arXiv:2512.13961）為基準，400B token 預訓練下 700M 的 U-MoLT 達 1.7 倍 token 效率；3B MoE 的 10 領域 perplexity 降 0.75、10 項任務準確率升 2.1 個百分點（皆為論文摘要所述）。
