---
slug: molt-weight-sharing-origins
title: 跨層權重共享的起點：Universal Transformer、ALBERT、DEQ
cluster: Architectures & Efficiency
kind: topic
tags: [weight-sharing, universal-transformer, albert, deq]
sources: [abstract:1807.03819, abstract:1909.11942, abstract:1909.01377, paper:2611.34923 Related Work]
arxiv: ["1807.03819", "1909.11942", "1909.01377", "2611.34923"]
related: ["weight-sharing-recursive-overview", "early-cross-layer-weight-sharing"]
---
# 跨層權重共享的起點

MoLT 的 Related Work 指出，跨深度共享權重的做法可追溯到 Universal Transformers 與 ALBERT（論文以此作為 looped Transformer 的起點）。

- **Universal Transformers**（Dehghani 等，2018，arXiv:1807.03819）：以同一個轉換函式在深度方向重複套用於整個序列，取代各層獨立參數的堆疊。
- **ALBERT**（Lan 等，2019，arXiv:1909.11942）：以跨層參數共享等方式縮減 BERT 的參數量，目的為降低記憶體與提高訓練速度。
- **Deep Equilibrium Models**（Bai、Kolter、Koltun，2019，arXiv:1909.01377）：把重複同一層視為求不動點，以 root finding 求解，而非逐層展開。MoLT 論文提到 DEQ 作為對照：MoLT-KV 以 embedding restart 與嚴格前綴遮罩得到有限前綴下的穩定，不需要 contraction 假設或迭代求根（論文 Section B.1）。

這三項工作共享的是「參數」，每次迭代傳給下一次的仍是 residual 形式的隱藏狀態。MoLT 改變的是傳遞的內容，而非是否共享參數。更完整的共享方式比較見既有筆記 [層間權重共享總覽](weight-sharing-recursive-overview.html) 與 [早期跨層權重共享](early-cross-layer-weight-sharing.html)，此處不重複。
