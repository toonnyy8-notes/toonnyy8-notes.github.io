---
slug: molt-looped-lm-scaling
title: Looped 語言模型的規模化：從推理能力到預訓練
cluster: Architectures & Efficiency
kind: topic
tags: [looped-transformer, latent-reasoning, test-time-compute, mor, ouro]
sources: [abstract:2502.17416, abstract:2502.05171, abstract:2507.10524, abstract:2510.25741, paper:2611.34923 Related Work]
arxiv: ["2502.17416", "2502.05171", "2507.10524", "2510.25741", "2410.20672", "2611.34923"]
related: ["looped-transformers-reasoning", "recursive-transformer-followups", "relaxed-recursive-transformer", "weight-sharing-recursive-overview"]
---
# Looped 語言模型的規模化

MoLT 論文將 Saunshi 等人、Geiping 等人、Bae 等人（Mixture-of-Recursions）與 Zhu 等人（Ouro）列為「在 dense 與 MoE 架構上規模化 looped 語言模型」的代表（引用 [2, 19, 71] 等，另有 [9, 57]，後兩者本筆記未查證）。各項工作的重點如下，內容取自各自摘要。

- **Reasoning with Latent Thoughts: On the Power of Looped Transformers**（Saunshi 等，2025，arXiv:2502.17416）：研究 looped 模型在推理任務上的表現與 loop 數的關係。細節見既有筆記 [Looped transformers 的理論與推理優勢](looped-transformers-reasoning.html)。
- **Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach**（Geiping 等，2025，arXiv:2502.05171）：以 recurrent depth 區塊在推論時調整迭代次數，於潛在空間進行推理。
- **Mixture-of-Recursions**（Bae 等，2025，arXiv:2507.10524）：以學習到的 token 層級路由決定每個 token 的遞迴深度。
- **Scaling Latent Reasoning via Looped Language Models**（Zhu 等，2025，arXiv:2510.25741）：把 looped 結構用於預訓練語言模型（Ouro）。

論文指出這些方法主要透過 residual state 在 loop 之間攜帶計算（Related Work）。上述後續工作的整理見 [遞迴 Transformer 後續工作](recursive-transformer-followups.html)；較早將共享層加上 LoRA 的 Relaxed Recursive Transformers（arXiv:2410.20672）見 [RRT 筆記](relaxed-recursive-transformer.html)，MoLT 論文未直接引用該篇。
