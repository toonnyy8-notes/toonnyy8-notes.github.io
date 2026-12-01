---
slug: molt-prefix-feedback-memory
title: 前綴回饋與記憶：Transformer-XL 與 Feedback Transformer
cluster: Architectures & Efficiency
kind: topic
tags: [recurrence, memory, feedback, transformer-xl]
sources: [abstract:1901.02860, abstract:2002.09402, paper:2611.34923 Related Work]
arxiv: ["1901.02860", "2002.09402", "2611.34923"]
related: ["recurrent-memory-segment-transformers", "molt-mola-and-loop-kv"]
---
# 前綴回饋與記憶

MoLT-KV 在每個 loop 讀取「前一 loop 輸出在較早位置投影出的 KV」。論文在 Related Work 中把「讀取先前計算過的隱藏狀態」這條線的起點放在以下工作。

- **Transformer-XL**（Dai 等，2019，arXiv:1901.02860）：在 segment 之間快取並重用先前的隱藏狀態，使注意力範圍超過固定長度。論文將其描述為「同層級的 recurrence」（same-level recurrence）。
- **Addressing Some Limitations of Transformers with Feedback Memory**（Fan 等，2020，arXiv:2002.09402）：讓較高層的表示回饋給後續 token。論文描述為「以加權的層混合作為後續 token 的記憶」。
- Staircase Attention 同樣列於論文的相同段落（[25]），本筆記未查證其 arXiv 編號，故不列入。

與 MoLT-KV 的差異（依論文）：這些方法並非 looped 架構；MoLT-KV 在 looped Transformer 中引入 loop KV：以逐層投影的嚴格前綴記憶 KV 加上目前 loop 在目前 token 的 local KV，並以 loop forcing 在每個 loop 監督下一 token 預測。segment 層級的記憶機制見既有筆記 [遞迴記憶與 segment Transformer](recurrent-memory-segment-transformers.html)。
