---
slug: molt-looped-decoding-cost
title: Looped 模型的解碼成本與既有對策
cluster: Architectures & Efficiency
kind: topic
tags: [decoding, latency, kv-cache, looped-transformer]
sources: [abstract:2510.24824, abstract:2610.31633, paper:2611.34923 Related Work]
arxiv: ["2510.24824", "2610.31633", "2611.06835", "2611.13378", "2611.31094", "2611.34923"]
related: ["molt-kv-sharing-across-layers", "molt-mola-and-loop-kv", "molt-looped-lm-scaling"]
---
# Looped 模型的解碼成本與既有對策

Loop residual 下，每個 token 依賴自己在前一 loop 的輸出，推論時必須依序執行所有 loop（MoLT 論文 Introduction）。因此 loop 數越多，解碼延遲越高，KV cache 也可能隨 loop 數增加。Related Work 列出的對策如下，各項說明取自論文描述與摘要標題。

- **Parallel Loop Transformer（PLT）**（Wu 等，2025，arXiv:2510.24824）：論文描述為以位移後的狀態讓不同 token 位置的 loop 重疊執行，降低解碼延遲。
- **BeNice!**（Prairie 等，2026，arXiv:2610.31633）：標題為以 KV-sharing 縮小 looping 的推論記憶落差；論文描述為共享最終 loop 的 KV。
- **LooM**（Yang 等，2026，arXiv:2611.06835）與 **Looping Deeper Without Growing the KV Cache**（Leng 等，2026，arXiv:2611.13378）：標題顯示為 causal encoder-decoder 的 loop 不變記憶與不增加 KV cache 的 recurrent depth。論文在此段未逐一描述其機制，這裡不推斷。
- **Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals**（Zhao 等，2026，arXiv:2611.31094）：標題顯示為對預訓練 LLM 加入 loop residual。

MoLT 的做法（依論文）：MoLT-KV 與 U-MoLT 以 embedding restart 加嚴格前綴記憶 KV，消除同位置的跨 loop 依賴，使每個新 token 只走訪共享層一次（MoL decoding）。論文報告在 S-size（約 113M）模型、4,096 token prompt、64 步解碼下，U-MoLT 搭配 MoL-Hybrid-2 為 996.6 ms，非 looped OLMo3 為 1,000.6 ms。
