---
slug: molt-kv-sharing-across-layers
title: 跨層 KV 共享與 YOCO
cluster: Architectures & Efficiency
kind: topic
tags: [kv-cache, cross-layer-attention, yoco, encoder-decoder]
sources: [abstract:2405.12981, abstract:2405.10637, abstract:2405.05254, abstract:2604.01220, paper:2611.34923 Related Work]
arxiv: ["2405.12981", "2405.10637", "2405.05254", "2604.01220", "2611.34923"]
related: ["molt-mola-and-loop-kv", "molt-looped-decoding-cost"]
---
# 跨層 KV 共享與 YOCO

KV cache 的大小隨層數與序列長度增加，因此有一系列工作讓多層共用 KV。MoLT 的記憶讀取與 U-shaped MoLT 的結構都與這條脈絡相連。

- **Cross-Layer Attention**（Brandon 等，2024，arXiv:2405.12981）：相鄰層共享投影後的 KV，縮小 KV cache。
- **Layer-Condensed KV Cache**（Wu、Tu，2024，arXiv:2405.10637）：只計算並快取少數層的 KV；論文描述為在嚴格前綴遮罩下，讓壓縮的各層共享頂層 KV。
- **You Only Cache Once（YOCO）**（Sun 等，2024，arXiv:2405.05254）：decoder-decoder 架構，self-decoder 建立全域共享 KV cache，cross-decoder 重複使用。
- **Universal YOCO**（Sun 等，2026，arXiv:2604.01220）：論文描述為對建立 KV cache 的 self-decoder 做 looping。

U-shaped MoLT 受 YOCO、Universal YOCO 與 DeepSeek 的 CED 架構啟發（論文 Introduction），把「建立記憶」與「預測讀出」分開：loop KV 的 MoLT Encoder 建立記憶，只做 cross attention 的 MoLT Decoder 讀取正規化後的 encoder 輸出。結果是推論時可略過中間 loop 與非最終 prompt 位置的 decoder 走訪，且不改變 next-token 預測。
