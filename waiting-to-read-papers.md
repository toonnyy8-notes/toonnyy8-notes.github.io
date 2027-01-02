# 等待閱讀-論文 論文整理

- 來源：Discord「研究手記」伺服器 › #等待閱讀-論文（2025-01-06 頻道起點至 2026-11-19）
- 擷取日期：2026-11-19
- 整理方式：讀取匯出的完整聊天紀錄，依主題分類，同類內依張貼時間排序；重複貼的連結已合併；標題依 arXiv 或論文頁面補上完整標題。

---

## 一、論文（依主題）

1. 記憶、Test-Time Training 與持續學習
   - [Learning to (Learn at Test Time): RNNs with Expressive Hidden States](https://arxiv.org/abs/2407.04620)（另貼 [OpenReview](https://openreview.net/forum?id=eifW0W0xgt)）
   - [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663)（實作：[lucidrains/titans-pytorch](https://github.com/lucidrains/titans-pytorch)）
   - [Test-Time Training Done Right](https://arxiv.org/abs/2505.23884)
   - [Self-Adapting Language Models](https://arxiv.org/abs/2506.10943)
   - [Introducing Nested Learning: A new ML paradigm for continual learning](https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/)（Google Research）
   - [Self-Distillation Enables Continual Learning](https://arxiv.org/abs/2601.19897)（SDFT；MIT／ETH；同一模型帶專家示範當 teacher、不帶的當 student，在 student 自己 rollout 上做 on-policy distillation（EMA teacher）；Qwen2.5-7B 三個技能任務新任務都高於 SFT 且舊能力幾乎不掉（65.4 vs base 65.5），知識注入 strict 89 vs SFT 80，可依序累積技能；3B 時反而輸 SFT，成本約 2.5× FLOPs）
   - [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372)（頻道內貼的是 [Google 分享連結](https://share.google/MVDHEYQYg2FKjGFeH)）
   - [Rethinking Memory as Continuously Evolving Connectivity](https://arxiv.org/abs/2605.28773)
   - [MemTrain: Self-Supervised Context Memory Training](https://arxiv.org/abs/2606.03197)
   - [TEMPO: Scaling Test-time Training for Large Reasoning Models](https://arxiv.org/abs/2604.19295)
   - [Memory for Large Language Models](https://arxiv.org/abs/2607.25380)
   - [Memory Decoder at Scale: A Pretrained, Parametric Long-Term Memory](https://arxiv.org/abs/2607.27919)
   - [Memory Caching: RNNs with Growing Memory](https://arxiv.org/abs/2602.24281)
   - [Model-Dowser: Data-Free Importance Probing to Mitigate Catastrophic Forgetting in Multimodal Large Language Models](https://arxiv.org/abs/2602.04509)（ICML 2026）
   - [Language Models Can Rewrite Their Own Weights](https://arxiv.org/abs/2611.21885)
   - [Learning Dynamics of Continual Learning: A Unified View of Data Attribution, Forgetting, and Plasticity Loss](https://arxiv.org/abs/2609.33620)（Oxford OATML／GDM；[專案頁](https://joshua-ren.github.io/learning-dynamics-cl/)；token 層級 learning dynamics 拆成 CH1／CH2 兩通道，統一解釋資料選擇、碰撞／侵蝕式遺忘與 readout 可塑性喪失；延續 Learning Dynamics of LLM Finetuning）
   - [For-Value: Efficient Forward-Only Data Valuation for finetuning LLMs and VLMs](https://arxiv.org/abs/2508.10180)（只用 forward 的資料估值，即上篇的 CH1）
   - [A Spectral Perspective on Catastrophic Forgetting](https://arxiv.org/abs/2611.38717)（以 Marchenko–Pastur bulk 界定權重的 spectral edge：任務主要透過 edge 學習與遺忘，新任務的 input／error 未訓練前就對準舊 edge；edge protection 讓 ResNet-18 遺忘 54% → 28%；[作者講解串](https://x.com/RLKallel/status/2128511526923288958)）
   - [MeMo: Memory as a Model](https://arxiv.org/abs/2605.15156)（NUS／MIT CSAIL；把新語料經五步 reflection QA 合成後 SFT 進獨立小型 MEMORY 模型，黑箱 EXECUTIVE 模型以三階段子問題協定查詢；NarrativeQA 配 Gemini-3-Flash 53.6% vs HippoRAG2 23.2%，抗檢索雜訊、可換主模型；代價是每份語料需合成上百萬題 QA）
   - [How Far Can Associative Learning Take a Pretrained Language Model?](https://arxiv.org/abs/2612.23547)（UC Berkeley；forward-only「Hebbian」寫入 MLP down-proj（key＝激活、value＝答案 input embedding，故事／規則用正則化閉式聯合解）；Qwen2.5-1.5B 32 條虛構事實 98.4%、新運算子 3.0% → 81.0%、210 篇 MCTest 從標題逐字背出；比少步數 AdamW 快 6.7–19× 且 VRAM 不隨層數成長；未比 MEMIT 類閉式編輯，每次寫完即還原、未測累積遺忘；延續 In-Place TTT）
   - [Catalyzed Finetuning: Simulating Pretrained Models Improves Continual Learning for Post-Trained Models](https://arxiv.org/abs/2612.34081)（CMU／Berkeley；先用一般預訓練資料把 post-trained 模型的複本微調成「模擬 base」，在其上 SFT 新任務，只把第二段更新移植回 θ_post；不需 base checkpoint，Qwen3 thinking 四任務新任務增益為最強 baseline 的 1.4–3.8×、AIME 不退步；延續同組 grafting；結果只有圖、舊任務只看 AIME；[專案頁](https://ar-forum.github.io/catalyzed-finetuning-web/)）
   - [Retrieval Layers: Fast End-to-End Retrieval with Sparse Attention（ReLay-LM）](https://arxiv.org/abs/2612.44477)（Columbia／IBM／NYU；[project](https://micah-lab-columbia.github.io/retrieval-layers/)、[code](https://github.com/rohunagrawal/retrieval-layers)；在 Qwen3-4B 第 35 層後插一層 top-64 稀疏 cross-attention，讀取 encoder 預先編碼的 token-level KV bank，不 prefill 檢索文字、可端到端 SFT+RL；多跳 QA 平均 70.5 vs RAG@20 63.4、TTFT 快 3.3×，RULER 到 32M）
   - [Retrieval as a Local Gradient Step for Language Models（Gradient Memory／MoRS）](https://arxiv.org/abs/2612.44519)（HKBU／HKUST／Edinburgh；[code](https://github.com/HKBU-KnowComp/retrieval-as-gradient-step)；線性層一步 GD＝以層輸入為 key、loss gradient 為 value 的 lookup，top-k 局部 lookup 在同遺忘下增益為全域步 3–5×；gradient memory 把鄰居 gradient 注入中間層，MoRS 以 fixed-share 混合 base／passages／GM，零重疊新聞達 CPT 增益 95% 且不遺忘，但 serve 57.8×）
   - [Online Context Distillation: Learning from a Single Forward Pass](https://arxiv.org/abs/2612.26372)（MidBrain AI；[code](https://github.com/MidbrainAI/online-context-distillation)；服務時在 attention 遮掉文件 token、重新正規化當特徵，以 W_O(z−x) 為 target 用累積 ridge／低秩直接更新擬合 o_proj adapter，約 70 請求後拿掉文件；分類接近 in-context、GSM8K 250 請求省 19–25% GPU 時間、80MiB adapter 取代 ~1GiB KV cache，但事實型 SQuAD 幾乎學不到）

2. 自蒸餾、強化學習與推理
   - [Less is More: Recursive Reasoning with Tiny Networks](https://arxiv.org/abs/2510.04871)
   - [Reasoning with Sampling: Your Base Model is Smarter Than You Think](https://arxiv.org/abs/2510.14901)
   - [PretrainZero: Reinforcement Active Pretraining](https://arxiv.org/abs/2512.03442)
   - [MaxRL: Maximum Likelihood Reinforcement Learning](https://zanette-labs.github.io/MaxRL/)
   - [Evolution Strategies at the Hyperscale](https://arxiv.org/abs/2511.16652)
   - [Self-Improving Training & Thinking](https://arxiv.org/abs/2601.21343)
   - [Reinforcement Learning via Self-Distillation](https://arxiv.org/abs/2601.20802)
   - [How to Steal Reasoning Without Reasoning Traces](https://arxiv.org/abs/2603.07267)
   - [AgentOPSD: Recursive Self-Distillation for Agentic Reinforcement Learning](https://arxiv.org/abs/2608.05987)
   - [Latent On-Policy Self-Distillation](https://arxiv.org/abs/2608.13040)
   - [Beyond Euclidean Clipping: Overcoming Exploration Collapse in LLM RL via Riemannian Isometric Policy Optimization](https://arxiv.org/abs/2607.10169)（RIPO，ICML 2026）
   - [Score Centering Stabilizes Off-policy Reinforcement Learning](https://arxiv.org/abs/2609.20807)
   - [關於 Trainer-Generator Mismatch，你需要知道的一切：差異來源、監控、零差異測試與故障調試](https://normaluhr.github.io/zh/p/trainer-generator-consistency/)（Yihua Zhang 部落格「GRPO 的譜系」，2026-11；同權重下 trainer／generator log-prob 仍不同的來源：歸約順序、中間精度、MoE 路由、prefill vs decode、請求恢復前綴錯位；trainer／prefill／decode 三路拆解的零差異測試，溫度與 speculative decoding 的採樣正確性，以及非零更新＋權重同步的回歸驗收）
   - [PUZZLES: A Benchmark for Neural Algorithmic Reasoning](https://arxiv.org/abs/2407.00401)（ETH Zürich；Simon Tatham 40 種邏輯謎題的 Gymnasium RL 環境，可調盤面大小／難度測泛化；約 26 種屬約束滿足問題（CSP）——數獨、Nonogram、Light Up 等，所有演算法都解不了的謎題多為 CSP 類；DreamerV3 最佳，解出 62.7% 實例）
   - [Finetuning with Sampling: SFT Learns Better Than You Think](https://arxiv.org/abs/2610.02140)（Harvard，NeurIPS 2026；Projection Sampling：以 MCMC（Metropolis-Hastings）從專家軌跡初始化、讓 base model 依專家解續寫，把 off-policy 資料推向 on-policy 再做 SFT；化學 34.3%→66.0%、MATH500 24.5%→58.2%，泛化勝 GRPO／OPSD 且遺忘最少）
   - [Mind the Gap: Examining the Self-Improvement Capabilities of Large Language Models](https://arxiv.org/abs/2412.02674)（Amazon／CMU／Harvard；把「生成→自我驗證→過濾蒸餾」形式化，以 generation-verification gap 為核心量；相對 gap 隨預訓練 FLOPs 單調上升、小模型無法自我改進、事實問答與小模型數獨無 gap、迭代 2–3 輪即因多樣性下降而飽和、多種驗證 AND 組合可擴大 gap）
   - [Nesterov Policy Optimization](https://arxiv.org/abs/2612.41057)（Microsoft Research；off-policy LLM RL：PMD 目標改成最小化 behavior policy 下的殘差變異數（免 importance ratio），anchor 用慢速平均＋Nesterov lookahead（β=0.99、α=0.9）；Qwen3.6-35B-A3B 非同步＋FP4 rollout，Countdown 68.16→83.98、Agentic 63.15→85.81，ΔPPL 維持 ±0.05；單次 run、沒比固定 π₀ 或純 EMA anchor）

3. Diffusion、Flow Matching 與生成模型
   - [Interpreting and Improving Diffusion Models from an Optimization Perspective](https://arxiv.org/abs/2306.04848)
   - [LanPaint: Training-Free Diffusion Inpainting with Asymptotically Exact and Fast Conditional Sampling](https://arxiv.org/abs/2502.03491)
   - [Token-Shuffle: Towards High-Resolution Image Generation with Autoregressive Models](https://arxiv.org/abs/2504.17789)
   - [Diffusion Model is Effectively Its Own Teacher](https://openaccess.thecvf.com/content/CVPR2025/papers/Ma_Diffusion_Model_is_Effectively_Its_Own_Teacher_CVPR_2025_paper.pdf)（CVPR 2025）
   - [Deep Researcher with Test-Time Diffusion](https://research.google/blog/deep-researcher-with-test-time-diffusion/)（Google Research）
   - [Diversity Has Always Been There in Your Visual Autoregressive Models](https://arxiv.org/abs/2511.17074)
   - [Why Diffusion Models Don't Memorize: The Role of Implicit...](https://openreview.net/forum?id=BSZqpqgqM0)（標題依頻道內預覽，原文截斷）
   - [Do Diffusion Models Learn to Generalize Basic Visual Skills?（Visual Generative Lab）](https://amishsethi.github.io/visual-generative-lab/)（NeurIPS 2026；以規則生成的合成資料測 diffusion 對大小、位置、旋轉、數量、顏色、形狀的外插與組合泛化；[arXiv 2611.22427](https://arxiv.org/abs/2611.22427)、[code](https://github.com/AmishSethi/visual-generative-lab)）
   - [Learning to Integrate Diffusion ODEs by Averaging the Derivatives](https://arxiv.org/abs/2505.14502)（Liu & Yue，NeurIPS 2025；secant loss 直接學 ODE 在一段步長上的積分（平均導數），屬 flow map / MeanFlow 系列的少步生成；[code](https://github.com/poppuppy/secant-expectation)）
   - [LeapAlign: Post-Training Flow Matching Models at Any Generation Step by Building Two-Step Trajectories](https://arxiv.org/abs/2604.15311)
   - [AnyFlow: Any-Step Video Diffusion Model with On-Policy Flow Map Distillation](https://arxiv.org/abs/2605.13724)
   - [Concurrent Image Understanding and Generation: Self-Correcting Coupled Markov Jump Processes](https://arxiv.org/abs/2607.13188)
   - [High-accuracy sampling for diffusion models and log-concave distributions](https://arxiv.org/abs/2602.01338)
   - [dRAE: Representation Autoencoder with Hyper-Spherical Codes](https://arxiv.org/abs/2607.22148)
   - [Hierarchical Diffusion Transformer for End-to-End Image Generation（HiT）](https://arxiv.org/abs/2611.22962)（pixel-space DiT 內以學習式漸進分組壓縮 token、再還原回 patch 位置；[project](https://nicholas0228.github.io/HiT-webpage/)）
   - [Scalable Beckmann Maps Improve One-step Generation（SBM）](https://arxiv.org/abs/2611.28286)（[project](https://tullebulle.github.io/projects/sbm/)；為 Beckmann Transport Models 加上 CFG 與可擴展訓練配方，ImageNet 256 一步 FID 1.61）
   - [Efficient Image Synthesis with Sphere Latent Encoder](https://arxiv.org/abs/2605.15592)（NeurIPS 2026；固定 RAE 當 tokenizer，在超球面 latent 內做少步去噪，ImageNet 256 6×2 NFE FID 2.11；[project](https://sphere-latent-encoder.github.io/)、[code](https://github.com/ItsThanhTung/SphereLatent)）
   - [Guidance as Variance Matching](https://arxiv.org/abs/2611.34801)（Sitzmann、Jaakkola 等；guidance 讓 posterior mean 預測變差卻補回變異數，用變異數匹配的 closed-form 規則挑 scale，還原 11 個模型手調的值）
   - [Generation as Reverse Encoding（RevFlow）](https://arxiv.org/abs/2611.34782)（以凍結 encoder 的中間表徵為逐級生成目標：先生成深層語意、再生成淺層表徵、最後解碼成像素；ImageNet 256 訓練 5 epoch 達 FID 1.74（1.55B）；[code](https://github.com/ChengShiest/RevFlow)）
   - [Simple Endpoint Reward Finetuning（SERF）](https://arxiv.org/abs/2611.36026)（Oxford／AITHYRA／Imperial／Mila；[code](https://github.com/francescoshox/simple-endpoint-reward-finetuning)；flow 模型可微 reward 微調：生成終點算 ∇R，獨立重新加噪後把速度 regress 到 v_ref＋∇R，免 BPTT；SD3.5-M 約 3 GPU 小時，FID／CLIPScore 優於 RSM、VGG-Flow、Adjoint Matching）
   - [Semantic Detour Flow](https://quandao10.github.io/blog/2026/semantic-detour-flow/)（Rutgers／UC Irvine／JHU 部落格；論文與 [code](https://github.com/quandao10/detour-flow) 即將公開；pixel-space flow 的路徑在高噪聲端經過以 pixel shuffle 對齊的凍結 DINOv2 特徵，再交還給 pixel，單一 velocity loss、取樣不需 decoder；ImageNet 256／512 FID-50k 皆 1.35（320／280 epoch），3.3B T2I GenEval 0.90）
   - [Perception-Alignment Tradeoff in CFG Based Sampling](https://arxiv.org/abs/2611.39906)（Tel Aviv University；以 CFG 版 Rényi I-MMSE 將兩個 denoiser 的差異連到 tilt 的 log-normalizer，證明對齊增益與 perception cost 的前沿為凸且 guidance scale 是邊際價格，實際 CFG sampler 落在前沿之下；另提出 V(0)＋ΔV 的覆蓋（多樣性）指標）
   - [AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression](https://arxiv.org/abs/2612.05524)（NVIDIA；[專案頁](https://nvlabs.github.io/AnyFlow/2.0/)；AnyFlow 續作：continuous curvature head 上對同一批 on-policy student 狀態同時做 velocity regression 與 distribution matching（DTR），加上 parameterized fake score；Wan2.1-14B 4 NFE 多樣性 V-JEPA 2 L2 25.41 vs AnyFlow 22.55）
   - [Dense Latent Reward Alignment for Text-to-Image Flow Matching Models（DeFlowCritic）](https://arxiv.org/abs/2611.28265)（NeurIPS 2026；Inria／ENS；[專案頁](https://zeeshank95.github.io/deflowcritic/)；[code](https://github.com/zeeshank95/DeFlowCritic)；建在 SD3.5-M MM-DiT 上的 latent critic 直接替 noisy latent 打分，當 Flow-GRPO 的逐步 dense reward 與推論 best-of-K 選擇；組合分數追平 Flow-GRPO、HPSv3 更高、訓練快約 10 倍）
   - [The Fault in Our Metrics: Revisiting Generative Model Evaluation with Chamfer Distance](https://arxiv.org/abs/2611.40442)（NeurIPS 2026 E&D Track；Simon Fraser University；[專案頁](https://serchirag.github.io/chamfer/)；FID 類指標混淆 fidelity／coverage、k-NN 球指標因支撐估計過大而不可靠；改用跨集合最近鄰距離的 Chamfer-Fidelity／Coverage，揭示 FID 已飽和、few-step 模型仍落後 DiT）
   - [ForceEdit: Scaling Multi-Turn Image Editing to 1,000 Turns](https://arxiv.org/abs/2612.16323)（University at Albany SUNY／陽明交大；[HF](https://huggingface.co/ming0531/ForceEdit)；[專案頁](https://ming053l.github.io/ForceEdit/)；[code](https://github.com/ming053l/ForceEdit)；多輪 pixel re-encode 編輯的漂移拆成 operator 色偏與 state 錨定衝突：DSF 在未編輯 token 上扣除 teacher 色偏做 self-forcing（rank-16 LoRA、<1.5 GPU-hr），PAB 以單一演化 anchor 免訓練穩定狀態；FLUX.2-klein-9B 10 輪 A&P PSNR 16.13→32.04，跨 11 個編輯器）
   - [Code as Pixels: Language Model Programs for Better Image Diffusion](https://arxiv.org/abs/2612.17346)（USC／Brown／Rice／Cornell／TRI；[專案頁](https://hongyang-du.github.io/code_as_pixels/)；[code](https://github.com/Hongyang-Du/code_as_pixels)；免訓練：VLM coding agent 以 Python 直接改像素、以像素差當 mask，凍結 flow 模型只在 mask 內去噪（SDEdit↔FlowEdit 統一速度 v_λ），T2I 於中間步 decode x̂₀ 修改；GEditBench v2 Elo 1134.1 居首，10 輪 LME-Bench 成功率 96–98%）
   - [Generative Couplings via Majorization–Minimization（MMC）](https://arxiv.org/abs/2612.10032)（CFM／NYU，Chalvidal & Vanden-Eijnden；[專案頁](https://mathieuchal.github.io/generative-couplings/)；[code](https://github.com/mathieuchal/majorization-minimization-couplings)；把 flow matching、rectified flow、drifting、WGAN 統一為 coupling 空間上的 MM：硬約束時 Minimize 步即模型輸出到資料的 OT，加吸引－排斥去偏估計；Priming 後訓練一步 ImageNet 256 FID 1.03、OGBench 一步 policy 90.2%）
   - [The Jacobian Energy Deficit in Generative Modeling](https://arxiv.org/abs/2612.27729)（UC Berkeley，Preechakul／Diaz Chao／Efros 等，2026-12；專案頁 https://jedeficit.konpat.me/ ；noise→多峰資料需要高 stretch，網路的 smoothness bias 供給不足即 JE deficit；JE=‖J‖²_F/d：低 JE noise 產生較典型影像、模型變大／訓練久／CFG／多步都提高 JE；path stretch 在 20 個 AE 上預測 gFID 優於 iFID（LOO ρ 0.81 vs 0.75）；WordNet 條件越細 JE 與 FID 越低、亂標 label 則否）
   - [SNaP: One-Step Posterior Sampling for Noisy Inverse Problems](https://arxiv.org/abs/2609.34071)（WashU／UW-Madison，Kamilov 組，2026-09；專案頁 https://wustl-cig.github.io/snapwww/ ；一步 MeanFlow 後驗取樣：以 Tikhonov 估計為中心、誤差共變異 τ²W 為散布的量測自適應高斯 source（perturb-and-solve 抽樣），證明精確一步映射送到真後驗；isotropic source 時抽樣塌成點估計（Δcal 0.00）；CelebA Δcal≈1、FID 最佳於 2/3 算子，比 DPS 快 2251×；但每個算子需各自訓練、僅限線性＋高斯雜訊）
   - [Denoising Lévy Scores for Generative Modeling（GLSM）](https://arxiv.org/abs/2612.28815)（CityU HK／NUS／APCTP；保留高斯 forward，只在取樣端用任意 Lévy 測度做跳躍：證明存在邊際一致的 Lévy–Itô 反向 SDE，Lévy score 以 DLSM 用同樣 clean–noisy pair 回歸學習，實作為 annealed Lévy Langevin corrector；Cauchy W1 降 9.4×、CIFAR-10-LT class-wise FID 10.8 vs LIM 44.6，但 CIFAR-10 32–128 NFE 輸 Heun／DPM-Solver++（81.8／34.1／10.07 vs ~8））
   - [UniMate: One Unified Model to Animate Diverse Skeletons](https://arxiv.org/abs/2609.05415)（SIGGRAPH Asia 2026；Princeton 等；[專案頁](https://linzhanmou.com/unimate/)／[code](https://github.com/Friedrich-M/UniMate)；骨架＋文字→動作的 topology-aware flow-matching DiT：graph-aware attention bias、Laplacian 特徵向量＋SignNet 的 Spec-RoPE、attention-pooled 全域拓撲條件；自建 UniML3D 13,006 段跨物種動作；未見骨架 FID 0.757 vs 改造 AnyTop 2.711，但 baseline 少、單 seed、有腳滑）
   - [World Tracing: Generative Pixel-Aligned Geometry Beyond the Visible](https://arxiv.org/abs/2606.13652)（NeurIPS 2026 Spotlight；World Labs／UIUC；[專案頁](https://haoz19.github.io/world-tracing-page/)／[code](https://github.com/haoz19/world-tracing)；每像素預測 6 層有序相機座標點（L0 可見、後續為遮擋面），1.7B 像素空間 flow-matching DiT＋凍結 MoGe encoder、層內／沿射線／全域三向注意力、depth filling 取代 mask 頭；合成 held-out 上可見深度與完整幾何皆最佳，但真實 NYU／ETH3D 仍輸 Pi3X，且生成式結果為 best-of-8）
   - [Martel: A Persistent 3D World Generator](https://wlt-ai-cdn.art/martel/assets/tech-report/261221/martel.pdf)（World Labs 技術報告，無 arXiv／code；從 Atlas 接續訓練三個 14B DiT，直接生成度量尺度、重力對齊 block 的 truncated UDF 幾何（coarse 64³＋fine 1024³），再生成 PBR material field 或 3D Gaussians；3D 資產與 RGB-D 融合共用同一 target（約 5×10¹¹ token，主要來自遊戲 Pax Dei）；80 m layout→10 m detail 以 MultiDiffusion 聯合取樣，支援俯視圖編輯與 outpainting 無限延伸；全文沒有量化評估或 baseline）
   - [Supercharging Visual Generation: Observations, Insights, and Recipes for Scaling Diffusion Reinforcement Learning](https://arxiv.org/abs/2612.26994)（NUS／KlingAI，DiffusionART 作者；[blog](https://vanzll.github.io/blog/diffusion-rl/)；以「力→梯度」框架分析 Flow-GRPO／DiffusionNFT／DiffusionART：高噪音步 credit 較準、NFT 隱含 consistency force、EMA＝restoration；提出 DiffusionART-Flash 只訓兩個高噪音步）
   - [AREX: Affine–Residual Exponential Integrator for Few-Step Sampling in Flow Matching](https://arxiv.org/abs/2610.03483)（KTH／Nordita／ICSI／LBNL；[blog](https://shoelim.github.io/arexblog/)；[code](https://github.com/glasgow233/AREX)；training-free 少步 sampler：以資料 mean／covariance 決定的各向異性 affine flow 精確傳播，NFE 只花在 non-Gaussian residual，配 Adams–Bashforth 與 residual profile；2–8 步 FID 最佳，16 步後差距消失）
   - [Gauge Freedom as a Numerical Design Variable in Generative Dynamics](https://arxiv.org/abs/2612.26990)（The Alan Turing Institute；NeurIPS 2026 DynaFront workshop；[code](https://github.com/crimbs/gauge-design)；保持 marginal 的 velocity 擾動（gauge）可改變少步數值誤差：RK 加旋轉提升一階、2D Gaussian FM 8 步 Euler W₂² 0.38→7.9e-6，但 regression loss 反而上升；僅 toy 計算）
   - [SliderEdit++: Improved Slider Trajectories in Instruction-Based Image Editing](https://arxiv.org/abs/2610.14253)（Adobe／UMD；[專案頁](https://armanzarei.github.io/SliderEditPlusPlus/)；在 SliderEdit 的 LoRA 滑桿上加 velocity／DINOv2 中點一致性與譜範數正則，約束中間 α 的軌跡；多滑桿加正交正則；提出 SlideBench（285 樣本、VLM 單調性＋連續性）；Overall 比最強 baseline +18.5%，但其中一部分來自換 Klein-4B）
   - [Spatially-Grounded Flow Matching: Structured Source Distributions for Image Generation（StructFlow）](https://arxiv.org/abs/2608.15452)（UMD／Netflix；[code](https://github.com/ArmanZarei/StructFlow)；flow matching 起點雜訊改成 SLIC 超像素內共用 anchor 的階層 Gaussian，加 cosine anchoring、coherence annealing（可後訓練現成 FM／SANA）、mixed coherence；生成品質與 FM 持平，換到區塊級局部重抽、保構圖生成；局部編輯沒有和其他方法做量化比較）
   - [FlowBender: Feedback-Aware Training for Self-Correcting Conditional Flows](https://arxiv.org/abs/2606.20404)（Technion／NVIDIA；兩次 pass：look-ahead 估 x̂₁，用 forward operator 算對齊誤差（梯度或 zero-order 殘差），回饋進第二次 pass 修正 velocity；SD3.5 ControlNet 的 SR／depth／edge／JPEG 與 TRELLIS-2 貼圖上 fidelity 和 FID 同時優於 Standard FT／ControlNet++／FlowChef；主表 NFE 為 2N，fidelity 用同一個 H 評估）
   - [One-Step Generation via Riemannian Wasserstein Gradient Flows（R-WGF）](https://arxiv.org/abs/2610.04454)（ICLR 2027；MBZUAI／KAIST／Applied AI Institute；[code](https://github.com/David-cripto/R-WGF)；把 Drifting 式一步生成推廣到黎曼流形（Fisher–Rao 乘積單純形、球面、SO(3)／SE(3)），比較 Sinkhorn／MMD／KL，各任務各有勝負；LM1B 1 NFE GenPPL 112.97（FMLM 119.34，但由 FLM checkpoint 微調）、離散 CIFAR-10 FID 46.9）
   - [SUPRA-Tex: 3D Generation with Super-Aligned Texture](https://arxiv.org/abs/2610.22352)（ICLR 2027；Huawei；[project](https://supra-3d.github.io/supratex/)｜[code](https://github.com/Supra-3D/supra-tex)；FireRed 影像編輯模型單步估參考視角 PBR，投影到可見表面後用 TRELLIS.2 material VAE 編成唯讀觀測 latent，交錯式 flow transformer 補全未觀測面；給定幾何 shaded PSNR 30.89（Pixal3D⋆ 29.19）；商業比較 SUPRA-Tex 多用一張合成背面，對 Hi3D 3.0 約平手；單一 seed）
   - [A Favorable Regime Between ODE and SDE for Few-Step Diffusion Sampling（FDS）](https://arxiv.org/abs/2612.41046)（NeurIPS 2026；SJTU；用 fast–slow 平均理論把 driver 拆成擴散強度 Q 與有限步餘項 C_χ，免訓練地在 ODE 中段加有界的 shuffled-Lorenz 擾動（3 維 tile 到整張圖）；DiT NFE 8 FID 4.79→3.95、EDM2 NFE 10 3.14→2.66，低 NFE 輸 TADA、UniPC 無效；tile 本身就貢獻大半效果）
   - [Correcting Stochastic Sampling in Coupled Flow Matching（PairAdd）](https://arxiv.org/abs/2612.40989)（單一作者；證明 reflow／minibatch OT 這類縮短配對成本的耦合會讓標準 velocity→score 換算失效、SDE 二階動差持續流失，提出多算一次 v(−z) 的免訓練頻帶修正；InstaFlow 2-RF 標準 SDE FID 54.86→26.49，但仍輸 ODE 21.84，評測子集經 safety checker 篩過）
   - [An Optimization Framework for Denoising Generation](https://arxiv.org/abs/2611.22202)（UW–Madison；導讀部落格 [Generating Data by Climbing a Fixed Landscape](https://xinyuzhou2001.github.io/opt4generation/)；noise-unconditioned score＝一個固定的 σ² 加權高斯混合，生成＝梯度上升；證明收斂到流形 O(mσ_min²/τ)、source–sink 區域覆蓋、平面構造下正頻寬可不背訓練集；四圓盤大步 guidance 成功率 73.7→96.1、CIFAR 100 貓擴增 balanced acc 59.75→65.33）
   - [Smoothing the Score Function to Enhance Generalization in Diffusion Models](https://arxiv.org/abs/2601.19285)（UW–Madison，CVPR 2026；empirical score 是尖銳 softmax 加權→單點主導而記憶化；提出 noise unconditioning 與 temperature smoothing；CIFAR-10 FID 6.49→7.33（uncond）→≥7.97（加溫度），泛化以最近鄰圖示範）
   - [Branching Flows: Discrete, Continuous, and Manifold Flow Matching with Splits and Deletions](https://arxiv.org/abs/2511.09465)（Karolinska Institutet，Murrell 組；[code](https://github.com/MurrellGroup/BranchingFlows.jl)；元素沿二元樹森林演化、以學到的速率分裂與刪除，生成時可控制元素數量；可接離散／連續／流形與混合空間的 flow matching，實驗含小分子、抗體序列、蛋白質骨架）
   - [ActionMeshV2: Self-Supervised 3D Shape Factorization for Long 4D Generation](https://arxiv.org/abs/2612.29558)（Meta／UCL；[project](https://actionmeshv2.rsabathier.com/)、[code](https://github.com/facebookresearch/ActionMeshV2)；video-to-4D：VecSet latent 拆成固定 identity＋128 個變形節點，只生成節點軌跡，mesh／3DGS 共用一個 motion 模型，長序列不漂移、比 ActionMesh 快 11×）
   - [Memor: Scaling Flexible Memory Decoding for Spatial Intelligence](https://arxiv.org/abs/2612.38632)（Meta／CMU；[project](https://facebookresearch.github.io/memor/)、[code](https://github.com/facebookresearch/memor)；只用 pose／幾何預訓練 6B memory backbone，離線／線上共用權重，凍結後以 query decoder 做 4D 追蹤、3D grounding、導航、NVS；資料為內部）
   - [ReDiverse: Restoring Diversity in Distilled Image and Video Generators by Probing Activations](https://arxiv.org/abs/2611.18550)（UIUC／fal／JHU，ICLR 2027；[project](https://rediverse-distillation.github.io/rediverse-distillation/)、[code](https://github.com/H-furkan/rediverse)；少步蒸餾學生在某中間 block 保留總變異量但方向數（participation ratio）塌縮；第一步在該層用 LoRA 回歸 teacher 激活（FT）或沿 teacher PCA 方向加擾動（TF）找回多樣性，SDXL／SD3／Wan 2.1／MiniMax-H3）
   - [FLiTo: Fast High-Fidelity 3D Generation via Image Supervision](https://arxiv.org/abs/2612.29504)（Apple／UCR；[code](https://github.com/apple-aiml-research/ml-flito)；以變分下界把 LiTo 蒸餾成 1／4 步：輸入視角重建＋DMD KL，再加 Fréchet 特徵匹配、HPSv3 成對偏好、CLIP 語意一致等 2D reward；1 步新視角 FID 13.1 vs MDT-dist 24.9，B200 67.5 ms、M5 Max 2.4 s）
   - [Kandinsky3D: Image-to-3D Geometry and PBR Texturing](https://github.com/ai-forever/Kandinsky3D)（Sber／ai-forever，開源 Apache-2.0；無論文，[Habr 技術文章](https://habr.com/ru/companies/sberbank/articles/1126662/)、[HF geo](https://huggingface.co/ai-forever/Kandinsky3D-geo)／[tex](https://huggingface.co/ai-forever/Kandinsky3D-tex)；兩階段幾何：BCC 晶格 DiT 粗形＋表面 32K 點 latent DiT、sparse VAE 1024³ 特徵查 SDF 至 2048³，stage 2 以 stage 1 生成取點訓練；貼圖以 CogView4-6B 生成 6 視角 albedo／roughness／metallic；內部人評勝 TRELLIS.2 59.4% vs 19.4%）
   - [Flow Map Credit Assignment for Diffusion Reinforcement Learning（FMPI）](https://arxiv.org/abs/2612.48168)（KlingAI Research；以線上蒸餾的 flow map 當 critic Q=R(F_ϕ(x,t,0))，沿 reverse SDE 做對稱兩點 ZDPG，證明等價於 step credit ½[Q(x⁺)−Q(x⁻)] 的標準 policy gradient，每 prompt 一條軌跡；FLUX HPSv3 15.62 vs TempFlow-GRPO 15.52，flow map 順便變成對齊的少步生成器；未報算力成本）
   - [Blog：扩散 × 表征 × 流形学习（Diffusion × Representation × Manifold）](https://wanshuiyin.github.io/ARIS-in-AI-Offer/blogs/diffusion_representation_manifold.html)（杨若峰／上海交大，ARIS Research Notes；綜述：去噪即 SSL（CM≈BYOL）→ Q(t) 單峰與 balanced 譜判別泛化／記憶 → 借 SSL 表徵（VA-VAE、REPA、RAE、V-JEPA2 推理裁判）→ 直接用流形（Multi-Subspace MoE、JiT x-pred、predict–perturb）→ 語言端 ELF／DSL／Cola-DLM，並續寫 Looped-DiT 的 loop-in-depth K vs 採樣步數 T）

4. Diffusion Language Models（dLLM）
   - [DiffCoT: Diffusion-styled Chain-of-Thought Reasoning in LLMs](https://arxiv.org/abs/2601.03559)
   - [LLaDA2.0: Scaling Up Diffusion Language Models to 100B](https://arxiv.org/abs/2512.15745)
   - [One Token Is Enough: Improving Diffusion Language Models with a Sink Token](https://arxiv.org/abs/2601.19657)（dLLM 的 moving sink 現象；加一個只看自己、全域可見的額外 sink token 穩定注意力）
   - [RES: Accelerating Diffusion Language Models with Rolling Entropy Sampling](https://arxiv.org/abs/2611.29066)（DiffusionGemma 免訓練 rolling sampler：最長連續已接受前綴 ≥ ℓmin 才 commit 進 KV cache，其餘已接受位置仍可修正；7 個 benchmark TPF 19.3→25.5、macro 80.7%→78.8%，IFEval −10.7）
   - [Into the Continuum: Efficient Semi-Continuous Diffusion LLMs（SC-dLLM）](https://arxiv.org/abs/2612.16310)（NUS；[code](https://github.com/xyangzhou/SC-dLLM)；以約 1.1B tokens 把 Qwen2.5 AR 模型轉成 blockwise 半連續 dLLM：MASK→乾淨 embedding 的 Brownian bridge，端點重建＋區塊內部去噪聯合訓練，生成時未定位置保留連續態、高信心者提早 commit；7B 九項平均 63.89 vs Fast-dLLM v2 60.3，程式增益最大）
   - [Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions](https://arxiv.org/abs/2502.06768)（ICML 2025 Outstanding Paper；Harvard／UT Austin；MDM 的 order-agnostic 訓練會碰到計算上難解的 infilling 子問題（L&O 分布理論＋文字 π-learner scaling），但推論時以 top probability margin 自適應選解碼位置即可避開；數獨 6.88%→89.49%，勝過有順序監督、大 7 倍的 ARM（87.18%），LLaDA 8B infill／Math 亦提升）
   - [Gumbel Straight Flow: Distilling Autoregressive Models into One-step Flow Maps（GSF）](https://arxiv.org/abs/2610.00497)（Google DeepMind；把 AR 的 Gumbel-max 取樣當確定性 noise→data 配對，證明 one-hot 空間直線插值不相交（單 token 即 semi-discrete OT），以 AR teacher 監督 flow map 的 diagonal loss；OWT 1 步 GM 0.94／Gen PPL 114.9（FMLM 168.3），4 步 99.7，但 teacher 為 46.5，4 步仍輸 D-MMD 66.1）
   - [Beyond the Words: A Continuous View of Language Generation](https://continuous-lm.github.io/blog/)（UPenn／KAIST／UvA，Continuous LM survey 作者群的導讀 blog；影像 diffusion 直覺搬到語言的 8 個設計點：表示空間、CE 取代 SE、one-hot 資訊懸崖、逐 token 時間、self-conditioning＝不動點、flow map 少步化、梯度引導、gPPL 評測陷阱；附開放問題）
   - [Laminar Latent Diffusion（LLD）](https://arxiv.org/abs/2612.34917)（Ivan Oseledets；encoder／decoder／denoiser 以「重建 CE＋v-pred diffusion＋s_min prior」單一 ELBO 聯合訓練，I-MMSE＋Girsanov 讓 MI 項相消、免 β，避免 collapse 與「cryptographic Gaussianity」；OWT 4 token→32 維、DMD-4 32 NFE GenPPL 32.6（τ=0.85），235k tok/s；AE 可零樣本轉移到 FineWeb；LM1B 83.1 勝 MDLM 但 entropy 低於資料；未引 VDM／LSGM）
   - [Alpha Diffusion Language Models: Factorization Alone Is Not the Problem（AlphaDLM）](https://arxiv.org/abs/2609.38066)（Applied AI Institute／Yandex；不改 factorized denoiser，把 alpha loss 套在被遮 token 的聯合機率上（α_eff=k/m），理論上可排除不合法組合；TinyGSM 4 NFE GSM8K 34.6%（同 sampler MDLM 4.2），64 NFE 50.0；SDAR-1.7B TPF +27–32% 但準確率只 +0.9；單一 seed、頭條數字來自 k=8／k=16 兩個 checkpoint）
   - [Representation-Space MMD for Diffusion Language Models](https://arxiv.org/abs/2610.06648)（Yandex Research；[code](https://github.com/yandex-research/dlm-mmd)；在凍結 DLM 的 token-level 特徵空間做 RBF MMD post-training，離散用 REINFORCE＋leave-one-out、連續（ELF）直接反傳；OWT 8／16／32 步 gPPL 43.5／26.8／21.5（IDLM 56.2／33.8／29.3）；16B DMax 訓 400 步 TPF +10–16%；連續模型 2／4 步仍輸 ELF-PD）

5. 可解釋性與學習理論
   - [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
   - [Why Language Models Hallucinate](https://cdn.openai.com/pdf/d04913be-3f6f-4d2b-b283-ff432ef4aaa5/why-language-models-hallucinate.pdf)（OpenAI）
   - [Maximal Brain Damage Without Data or Optimization: Disrupting Neural Networks via Sign-Bit Flips](https://arxiv.org/abs/2502.07408)
   - [The Remarkable Robustness of LLMs: Stages of Inference?](https://arxiv.org/abs/2406.19384)
   - [To Grok Grokking: Provable Grokking in Ridge Regression](https://arxiv.org/abs/2601.19791)
   - [(How) Do Language Models Track State?](https://arxiv.org/abs/2503.02854)
   - [Proving and Improving the Platonic Representation Hypothesis with JEPAs](https://arxiv.org/abs/2610.39302)
   - [Interpretable Weight-Space Programming](https://www.alphaxiv.org/abs/2611.interpretable-weight-space-programming)
   - [What drives the emergence of symbolic mechanisms in large language models?](https://arxiv.org/abs/2611.13270)（Li & Webb，NeurIPS 2026；符號機制的湧現主要來自資料多樣性，而非架構歸納偏置）
   - [Returning to the Neuron Basis for Interpretability, Part 1: Answering Three Objections](https://alignment.anthropic.com/2026/neuron-basis-theory/)（Anthropic；神經元輸出向量＋J-lens，回應多義性、跨層座標、事實分散三個反對理由）
   - [Returning to the Neuron Basis for Interpretability, Part 2: Using Neurons For Safety Applications](https://alignment.anthropic.com/2026/neuron-basis-applications/)（Anthropic；零樣本偵測、steering、微調稽核、後門 trigger 搜尋、unlearning 稽核）
   - [Logic and Conversation](https://www.sfu.ca/~jeffpell/Cogs300/GriceLogicConversation.pdf)（H. P. Grice，1975；合作原則、四準則與 conversational implicature；與 AI safety 中 CoT／輸出 monitor 只讀字面、無法捕捉言外之意的問題相關）
   - [Who Else Is In? Multi-Agent Collusion Initiation via Strategic Vagueness](https://arxiv.org/abs/2610.37984)（AI safety／monitoring；agent 以刻意含糊在 monitor 面前互相辨識並共謀）
   - [When can we trust untrusted monitoring? A safety case sketch across collusion strategies](https://arxiv.org/abs/2602.20628)（AI safety／monitoring；untrusted monitoring 的共謀策略分類與 safety case）
   - [Tool Use Enables Undetectable Steganography in Multi-Agent LLM Systems](https://arxiv.org/abs/2606.28425)（AI safety／monitoring；工具使用讓 agent 能實作不可偵測的隱寫，瓶頸轉為 Schelling point 協調）
   - [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)（Hazy Research blog；用旋轉加縮放的 closed-form 映射在 LLM 間互換事實 key 的 hidden state，保留 self-swap 中位數 73%，作為 PRH 的功能性證據）
   - [Beautiful on the Inside（ANNA）](https://the-puzzler.github.io/blog/beautiful-on-the-inside/)（部落格；把每層 activation 拉向 k 個最近鄰，不需 UFO 輔助網路即得到對稱、可重用的內部表徵，grokking 比只用 weight decay 快約 6 倍；[code](https://github.com/the-puzzler/ANNA)）
   - [The Multi-State Neuron: The Knowledge Time Neuron](https://www.alphaxiv.org/abs/2611.knowledge-time-stateful-neuron)（Darren Hall，alphaXiv 自行發表、未經審查；[code](https://github.com/iamvolshi/KT-neuron)；每個神經元帶 KID、hash-chain 來源紀錄、authority 與 scar，用於資料投毒的追溯／隔離／修復；僅 105K 參數玩具驗證，偵測未測、修復比重訓慢）
   - [Plato's Imprint: Closed-Form Cross-Model Knowledge Transfer Across Language Models](https://divergentlabs.xyz/blog/platos-imprint)（Divergent Labs 技術報告；[PDF](https://divergentlabs.xyz/papers/platos-imprint.pdf)、[code](https://github.com/divergentlabsxyz/platos-imprint)；接續 Plato's Key：用「\n」承接位置 0 的 attention sink、多層 whitened Procrustes 對齊軌跡，再以 Woodbury null-space 更新寫入 W_down，拔掉 donor 後仍保留 26–39% 轉移事實）
   - [Latent Taxonomies: How Property Induction Develops in Language Model Pre-training](https://arxiv.org/abs/2610.15836)（EPFL／AXA；把假詞組成的深度 3 隱含分類注入 Pythia／OLMo 2 的接續預訓練，純 next-token 就學到沿類別的屬性歸納，且分類樹可從第 8 層表徵完整分群重建；資料量固定時模型越大歸納越弱，in-context 分類可覆蓋權重分類）
   - [A theory of platonic representations in language models](https://arxiv.org/abs/2610.07168)（多語 Random Hierarchy Model + belief propagation 解釋 PRH：跨語言相似度在中間層最高；similarity 與 alignment 之分，後者需 code-switching；layerwise novelty）
   - [Linear? Representation? Hypothesis?](https://arxiv.org/abs/2612.06321)（RIKEN／Tohoku／MBZUAI；把 LRH 拆成 7 類主張：decodability、efficiency、robustness、invariance、structural correspondence、necessity、sufficiency（causal／mechanistic）並訂檢驗標準；數字實驗：4 種 probe R²>.99 但跨 prompt 變體 MAE 約 4 倍、probe 編輯加法 0% 成功，joint 預測器 77%）
   - [Chain-of-Thought Is Not Explainability](https://arxiv.org/abs/2611.31271)（NeurIPS 2026 position paper，Barez…Bengio；以 causal relevance／dependence／completeness／soundness 定義 CoT faithfulness，整理 bias 合理化、silent error correction、latent shortcut 三類不忠實；GPT-4o 分級 1,000 篇 CoT 論文，21.7% 把 CoT 當 load-bearing 可解釋性，醫療 40%）
   - [Measuring model capabilities for pacing the frontier](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier)（Anthropic，Jared Kaplan，2026-12；回應 OpenAI 以 pretraining loss 作為放緩前沿的共同上限：公開 Anthropic loss 曲線，指出 loss 看不到 RL 帶來的能力（o1→o3 loss 幾乎不變、AECI 127→149）、容易被 Goodhart，且只限 loss 會把 lab 推向更多 RL；主張搭配 ECI 類整體能力、監測規避能力與 AI 加速 AI 研發程度等指標）
   - [Recursive Self-Improvement and the Pace of AI Progress](https://www.anthropic.com/research/working-papers/2026-04)（The Anthropic Institute Working Paper 2026-04，C. Jones／B. Jones／Korinek／Tonetti 等，2026-12；用 idea production function＋研究自動化的成長模型解讀 AECI 斜率 15.3→32.3 點／年的加速：回饋比 λs_Kθ/β>1 則爆炸；216 組參數中 69% 在 2028 年底前 AECI>300；凍結投入只能延後爆炸，等待期（晚 1–3 個月才用新模型做研究）延後 3.5–9 個月）
   - [Asymptotic analyses of stochastic gradient descent](https://francisbach.com/asymptotic-analyses-of-sgd/)（Francis Bach 部落格，2026-12；定步長 SGD 在 γ→0、γK→常數下 = gradient flow + √γ 尺度 tangent 線性 SDE，極限共變異數由 Lyapunov 方程決定；以此分析 averaging（β/(k+β) 與 EMA 的變異數／收斂速度取捨）與 mini-batching（極限中看不出步長上限的縮小））
   - [The Looped Lens Challenge](https://ndif.us/looped-lens-challenge/)（NDIF／Northeastern 主辦，與 Thinking Machines、Goodfire 合作；[code](https://github.com/ndif-team/looped-lens-challenge)；為 looped 架構的 Inkling 2 Mini 打造能讀出未寫出之中間計算的 lens，以 LLM judge 評分）
   - [WorkspaceBench: Evaluating Interpretability Methods for the Global Workspace](https://www.lesswrong.com/posts/Zeg2JztbdhguL48uH/workspacebench-evaluating-interpretability-methods-for-the)（LessWrong，Camila Blank et al.／Neel Nanda；[code](https://github.com/camilablank/workspace-bench)；評測 activation-to-text 工具能否讀出 Qwen-3.6-27B 中間變數，3,356 題、27 類；NLA 嚴重 confabulation）
   - [LLMs Process Lists With General Filter Heads](https://arxiv.org/abs/2510.26784)（ICLR 2026；Northeastern／Bau Lab；[code](https://github.com/arnab-api/filter)；少數 filter heads 在 query state 編碼可攜的篩選謂詞，可跨清單、格式、語言與任務重用）
   - [Function Vectors in Large Language Models](https://arxiv.org/abs/2310.15213)（ICLR 2024；Northeastern／Bau Lab；[專案頁](https://functions.baulab.info)；少數 attention heads 搬運 ICL 任務的緊湊向量，加入新情境即可觸發任務並可做向量組合）
   - [Goal Encoding in LLMs](https://arxiv.org/abs/2611.17297)（Northeastern 等／Bau Lab；[專案頁](https://goals.baulab.info)；在程式生成中定位編碼下一子目標的 goal heads，提出模型反覆重讀任務來維持目標的 NRGS）
   - [How VLMs Plan What's Next](https://arxiv.org/abs/2611.21600)（Northeastern／Bau Lab；[code](https://github.com/rohitgandikota/vlm-planning)；拆解 Qwen3-VL 描述圖片時的規劃機制：binding、cursor 式進度、select、gaze 與 language heads）
   - [Patchscopes: A Unifying Framework for Inspecting Hidden Representations of Language Models](https://arxiv.org/abs/2401.06102)（ICML 2024；Google Research／Tel Aviv；[code](https://pair-code.github.io/interpretability/patchscopes)；把 hidden state patch 進專門設計的 target prompt，讓 LLM 用自然語言解釋自己的表示；統一 logit／tuned lens、causal tracing 等方法，並能做跨模型解讀與修正 multi-hop 錯誤）
   - [Introducing Theta: The first foundation model of neural networks](https://weightspacelabs.ai/theta/)（Weight Space Labs／St.Gallen 部落格，2026-12；3B transformer VAE，以 5 萬個 Hugging Face 模型權重（約 170B 權重 token）預訓練，權重逐神經元切成 256 維 token＋LAPE 層名位置編碼；可嵌入模型（94% 最近鄰同領域）、重建（ResNet-50 10 步 latent refinement 達 67.4%，原 76.3%）、latent 上訓練 CNN 少 2.8× 步數）
   - [Do Explanations Generalize across Large Reasoning Models?](https://arxiv.org/abs/2601.11517)（Northeastern／Microsoft Research；[code](https://genex.baulab.info)；把一個 LRM 的 CoT 給其他 LRM，看是否導向同一答案：共享 CoT 讓 MedCalc 跨模型一致性 25%→66%，也包括一起錯；句子層級 ensemble CoT；一致性與人類偏好、GRPO 正相關）
   - [Pencil Puzzle Bench: A Benchmark for Multi-Step Verifiable Reasoning](https://arxiv.org/abs/2603.02119)（Approximate Labs；CSP 逐句監督相關：94 種 pencil puzzle、逐步檢查可指出違反規則與位置，分必要步／hint 步；僅文字盤面）
   - [VGRP-Bench: Visual Grid Reasoning Puzzle Benchmark for Large Vision-Language Models](https://arxiv.org/abs/2503.23064)（EPFL／Meta；CSP 逐句監督相關：20 種視覺格子謎題＋純文字版，分離感知與推理；solver 逐步軌跡 R-SFT；未強制唯一解）
   - [SymStep: Symbolic Step Verification for Logical Reasoning](https://arxiv.org/abs/2607.23055)（Leuphana／MBZUAI；CSP 逐句監督相關：原子 DEDUCE 主張＋約束傳播逐步檢查；只保證一致性、不保證蘊含）
   - [Rewarding Novel Deductions: Solver-guided Process Supervision for Logical Reasoning（SPRING）](https://arxiv.org/abs/2609.34660)（NeurIPS 2026；CSP 逐句監督相關：Z3 把每步標成 valid／novel／重述／矛盾，當 GRPO process reward）
   - [Verifiable Process Rewards for Agentic Reasoning（VPR）](https://arxiv.org/abs/2605.10325)（清華；CSP 逐句監督相關：Sudoku／Minesweeper／Sokoban oracle 給逐動作 process reward）
   - [Transformers Linearly Represent Highly Structured World Models](https://arxiv.org/abs/2605.18847)（LaBRI／Bordeaux；CSP 逐句監督相關：Sudoku solver 軌跡訓練的 transformer 以行／列／宮線性表徵盤面，最後層 MLP 有 91 個 naked-single 神經元）
   - [Causal Language Modeling Can Elicit Search and Reasoning Capabilities on Logic Puzzles](https://arxiv.org/abs/2409.10502)（UT Austin／Google；CSP 逐句監督相關：solver 順序訓練 42M 模型解 Sudoku／Zebra；候選集合比對是讀 logits，不是隱藏層 probe）
   - [Local Causal Attribution of Chain-of-Thought Reasoning（AttriCoT）](https://arxiv.org/abs/2606.21821)（IBM Research，ICML 2026 MechInterp Workshop；CSP 逐句監督相關：刪除介入＋線性 SCM 的 CoT 步驟歸因矩陣，無 ground truth 驗證）
   - [Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds（MSA）](https://arxiv.org/abs/2603.28764)（ENS／PSL，NeurIPS 2026 Oral；用 pullback metric＋spectral ratio 比較表徵內在幾何，分得出 rich／lazy、RNN／SSM；共形不變、需白箱 Jacobian）

6. JEPA 與表徵學習
   - [LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures](https://arxiv.org/abs/2509.14252)
   - [Better Together: Leveraging Unpaired Multimodal Data for Stronger Unimodal Models](https://arxiv.org/abs/2510.08492)
   - [INTACT-JEPA](https://zju3dv.github.io/INTACT-JEPA/)
   - [SIGReg tutorial](https://rezabyt.github.io/blogposts/sigreg-tutorial.html)
   - [SADL: On the Demand-Supply Geometry of Representation Collapse](https://arxiv.org/abs/2611.21596)（JEPA 的表徵崩塌；實驗含 LeWorldModel 與 INTACT；[X 討論串](https://x.com/DavidSunok47/status/2123394363124523226)）
   - [bispectrum: Selective G-Bispectra Made Practical](https://arxiv.org/abs/2605.07270)（NeurIPS 2026；[專案頁](https://johmathe.github.io/bispectrum/)；選擇性 G-bispectrum 的對稱不變特徵 PyTorch 函式庫）
   - [Sparse-Change JEPA: Learning What an Action Does When Little of the Scene Moves](https://happyfox.dev/blog/sparse-change-jepa/)（部落格；JEPA world model 預測器以描述長度推得的 gate 只更新會變的 token、其餘照抄，32 步規劃成功率 47.5% → 94.5%）
   - [Geometric imprinting in pretraining](https://www.radicalnumerics.ai/blog/geometric-imprinting-pretraining)（Radical Numerics blog，無論文／code；用 teacher token 幾何做 spectral init，並每 K 步以 Procrustes／Koopman ΔH／Haar／top-32 logit 等座標不變 loss 對齊幾百萬 token 的固定 blueprint；18M–1.6B ladder 上 compute multiplier 隨規模成長，1.6B 超過 1.5×、code 約 2×，增益集中在 in-context recall）
   - [Counterfactual World Models: JEPAs That Reason About "What If"](https://arxiv.org/abs/2611.24778)（Balestriero／LeCun；factual world model 無法識別個體反事實，residual reuse ẑ=z_obs+μ(a′)−μ(a) 誤差 O(h²) 且 minimax 最佳；counterfactual R² 38–46% → 86–96%）
   - [StepJEPA: Step-Level Joint-Embedding Prediction as a Paradigm for Adaptive Latent Reasoning in Language Models](https://arxiv.org/abs/2611.40377)（MBZUAI／NICT；以「一個邏輯步驟」為 latent 單位，同一個 causal transformer 兼任 step encoder／JEPA predictor（looped draft＋halting）／step decoder／readout，L_JEPA＋SIGReg 訓練；1B iGSM 8 步 OOD 80.5% vs CoT 55.5%，124M GSM8k 45.4% 且比 CoT 快 2.4–2.9×，但 1B GSM8k 仍落後 CoT 15.3 分）
   - [An Exploration of Large Embedding Transformers](https://sihanxu.me/large-embedding-transformer/)（Sihan Xu 等，部落格，論文未出；NEPA 延伸到文字＋影像，預測下一個 embedding；回歸會崩塌或落在平均值，改用 K=32000 方向混合似然（文字 CE 3.41 vs next-token 3.38）；340M 加影像時 zero-shot 7/8 勝 Transfusion，影像 hidden state 可讀出 caption 詞 64% vs 0.8%；0.16B–7B scaling 預測命中）
   - [RwR: Reconstructing High-Resolution Features without Reconstruction Loss](https://arxiv.org/abs/2612.36271)（成均館大學／ETRI；[code](https://github.com/2minkyulee/RwR)；通用 VFM 特徵上採樣器不用重建 loss，改用 DINOv3-L 的 HR–LR 特徵相似度（oracle kernel）以 KL 直接監督只看 RGB 的聚合 kernel；VOC unseen 平均 75.79 → 80.59，非 DINO 系 backbone 增益最大）
   - [PhiJEPA: Robust Visual Representations for World Models via Denoising Latent Predictions](https://arxiv.org/abs/2611.27516)（OIST；[code](https://github.com/oist/PhiJEPA)；把 PhiNet 的 CA3→CA1 兩段預測搬到 I-JEPA：先預測獨立 corrupt 的 teacher view，再用 token-wise MLP 映射到 clean token；ViT-B VOC 69.3 vs Simple I-JEPA 66.2，predictor 可在 DINO-WM 補完遮擋 token，PushT blur+遮擋 0.33→0.65）

7. 資料篩選、合成資料與資料效率
   - [Achieving 10,000x training data reduction with high-fidelity labels](https://research.google/blog/achieving-10000x-training-data-reduction-with-high-fidelity-labels/)（Google Research）
   - [High-dimensional Analysis of Synthetic Data Selection](https://arxiv.org/abs/2510.08123)
   - [Why Less is More (Sometimes): A Theory of Data Curation](https://arxiv.org/abs/2511.03492)
   - [Less is Enough: Synthesizing Diverse Data in LLM Feature Space with Sparse Autoencoders](https://arxiv.org/abs/2602.10388)
   - [Synthetic Pre-pretraining Survives Scale, But Not as a Grammatical Prior](https://arxiv.org/abs/2609.39827)（Sheffield／MBZUAI／HF／NII；[code](https://github.com/gucci-j/verify-ppt-at-scale)；合成資料 pre-pretraining 放大到 500M–7B、100B tokens、4 種配比：下游增益保留（3B Marin 省 ≥21B tokens），但 BLiMP 不穩定、verbatim retrieval 穩定 → 學到的是長距離檢索而非文法先驗；Set 任務 −7.2）

8. VLM 與多模態
   - [Large (Vision) Language Models are Unsupervised In-Context Learners](https://arxiv.org/abs/2504.02349)
   - [Language Model as Visual Explainer](https://neurips.cc/virtual/2024/poster/96068)（NeurIPS 2024）
   - [TTRV: Test-Time Reinforcement Learning for Vision Language Models](https://arxiv.org/abs/2510.06783)
   - [Time Blindness: Why Video-Language Models Can't See What Humans Can?](https://arxiv.org/abs/2505.24867)
   - [Visual-RFT: Visual Reinforcement Fine-Tuning](https://arxiv.org/abs/2503.01785)
   - [SAM Audio: Segment Anything in Audio](https://ai.meta.com/research/publications/sam-audio-segment-anything-in-audio/)（Meta）
   - [Beyond Text-Dominance: Understanding Modality Preference of Omni-modal Large Language Models](https://arxiv.org/abs/2604.16902)
   - [VISTA: A Visual Harness for Reasoning in an Interactive World](https://vista-research.github.io/)
   - [OpenReview fUvuEfZSEE](https://openreview.net/forum?id=fUvuEfZSEE&noteId=Ss61T4bJxw)（標題未知，串內討論歸為 VLM alignment）
   - [Rethinking Layer-Wise Information Allocation for Vision Foundation Model Adaptation](https://arxiv.org/abs/2607.21973)
   - [Editable Visual Design](https://arxiv.org/abs/2609.04034)
   - 2026-09-12 VLM 文獻清單：
     - [Seeing but Not Believing: Probing the Disconnect Between Visual Attention and Answer Correctness in VLMs](https://arxiv.org/abs/2510.17771)
     - [Self-Correction is More than Refinement: A Learning Framework for Visual and Language Reasoning Tasks](https://arxiv.org/abs/2410.04055)
     - [VisCache: Visual KV Cache Pruning for Efficient Vision Large Language Model Inference](https://arxiv.org/abs/2608.24063)
     - [LOOK-M: Look-Once Optimization in KV Cache for Efficient Multimodal Long-Context Inference](https://www.researchgate.net/publication/386197058_LOOK-M_Look-Once_Optimization_in_KV_Cache_for_Efficient_Multimodal_Long-Context_Inference)
     - [Make Each Token Count: Towards Improving Long-Context Performance with KV Cache Eviction](https://arxiv.org/abs/2605.09649)
     - [Don't Blind Your VLA: Aligning Visual Representations for OOD](https://openreview.net/pdf/72659aab554382b57e41f355d0fc9bf241a8347f.pdf)
     - [A Survey of Image-Grounded Chain-of-Thought Reasoning in Vision-Language Models](https://aclanthology.org/2026.acl-long.2087.pdf)
     - [An approach to Debugging Reasoning in Vision-Language Models (RVI)](https://openreview.net/forum?id=QOZ7VB1cJm)

9. 高效推論、架構與系統
   - [MLP-Mixer: An all-MLP Architecture for Vision](https://arxiv.org/abs/2105.01601)
   - [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545)
   - [SwiftKV: Fast Prefill-Optimized Inference with Knowledge-Preserving Model Transformation](https://arxiv.org/abs/2410.03960)
   - [Deep Fourier-based Arbitrary-scale Super-resolution for Real-time Rendering](https://iamxym.github.io/DFASRR.github.io/)
   - [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)（Thinking Machines）
   - [The End of Manual Decoding: Towards Truly End-to-End Language Models](https://arxiv.org/abs/2510.26697)
   - [KV Cache Transform Coding for Compact Storage in LLM Inference](https://arxiv.org/abs/2511.01815)
   - [Mamba-3: Improved Sequence Modeling using State Space Principles](https://arxiv.org/abs/2603.15569)
   - [TurboQuant: Redefining AI efficiency with extreme compression](https://share.google/HGnxpQwhssX4U9Kvf)（Google 分享連結）
   - [Quantizing Recurrent Language Models Is Easier Than You Think（LoReS）](https://phnazari.github.io/blog/2026/lores/)（線性遞迴 / SSM 模型的權重、激活與遞迴狀態 PTQ；[arXiv 2611.01864](https://arxiv.org/abs/2611.01864)、[code](https://github.com/camail-official/LoReS)）
   - [MegaTrain: Full Precision Training of 100B+ Parameter Large Language Models on a Single GPU](https://arxiv.org/abs/2604.05091)
   - [Reducing Doom Loops with Final Token Preference Optimization](https://www.liquid.ai/blog/antidoom)（Liquid AI）
   - [A Few Gaussians Is All You Need: SSOG-Attention That Steers Instead of Scores](https://pisoni.ai/posts/ssog/)
   - [Attention Sink Forges Native MoE in Attention Layers: Sink-Aware Training to Address Head Collapse](https://arxiv.org/abs/2602.01203)（ICML 2026；attention sink 讓 attention 層形成原生 MoE，head collapse 的成因，並以 head 負載平衡輔助損失訓練）
   - [DeepCrossAttention: Supercharging Transformer Residual Connections](https://arxiv.org/abs/2502.06785)（ICML 2025；[Google Research 部落格](https://research.google/blog/supercharging-transformer-residual-connections/)；以跨層動態路由與 depth-wise cross-attention 取代殘差連接的等權相加）
   - [Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals（LoopRes）](https://arxiv.org/abs/2611.31094)（NUS；[code](https://github.com/NUS-HPC-AI-Lab/LoopRes)；把預訓練 LLM 微調成 looped Transformer，以 Attention Residuals＋loop-aware key＋殘差窗口讓各 loop 直接讀取先前 loop 輸出）
   - [Give the Drafter a Second Chance to Guess: Parallel Reconsideration for Speculative Decoding](https://arxiv.org/abs/2611.05724)（Google；EAGLE drafter 在不確定位置平行多跑一次 forward 修正猜測，接受長度 +5.3–10.2%）
   - [Gated Delta Networks: Improving Mamba2 with Delta Rule（Gated DeltaNet）](https://arxiv.org/abs/2412.06464)（ICLR 2025；NVIDIA／MIT；[code](https://github.com/NVlabs/GatedDeltaNet)；在 delta rule 上加 Mamba2 式資料依賴衰減 α_t，gating 負責清記憶、delta rule 負責精準改寫，並有 SWA／Mamba2 混合版 H1／H2）
   - [Mixture-of-Loops Transformer（MoLT）](https://arxiv.org/abs/2611.34923)（HUST／ByteDance Seed；[code](https://github.com/hustvl/MoLT)；looped Transformer 圈間改傳 KV 記憶（MoLA），loop KV＋loop forcing 支援單次走訪的 MoL decoding；U-MoLT 在 400B tokens 對 OLMo3 達 1.7× token 效率，但訓練 FLOPs 約 2×）
   - [Active Vision Transformers（aViT）](https://arxiv.org/abs/2611.39952)（Imperial College London／Manchester；[專案頁](https://www.shinjeongkim.com/avit/)；[code](https://github.com/nmjfry/active-vision-transformers)；把預訓練 ViT 微調成 foveated glimpse encoder＋與 teacher 特徵同形的 canvas 記憶，每 glimpse 約 100 token，邊緣裝置上比 DINOv3-B 整張圖快 7–10×，VGGT-Ω encoder 在 iPhone 13 達 37 fps）
   - [Architecture Decisions for Marin 535B-A23B](https://openathena.ai/blog/marin-535b-architecture/)（Open Athena blog，Larry Dial；768 GB200 訓練 18T tokens 的 535B-A23B MoE 架構決策全紀錄：normalized Latent MoE、SConv、XSA、Hyperball（MuonH／AdamH）、raw-logit quantile balancing、EP token dropping 去風險；scaling ladder 外推 300x 預測 2.039，實際 1.982）
   - [SoloSpec: Turning Any LLM into Its Own Diffusion Drafter](https://nvlabs.github.io/SoloSpec/downloads/SoloSpec.pdf)（NVIDIA；[專案頁](https://nvlabs.github.io/SoloSpec/)；[code](https://github.com/NVlabs/SoloSpec)；凍結 AR 模型只訓練 LoRA，開 LoRA 雙向一次起草整塊、關 LoRA causal 驗證，lossless self-speculation、無 drafter KV cache；verifier carry、expected-length loss、LiteTree、lossy drafting、one-pass；batch 1 下比 DFlash 快 1.15–1.37×）
   - [Recirculation](https://arxiv.org/abs/2608.17981)（Google DeepMind，Mozer 等，2026-08；推論時把前一 token 深層 residual 以 L2 對齊後少量混入當前 token 淺層，做跨 token 的 RNN 式 state 追蹤；training-free 版 PPL 僅降 0.1–0.6%、IT／去 BOS 時 7–18%；只學逐 token α/β 向量的 adaptive 版 PPL −23%（勝過全模型 FT 21.6%），GSM8k pass@1 29.3→35.5；prefill 須逐 token 序列化）
   - [Decoding as Optimisation on the Probability Simplex: From Top-K to Top-P (Nucleus) to Best-of-K Samplers](https://arxiv.org/abs/2602.18292)（Huawei Noah's Ark；解碼＝單純形上 max ⟨q,s⟩−λΩ(q) s.t. C_t，由 KKT 推出 greedy／softmax／Top-K/P／Sparsemax；提出 KL＋K 樣本覆蓋效用的 Best-of-K，每 token 5 步 mirror ascent；Qwen2.5-Math-7B MATH500 τ=0.9 53.0→71.6，但低溫 Base 已 72.2）
   - [Composable Decoding on the Probability Simplex: Theory and Implementation（CompoSimplex）](https://arxiv.org/abs/2609.34992)（上篇續作；多正則項加權組合＋Transformers/vLLM 函式庫，四模型評 pass@k／SC@16／語意多樣性；KL＋Diversity 保住 KL 的 pass@1 64.4、pass@16 90.0，最大增益 pass@1 +10.6pp、pass@16 僅 +5.1pp，成本 1.13–2.88×）
   - [New World Record on modded-nanogpt: GPT-2 in 2,265 Steps](https://www.fermionresearch.com/research/gpt-2-in-2265-steps/)（Fermion Research blog；[code](https://github.com/fermionresearch/eigen-swa)；[PR #434](https://github.com/KellerJordan/modded-nanogpt/pull/434) 尚未認可；ReLU² MLP 的 symmetry teleportation（連優化器狀態一起轉換）＋在優化器 eigenbasis 裡逐 mode 決定平均係數的 Eigen-SWA（低變異方向外插），Track 3 從 2,275 步降到 2,265 步）
   - [Beam Search as Test-Time Self-Distillation via Counterfactual Contexts](https://arxiv.org/abs/2609.37041)（Huawei Noah's Ark；SDFT 的 PMI reward 改用固定的「excellent／wrong reasoning」反事實前綴，R = log π(a|q,c⁺) − log π(a|q,c⁻)，用 chunk 式 beam search 近似 Gibbs 重加權；MATH500／HumanEval／GPQA 上贏 beam search 和 power sampling，但每格取兩個 α 中較好的、單次 run、GPQA baseline 低於隨機）
   - [One Model to Loop Them All: Elastic Latent Recurrence for Language Models（ELR）](https://arxiv.org/abs/2610.12582)（NVIDIA；adaptive-delta 狀態更新＋同一次更新內混合圈數（1 圈 rank override）＋零初始化 loop conditioning，消除 looped LM 的 one-loop tax；4B 1 圈 65.13 vs 基線 65.65、4 圈 72.38；延後混合、MoE route replay、last-loop KV；Koi-4B AA-Index 18→29）
   - [Dory1.0-4B: A Looped Normalized-GPT](https://arxiv.org/abs/2611.03998)（NVIDIA；[weights](https://huggingface.co/collections/nvidia/nemotron-labs-dory)；nGPT 骨幹 16+40 共享+16 層、SWA／full attention，NVFP4 預訓練、難度感知 loop curriculum RLVR；12 項平均 k=1/2/4 = 35.17/39.67/40.60，但被 AA-Omniscience non-hallucination 拉高）
   - [Nemotron-Labs Dory2.0 4B: A Looped Language Model That Teaches Itself](https://research.nvidia.com/labs/nemotron/dory2.0/)（NVIDIA 部落格 2026-12-22；[weights](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16)；GDP＋attention 混合、ELR 配方＋depth distillation（k+1 圈教 k 圈的 on-policy 蒸餾）；13 項平均 1 圈 43.3→4 圈 58.6，自推測解碼 1.78×）
   - [ConvNets Beat Transformers in Parameter-Matched Looped Vision Models（Looped ConvNeXt）](https://arxiv.org/abs/2612.37755)（JHU；[project](https://looped-convnext.github.io/)；ConvNeXt V2 逐 stage 選 block 數與圈數，11.87M 4 圈 ImageNet 81.53% vs. looped ViT-5 79.50%；生成同 grid 時 SiT 略勝，優勢來自 hourglass）
   - [Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents（TALA）](https://arxiv.org/abs/2611.39694)（復旦／上海 AI Lab；[project](https://ddshif.github.io/TALA/)、[code](https://github.com/ddshif/TALA)；Looped Transformer 的 KV 拆成從 token embedding 投影、全層全 loop 共用的 Base＋每次執行的小 Stage，對 vanilla-LT 壓縮 12×，同 cache 下 NLL／RULER 優於 LT-MLA，非 loop 模型也適用）
   - [Fast Weight Attention for Continual Learning（Falcon）](https://arxiv.org/abs/2608.27763)（ByteDance Seed／Princeton／清華；[code](https://github.com/yifanzhang-pro/fast-weight-attention)；主張 read-after-write 下 fast-weight 應寫入錯位一格的 (φ(k_{t−1}), v_t)，推導 NLMS 正規化的回歸／內積更新 Falcon-1/2/3 與 1A/2A/3A 及 chunk-parallel 形式；130M 語言建模與 Gated DeltaNet 相當，加法長度外推較好）
   - [What Transformer FFNs Never See: Theory, Diagnosis, and Lightweight Remediation（Route-Aware FFN）](https://arxiv.org/abs/2612.37213)（清華／上海期智研究院；NeurIPS 2026；[project](https://oliverz-dot.github.io/what-transformer-ffns-never-see/)、[code](https://github.com/OliverZ-dot/route-aware-ffn)；以 rank-nullity 論證 per-head V 使 attention 權重的來源資訊在進 FFN 前遺失，RA-FFN 注入每 head 的 max／entropy／sparsity／top-k 位置統計，多跳 QA 與 GSM8K 增益最大）
   - [ReDAPT: Recurrent Depth Adaptation for Large Reasoning Models](https://arxiv.org/abs/2612.44397)（MIT／NVIDIA；[code](https://github.com/jet-ai-projects/ReDAPT)；把已 post-train 的推理模型以 LoopRes 改成中間層跑 3 圈，先 SFT 學會用 loop、再做 DOPD on-policy 蒸餾；6 個模型（Qwen3 1.7B–30B-A3B、OLMo 3、Ministral 3）全部勝過同 recipe 的非 loop 版，Qwen3-8B AIME26 86.4，每 token 層計算量約 2×）
   - [R-DiT: Recursive Diffusion Transformers](https://arxiv.org/abs/2612.48479)（KAIST；[code](https://github.com/cosmosjhj/R-DiT)；在每個 denoising step 內重複跑共享 DiT block，2D (t,r) 條件＋gated residual modulation＋後段加重的 time-adaptive 圈數；R̄=4（186M）FID 2.55 近 L=28（674M）2.47，但 FLOPs 相同、latency 略慢；1 block 43M FID 2.25、3 block 1.65）
   - [CliffordNet: All You Need is Geometric Algebra](https://arxiv.org/abs/2601.06793)（Zhongping Ji；[code](https://github.com/ParaMind2025/CAN)；以 Clifford 幾何積（inner＋wedge）經 channel 循環位移（sparse rolling）做 token 交互的 isotropic 無 FFN 視覺 backbone；僅 CIFAR-100：Nano 1.4M 77.82、Lite 2.6M 79.05、8.6M 82.46（inner only），未報 FLOPs、baseline 偏舊）
   - [Scaling Predictive Coding to Large Language Models](https://arxiv.org/abs/2612.49276)（Relational Intelligence／TU Wien；[code](https://github.com/rel-int/ScalingPCtoLLMs)；小 nudge 下 PC-EP 推論＝線性系統，以 gain 設定 equilibrated precisions 把條件數壓到 ≤L² 量級、heavy ball 使步數隨深度線性；TanPC／∆PC 把位移與 activity 分開存，避免 fp32 rounding；Qwen3-0.6B 1B tokens PPL 26.49／26.69 vs BP 26.38，但 GPU 上 FLOPs 34–59×、時間 12–23×）

10. Agent、Context Engineering 與 LLM 應用
    - [A Systematic Survey of Prompt Engineering in Large Language Models: Techniques and Applications](https://arxiv.org/abs/2402.07927)
    - [Long Context vs. RAG for LLMs: An Evaluation and Revisits](https://arxiv.org/abs/2501.01880)
    - [Small Language Models are the Future of Agentic AI](https://arxiv.org/abs/2506.02153)
    - [One Token to Fool LLM-as-a-Judge](https://arxiv.org/abs/2507.08794)
    - [A Survey of AIOps in the Era of Large Language Models](https://arxiv.org/abs/2507.12472)
    - [LL3M: Large Language 3D Modelers](https://threedle.github.io/ll3m/)
    - [Robustness in Large Language Models: A Survey of Mitigation Strategies and Evaluation Metrics](https://arxiv.org/abs/2505.18658)
    - [On the Theoretical Limitations of Embedding-Based Retrieval](https://arxiv.org/abs/2508.21038)
    - [A brain-inspired agentic architecture to improve planning with LLMs](https://www.nature.com/articles/s41467-025-63804-5)（Nature Communications）
    - [Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models](https://arxiv.org/abs/2510.04618)（2025-10-11、2026-04-07 各貼一次）
    - [Agent Learning via Early Experience](https://www.themoonlight.io/zh/review/agent-learning-via-early-experience)（頻道內貼的是 Moonlight 導讀）
    - [Self-Harness: Harnesses That Improve Themselves](https://arxiv.org/abs/2606.09498)
    - [Shepherd: Enabling Programmable Meta-Agents via Reversible Agentic Execution Traces](https://arxiv.org/abs/2605.10913)
    - [From Code Foundation Models to Agents and Applications: A Comprehensive Survey and Practical Guide to Code Intelligence](https://arxiv.org/abs/2511.18538)
    - [CoEvo-RSI: A Recursive Self-Improvement Framework for Long-Horizon Model–Harness Co-Evolution](https://arxiv.org/abs/2612.06756)（Oxford／TUM／Stanford／MBZUAI／CMU；模型（GRPO）與 harness（coding-agent evolver）交替演化，以 null 校正的 Behavioral-Change＋自評歸因 Self-Judgment＋自適應 β 分配軌跡；40 輪在 TB2／SWE-bench Pro／GAIA／SearchQA 超過標準化改編的 HarnessX／HASE／HELIX 等）
    - [VERSE: Verified Self-Evolving Optimizer for Agent Harnesses](https://arxiv.org/abs/2610.02616)（MIT／Amazon；harness optimizer 也演化自己的 prompt／skill／tool／hook／notes，但先提供執行驗證工具（verification／replay／perturbation）、trace minimization 和 training audit；沒有驗證時自我演化反而變差；SWE-rebench 上四個重新實作的 host 都被改善，最佳 42.3%（ID）／37.7%（OOD）；主表每格只跑一次演化）
    - [GEPA-Curator: Curated Learning for Self Improving Agents](https://arxiv.org/abs/2610.37651)（UC Berkeley／ICSI／LBNL／Furiosa AI／KAIST；在 GEPA 外包一個 Curator agent，依每題歷史跳過雜訊題（穩定成功、外部因素失敗、judge 不一致），並挑可信的過去成功軌跡給 Reflector 對照；WebArena Overall 78.7→82.1（Gemini）／79.5→84.5（Opus），AppWorld Test-C 27.8→46.2；std 為重複評估、優化各只跑一次）
    - [Looped-RSI: When the Consolidated Whole is Greater Than The Sum of Its Parts](https://arxiv.org/abs/2612.47265)（KAUST／Schmidhuber；在 HyperAgent 式分支 RSI 上每 15 次 expansion 做 population-level consolidation：以全族群證據（含 0 分 node）合成新 task agent，另依 children 表現合成 improver；MiniHack 41.7 vs 4.2%、BabyAI 100 vs 84%，全 0 分族群也能拼出 80% agent；各設定單一軌跡）
    - [Harness-Zero: Harness Distillation via Agent-as-Harness](https://arxiv.org/abs/2609.24974)（北大／Google／HKUST；[code](https://github.com/metaevo-ai/harness-zero)；把演化出的專用 harness h⋆ 改寫成 reviewer 用的 reference harness K，由 GPT-5.6 Sol 在最小 bash harness 下逐步審查／改寫 student 提案再 SFT；Qwen3.5-9B 三領域平均 23.3→44.3（單領域模型），超過帶 h⋆ 的 41.7，但三領域合訓只有 35.8）

11. 教材
    - [Pen and Paper Exercises in Machine Learning](https://arxiv.org/abs/2206.13446)
    - [Optimal Transport for Machine Learners](https://arxiv.org/abs/2505.06589)
    - [MIT Diffusion 課程 2026](https://diffusion.csail.mit.edu/2026/index.html)

---

## 二、未收錄內容

收錄標準與 ai-research-topic 整理相同：第一部分只收論文、論文 project page 與原創研究文章。以下為未收錄的部分。

- **GitHub repo / 資源清單**
  - [VILA-Lab/Awesome-DLMs](https://github.com/VILA-Lab/Awesome-DLMs)
  - [piesauce/awesome-dLLM-resources](https://github.com/piesauce/awesome-dLLM-resources)
  - [NVIDIA-NeMo/labs-molt](https://github.com/NVIDIA-NeMo/labs-molt)
  - [nvidia/Nemotron-Labs-Diffusion-3B](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-3B)（HuggingFace 模型）
- **標題未能確認的 OpenReview 連結**（OpenReview 擋自動存取，頻道內也沒有預覽）
  - [BDBdblmyzY](https://openreview.net/pdf?id=BDBdblmyzY)（2025-05-30）
  - [iiZy6xyVVE](https://openreview.net/forum?id=iiZy6xyVVE)（2026-07-16）
  - [GW3umRqsZZ](https://openreview.net/forum?id=GW3umRqsZZ&noteId=HiMKJ3Orgz)（2026-07-17）
- **新聞 / 報導**
  - [Why Your Next LLM Might Not Have A Tokenizer](https://towardsdatascience.com/why-your-next-llm-might-not-have-a-tokenizer/)（Towards Data Science）
  - [Google DeepMind Finds a Fundamental Bug in RAG](https://www.marktechpost.com/2025/09/04/google-deepmind-finds-a-fundamental-bug-in-rag-embedding-limits-break-retrieval-at-scale/)（MarkTechPost，對應 2508.21038）
  - [台積用頂大碩士「顧機台」很浪費？](https://www.cw.com.tw/article/5134290)（天下雜誌）
- **社群貼文**
  - [X：@ReeceShuttle](https://x.com/ReeceShuttle/status/1983224848735178843)（LoRA vs full fine-tuning，NeurIPS '25）
  - [X：@swann_bessa](https://x.com/swann_bessa/status/2120200714630594911)（k-means 升級）
  - [Threads：@theturingpost](https://www.threads.net/@theturingpost/post/DEzW2IsN6B4)（2025-01-15）
  - [Threads：@theturingpost](https://www.threads.com/@theturingpost/post/DMG36ODo0X-)、[@calvin.j.ku](https://www.threads.com/@calvin.j.ku/post/DMH-vGKsgtx)、[@theturingpost](https://www.threads.com/@theturingpost/post/DMIaNl-Ijr6)（2025-07-15）
  - [Threads：@oreo.ai.tech](https://www.threads.com/@oreo.ai.tech/post/DMPLFnDyhdk)（2025-07-19）
  - [Threads：@omarsar0](https://www.threads.com/@omarsar0/post/DNTLLWQNpg7)（2025-08-14）、[@omarsar0](https://www.threads.com/@omarsar0/post/DOt4a4CjC-U)（2025-09-18）
  - [Threads：@pupu123485074](https://www.threads.com/@pupu123485074/post/DNiNhydB2TR)（2025-08-19）
  - [Threads：@jwliao1209](https://www.threads.com/@jwliao1209/post/DQhkWaEk7l9)（2025-11-02）
  - [Threads 分享](https://www.threads.com/share/BARQ-XVFEB/)（2026-08-02）
- **AI 對話 / artifact 分享**
  - [ChatGPT 分享](https://chatgpt.com/share/685d0615-0efc-8001-8b34-81159cb5ae54)（2025-06-26）、[ChatGPT 分享](https://chatgpt.com/share/6a4dd66c-f99c-83ea-b6c2-502416dd6826)（2026-07-08）
  - [Claude artifact](https://claude.ai/public/artifacts/f8f34f33-ca98-4bb2-96fd-8501675e1450)（2026-07-09）
  - [Claude 分享](https://claude.ai/share/5ba71842-f27c-4fc7-994b-c8c3cee1cfff)、[Claude 分享](https://claude.ai/share/1c84df7f-b46c-4ad0-a535-3c2709f1cb70)（2026-07-18）
  - LLM_.html（2026-07-08 上傳的 Discord 附件）
- **其他**
  - [Google Scholar 引用頁](https://scholar.google.com/citations?view_op=view_citation&hl=en&user=5sxXSfwAAAAJ&citation_for_view=5sxXSfwAAAAJ:LkGwnXOMwfcC)（2026-07-08）
  - [YouTube](https://www.youtube.com/watch?v=AGehkbQrBpY)（2026-11-13）
  - 頻道內部連結：[論文頻道](https://discord.com/channels/745220253990256651/1536135705288253522)（2026-08-12）、[轉發頻道](https://discord.com/channels/745220253990256651/1544834951520976926)（2026-11-06）
