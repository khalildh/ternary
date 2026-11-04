# Prior art: crowd training, browser training, verifiable training

A survey (2026-11-03) of published work close to the crowd-training stack ([crowd_training.md](crowd_training.md),
[wasm.md](wasm.md) "Training on WebGPU"). It covers how our stack compares, and what we could take from others. It
follows [prior_art.md](prior_art.md)'s conventions:

- **[V]**: the page (paper, PDF, repository README or project page) was opened during this survey, and its claims were
  read there.
- **[S]**: seen only in search results or cited secondhand.
- "Measured" means the source reports an experiment.
- "Claimed" means a README or blog states it without numbers we could check.
- "We found nothing" means targeted searches turned nothing up. It is not proof that nothing exists.

Every number for our side comes from [crowd_training.md](crowd_training.md) and [wasm.md](wasm.md). Some of it is
PR #214's (branch `crowd-gpu`, open at the time of writing).

## What we built (the claims to position)

- **Integer-exact training of a ternary-embedding LLM.** next6-l8: d768, 12 layers, 8k context, local / global heads,
  block diffusion, the two-level head and a trit embedding; 225M parameters counting E (136M entries).
  - The training step is integer end to end ([paper](paper/integer_ternary_training.md)).
  - The same checkpoint bytes (SHA-256 of a 437-file manifest) come out of native CPU, native Metal, WebAssembly
    (wasm64, plus a wasm32 build for Safari / iPhone, CPU only) and WebGPU in Chrome.
  - The WebGPU kernels are WGSL generated from tern `gpu kernel`s: int64 as u32 pairs, soft floats with IEEE results.
  - WebGPU is checked on Apple (M4 Pro) and NVIDIA (RTX 2080 Super, Windows): 437 / 437 files identical to native.
  - Speed: ~520–830 tokens/s for a 16-step full-weight job in Chrome; native Metal does ~2800.
- **Volunteer crowd training in browsers.**
  - Jobs: a coordinator hands out 16-step jobs (seq 256, batch 1, 22 KB of data each).
  - Verification: results are checked by exact native replay and a SHA-256 compare.
    - A new worker's first `--probation` results are always replayed (default 1 in `crowd/llm.py`), then a share
      `--verify` (25%) of the rest.
    - One mismatch bans the worker. Names only, no accounts.
  - Merge, every round:
    - the masters' real values (P·e) are averaged exactly and requantized;
    - the normalizers r2 are averaged;
    - trit E is merged by a λ average with hysteresis;
    - outer learning rate 1, no outer momentum: DiLoCo's loop with FedAvg's outer step.
  - Momentum: with `--momentum zero`, inner momentum is zeroed every round.
    - That removed the 0.009–0.015 nats penalty first blamed on averaging. The cause was the base checkpoint's
      momentum.
    - It cut a returning worker's traffic per round from 300–350 MB to ~53 MB: ~25 MB up, ~28 MB down.
  - Costs:
    - a native Metal replay takes 5–9 s and 4.4 GB, the CPU 125–200 s;
    - unpacking and checking an upload takes ~10 s;
    - the merge of 16 results would need ~11 GB.
  - Known gaps: no per-address rate limits; a coordinator restart starts training over.
  - LoRA mode for phones and CPU browsers.

## Summary

| area | closest prior work | what is different here | novelty |
|---|---|---|---|
| A. Training in the browser on WebGPU | Piston / Sequence Toy (135M, ~90 tok/s, float); TabGPT (24M, f16/f32); webgpu-llm; jax-js; DaisyChain-Web (P2P WebRTC, int8 GEMMs, replicas bit-identical by weight hash, small models) | a 225M LM trained at ~520–830 tok/s in Chrome, whose checkpoint is bit-identical to native CPU / Metal / WebAssembly across two GPU vendors, by integer arithmetic end to end (soft floats where floats remain) | **medium** (DaisyChain already claims bit-identical browser replicas with int8 GEMMs, at small scale and with float Adam / softmax) |
| B. Volunteer / decentralized LLM training | DeDLOC / sahajBERT, Training Transformers Together, BTARD, SWARM (Hivemind line); DiLoCo, OpenDiLoCo, INTELLECT-1; DeMo / Psyche; SparseLoCo / Gauntlet / Covenant-72B; Gensyn (Verde, NoLoCo, OPEN-1B); BOINC; JSDoop, MLitB (browser, tiny) | browsers as the workers, at 10^8 parameters; every accepted job either replayed exactly or sampled for exact replay, before it is merged | **low-medium** (the round structure is DiLoCo's; the volunteer model is BOINC's) |
| C. Verification of untrusted training work | Proof-of-Learning and its attacks; Srivastava–Arora–Boneh 2024 (exact FP32 replay of GPT-2 117M across NVIDIA GPUs); Verde / RepOps; OPEN-1B (bitwise per-step audit on NVIDIA, x86, ARM, Apple Metal); BTARD (hash commitments, random recomputation, bans); BOINC homogeneous redundancy | exactness comes from integer arithmetic, so it costs no order control and holds on WebAssembly and WebGPU; replay is a plain SHA-256 compare against anonymous browser workers | **low-medium** (cross-hardware bitwise replay of LM training is OPEN-1B's, at larger scale) |
| D. Merging, momentum, compression | DiLoCo (Nesterov outer step), SNOO, Streaming DiLoCo, SlowMo (buffer reset), DES-LOC, SparseLoCo, DeMo, INTELLECT-1's int8 deltas | an exact integer merge, trit E merged in λ space, and the finding that zeroing the inner momentum costs nothing measurable over 4 rounds (SlowMo has the same result for SGD momentum) | **low** |
| E. Hosting / ops | BOINC's server, DeDLOC's signed tokens, SHARDCAST relays, Cloudflare R2, WebTorrent web seeds, COOP / COEP guides | nothing new: our gaps are the ones these solve | n/a |

**Correction to [prior_art.md](prior_art.md) §13.** It describes OPEN-1B as trained "in **floating point**". The
paper's body (opened, §3.4 / §4.3) is more specific:

- Every linear layer runs **int8 quantization-aware training** on int8 tensor cores, forward and backward, and so does
  attention's P·V product.
- Normalization, embedding, the head and the loss stay in BF16 / FP32.
- Attention's ∇Q is accumulated "in 64-bit fixed point".
- They chose int8 partly because reproducible bf16 is "≈ 1.6× slower" than reproducible int8.

So OPEN-1B is a hybrid: integer GEMMs, fixed-order floats elsewhere. Our distinguishing point stays "no float
anywhere in the step", not "integer GEMMs".

## A. Training in the browser and on WebGPU

| work | date | scale and speed | precision, determinism | distributed / verification | link |
|---|---|---|---|---|---|
| **DaisyChain-Web / DaisyChain-Train** (D. Byrne) [V] | repo Jul 2026, updated Oct 2026 | small: web docs give width 16–128; the panel allows hidden 768 / seq 512; no parameter count or tokens/s | "block-scaled int8 GEMM: exact LUT products, exact int32 accumulation, bit-exact f32 epilogue"; DP4A or a LUT shader; a "3×INT8" scheme modeled on CUTLASS's 3xTF32; Adam and the nonlinearities in f32 | WebRTC full mesh, data parallel. "replicas stay bit-identical" (seeded init, roster-order averaging, deterministic Adam); per-step weight hashes; a per-step kernel probe on every device; the run stops on a mismatch. Its docs: no gradient authentication, a malicious peer "could poison the model" | <https://huggingface.co/DaisyChainAI/DaisyChain-Train> |
| **Piston / Sequence Toy** (V. Howe) [V] | repo Jan 2025; blog 20 Nov 2025 | largest run 135.4M parameters at "roughly 90 tokens per second" (batch 1, ctx 330, a laptop) | f16 / f32; no determinism claim | none; DiLoCo across browsers named as future work | <https://vin.how/blog/train-a-language-model-in-your-browser>, <https://github.com/vinhowe/piston> |
| **TabGPT** [V] | Aug 2026 | 24M (10 layers, d384, ctx 128), Norwegian FineWeb-2 slice; no tokens/s | f32 masters and Adam, f16 compute shadow | none | <https://github.com/jbingen/tabgpt> |
| **webgpu-llm** [V] | May 2026 | example config d512, 8 layers; no speed | presumably f32; none | none | <https://github.com/toprakdeviren/webgpu-llm> |
| **jax-js** (E. Zhang) [V] | Dec 2025 | MNIST; ~3 TFLOP/s matmul on an M4 Pro | f32; none | none | <https://ss.ekzhang.com/p/jax-js-an-ml-library-for-the-web> |
| **TensorFlow.js WebGPU backend** [V] | 2023– | training? "Maybe": ops missing, the focus is inference | none | none | <https://github.com/tensorflow/tfjs/tree/master/tfjs-backend-webgpu> |
| **Burn / CubeCL** (wgpu) [V] | 2023– | native training on wgpu; the browser examples are inference | none | none | <https://github.com/tracel-ai/burn> |
| **ONNX Runtime Web training** [V] | Feb 2024 | "training only on CPU", WebAssembly, single-threaded | none | aimed at federated learning | <https://opensource.microsoft.com/blog/2024/02/06/on-device-training-training-a-model-in-browser> |
| **JSDoop** (Morell, Camero, Alba; IEEE Access) [V] | Oct 2019 | a 2×50-cell LSTM; up to 32 volunteer browsers, ~9× speedup | f32 | task queue, timeouts and re-queuing; no detection of bad results | <https://arxiv.org/abs/1910.07402> |
| **MLitB** (Meeds et al.) [V abstract] | Dec 2014 | small conv nets, volunteer browsers, synchronized SGD | f32 | none | <https://arxiv.org/abs/1412.2432> |
| **DistML.js** [V abstract] | Jul 2024 | WebGL, data parallel through a server | f32 | none | <https://arxiv.org/abs/2407.01023> |
| WebLLM [S], transformers.js [S], LlamaWeb (arXiv 2605.20706) [V], bitgpu [V] | 2024–2026 | inference only; bitgpu (1-bit Bonsai models) is "gated bit-exact" against a reference forward | — | — | context |

**WebGPU itself** [V, the WGSL spec <https://gpuweb.github.io/gpuweb/wgsl/>]:

- Floats: implementations "may perform algebraic reassociation and fusion"; subnormals may be flushed; ÷ and sqrt
  only have ULP bounds.
- Integers wrap exactly.
- Subgroup size is up to the implementation.

So native float WGSL cannot be bit-exact across vendors by the spec. Integer arithmetic, or soft floats as in our
`sf_*` prelude, is the portable route. Two related features:

- 64-bit integers are absent from core WGSL. u32 pairs are the common workaround (ORT's WebGPU EP, luma.gl) [S].
- Subgroup matrices exist as `chromium_experimental_subgroup_matrix` [S]. web3dsurvey reports ~0.06% of browsers
  support them [V].

**Reading.**

- No in-browser training project trains an LM of ~10^8 parameters at our speed. The largest float one, Piston,
  reached 135M at ~90 tok/s.
- No browser project trains to a checkpoint that is bit-identical to native builds.
- DaisyChain's claim is the nearest:
  - bit-identical replicas among browser peers (claimed in its docs; we did not run it);
  - integer GEMMs;
  - hash checks every step.
- It differs from ours in four ways:
  - its float epilogue, softmax and Adam rely on every device producing the same f32 results, which WGSL does not
    guarantee;
  - it checks peers against each other, not against a native reference;
  - it has no defence against a malicious peer;
  - its models are much smaller.

## B. Decentralized and volunteer training over the internet

| work | date | scale | how untrusted contributions are handled | traffic | link |
|---|---|---|---|---|---|
| **DeDLOC / sahajBERT** (Diskin et al., NeurIPS 2021) [V] | Jun 2021 | ALBERT-large; 40 volunteers on 91 devices; "1.8x" faster than 8×V100 | allowlist of Hugging Face accounts; signed, expiring access tokens; moderators can remove a peer and roll back; CenteredClip suggested | ~7 GB per volunteer-hour | <https://arxiv.org/abs/2106.10207>, <https://huggingface.co/blog/collaborative-training> |
| **Training Transformers Together** (NeurIPS 2021 demo) [V] | 2021–22 | ~1.1B (before sharing) text-to-image; 37 volunteers ≥ 10 min | peers "only exchange tensors and never send code"; authentication / robust aggregation | 8-bit tensors | <https://arxiv.org/abs/2207.03481> |
| **BTARD** (Gorbunov, Borzunov, Diskin, Ryabinin; ICML 2022) [V] | Jun 2021 | ResNet / ALBERT experiments | peers broadcast gradient **hashes** before averaging; a multi-party RNG (coin tossing) picks **validators that recompute** others' gradients from public seeds; false accusers and contradictory peers are **banned**; CenteredClip | O(d) | <https://arxiv.org/abs/2106.11257> |
| Learning@home [S], Moshpit SGD [S], SWARM [S], Petals [S] | 2020–23 | MoE over a DHT; SWARM: ~1B shared params on preemptible T4s | none / robust aggregation | — | <https://arxiv.org/abs/2002.04013>, <https://arxiv.org/abs/2103.03239>, <https://arxiv.org/abs/2301.11913>, <https://arxiv.org/abs/2209.01188> |
| **DiLoCo** (Douillard et al.) [V] | Nov 2023 | 60–400M, 8 workers, H = 500 | trusted workers | "500 times less" than data parallel | <https://arxiv.org/abs/2311.08105> |
| **OpenDiLoCo** (Prime Intellect) [V abstract] | Jul 2024 | 2 continents, 90–95% utilization; FP16 pseudo-gradients | trusted | FP16 | <https://arxiv.org/abs/2407.07852> |
| **INTELLECT-1** (Prime Intellect) [V] | Dec 2024 | 10B, 1T tokens, up to 14 nodes, 30 providers | known partners | int8 pseudo-gradients, ~400× less than DP | <https://arxiv.org/abs/2412.01152> |
| **INTELLECT-2** [V] | May 2025 | 32B async RL; permissionless *inference* workers | TOPLOC proofs, sampling and sanity checks; "slashed and evicted"; SHARDCAST relays, SHA-256 checked | 62 GB broadcast in ~14 min | <https://arxiv.org/abs/2505.07291> |
| **DeMo** (Peng, …, Kingma) [V abstract] / DisTrO [S] | Nov 2024 | 300M–1B | trusted | "up to 85x less" (DeMo) | <https://arxiv.org/abs/2411.19870> |
| **Psyche** (Nous) [V, blog and repo docs] | 2025 | Consilience 40B | random **witnesses** attest receipt with Bloom filters; no recomputation; similarity checks; whitelisted joiners | sign of DCT coefficients | <https://nousresearch.com/nous-psyche/>, <https://github.com/PsycheFoundation/psyche> |
| **SparseLoCo** (Templar) [V] | Aug 2025 | 512M, 8 workers, H = 15 | — | top-k 0.78–3.12% in 64×64 chunks, 2-bit values, error feedback | <https://arxiv.org/abs/2508.15706> |
| **Gauntlet** (Templar, Bittensor) [V] | May 2025 | 1.2B, permissionless | statistical: LossScore on assigned vs random data, OpenSkill ratings, sync and format checks; ~5 peers fully scored per round | — | <https://arxiv.org/abs/2505.21684> |
| **Covenant-72B** (Templar) [V] | Mar 2026 | 72B, ~1.1T tokens, ≥ 70 permissionless peers (8×B200 each) | Gauntlet-style scoring; contributions normalized to the median norm | ">146×"; uploads through Cloudflare R2 | <https://arxiv.org/abs/2603.08163> |
| **Verde + RepOps** (Gensyn; Arun et al.) [V] | Feb 2025 | Llama-1B-scale tests on T4 / 3090 / A100 | refereed delegation: correct if one provider is honest; bisect to the step, then to one operator | — | <https://arxiv.org/abs/2502.19405> |
| **NoLoCo** [S], **HDEE** [S], **RL Swarm / SAPO** [S] (Gensyn) | 2025 | 125M–6.8B (NoLoCo) | — | gossip-style partial averaging | <https://arxiv.org/abs/2506.10911> |
| **Pluralis** (async pipeline Nesterov, subspace models, Node0-7.5B) [S] | 2025 | 7.5B model-parallel, permissionless | — | compressed activations | <https://arxiv.org/abs/2505.01099>, <https://arxiv.org/abs/2506.01260> |
| **Together** (Yuan et al. NeurIPS 2022 [S]; CocktailSGD [S]) | 2022–23 | up to 20B fine-tuning | trusted | CocktailSGD 117× | <https://arxiv.org/abs/2206.01288> |
| **BOINC** (Anderson 2019) [V] | 2002– | millions of hosts | **replication** with a quorum; **homogeneous redundancy** (only hosts that give bitwise-identical results are compared); **adaptive replication** (after N consecutive valid results per host and app version, replication probability falls toward zero, and an error resets the count); credit only for validated results | — | <https://arxiv.org/abs/1903.01699>, <https://github.com/BOINC/boinc/wiki/Adaptive-Replication> |
| Folding@home [S], Leela Zero / Lc0 [S] | 2000– / 2017– | volunteers generate data; training is central | server sanity checks; Lc0 promotes a net only after a gating match | — | — |

**Reading.**

- Our round structure is DiLoCo's with an outer step of 1, i.e. FedAvg's.
- Our trust model is BOINC's, simplified by exactness:
  - every host is in one homogeneous class;
  - so one trusted replay settles a result, with no quorum needed.
- BTARD already combined hash commitments, random recomputation and bans in volunteer training. Its recomputation
  assumes the gradient reproduces exactly from public seeds; we did not check how it handles float nondeterminism.
- The permissionless LLM runs judge contributions **statistically**: Gauntlet, Covenant and Psyche's similarity
  checks.
- The verified ones audit **after the fact** on trusted clusters: OPEN-1B.
- INTELLECT-2 verifies **inference** within tolerances.
- We found no deployed system that checks permissionless *training* contributions exactly, before merging, in
  browsers.

## C. Verifiable and reproducible training

| work | date | determinism assumption | verifier cost | limits | link |
|---|---|---|---|---|---|
| **Proof-of-Learning** (Jia et al., S&P 2021) [V] | Mar 2021 | none: replayed segments are compared within a distance tolerance | re-executes sampled segments | spoofed inside the tolerance: Zhang et al. S&P 2022 [S] <https://arxiv.org/abs/2108.09454>; Fang et al. EuroS&P 2023 [V] <https://arxiv.org/abs/2208.03567> | <https://arxiv.org/abs/2103.05633> |
| **Optimistic verifiable training** (Srivastava, Arora, Boneh; NeurIPS 2024) [V] | Mar 2024 | makes FP32 replay exact by logging rounding decisions near boundaries | trainer 1.2–1.4×, auditor 1.3–1.7×; logs 18–96 MB | NVIDIA GPUs only (A40, Titan XP, 2080 Ti); ResNet-50 and GPT-2 117M; a trusted auditor; disputes by binary search over a Merkle tree of checkpoint hashes | <https://arxiv.org/abs/2403.09603> |
| **Verde / RepOps** (Gensyn) [V] | Feb 2025 | fixed float order (RepOps) | the referee runs ~one operator after a two-phase bisection; RepOps overhead "<30%" on large matmuls, ~60% for 1B training | needs ≥ 1 honest, non-colluding provider; FP32, single GPU | <https://arxiv.org/abs/2502.19405> |
| **OPEN-1B** (Donaghy et al., Gensyn) [V] | 15 Sep 2026 | fixed order for kernels, batches and collectives; int8 QAT GEMMs, BF16 / FP32 elsewhere | a per-step sharded state hash (~6 s per step on the host); "many independent auditors each certify individual steps" on NVIDIA, x86, ARM or Apple Metal; ~5× slower than optimized PyTorch | the training cluster is trusted, auditing comes after; 1B, 400B tokens, 48×H100; the paper's conclusion calls RepOps proprietary [unverified] | <https://arxiv.org/abs/2609.17380> |
| **RepDL** (Microsoft) [V] | Oct 2025 | correctly rounded, order-invariant FP32 | — | FP32 only | <https://arxiv.org/abs/2510.09180> |
| DASH (ICLR 2026) [S], Thinking Machines' batch-invariant kernels [V in prior_art.md], cuDNN docs [V: "no cuDNN routines guarantee bitwise reproducibility" across architectures] | 2025–26 | same hardware | — | — | <https://docs.nvidia.com/deeplearning/cudnn/backend/latest/developer/misc.html> |
| **mojolearn** (a 0.8.7 release) [S: reported secondhand, not rechecked] | Sep 2026 | a "frozen numerical profile" (reduction order, FMA, FTZ) gives float training bitwise-identical on Apple, NVIDIA and AMD | — | a 35k-parameter byte LM; no WebGPU | — |
| **TOPLOC** (Prime Intellect) [V] | Jan 2025 | tolerances: an LSH of top-k activations, 258 bytes per 32 tokens | validation up to 100× faster than generation | **inference only**; the authors call training an open challenge because of "cascading differences" | <https://arxiv.org/abs/2501.16007> |
| **zkPoT / Kaizen** (Abbaszadeh et al., CCS 2024) [V] | 2024 | exact, in a proof system | ~15 min of proving per iteration for a ~10M VGG-11; 1.6 MB proofs | orders of magnitude from LM pretraining | <https://eprint.iacr.org/2024/162> |
| zkDL [S], zkLLM (inference) [S], zkLoRA [S] | 2023–26 | — | — | — | <https://arxiv.org/abs/2307.16273>, <https://arxiv.org/abs/2404.16109> |
| Truebit [S], Arbitrum BoLD [S], Canetti–Riva–Rothblum (CCS 2011) [S] | 2011– | — | bisection games to one instruction / step; Truebit's "forced errors" keep verifiers alert | deposits, challenge periods | <https://people.cs.uchicago.edu/~teutsch/papers/truebit.pdf> |
| **Sarmenta 2001/2002**, sabotage tolerance for volunteer computing [V IC 2001] | 2001 | — | spot-checking at rate q costs 1/(1−q); credibility-based acceptance | the error bound holds only if a caught saboteur can't rejoin: with free re-entry it degrades to ~f / (q·l) | <https://groups.csail.mit.edu/cag/bayanihan/papers/ic2001/ic2001.pdf> |
| Integer-only training: NITI [V in prior_art.md], Shalby et al. 2026 [V] | 2020, 2026 | no cross-platform bit-exactness claimed (abstracts) | — | CNN / ViT image tasks | <https://arxiv.org/abs/2610.16298> |

**Reading.**

- **Bitwise replay of LM training across hardware vendors is not new.** OPEN-1B did it at 1B, Apple Metal included.
  Srivastava et al. did it at 117M across NVIDIA GPUs.
- **Hash commitments plus bisection are not new either**: Srivastava, Verde, OPEN-1B, BTARD.
- What we found in no source: exactness *by construction*, with no float in the step. This brings three things:
  - no order control or rounding logs to pay for (OPEN-1B: ~5× slowdown; RepOps 30–300%);
  - the same bytes on **WebAssembly and WebGPU**;
  - therefore exact checks of **anonymous browser** workers.
- Because a job is a pure function of (state, job), a worker's only freedom is the bytes it uploads. The
  tolerance-based spoofing attacks on Proof-of-Learning, and Gauntlet's data-skipping concern, do not apply.

## D. Merging, outer optimizers, inner state, compression

What the literature says about our three choices (outer step 1, no outer momentum, inner momentum zeroed each round):

- **The outer Nesterov step: the consensus, and untested here.**
  - DiLoCo [V, §4]: an SGD outer step ("equivalent to FedAvg") and Adam "performed poorly". Nesterov at outer
    lr 0.7, momentum 0.9 is "very robust". The tests used H = 500, and the authors guess Nesterov helps "outer
    gradient that span hundred of training steps".
  - SNOO (Kallusky et al., Meta, Oct 2025) [V abstract]: Nesterov on the pseudo-gradient gives "compute factor gains
    of 1.5 - 2.5×" even **without distribution**, up to 1e23 FLOPs. The search agent's reading of the body gives the
    best K as 10–100 (K = 20); that is unchecked, but if right it includes our S = 16.
  - INTELLECT-1 [V] uses 0.7 / 0.9; Streaming DiLoCo [V] uses outer lr 0.4.
  - DiLoCo scaling laws (Charles et al. 2025) [V]: the best outer lr grows with the number of replicas.
  - Restarting the outer momentum every K rounds widens the stable region (Topollai et al. 2026) [V abstract,
    <https://arxiv.org/abs/2605.28585>].
  - The counterpoint is Covenant-72B: outer lr 1 (later 0.65). SparseLoCo, which it uses, describes its error
    feedback as "a local approximation of outer momentum".
  - Our own evidence is narrower. On the MNIST trit net, outer lr 2 and 4 *without momentum* hurt badly
    ([crowd_training.md](crowd_training.md) "A larger outer step hurts"). That is the trit update, and not Nesterov
    at 0.7 / 0.9. The LLM masters were never tested with an outer optimizer.
- **Zeroing the inner momentum: supported, with one caveat.**
  - SlowMo (Wang et al., ICLR 2020) [V, App. B] compares reset, maintain and average for the base optimizer's
    buffers:
    - with SGD momentum (ImageNet) the three are similar, and reset is the default;
    - with Adam (WMT'16) reset is much worse (training loss 5.09 vs 2.44–2.45), because "reseting the second moment to
      zeros hurts".
  - Our zeroed state is the first moment only. The per-row r2 normalizer, the second-moment analogue, is averaged and
    kept. That is the combination SlowMo's results support.
  - DES-LOC (2025) [V] finds averaging the optimizer state best at 1.7B, and that the moments can be synced less often
    than the parameters.
  - DiLoCo and the scaling-law paper keep each replica's AdamW state. Volunteers churn, so we can't.
- **Compression.**
  - Our upload is ~25 MB per 16-step job, ~0.9 bits per parameter (counting E).
  - Others' compression ratios:
    - INTELLECT-1: int8 (~400× vs DP);
    - Streaming DiLoCo: FP4 outer gradients;
    - DeMo: 85×;
    - SparseLoCo: top-k 1–3% + 2-bit + error feedback, about 0.2 bits per parameter per sync by our arithmetic
      (indices included), so ~4× below ours;
    - Psyche: sign-only.
  - These are lossy. Ours is the exact delta, gzip'd.
- **Overlap.**
  - Streaming DiLoCo [V] syncs fragments and overlaps communication with compute (peak bandwidth 8× lower).
  - Eager updates [S] and async local-SGD with delayed Nesterov (Liu et al. 2024) [V,
    <https://arxiv.org/abs/2401.09135>] tolerate one round of staleness.
  - INTELLECT-2 runs two steps off-policy.

## E. Untrusted workers and hosting

- **Free identities are the weak point** (Sarmenta, BOINC).
  - Names cost nothing. With probation 1 and q = 25% sampled replay, a fresh name that cheats on every job after
    probation gets on average (1 − q)/q = **3** unverified bad results into merges before its first check bans it.
    Each one moves the merge by 1/K of its delta.
  - Defences others use:
    - backtracking: invalidate everything a caught worker sent and recompute (Sarmenta);
    - rollback to the last clean checkpoint (DeDLOC);
    - median-norm normalization of contributions (Covenant);
    - signed, expiring tokens tied to an identity provider (DeDLOC);
    - a cost for new identities.
  - Cheap new-identity costs for a web coordinator:
    - Cloudflare Turnstile [S] <https://developers.cloudflare.com/turnstile/>;
    - ALTCHA, a self-hosted proof-of-work captcha [S] <https://altcha.org/>.
- **The replay draw must be unpredictable** (BTARD's multi-party RNG; Truebit).
  - Our decision is made after the upload, which is right.
  - But it comes from `random.Random(a.seed)` with `--seed 1` by default (`crowd/llm.py`, `crowd/server.py`). The
    Mersenne Twister is predictable to anyone who knows the code and the order of uploads, and the coordinator tells
    a worker when a result was "(verified)".
- **State distribution.**
  - SHARDCAST [V via INTELLECT-2] relays the 62 GB weights through CDN-like nodes, SHA-256-checked.
  - Covenant uploads through Cloudflare R2.
  - R2 has no egress fees [S] <https://www.cloudflare.com/developer-platform/products/r2/>.
  - WebTorrent web seeds (BEP 19) need CORS and byte ranges on the seed.
  - Hugging Face Xet dedups ~64 KB chunks [S], which helps only with sparse byte-level changes.
- **Cross-origin isolation** [V, <https://web.dev/articles/cross-origin-isolation-guide>]:
  - needs `COOP: same-origin` and `COEP: require-corp` (or `credentialless`, effectively Chrome-only per web.dev);
  - every cross-origin subresource then needs CORP or CORS;
  - so a CDN or bucket serving the state must send them.
  - The coordinator already sends COOP / COEP / CORP for its own routes.
- **Restarts.**
  - BOINC keeps job, result and host state in a database, and reissues late or invalid work.
  - OPEN-1B validated its restart by hash comparison.
  - Our coordinator holds rounds in memory, so a restart starts training over.

## What we could adopt

Ordered by payoff per cost. "Cost" is a rough guess of the work to try it.

1. **Draw replays unpredictably, and raise LLM probation.** *Done (PR #214): `secrets.SystemRandom()`, probation 2.*
   - Source: BTARD's MPRNG; Sarmenta's spot-checking assumes the worker can't predict checks.
   - Change: `secrets.SystemRandom()` for the replay draw, and keep `--seed` for job seeds only. Make `--probation 2`
     the LLM default, as `crowd/server.py` has.
   - Why: the current draw is reproducible from seed 1. An attacker who reconstructs it cheats only on unsampled
     uploads and is never caught.
   - Effect: closes that hole; the extra probation replay costs ~5–9 s of GPU per new worker.
   - Cost: minutes.
2. **Try an outer Nesterov step on the masters' averaged delta.** *Built and measured (`--outer nesterov`,
   docs/crowd_training.md "The outer optimizer"): over 6 rounds and two seeds at lr 0.7 / β 0.9 it leans better
   (−0.0014 nats on average) but not beyond seed noise, and the delta grows 8–21%; not the default.*
   - Source: DiLoCo, SNOO, INTELLECT-1, Streaming DiLoCo.
   - Change: the coordinator keeps an integer buffer of the outer momentum over the masters' real values, ~90M int16
     masters → ~360 MB as int32. The new state is base + lr·(β·m + Δ̄), with m ← β·m + Δ̄.
     - Start at lr 0.7 / β 0.9 and lr 0.4 / β 0.9, as in DiLoCo and Streaming DiLoCo.
     - Leave trit E on the λ vote, and the gains and r2 as now.
   - Why: it is the one standard ingredient we lack. SNOO reports 1.5–2.5× compute-equivalent gains at K ≈ 20 even on
     one worker; with zero momentum our crowd only matches sync, and this might beat it.
   - Effect: unknown at continued-pretraining lrs.
   - Watch:
     - the download: an outer momentum moves every entry it touched, so the 28 MB delta (10.6% of masters' entries
       change today) may grow;
     - the MNIST result that lr > 1 without momentum hurt.
   - Replay and determinism are unaffected: it is the coordinator's merge, in integers.
   - Cost:
     - a `momentum` mode in `crowd_llm_tool merge` (tern);
     - an arm in `scripts/research_crowd/llm_dynamics.py`;
     - ~40 s a round on Metal, so 3 settings × 8 rounds ≈ 20 GPU-minutes, when the GPU is free.
3. **Contain post-probation cheaters.** *Built (docs/crowd_training.md "Containing cheaters"): rollback of the kept
   rounds, a clip at 2x the median norm (honest d768 results: at most 1.029x), per-address limits, a new-name hook
   with a no-op default and an invite-token check; also each round's first result replayed, since an unverified
   result with the wrong step counts stalled the merge.*
   - Sources: Sarmenta (backtracking), DeDLOC (rollback), Covenant (median-norm), Turnstile / ALTCHA (new-name cost).
   - Changes:
     - (a) Record which names fed each round. On a ban, rebuild from the last round with none of that name's
       unverified results. The merge is exact, so the rebuild is cheap to define: re-merge the kept results; later
       rounds' jobs are invalid and get reissued.
     - (b) Clip each result's master delta to a multiple of the round's median norm before averaging. This is an
       integer operation, and replay still checks the input.
     - (c) A Turnstile or ALTCHA check when a name first asks for a job.
     - (d) Per-address limits on new names and on uploads. One upload costs us ~10 s of checking.
   - Why: with free names, one throwaway name gets ~3 bad results merged at q = 25% (section E). The "no per-address
     rate limits" gap.
   - Effect: (a) bounds the damage to rounds since the ban, (b) bounds each bad result's push, and (c, d) raise the
     price of a name.
   - Cost: (b–d) a day; (a) a few days with tests.
4. **Make the coordinator survive a restart.** *Built: DIR/coord.json after every change; tested by SIGKILL mid-round
   and mid-merge (docs/crowd_training.md "Restarts").*
   - Source: BOINC's database-backed server; OPEN-1B's hash-validated restart.
   - Change: persist round number, state dir, jobs, results (manifest hashes) and the worker table, e.g. a JSON or
     SQLite file per round. On start, load the newest state whose manifest hash matches the record and reissue open
     jobs.
   - Why: today "a restart starts training over" although the states are on disk.
   - Effect: a crash costs one round.
   - Cost: a day.
5. **Overlap rounds** (Streaming DiLoCo; one-round-delayed updates as in eager updates / async local-SGD; INTELLECT-2's
   off-policy lag). *Built (`--overlap 1`, docs/crowd_training.md "Overlapping rounds"): one round of staleness costs
   nothing measurable on d768 (+0.0002 nats on average over 10 rounds, two seeds); ~2x tokens per volunteer-hour,
   estimated from the measured stages.*
   - The problem: a ~1.5 min round is ~20 s of the slowest job, ~20 s of upload and check, and 25–35 s of merge,
     publish and eval. A volunteer's GPU idles for most of it.
   - Change: hand out round r + 1's jobs on round r − 1's state (or at once, on the newest published state), and
     merge each result as a delta onto the current base.
   - Effect: up to ~2–3× more tokens per volunteer-hour, at one round of staleness.
   - Cost: coordinator changes plus an `llm_dynamics.py` arm with a stale base; the dynamics test decides.
6. **Serve the round's state from a CDN or bucket** (SHARDCAST; Covenant's R2; BEP 19 web seeds). *Built
   (`--state-base-url`, `--publish-hook`, the manifest hash checked, the coordinator the fallback); no host is set up.*
   - Change: publish each round's delta and state to R2 (or the Hugging Face Hub) with CORS / CORP headers, and keep
     the coordinator as a fallback web seed.
   - Why: the download is the same ~28 MB for everyone. 16 volunteers already make ~18 GB/h out of the coordinator.
   - Effect: coordinator egress near zero.
   - Cost: a day, plus an account.
7. **Volunteers as verifiers, the coordinator as referee** (BOINC replication and adaptive replication;
   Verde / Canetti–Riva–Rothblum; BTARD).
   - Change: send some jobs to two randomly paired names. Agreement counts only when one of them has a long verified
     streak; disagreement means a coordinator replay.
   - Why: the coordinator's GPU replays ~400–700 jobs an hour, about 40–70 volunteers at q = 25%. Unpack and check
     (~360 an hour per core) limits sooner, so that comes first.
   - Exactness makes BOINC's homogeneous redundancy unnecessary: every host is one class.
   - Cost: moderate. Sybil pairs are the risk, so keep a coordinator sample.
8. **Per-step hash commitments inside a job** (Srivastava et al., Verde, OPEN-1B).
   - Change: the trainer prints the manifest hash at a few steps (say 4, 8, 12).
   - Uses:
     - debugging: a cross-backend divergence points at its step;
     - disputes: one step can be replayed if the worker uploads that step's state on challenge.
   - Routine verification gains little: a full replay (5–9 s) is already cheaper than the job itself (15–23 s in
     Chrome), and the coordinator lacks intermediate states.
   - Cost: hashing ~1 GB of state in WebAssembly per commitment (seconds; not measured). Low priority.
9. **Compress the upload further** (SparseLoCo, DeMo, Streaming DiLoCo's FP4).
   - Change: a deterministic integer top-k + low-bit delta with error feedback is still replayable, since the
     compressor is part of the job.
   - Problems:
     - error feedback needs per-worker state that churn loses;
     - it is lossy, so it changes the dynamics.
   - Effect: ~4× on the 25 MB upload, by SparseLoCo's density.
   - Cost: high, plus a dynamics study. The exact gzip'd delta is already modest. Low priority.
10. **Streamed merge** (our own MNIST group sums; Hivemind-style partial aggregation).
    - Change: the LLM merge is an exact integer average, so it can stream file by file, or row block by row block,
      over the results.
    - Effect: ~11 GB for 16 results → about one result's worth.
    - Cost: tern work in `crowd_llm_tool merge`.

**Not worth adopting here.**

- TOPLOC-style fingerprints are tolerance-based; an exact hash is stronger and costs nothing more.
- zkML proofs of training are orders of magnitude too slow (Kaizen: ~15 min per step at 10M).
- Hivemind's DHT and peer discovery: a central coordinator suffices at our scale, and BitTorrent already covers peer
  distribution.
- Gauntlet-style loss scoring is statistical, and exact replay already decides the question it answers.

## Novelty statement

None of the parts is new:

- training in the browser on WebGPU (Piston, TabGPT, DaisyChain);
- volunteer training with local steps and averaging (DeDLOC, DiLoCo, INTELLECT-1, Covenant);
- exact-hash verification by recomputation with bans (BTARD; BOINC's homogeneous redundancy);
- bitwise-reproducible LM training audited per step on mixed hardware, Apple Metal included (OPEN-1B, at 1B and 400B
  tokens, an order of magnitude beyond our run);
- integer GEMMs to make reproducibility cheaper (OPEN-1B, DaisyChain);
- resetting the first-moment buffer at each outer step (SlowMo).

We found no work that combines these four:

- training a ~10^8-parameter LM inside browsers on WebGPU;
- results bit-identical to native CPU and GPU builds across two GPU vendors and WebAssembly;
- exactness from integer arithmetic end to end rather than from controlled float order;
- that exactness used to verify anonymous volunteers' jobs by exact replay before they are merged.

The closest are OPEN-1B (exact, cross-hardware, not in browsers, trusted training cluster) and DaisyChain-Web
(browsers, bit-identical peers claimed, small models, float optimizer, no defence against malicious peers).

Novelty: **medium for the combination, low for each part.** The claim to make is that exactness by construction makes
cheap, tolerance-free verification of untrusted browser workers possible. It is not that crowd training, bitwise
reproducibility or browser training are new.

Gaps a reviewer would point at:

- the crowd has run only with our own browsers on one or two machines, not with real volunteers;
- the dynamics are one seed over 4 rounds;
- the outer optimizer is untested on the LLM.

## Sources

[V] = opened during this survey (2026-11-03); [S] = search results / secondhand. Several [V] pages were read through a
fetch tool's summary rather than in full; the DiLoCo §4, SlowMo App. B, BTARD §3, OPEN-1B §3.4 / §4.3, BOINC and
Sarmenta texts were read directly.

Browser and WebGPU training:

- [V] Byrne 2026, DaisyChain-Train / DaisyChain-Web. <https://huggingface.co/DaisyChainAI/DaisyChain-Train>
- [V] Howe 2025, "You probably shouldn't train a language model in your browser". <https://vin.how/blog/train-a-language-model-in-your-browser>; Piston <https://github.com/vinhowe/piston>
- [V] TabGPT 2026. <https://github.com/jbingen/tabgpt>
- [V] webgpu-llm 2026. <https://github.com/toprakdeviren/webgpu-llm>
- [V] Zhang E. 2025, jax-js. <https://ss.ekzhang.com/p/jax-js-an-ml-library-for-the-web>
- [V] TensorFlow.js WebGPU backend README. <https://github.com/tensorflow/tfjs/tree/master/tfjs-backend-webgpu>
- [V] Burn. <https://github.com/tracel-ai/burn>
- [V] ONNX Runtime Web on-device training, 2024. <https://opensource.microsoft.com/blog/2024/02/06/on-device-training-training-a-model-in-browser>
- [V] Morell, Camero, Alba 2019, JSDoop. <https://arxiv.org/abs/1910.07402>
- [V] Meeds et al. 2014, MLitB. <https://arxiv.org/abs/1412.2432>
- [V] Hidaka et al. 2024, DistML.js. <https://arxiv.org/abs/2407.01023>
- [V] Levine et al. 2026, Llamas on the Web (inference). <https://arxiv.org/abs/2605.20706>
- [V] bitgpu (inference, bit-exact gated). <https://github.com/stfurkan/bitgpu>
- [S] WebLLM 2024. <https://arxiv.org/abs/2412.15803>
- [V] WGSL specification. <https://gpuweb.github.io/gpuweb/wgsl/>
- [V] Chrome, What's next for WebGPU (subgroup matrices). <https://developer.chrome.com/blog/next-for-webgpu>
- [V] web3dsurvey, chromium-experimental-subgroup-matrix. <https://web3dsurvey.com/webgpu/features/chromium-experimental-subgroup-matrix>

Decentralized and volunteer training:

- [S] Ryabinin & Gusev 2020, Learning@home. <https://arxiv.org/abs/2002.04013>
- [V] Diskin et al. 2021, DeDLOC. <https://arxiv.org/abs/2106.10207>
- [V] Borzunov et al. 2022, Training Transformers Together. <https://arxiv.org/abs/2207.03481>
- [V] Gorbunov et al. 2022, Secure Distributed Training at Scale (BTARD). <https://arxiv.org/abs/2106.11257>
- [S] Ryabinin et al. 2021, Moshpit SGD. <https://arxiv.org/abs/2103.03239>
- [S] Ryabinin et al. 2023, SWARM Parallelism. <https://arxiv.org/abs/2301.11913>
- [S] Borzunov et al. 2022, Petals. <https://arxiv.org/abs/2209.01188>
- [S] Yuan et al. 2022, Decentralized Training of Foundation Models in Heterogeneous Environments. <https://arxiv.org/abs/2206.01288>
- [V] Douillard et al. 2023, DiLoCo. <https://arxiv.org/abs/2311.08105>
- [V] Jaghouar et al. 2024, OpenDiLoCo. <https://arxiv.org/abs/2407.07852>
- [V] Prime Intellect 2024, INTELLECT-1 Technical Report. <https://arxiv.org/abs/2412.01152>
- [V] Prime Intellect 2025, INTELLECT-2. <https://arxiv.org/abs/2505.07291>
- [V] Ong et al. 2025, TOPLOC. <https://arxiv.org/abs/2501.16007>
- [V] Peng et al. 2024, DeMo. <https://arxiv.org/abs/2411.19870>
- [V] Nous Research, Psyche. <https://nousresearch.com/nous-psyche/>; <https://github.com/PsycheFoundation/psyche>
- [V] Sarfi et al. 2025, SparseLoCo. <https://arxiv.org/abs/2508.15706>
- [V] Templar 2025, Gauntlet. <https://arxiv.org/abs/2505.21684>
- [V] Templar 2026, Covenant-72B. <https://arxiv.org/abs/2603.08163>
- [S] Gensyn 2025, NoLoCo. <https://arxiv.org/abs/2506.10911>
- [S] Pluralis 2025, Nesterov for asynchronous pipeline parallelism. <https://arxiv.org/abs/2505.01099>
- [S] Pluralis 2025, Protocol Models (subspace compression). <https://arxiv.org/abs/2506.01260>
- [V] Anderson 2019, BOINC: A Platform for Volunteer Computing. <https://arxiv.org/abs/1903.01699>
- [V] BOINC wiki, Adaptive Replication. <https://github.com/BOINC/boinc/wiki/Adaptive-Replication>

Merging, outer optimizers, compression:

- [V] Charles et al. 2025, Scaling Laws for DiLoCo. <https://arxiv.org/abs/2503.09799>
- [V] Douillard et al. 2025, Streaming DiLoCo. <https://arxiv.org/abs/2501.18512>
- [V] Kallusky et al. 2025, SNOO. <https://arxiv.org/abs/2510.15830>
- [V] Topollai et al. 2026, outer-momentum restarting. <https://arxiv.org/abs/2605.28585>
- [V] Wang J. et al. 2020, SlowMo (ICLR). <https://arxiv.org/abs/1910.00643>
- [V] DES-LOC 2025. <https://arxiv.org/abs/2505.22549>
- [V] Liu B. et al. 2024, Asynchronous Local-SGD Training for Language Modeling. <https://arxiv.org/abs/2401.09135>
- [S] Kale et al. 2025, Eager Updates for Overlapped Communication. <https://arxiv.org/abs/2502.12996>
- [S] Zhang M. et al. 2019, Lookahead. <https://arxiv.org/abs/1907.08610>
- [S] Lin T. et al. 2020, Post-local SGD. <https://arxiv.org/abs/1808.07217>
- [S] MuLoCo 2025. <https://arxiv.org/abs/2505.23725>

Verification and reproducibility:

- [V] Jia et al. 2021, Proof-of-Learning. <https://arxiv.org/abs/2103.05633>
- [S] Zhang R. et al. 2022, Adversarial Examples for Proof-of-Learning. <https://arxiv.org/abs/2108.09454>
- [V] Fang et al. 2023, Proof-of-Learning is Currently More Broken Than You Think. <https://arxiv.org/abs/2208.03567>
- [V] Srivastava, Arora, Boneh 2024, Optimistic Verifiable Training. <https://arxiv.org/abs/2403.09603>
- [V] Arun et al. 2025, Verde / RepOps. <https://arxiv.org/abs/2502.19405>
- [V] Donaghy et al. 2026, OPEN-1B. <https://arxiv.org/abs/2609.17380>
- [V] Xie et al. 2025, RepDL. <https://arxiv.org/abs/2510.09180>
- [V] NVIDIA cuDNN reproducibility notes. <https://docs.nvidia.com/deeplearning/cudnn/backend/latest/developer/misc.html>
- [V] Abbaszadeh et al. 2024, Kaizen (zkPoT). <https://eprint.iacr.org/2024/162>
- [S] Sun H. et al. 2023, zkDL. <https://arxiv.org/abs/2307.16273>
- [S] Sun H. et al. 2024, zkLLM. <https://arxiv.org/abs/2404.16109>
- [S] Teutsch & Reitwießner, Truebit. <https://people.cs.uchicago.edu/~teutsch/papers/truebit.pdf>
- [S] Canetti, Riva, Rothblum 2011, Practical delegation of computation using multiple servers (CCS).
- [V] Sarmenta 2001, Sabotage-tolerance mechanisms for volunteer computing systems. <https://groups.csail.mit.edu/cag/bayanihan/papers/ic2001/ic2001.pdf>
- [V] Shalby, Pittorino, Roveri 2026, Memory-Efficient Integer-Only Training. <https://arxiv.org/abs/2610.16298>

Hosting:

- [V] web.dev, cross-origin isolation guide. <https://web.dev/articles/cross-origin-isolation-guide>
- [S] Cloudflare Turnstile. <https://developers.cloudflare.com/turnstile/>
- [S] ALTCHA. <https://altcha.org/>
- [S] Cloudflare R2. <https://www.cloudflare.com/developer-platform/products/r2/>
- [S] Hugging Face Xet deduplication. <https://huggingface.co/docs/hub/xet/deduplication>
