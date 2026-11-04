# Prior art and novelty check

A survey (2026-10-19) of the closest published work for each of the project's main components, and an honest
reading of what is new. Every citation was looked up on the web. **[V]** means the page was opened (arXiv abstract,
paper PDF, repo or project page) and title, authors and date were checked. **[S]** means it was seen only in search
results or cited secondhand, and not opened. The "Sources" list at the end has every reference with its tag. "We
found nothing" means a targeted search (queries listed per section) turned up nothing. It is not proof that nothing
exists: the low-precision training literature is large and moves fast, and a reviewer may know a paper we missed.

Read with [research_status.md](research_status.md): several results below are single-seed or small-scale.

## Summary

| area | closest prior work | what is new here | novelty |
|---|---|---|---|
| 1. Float-free LM training, bit-exact across implementations | NITI, WAGEUBN, NITRO-D (integer-only CNN training); Ghaffari et al. 2022 (integer training incl. ViT); GSQ-Tuning (float-free LoRA fine-tuning of LLMs); EGGROLL (gradient-free pretraining of integer recurrent LMs); int-llm (a tiny char-GPT trained in Q16.48, bit-identical across CPUs); I-BERT / I-LLM (integer softmax / norm, inference only) | backprop pretraining of a 114M transformer LM on 1.1B tokens where every value of the step is an integer (integer softmax, RMSNorm, RoPE tables, loss, backward, an SR + momentum + RMS-normalizer optimizer); one numpy spec reproduced bit for bit by an interpreter, compiled CPU code and Metal GPU kernels; matches its float twin at d192 / d384 | **medium-high** (the parts exist; we found nothing that combines them at this scale) |
| 2. Triadic FFN (C (â ⊗ b̂), no activation) | bilinear layers (Mnih & Hinton 2007, via Shazeer 2020 FFN_Bilinear; Pearce et al. 2024); MUTAN (Tucker-factored bilinear fusion); product-key memory's index structure | the full outer product of two L2-normalized halves of one projection (F² = 6400 pairs) read by a dense D × F² matrix, used as the transformer FFN, with int8 codes; comes from Overmann's triadic memory | **low-medium** (a Tucker-format bilinear layer; we found no exact match, but it is a short step from known forms) |
| 3. Weight-based interpretability (M_u SVD, exact pair attribution) | Pearce et al. 2024 (eigendecomposition of bilinear interaction matrices per output direction); Sharkey 2023 | SVD of the asymmetric M_u (two different codes); per-pair attribution that sums to the model's integer output bit for bit; ablation against random and matched-coefficient controls; C turns out *not* low-rank | **low-medium** |
| 4. Exact function-preserving growth | Net2Net; MSG (strictly function-preserving); LLaMA Pro (zero W_O and W_3 in new blocks); bert2BERT, LiGO, stacking | logits equal integer for integer after growth (depth, FFN width, residual width through a stored base width D0), with the optimizer state | **low** |
| 5. FFN activation sparsity | Deja Vu, CATS, TEAL, ReLU strikes back, ProSparse, lazy neurons; massive activations, super weights | measured on bilinear pair codes: 50 % free, 75 % not; the top 1 % carries recall; sparse decode kernels exact by construction (speedup not measured) | **low** (one data point on a new FFN form) |
| 6. Training-free context extension | PI, NTK-aware scaling, YaRN, LongRoPE | YaRN in Q14 integer tables (temperature on q only, since k is quantized) on an integer model | **low** (confirms known methods) |
| 7. Triadic memory as an in-context n-gram side memory | cache LMs (Kuhn & De Mori 1990; Grave et al. 2016), kNN-LM, infini-gram, Memorizing Transformers, PKM / Memory Layers, Larimar, Hopfield / SDM | Overmann's integer cube as the store (count-min reads, exact deletes, chunking); the measured finding that a gate fitted on natural text barely opens | **low** |
| 8. The tern language | Setun (1958); Telo (2026, v0), SBTCVM; Triton, Halide, TVM, Mojo; CompCert | a balanced-ternary-native language with interpreter-as-semantics, ARM64 / Metal / x86-64 back ends, a partly self-hosted compiler and parse-time proofs, used to write the training stack | **medium** as an artifact (we found no comparable ternary language); **low** as a research claim |
| 9. Other components | Tracr / RASP / Learning Transformer Programs; Domingos' tensor logic; equilibrium propagation; EGGROLL; TIES; LLaVA; zkLLM | mostly re-implementations in the integer / ternary setting | **low** (wire and the measurements are the notable parts) |
| 10. Benchmarks | GPT-3 Small (300B tokens), GPT-2 small (~10B), Pythia-160M (~300B), SmolLM-135M (600B) | 114M params, 1.1B tokens: ARC-E level with GPT-3 Small, below it on everything else | n/a (context, not a claim) |

**Update 2026-10-22** ([section 13](#13-addendum-2026-10-22-gaps-filled-for-the-paper)). Row 1 now has two closer
competitors: integer-only training of ViTs and CNNs (Shalby et al., Oct 2026), and float, bitwise-reproducible 1B LM
training (OPEN-1B, Sep 2026). Row 4 has the closest exact precedent, Gesmundo & Maile 2023, whose norm rescale
corresponds to D0. Joint AR + diffusion training (Dual-objective LMs, TiDAR), the two-level head (Goodman; Vennam et
al. 2024), dense ↔ experts (MoEfication, upcycling) and the latent-free trit update (GXNOR-Net, Bop-and-Beyond, TTF)
all have direct precedents. No novelty rating went up.

**Crowd training (2026-11-03).** Browser / WebGPU training, volunteer training and verification of untrusted
workers are surveyed separately in [prior_art_crowd.md](prior_art_crowd.md). It corrects one reading below: OPEN-1B
trains its linear layers by int8 quantization-aware training (BF16 / FP32 elsewhere), not wholly in floating point.

## 1. Integer-only training of transformer LMs

**What the repo does** ([integer_hybrid.md](integer_hybrid.md), [integer_params.md](integer_params.md),
[integer_training.md](integer_training.md)). The hybrid LM (attention with ternary or 2-trit keys / values,
triadic FFNs) is trained with no float computed after initialization:

- matrices as an int16 master with a per-row Q32 scale, read through an int8 copy;
- integer RMSNorm (isqrt), an integer causal softmax (iexp, exact division), Q14 RoPE tables, integer cross-entropy
  (iexp / iln);
- int32 Q24 activation gradients, and int8 stochastically rounded errors for the dX / dW products (counter-based PRNG
  streams);
- the update rule `srm`: normalized SGD with stochastic rounding, int16 momentum 7/8, a per-row int128 running mean
  square, decoupled weight decay, and global clipping in exact integer sums.

State is 5 bytes per parameter (AdamW: 12). One numpy spec (`tern/intref_hybrid.py`) is reproduced bit for bit by
the tern interpreter, compiled CPU code and 35 Metal kernels. Integer sums are order-free, so the GPU result does not
depend on the schedule. Separately, a ternary-weight BitLinear transformer trains with the latent-free trit update
([integer_update.md](integer_update.md)) after Helwegen et al.'s Bop **[V]**, but only at small scale (0.6M-token
runs).

Results: matched-float parity at d192 and d384 on TinyStories (10M tokens: integer 2.297 / 2.200, the float tern
model 2.293 / 2.226, MLX 2.297 / 2.227). A d768 L12 model (114M parameters) was trained to 1.1B tokens of a mixed
corpus, with **no float twin at that scale**.

**Prior work.**

- *Integer-only training, CNNs / MLPs.*
  - NITI (Wang, Rasoulinezhad, Leong, So; arXiv 2020) **[V]**: all parameters and intermediates are integers, with
    a pseudo-stochastic rounding and an integer cross-entropy backward. 8-bit on MNIST / CIFAR-10; ImageNet needs
    16-bit weight accumulation.
  - WAGEUBN (Yang et al. 2019) **[V]**: INT8 on all data paths, including batch norm and the momentum optimizer;
    ResNets on ImageNet.
  - NITRO-D (Pirillo, Colombo, Roveri; ECAI 2025) **[V]**: integer-only CNN training with local losses and an
    IntegerSGD.
  - Ghaffari et al. (NeurIPS 2022) **[V]**: a fully integer pipeline (forward, backprop, SGD), including vision
    transformers.
- *Integer training of language models.*
  - Tayaranian et al. 2022 **[V]**: integer forward and backward for BERT *fine-tuning*. The abstract does not
    describe it as float-free; 16-bit integers match FP32, 8-bit loses about 3.1 points.
  - GSQ-Tuning (Zhou et al.; Findings of ACL 2025) **[V]**: float-free on-device LLM *fine-tuning* with
    group-shared-exponent integers and LoRA-style adapters.
  - EGGROLL (Sarkar et al. 2025) **[V]**: "stable pretraining of nonlinear recurrent language models that operate
    purely in integer datatypes", but with evolution strategies, not backprop.
  - The int-llm repo (nmicic, 2026) **[V]**: a pure-C Q16.48 fixed-point stack. It trains a tiny character-level
    GPT on a names dataset, runs TinyLlama-1.1B inference bit-identically across 14+ hardware targets, CPU only.
    This is the closest match in spirit (integer, bit-identical, a GPT trained), at toy training scale.
- *Low-precision GEMMs with float elsewhere.* Training Transformers with 4-bit Integers (Xi et al.; NeurIPS 2023)
  **[V]**, Jetfire (INT8 data flow; Xi et al.; ICML 2024) **[V]**, FP8 formats (Micikevicius et al. 2022) **[V]**,
  FP8-LM (Peng et al. 2023) **[V]**, NVFP4 pretraining at 12B / 10T tokens (NVIDIA 2025) **[V]**. These are far
  larger and faster, but keep float master weights, optimizer and nonlinearities somewhere in the step. The survey
  by Hao et al. (2025) **[V]** catalogues this space.
- *Integer nonlinearities (inference).* I-BERT (Kim et al.; ICML 2021) **[V]**: integer GELU, softmax and LayerNorm
  (with an integer square root). I-LLM (Hu et al. 2024) **[V]**: integer softmax and RMSNorm by bit shifts for
  LLM inference.
- *Stochastic rounding.* Gupta et al. 2015 **[V]**: 16-bit fixed-point training works with SR. SR is standard; the
  NVFP4 recipe uses it too.
- *Ternary LLMs.* BitNet b1.58 (Ma et al. 2024) **[V]**, BitNet b1.58 2B4T (2025) **[V]**, Spectra / TriLM
  (Kaushal et al. 2024; 99M-3.9B parameters, 300B tokens) **[V]**. All train ternary weights through float latent
  weights and float optimizers.
- *Determinism.* Horace He / Thinking Machines (2025) **[V]**: inference nondeterminism comes from kernels that are
  not batch-invariant, and is fixed with batch-invariant RMSNorm / matmul / attention kernels, in float.

**Verdict.** None of the parts is new: integer-only training, integer softmax / norm, SR, integer momentum and
bit-exactness through integer arithmetic all have prior work. Queries tried: "integer-only training transformer
language model", "fully integer training LLM fixed-point", "pretraining language model entirely integer arithmetic
forward backward optimizer bit-exact". **We found no backprop-based, float-free *pretraining* of a transformer LM at
~100M parameters / 1B tokens**, and none whose GPU kernels are bit-identical to a CPU spec. The prior float-free
work is CNNs / ViT image tasks, LLM fine-tuning, gradient-free recurrent LMs, or toy GPTs. What we add is that
combination, at a real (if small) scale, plus a matched-float parity result at d192 / d384. The claim to make is
"float-free and reproducible at no loss in quality at small scale". It is not "faster": the integer trainer is
slower than MLX (68k vs 115-121k tokens/s at d192). Novelty: **medium-high**, and it depends on the d768 float
baseline (section 11).

## 2. The triadic FFN

**What it is** ([bilinear.md](bilinear.md), triadic/README.md section 13). p = W_xy h is split into two halves of
F = 80. Each half is L2-normalized and rounded to int8 codes â, b̂. The hidden layer is every product â_i b̂_j
(F² = 6400), and out = √D0 · C (â ⊗ b̂), with C of shape D × F². There is no activation function. It came from
Overmann's triadic memory ("a slow triadic memory in place of the MLP"). At 10M TinyStories tokens and matched
parameters it costs 0.060 nats against SwiGLU ([modelbench.md](modelbench.md)).

**Prior work.**

- Shazeer's GLU Variants Improve Transformer (2020) **[V, PDF]** defines FFN_Bilinear(x) = (xW ⊙ xV) W2, the GLU
  with the activation omitted, and attributes the bilinear layer to Mnih & Hinton 2007 **[S, via Shazeer]**.
- Sharkey 2023 **[V]** and Pearce, Dooms, Rigg, Oramas, Sharkey (ICLR 2025) **[V]**: bilinear MLPs written as a
  third-order tensor.
- Elementwise bilinear layers take only the *diagonal* of the outer product of two d_ff-wide projections. That is a
  CP-like factorization of the third-order tensor B_{o,i,j}. The triadic FFN takes the *full* outer product of two
  narrow projections and reads it with a dense core: a Tucker-2 factorization B = C ×₁ W_x ×₂ W_y.
- MUTAN (Ben-younes et al. 2017) **[V]** is exactly a Tucker-factored bilinear interaction, between two modalities
  (VQA) rather than two halves of one token's projection.
- The F × F index structure of two half-codes is product-key memory's (Lample et al. 2019) **[V]**. The repo's
  [transcoder.md](transcoder.md) already discusses the differences: products not sums, dense not top-k.
- Related families: quadratic / second-order neurons (Fan, Cong, Wang 2017) **[S]**; multiplicative interactions
  (Jayakumar et al.; ICLR 2020) **[S]**; unit-normalized representations (nGPT, Loshchilov et al. 2024) **[V]**.

**Verdict.** Query: "transformer feed-forward outer product two projections ... no activation". **We found no
paper using exactly this layer**: full outer product of L2-normalized halves of one projection, dense core, as the
transformer FFN. It is a Tucker-format bilinear layer, so a reviewer will see it as a variant of known forms.
Novelty **low-medium**. Its case rests on measured properties: the exact weight-based reading (section 3), fact
storage and editing ([fact_editing.md](fact_editing.md)), and int8-friendliness. Quality is not its case: it trails
SwiGLU slightly at 10M tokens, and the full hybrid trails a matched transformer by 0.19-0.21 nats on TinyStories,
mostly because of the ternary cache.

## 3. Weight-based interpretability from the bilinear form

**What the repo does** ([bilinear.md](bilinear.md)).

- u · y = √D0 â^T M_u b̂, with M_u = reshape(u^T C) (F × F, input-free). Its SVD gives the code-direction pairs
  that write a residual direction u, such as a token's logit direction.
- An exact integer per-pair attribution whose 6400 terms plus one rounding term sum to the model's output, bit for
  bit.
- C's spectra: not low-rank. Effective rank is 459-634 of 768, against 723 for a Gaussian matrix.
- Causal validation in the exact integer forward: removing one singular pair per layer costs the target 1.1-3.9
  nats, while random or matched-coefficient components change it by under 0.4.

**Prior work.** Pearce et al. 2024 **[V]** do the same kind of analysis for symmetric bilinear MLPs:
eigendecomposition of the interaction matrix for an output direction, low-rank structure, circuits read from
weights, and adversarial examples. Sharkey 2023 **[V]** places bilinear layers in the transformer-circuits framework.
Transcoders (Dunefsky, Chlenski, Nanda; NeurIPS 2024) **[V]** give the input-independent / input-dependent
factorization for sparse MLP replacements.

**Verdict.** The method is Pearce et al.'s, carried to an asymmetric two-code form (SVD in place of
eigendecomposition). What we add:

- exactness: the attribution is the integer computation itself, not an approximation of a float one;
- a validation protocol with matched-coefficient controls;
- the observation that C is not low-rank in a 114M LM trained on 1.1B tokens, which contrasts with the low-rank
  structure Pearce et al. report (their models and tasks differ).

Novelty **low-medium**; a solid workshop contribution if written against Pearce et al. directly.

## 4. Exact function-preserving growth

**What the repo does** ([grow.md](grow.md)). It adds layers whose W_o and C are zero; widens the FFN with zero
W_xy rows; and widens the residual with zero dimensions plus a stored base width D0 that keeps the norms' divisor
and the cube's √D. The logits stay equal integer for integer, verified on the d768 checkpoint grown to L24 / F90 /
d960. Continued training of a grown model has only been run in a CPU test.

**Prior work.**

- Net2Net (Chen, Goodfellow, Shlens; ICLR 2016) **[V]** introduced function-preserving transformations.
- MSG (Yao et al.; ICLR 2024) **[V]** makes growth *strictly* function-preserving, independent of the new weights'
  initialization, through masks.
- LLaMA Pro (Wu et al.; ACL 2024) **[V]**: "We initialize the W^O and W_3 weight matrices in the identity blocks to
  zero". This is the same depth trick as ours.
- bert2BERT (Chen et al. 2021) **[V]**, LiGO (Wang et al.; ICLR 2023) **[V]**, Staged Training (Shen et al. 2022)
  **[V]** and depthwise stacking (Du et al.; NeurIPS 2024) **[V]** cover the growth-for-speed side.

**Verdict.** **Not novel** as a method. The integer setting makes "function-preserving" a bit-exact, testable
property. The D0 device, for residual widening under RMSNorm, is a small engineering point. Novelty **low**.
Whether growth *saves compute* here (the point of LiGO, MSG and stacking) has not been measured.

## 5. Activation sparsity of the FFN

**What the repo measures** ([bilinear.md](bilinear.md) "Activation sparsity", [integer_hybrid.md](integer_hybrid.md)
"Sparse pairs"). On the d768 checkpoint:

- zeroing the weakest 50 % of pair activations costs 0.007 nats;
- 75 % costs 0.078 nats, and capitals accuracy falls from 88.7 to 79.2;
- zeroing only the top 1 % of extreme pairs costs 0.21 nats and 19 points of capitals;
- structured (whole-code) zeroing is worse than per-pair zeroing.

The sparse decode kernels give the dense integers of the zeroed codes bit for bit. The speedup was *estimated* from
memory traffic (~1.1-1.25× at 50 %) and **not measured**.

**Prior work.**

- Deja Vu (Liu et al.; ICML 2023) **[V]**: contextual sparsity.
- CATS (Lee et al. 2024) **[V]**: 50 % activation sparsity within 1-2 % of the base model, ~15 % latency gain.
- TEAL (Liu et al.; ICLR 2025) **[V]**: training-free 40-50 % magnitude sparsity, up to 1.53-1.8× decoding.
- ReLU Strikes Back (Mirzadeh et al. 2023) **[V]**; ProSparse (Song et al. 2024) **[V]**: up to 89 % with
  regularization.
- The Lazy Neuron Phenomenon (Li et al. 2022) **[V]**: a few percent of entries nonzero in ReLU T5 / ViT.
- For the extremes: Massive Activations (Sun et al.; COLM 2024) **[V]** and The Super Weight (Yu et al. 2024)
  **[V]**.

**Verdict.** **Low**. The finding is consistent with CATS / TEAL (about 50 % is cheap without training; more needs
training) and with the outlier literature (a few extreme values matter a lot). The only new data point is that it
holds for a bilinear pair code, whose product structure makes it denser than ReLU MLPs. A paper would need measured
decoding speedups.

## 6. Training-free context extension on an integer model

**What was measured.** The d768 model was trained at T = 1024. The numbers below were reported by the main session
from runs on the `hybrid-long-context` branch, and are **not yet written up in a doc**:

- plain RoPE: +1.2 nats at 1.5-2k positions;
- YaRN at a target length of 2048: +0.02 nats at short range, flat past 1024;
- YaRN at 4096: +0.06 nats, flat to 4096;
- NTK-aware scaling breaks past ~3k.

YaRN is implemented as integer Q14 tables, with the attention temperature applied to q only, because k is
quantized per head vector. The branch's doc covers this implementation and its bit-exactness tests.

**Prior work.** Position Interpolation (Chen et al. 2023) **[V]**; NTK-aware scaled RoPE (bloc97, r/LocalLLaMA,
2023) **[S]** (credited in YaRN and implemented in vLLM / llama.cpp; the post was not opened); YaRN (Peng et al.
2023) **[V]**; LongRoPE (Ding et al. 2024) **[V]**.

**Verdict.** **Low**. This confirms that YaRN works without fine-tuning on a model whose RoPE and attention are
integer, and that NTK-aware scaling degrades earlier. That is useful as a check and expected from the literature.
Worth a paragraph, not a paper.

## 7. Triadic memory as an exact in-context n-gram side memory

**What the branch does** (`origin/trimem`, `docs/trimem.md` there). Every n-gram (orders 2-4) → next-token
association of the context is written into Overmann cubes of integer counters: fixed hashed sparse codes, count-min
reads, exact deletes, a new cube set every 16k tokens. At each position the memory returns what followed the same
n-gram before. Mixed into the logits kNN-LM style with λ = 0.5, it recalls 1.000 of passkeys and MQAR values at
512-4096 tokens, where the model alone gets 0.00-0.19, at +0.017 nats per token on book text. A gate fitted to
natural text alone barely opens (recall 0-0.81). A trained read-in through the image projector is prepared but not
run.

**Prior work.**

- The cache language model (Kuhn & De Mori, IEEE PAMI 1990) **[S]** mixed a recency cache into an n-gram model.
- The neural continuous cache (Grave, Joulin, Usunier 2016) **[V]** does the same with past hidden states.
- kNN-LM (Khandelwal et al.; ICLR 2020) **[V]** interpolates a retrieval distribution into the logits with a fixed
  λ, which is our mixing rule.
- Infini-gram (Liu et al.; COLM 2024) **[V]**: unbounded n-gram with backoff over a suffix array, complementing
  neural LMs.
- Memorizing Transformers (Wu et al.; ICLR 2022) **[V]**: a non-differentiable kNN memory of past (key, value)
  pairs.
- Trained memory layers: PKM **[V]**, Memory Layers at Scale (Berges et al. 2024) **[V]**, Larimar (Das et al.;
  ICML 2024) **[V]**.
- Associative-memory views: modern Hopfield networks (Ramsauer et al. 2020) **[V]**, attention as Kanerva's SDM
  (Bricken & Pehlevan; NeurIPS 2021) **[V]**, Overmann's Triadic Memory repo (2021-) **[V]**.
- MQAR is from Zoology (Arora et al. 2023) **[V]**.

**Verdict.** **Not novel** as an idea: an exact n-gram cache interpolated into an LM is 35 years old, and kNN-LM /
infini-gram are its modern forms. Recall of 1.000 on synthetic passkey / MQAR is what an exact cache gives by
construction, so it should not be presented as a capability result. What is ours: Overmann's integer cube as the
store, with its capacity / absence analysis (crosstalk grows like N p⁵ / n³, so small p wins) and chunking; and the
negative result that a likelihood-fitted gate on natural text does not learn to trust the memory. That gate result
is the most citable part. Novelty **low**.

## 8. The tern language

**What it is** (tern/README.md, [LANGUAGE.md](LANGUAGE.md), [selfhost.md](selfhost.md)).

- Language: 40-trit balanced-ternary integers, trits and Kleene logic as first-class types, tfloat / rational /
  decimal, packed trit vectors, HM type inference with generics.
- Implementations: a Python interpreter that defines the semantics; an ARM64 compiler held to identical output by
  differential tests; Metal GPU kernels written in tern; x86-64 by translation of the ARM64 output.
- Self-hosting: a self-hosted type checker / codegen that reaches a fixed point and is byte-identical to the Python
  compiler; the lexer and parser in tern.
- Proofs: `theorem` / `invariant` / `decreases` proved at parse time by a prover written in tern (normal forms over
  Z/3^40, induction, linear inequalities).
- The entire integer training stack is written in it.

**Prior work.**

- *Balanced-ternary computing.* Setun (Moscow State University, Sobolev and Brusentsov, 1958; 50 built) **[V,
  Wikipedia]**.
- *Ternary languages today.*
  - Telo (2026) **[V]**: a ternary language targeting the Setnex ternary ISA, at v0 a "trilean calculator" with
    selectable three-valued logics.
  - SBTCVM, a balanced-ternary VM with small languages **[S]**.
  - D. W. Jones's C libraries for ternary types **[S]**.
- *ML kernel languages.* Triton (Tillet, Kung, Cox; MAPL 2019) **[V]**, Halide (Ragan-Kelley et al.; PLDI 2013)
  **[S]**, TVM (Chen et al. 2018) **[V]**, Mojo (Modular) **[V]**.
- *Verified compilation.* CompCert (Leroy; CACM 2009) **[S]**. Program verifiers with proof obligations at compile
  time (Dafny, Liquid Haskell and similar) were not surveyed.

**Verdict.** We found no other balanced-ternary language anywhere near this scope: types, a native compiler with
GPU kernels, self-hosting, and a real workload. Telo and SBTCVM are small and target ternary VMs / ISAs, not binary
hardware. As research, though, a ternary-native language is not by itself a claim reviewers value. The interesting
claim is narrower and well supported: the language's exact integer semantics *are* the spec, so one source runs as
reference, CPU code and GPU kernels with bit-identical results, and the interpreter can simulate GPU kernels and
detect races. Triton / Halide / Mojo target speed and do not give that guarantee. The compiler is *not* formally
verified (differential tests only), and the parse-time prover is modest next to Dafny-class tools. Novelty:
**medium** as an artifact (a tool / systems paper or a long blog post), **low** as a PL research contribution.

## 9. Other components, briefly

- **wire** (programs compiled to exact ternary-weight ReGLU nets; a step-net VM; decompilation; a proved adder
  patched into the integer LM). Tracr (Lindner et al.; NeurIPS 2023) **[V]** compiles RASP (Weiss et al.; ICML
  2021) **[V]** into transformers. Learning Transformer Programs (Friedman et al.; NeurIPS 2023) **[V]** trains
  decompilable ones. Ours adds ternary weights, exact integer semantics, `theorem`-proved gadgets, and a patch whose
  logits are bit-identical to the base model elsewhere. The patch was done on a random-weights base, so it is still
  provisional. This is the most distinctive item in this group, but small-scale.
- **Tensor logic** implements Domingos' proposal (arXiv 2025) **[V]** with three-valued Kleene relations as trit
  tensors. It is a re-implementation; the Kleene extension is a small addition.
- **Energy-based spin-1 models** trained by equilibrium propagation (Scellier & Bengio 2016) **[V]** with the trit
  update. A known method in a new number format.
- **Neuroevolution of trit networks.** Low-rank ES follows EGGROLL **[V]**, which itself already reports
  integer-datatype LM pretraining. The "Boost" readout-credit results are small-MNIST-scale.
- **Merging ternary forks** (TIES: Yadav et al.; NeurIPS 2023 **[V]**). The diagnosis that whole-level accumulator
  flip noise prevents merging ([research_q6_ternary_merging.md](research_q6_ternary_merging.md)) is a small
  original finding, toy-scale.
- **VLM** follows LLaVA (Liu et al.; NeurIPS 2023) **[V]**; smoke-scale only.
- **STARK proofs of wire nets.** zkML exists at scale (zkLLM, Sun et al.; CCS 2024 **[V]**); ours is a small
  self-contained prover.
- **Ternary / 2-trit K/V cache, trained straight-through.** Post-hoc KV quantization to 2 bits is known (KIVI, Liu
  et al.; ICML 2024 **[V]**). Training the model with a ternary cache is less common, but we did not search it
  exhaustively.

## 10. Benchmarks in context

From [modelbench.md](modelbench.md). The d768 L12 hybrid (114M parameters including a 25M tied embedding / head,
int8; vocabulary 32768) after 1B stable + 100M decay tokens, against published zero-shot scores:

| model | train tokens | HellaSwag | ARC-E | ARC-C | PIQA | WinoGrande | LAMBADA |
|---|---:|---:|---:|---:|---:|---:|---:|
| integer hybrid d768 (ours) | 1.1B | 27.8 | 43.0 | 18.4 | 58.1 | 51.7 | 22.6 |
| GPT-3 Small 125M (Brown et al. 2020, Table H.1 **[V]**) | 300B | 33.7 | 43.6 | 26.6 | 64.6 | 52.0 | 42.7 |
| GPT-2 small 124M (lm-eval-harness, secondary **[S]**) | ~10B | 31.1 | 43.8 | 22.4 | 62.8 | 51.6 | 32.6 |

Further reference points: Pythia-160M (Biderman et al. 2023 **[V]**; ~300B tokens, from the paper body) and
SmolLM-135M (Hugging Face, 2024 **[V]**; 600B tokens of SmolLM-Corpus). Chinchilla (Hoffmann et al. 2022 **[V]**)
scales tokens with parameters at roughly 20 per parameter; our 1.1B / 114M ≈ 10 per parameter.

Reading:

- ARC-Easy is level with GPT-3 Small at ~270× fewer tokens. Everything else is below: HellaSwag and WinoGrande are
  near chance, and LAMBADA is 20 points under.
- This is roughly what a well-trained float model of this size would score at 1B tokens. We have no matched float
  run to say whether the integer constraint costs anything at this scale.
- Scoring protocols differ between rows (GPT-3's prompts, harness versions, our `acc_norm` choices); differences of
  a point or two mean nothing.

## 11. What a reviewer would ask for

1. **A matched float baseline at d768 / 1.1B tokens.** Same architecture (triadic FFN + 2-trit cache), same data,
   tokenizer and schedule, bf16 / fp32 AdamW; plus a standard SwiGLU transformer at the same parameters. Without
   it the headline is "it trains", not "it trains as well". The d192 / d384 parity is the only matched evidence.
2. **Seeds.** Nearly every comparison is one seed. The parity margins at d192 (0.004 nats) are inside seed noise.
3. **Standard harness numbers.** lm-evaluation-harness on the same tasks, so rows are comparable with Pythia /
   SmolLM.
4. **Ablations of the integer pieces.** SR vs round-to-nearest, momentum, per-channel dW error scales, Q-formats.
   The repo has some at d192 (the momentum table, the gap diagnosis); a reviewer would want them at the largest
   scale.
5. **What float-free buys.** It is slower than MLX on the same Mac, so the argument has to be reproducibility (show
   a use, e.g. exact replay, verifiable training, bit-identical distributed runs), integer-only hardware, or energy.
   Bit-exactness was measured at smoke scale only ([reproducibility.md](reproducibility.md)).
6. **Measured speedups** for sparse pairs, and the decoder against a float baseline (llama.cpp / MLX at the same
   size).
7. **Positioning against the closest papers** named above: NITI / WAGEUBN / NITRO-D, GSQ-Tuning, EGGROLL, int-llm
   (training side); Pearce et al. (interpretability side); LLaMA Pro / MSG (growth); kNN-LM / infini-gram (memory).

## 12. Suggested positioning and possible papers

1. **"Float-free pretraining of a transformer language model, bit-exact on CPU and GPU"** (systems / numerics:
   MLSys, or an efficient-ML workshop). Content: the formats and bounds, the `srm` rule, the gap diagnosis (a
   wrong-unit bug, then per-channel dW scales, then momentum), d192 / d384 parity, the d768 run and the matched
   float baseline (needed). Claim: float-free and reproducible at no measured loss in quality. Do not claim speed.
   Highest novelty of the set, conditional on item 1 of section 11.
2. **"Reading a Tucker-bilinear FFN from its weights, exactly"** (interpretability workshop). The triadic FFN as the
   full-outer-product sibling of Pearce et al.'s bilinear MLP: M_u SVDs, exact integer attribution, matched-control
   ablations, the not-low-rank finding, fact editing in the cube. Needs the SwiGLU / elementwise-bilinear comparison
   at the same scale.
3. **Short notes or negative results.** Activation sparsity of bilinear pair codes; YaRN on an integer model; the
   n-gram side memory's gate result (a likelihood-trained gate does not learn to trust an exact cache); why
   ternary forks don't merge (accumulator flip noise).
4. **The tern language** as a tool / experience report: one integer-exact source for spec, CPU and GPU, interpreter
   simulation of GPU kernels with race detection, self-hosting. A blog post or a workshop paper (e.g. a
   PL-for-ML workshop), not a main-track PL paper.

The provisional equal-memory hypothesis (latent-free ternary beats float at fixed memory,
[equal_memory.md](equal_memory.md)) lost its only run so far and should not be positioned until the pre-registered
runs are done.

## 13. Addendum (2026-10-22): gaps filled for the paper

A second search for [paper/integer_ternary_training.md](paper/integer_ternary_training.md), covering the gaps the
first survey named: QAT foundations, recent integer-only training, ternary LLMs and latent-free successors,
deterministic training, integer softmax, diffusion LMs and hybrid objectives, growth (with quantization), experts,
and class-based heads. Tags as above. New entries are in "Sources" below, marked (2026-10-22).

**Corrected or sharpened readings.**

- **Section 1 (integer-only LM training).** The verdict stands, but the nearest competitors are closer than the
  first survey showed:
  - Shalby, Pittorino, Roveri, "Memory-Efficient Integer-Only Training of Deep Neural Networks" (arXiv 2610.16298,
    12 Oct 2026) **[V]**. Every tensor is INT8 with power-of-two exponents, and every operation, update included, is
    integer, with integer softmax and LayerNorm. ViT-Ti/B and ResNets on ImageNet. No language models, and no
    bit-exactness claim in the abstract. It removes "integer-only training of a *transformer*" as a distinguishing
    point; what remains is a *language model*, *pretraining*, ~10^8 parameters / 10^9 tokens, and bit-exactness
    across implementations.
  - OPEN-1B (Donaghy et al., Gensyn; arXiv 2609.17380, 15 Sep 2026) **[V]**. A 1B LM trained bitwise-reproducibly on
    heterogeneous hardware, in **floating point** with fixed reduction / batch / collective order. That is the
    larger reproducibility result. Ours differs in mechanism (integer, order-free), not in being first. Related float
    tools: RepOps / Verde (2025) **[V]**, RepDL (2025) **[V]**, DASH (ICLR 2026) **[V]**, Srivastava et al. (NeurIPS
    2024) **[V]**, Hawkeye (2026) **[V]**.
  - Novelty for item 1 stays **medium-high for the combination**, with these two papers named as the closest.
- **Latent-free trit update.** Earlier prior art beyond Bop: GXNOR-Net (Deng et al., Neural Networks 2018) **[V]**,
  ternary weights by discrete state transitions with no full-precision copy; Bop and Beyond (2021) **[V]**, with
  second-moment normalization before the threshold. Two concurrent items: TTF, "two-timescale threshold flips"
  (Eldeliği, a repository, Oct 2026, preprint promised) **[V]**, which flips ternary weights one level when an
  accumulator of Adam-normalized gradients crosses a threshold, ~1 byte per weight, claimed up to 23B, in float;
  and Σ∆-Sampler (Chen et al., arXiv 2610.22621) **[V]**, discrete binary / ternary updates through a noise-shaping
  loop, up to 2.7B. The trit update is an integer instance of this idea. Novelty **low**.
- **Section 4 (growth): still not novel, now with the closest exact precedent named.** Gesmundo & Maile,
  "Composable Function-preserving Expansions for Transformer Architectures" (2023) **[V]**: six exact
  transformations (MLP width, heads, head size, key size, hidden size, layers) under zero-initialization
  constraints. For hidden size they rescale the norm's parameters by √h / √ĥ. That is the real-arithmetic version of
  our base width D0, which keeps the norm's divisor instead (a rescaled gain would not reproduce the integer
  roundings). Also Network Morphism (Wei et al. 2016) **[V]**, exact morphs, and HyperCloning (Samragh et al. 2024)
  **[V]**, exact logits by duplicating the hidden state. The other session's framing, "a systems result, not a new
  technique", is right. **We found no function-preserving growth of quantized, binary, ternary or integer
  networks.** Queries: "function-preserving growth quantized binary ternary", "network morphism binary neural
  networks", "progressive growing BitNet ternary depth expansion", "growth low-bit quantized init larger from smaller
  exact". That absence is weak evidence; the integer case is a straightforward specialization.
- **The 2026 depth-growth paper** (arXiv 2608.13156): Ren et al., "Rethinking Normalization Placement for LLMs:
  Post-Norm under Curriculum Depth Growing", 13 Aug 2026 **[V]**. It appends randomly initialized blocks (not
  function-preserving, by design), resets the optimizer state and restarts warmup at every phase ("Resetting Adam
  momentum prevents statistics accumulated in the shallower phase from biasing the deeper network"), and finds
  post-norm better than pre-norm under growth (−0.033 CE). Our grow keeps the optimizer state by default (`--opt
  keep`); which is better here is untested. Unlu (arXiv 2604.04281, 2026) **[V]** argues growth should be judged as
  an operation on the whole training state.
- **Experts.** MoEfication (Zhang et al., Findings of ACL 2022) **[V]** states the identity "all experts selected
  ⇒ dense" (its Eq. 7); sparse upcycling (Komatsuzaki et al.) **[V]** is exact for copies under normalized routing.
  Our dense ↔ experts table (next_pretraining.md) restates these. The only integer-specific point is that rounding
  must come after the sum of the experts' partial sums. Novelty **low**. MoTE (2025) **[V]** is the only ternary
  upcycling paper found (new ternary experts, not function-preserving).
- **Block diffusion alongside next-token prediction.** Not new as an objective: Dual-objective Language Models
  (Samuel & Charpentier, ICLR 2026) **[V]** train one transformer on AR and masked-diffusion losses with only the
  input and mask changing, and TiDAR (Liu et al. 2025) **[V]** trains AR and diffusion losses jointly in one forward
  pass. BD3-LM (ICLR 2025) **[V]** is the layout used. Novelty of the integer version: **low** (exactness only).
- **Two-level head.** Goodman 2001 **[V]** is the method; a √V × √V two-level head for small LLMs is in Vennam et al.
  (NeurIPS 2024 workshop) **[V]**; adaptive softmax **[V]**, HLBL (Mnih & Hinton, NIPS 2008, not 2009) **[V]**,
  Mikolov et al. 2011 **[V]**. Binary code prediction (Oda et al., ACL 2017) **[V]** is the nearest coded-vocabulary
  precedent; we found nothing base-3. Novelty **low**.
- **Integer softmax.** Add Softermax (base-2 with online normalization, DAC 2021) **[V]**, I-ViT's Shiftmax (ICCV
  2023) **[V]**, FQ-ViT (2022) **[V]**, Lin et al. 2020 (fully 8-bit transformer inference) **[V]**, ConSmax (2024)
  **[V]**, IntAttention (2025) **[V]**. All inference. The base-2 exponent of next_pretraining.md is Softermax /
  Shiftmax's idea.
- **Exact block skipping.** FlexAttention (2024) **[V]** skips fully masked tiles through block masks;
  FlashAttention-2 **[V]** skips above the causal diagonal. Not new; in integers any re-tiling is also exact.

**Correction to a doc.** `tern/intref.py`'s `isoftmax` comment says the softmax sum is ≥ 2^30; it is ≥ iexp(0) =
1073682383 = 2^30 − 59441 (pointed out by the lean-proofs agent; the code is unaffected). Also found while writing
the paper: `iexp` is not monotone. It steps down by a relative 3.1e-5 at each octave boundary (16 places on
[−40 ln 2, 0]). No property of the softmax depends on monotonicity.

## Sources

[V] = page opened and details checked; [S] = search results / secondhand only.

- [V] Arora et al. 2023, Zoology (MQAR). <https://arxiv.org/abs/2312.04927>
- [V] Ben-younes, Cadene, Cord, Thome 2017, MUTAN. <https://arxiv.org/abs/1705.06676>
- [V] Berges et al. 2024, Memory Layers at Scale. <https://arxiv.org/abs/2412.09764>
- [V] Biderman et al. 2023, Pythia. <https://arxiv.org/abs/2304.01373>
- [V] Bricken & Pehlevan 2021, Attention Approximates Sparse Distributed Memory. <https://arxiv.org/abs/2111.05498>
- [V] Brown et al. 2020, Language Models are Few-Shot Learners. <https://arxiv.org/abs/2005.14165>
- [V] Chen, Goodfellow, Shlens 2015, Net2Net. <https://arxiv.org/abs/1511.05641>
- [V] Chen C. et al. 2021, bert2BERT. <https://arxiv.org/abs/2110.07143>
- [V] Chen S. et al. 2023, Position Interpolation. <https://arxiv.org/abs/2306.15595>
- [V] Chen T. et al. 2018, TVM. <https://arxiv.org/abs/1802.04799>
- [V] Das et al. 2024, Larimar. <https://arxiv.org/abs/2403.11901>
- [V] Ding et al. 2024, LongRoPE. <https://arxiv.org/abs/2402.13753>
- [V] Domingos 2025, Tensor Logic: The Language of AI. <https://arxiv.org/abs/2510.12269>
- [V] Du et al. 2024, Stacking Your Transformers. <https://arxiv.org/abs/2405.15319>
- [V] Dunefsky, Chlenski, Nanda 2024, Transcoders. <https://arxiv.org/abs/2406.11944>
- [V] Friedman, Wettig, Chen 2023, Learning Transformer Programs. <https://arxiv.org/abs/2306.01128>
- [V] Ghaffari et al. 2022, Is Integer Arithmetic Enough for Deep Learning Training? <https://arxiv.org/abs/2207.08822>
- [V] Grave, Joulin, Usunier 2016, Continuous Cache. <https://arxiv.org/abs/1612.04426>
- [V] Gupta et al. 2015, Deep Learning with Limited Numerical Precision. <https://arxiv.org/abs/1502.02551>
- [V] Hao et al. 2025, Low-Precision Training of LLMs (survey). <https://arxiv.org/abs/2505.01043>
- [V] He (Thinking Machines) 2025, Defeating Nondeterminism in LLM Inference. <https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/>
- [V] Helwegen et al. 2019, Latent Weights Do Not Exist (Bop). <https://arxiv.org/abs/1906.02107>
- [V] Hoffmann et al. 2022, Chinchilla. <https://arxiv.org/abs/2203.15556>
- [V] Hu et al. 2024, I-LLM. <https://arxiv.org/abs/2405.17849>
- [V] Hugging Face 2024, SmolLM blog. <https://huggingface.co/blog/smollm>
- [V] Kaushal et al. 2024, Spectra (TriLM). <https://arxiv.org/abs/2407.12327>
- [V] Khandelwal et al. 2019, kNN-LM. <https://arxiv.org/abs/1911.00172>
- [V] Kim et al. 2021, I-BERT. <https://arxiv.org/abs/2101.01321>
- [V] Lample et al. 2019, Product Keys. <https://arxiv.org/abs/1907.05242>
- [V] Lee et al. 2024, CATS. <https://arxiv.org/abs/2404.08763>
- [V] Li et al. 2022, The Lazy Neuron Phenomenon. <https://arxiv.org/abs/2210.06313>
- [V] Lindner et al. 2023, Tracr. <https://arxiv.org/abs/2301.05062>
- [V] Liu H. et al. 2023, LLaVA. <https://arxiv.org/abs/2304.08485>
- [V] Liu J. et al. 2024, Infini-gram. <https://arxiv.org/abs/2401.17377>
- [V] Liu J. et al. 2024, TEAL. <https://arxiv.org/abs/2408.14690>
- [V] Liu Z. et al. 2023, Deja Vu. <https://arxiv.org/abs/2310.17157>
- [V] Liu Z. et al. 2024, KIVI. <https://arxiv.org/abs/2402.02750>
- [V] Loshchilov et al. 2024, nGPT. <https://arxiv.org/abs/2410.01131>
- [V] Ma et al. 2024, BitNet b1.58. <https://arxiv.org/abs/2402.17764>
- [V] Ma et al. 2025, BitNet b1.58 2B4T. <https://arxiv.org/abs/2504.12285>
- [V] Micikevicius et al. 2022, FP8 Formats. <https://arxiv.org/abs/2209.05433>
- [V] Mirzadeh et al. 2023, ReLU Strikes Back. <https://arxiv.org/abs/2310.04564>
- [V] Modular, Mojo. <https://mojolang.org/>
- [V] nmicic, int-llm (2026). <https://github.com/nmicic/int-llm>
- [V] NVIDIA 2025, Pretraining LLMs with NVFP4. <https://arxiv.org/abs/2509.25149>
- [V] Overmann, TriadicMemory. <https://github.com/PeterOvermann/TriadicMemory>
- [V] Pearce, Dooms, Rigg, Oramas, Sharkey 2024, Bilinear MLPs. <https://arxiv.org/abs/2410.08417>
- [V] Peng B. et al. 2023, YaRN. <https://arxiv.org/abs/2309.00071>
- [V] Peng H. et al. 2023, FP8-LM. <https://arxiv.org/abs/2310.18313>
- [V] Pirillo, Colombo, Roveri 2024, NITRO-D. <https://arxiv.org/abs/2407.11698>
- [V] Ramsauer et al. 2020, Hopfield Networks is All You Need. <https://arxiv.org/abs/2008.02217>
- [V] Sarkar et al. 2025, Evolution Strategies at the Hyperscale (EGGROLL). <https://arxiv.org/abs/2511.16652>
- [V] Scellier & Bengio 2016, Equilibrium Propagation. <https://arxiv.org/abs/1602.05179>
- [V] Setun (Wikipedia). <https://en.wikipedia.org/wiki/Setun>
- [V] Sharkey 2023, Bilinear layers technical note. <https://arxiv.org/abs/2305.03452>
- [V] Shazeer 2020, GLU Variants Improve Transformer (PDF read; defines FFN_Bilinear). <https://arxiv.org/abs/2002.05202>
- [V] Shen et al. 2022, Staged Training. <https://arxiv.org/abs/2203.06211>
- [V] Song et al. 2024, ProSparse. <https://arxiv.org/abs/2402.13516>
- [V] Sun H. et al. 2024, zkLLM. <https://arxiv.org/abs/2404.16109>
- [V] Sun M. et al. 2024, Massive Activations. <https://arxiv.org/abs/2402.17762>
- [V] Tayaranian et al. 2022, Integer fine-tuning of PLMs. <https://arxiv.org/abs/2209.09815>
- [V] Telo (setnex-org). <https://codeberg.org/setnex-org/telo>
- [V] Tillet, Kung, Cox 2019, Triton (MAPL). <https://pldi19.sigplan.org/details/mapl-2019-papers/1/Triton-An-Intermediate-Language-and-Compiler-for-Tiled-Neural-Network-Computations>
- [V] Wang M. et al. 2020, NITI. <https://arxiv.org/abs/2009.13108>
- [V] Wang P. et al. 2023, LiGO. <https://arxiv.org/abs/2303.00980>
- [V] Weiss, Goldberg, Yahav 2021, RASP. <https://arxiv.org/abs/2106.06981>
- [V] Wu C. et al. 2024, LLaMA Pro (HTML read for the zero-init sentence). <https://arxiv.org/abs/2401.02415>
- [V] Wu Y. et al. 2022, Memorizing Transformers. <https://arxiv.org/abs/2203.08913>
- [V] Xi et al. 2023, Training Transformers with 4-bit Integers. <https://arxiv.org/abs/2306.11987>
- [V] Xi et al. 2024, Jetfire. <https://arxiv.org/abs/2403.12422>
- [V] Yadav et al. 2023, TIES-Merging. <https://arxiv.org/abs/2306.01708>
- [V] Yang et al. 2019, WAGEUBN. <https://arxiv.org/abs/1909.02384>
- [V] Yao et al. 2023, Masked Structural Growth. <https://arxiv.org/abs/2305.02869>
- [V] Yu et al. 2024, The Super Weight. <https://arxiv.org/abs/2411.07191>
- [V] Zhou et al. 2025, GSQ-Tuning. <https://arxiv.org/abs/2502.12913>
- [S] bloc97 2023, NTK-aware scaled RoPE (r/LocalLLaMA post; credited in YaRN and vLLM).
- [S] Fan, Cong, Wang 2017, A New Type of Neurons for Machine Learning (quadratic neurons). <https://arxiv.org/abs/1704.08362>
- [S] GPT-2 small lm-eval-harness numbers (as quoted in modelbench.md).
- [S] Jayakumar et al. 2020, Multiplicative Interactions and Where to Find Them (ICLR).
- [S] Jones, D. W., ternary data types for C. <https://homepage.divms.uiowa.edu/~jones/ternary/libtern.shtml>
- [S] Kuhn & De Mori 1990, A Cache-Based Natural Language Model for Speech Recognition, IEEE TPAMI 12(6).
- [S] Leroy 2009, Formal Verification of a Realistic Compiler, CACM 52(7).
- [S] Mnih & Hinton 2007 (the bilinear layer), as cited by Shazeer 2020.
- [S] Ragan-Kelley et al. 2013, Halide (PLDI).
- [S] SBTCVM (balanced-ternary VM).

### Added 2026-10-22 (section 13 and the paper)

Venues marked "(from memory)" were not shown on the page opened; the title, authors and date were checked.

Integer, low-precision and stochastic-rounding training:

- [V] Jacob et al. 2018, Quantization and Training of NNs for Efficient Integer-Arithmetic-Only Inference (CVPR, from memory). <https://arxiv.org/abs/1712.05877>
- [V] Courbariaux, Bengio, David 2015, BinaryConnect. <https://arxiv.org/abs/1511.00363>
- [V] Courbariaux et al. 2016, Binarized Neural Networks. <https://arxiv.org/abs/1602.02830>
- [V] Rastegari et al. 2016, XNOR-Net. <https://arxiv.org/abs/1603.05279>
- [V] Zhou et al. 2016, DoReFa-Net. <https://arxiv.org/abs/1606.06160>
- [V] Wu, Li, Chen, Shi 2018, WAGE: Training and Inference with Integers in DNNs (ICLR). <https://arxiv.org/abs/1802.04680>
- [V] Li et al. 2016, Ternary Weight Networks. <https://arxiv.org/abs/1605.04711>
- [V] Zhu, Han, Mao, Dally 2017, Trained Ternary Quantization (ICLR). <https://arxiv.org/abs/1612.01064>
- [V] Deng et al. 2018, GXNOR-Net (Neural Networks 100). <https://arxiv.org/abs/1705.09283>
- [V] Bengio, Léonard, Courville 2013, the straight-through estimator. <https://arxiv.org/abs/1308.3432>
- [V] Esser et al. 2020, LSQ (ICLR). <https://arxiv.org/abs/1902.08153>
- [V] Choi et al. 2018, PACT. <https://arxiv.org/abs/1805.06085>
- [V] Banner et al. 2018, Scalable Methods for 8-bit Training. <https://arxiv.org/abs/1805.11046>
- [V] Wang N. et al. 2018, Training DNNs with 8-bit Floating Point Numbers (NeurIPS). <https://arxiv.org/abs/1812.08011>
- [V] Sun X. et al. 2019, HFP8 (NeurIPS). <https://mlanthology.org/neurips/2019/sun2019neurips-hybrid>
- [V] Sun X. et al. 2020, Ultra-Low Precision 4-bit Training (NeurIPS). <https://proceedings.neurips.cc/paper/2020/hash/13b919438259814cd5be8cb45877d577-Abstract.html>
- [V] Zhu F. et al. 2019, Towards Unified INT8 Training for CNNs. <https://arxiv.org/abs/1912.12607>
- [V] Zhao K. et al. 2021, Distribution Adaptive INT8 Quantization (AAAI). <https://arxiv.org/abs/2102.04782>
- [V] Kalamkar et al. 2019, A Study of BFLOAT16. <https://arxiv.org/abs/1905.12322>
- [V] Guo et al. 2024, Towards Accurate and Efficient Sub-8-Bit Integer Training. <https://arxiv.org/abs/2411.10948>
- [V] Song, Lin 2022, PocketNN. <https://arxiv.org/abs/2201.02863>
- [V] Anada et al. 2025, PRIOT. <https://arxiv.org/abs/2503.16860>
- [S] Hu et al. 2025, Tin-Tin (integer on-MCU training). arXiv 2504.09405.
- [V] Li Z. et al. 2023, QFT: Quantized Full-parameter Tuning of LLMs. <https://arxiv.org/abs/2310.07147>
- [V] Ozkara, Yu, Park 2025, Stochastic Rounding for LLM Training (AISTATS). <https://arxiv.org/abs/2502.20566>
- [V] Liu et al. 2025, Training with Fewer Bits: Edge LLM Training with Stochastic Rounding. <https://arxiv.org/abs/2511.00874>
- [V] Shalby, Pittorino, Roveri 2026, Memory-Efficient Integer-Only Training of Deep Neural Networks. <https://arxiv.org/abs/2610.16298>

Integer softmax and attention (inference):

- [V] Lin Y. et al. 2020, Towards Fully 8-bit Integer Inference for the Transformer (IJCAI). <https://arxiv.org/abs/2009.08034>
- [V] Lin Y. et al. 2022, FQ-ViT (IJCAI). <https://arxiv.org/abs/2111.13824>
- [V] Li, Gu 2023, I-ViT (ICCV). <https://arxiv.org/abs/2207.01405>
- [V] Marchisio et al. 2023, SwiftTron (IJCNN). <https://arxiv.org/abs/2304.03986>
- [V] Stevens et al. 2021, Softermax (DAC). <https://arxiv.org/abs/2103.09301>
- [V] Liu S. et al. 2024, ConSmax (ICCAD). <https://arxiv.org/abs/2402.10930>
- [V] Zhong et al. 2025, IntAttention. <https://arxiv.org/abs/2511.21513>
- [V] Danopoulos et al. 2026, Taming the Exponential (HCCS). <https://arxiv.org/abs/2604.02292>

Ternary and 1-bit LLMs, optimizer states, latent-free training:

- [V] Wang H. et al. 2023, BitNet. <https://arxiv.org/abs/2310.11453>
- [V] Wang H. et al. 2024, BitNet a4.8. <https://arxiv.org/abs/2411.04965>
- [V] Wang H. et al. 2025, BitNet v2. <https://arxiv.org/abs/2504.18415>
- [V] Wang J. et al. 2024, 1-bit AI Infra / bitnet.cpp. <https://arxiv.org/abs/2410.16144>
- [V] Chen T. et al. 2024, TernaryLLM. <https://arxiv.org/abs/2406.07177>
- [V] Zhang W. et al. 2020, TernaryBERT (EMNLP). <https://arxiv.org/abs/2009.12812>
- [V] Bai et al. 2020, BinaryBERT. <https://arxiv.org/abs/2012.15701>
- [V] Zhu R.-J. et al. 2024, Scalable MatMul-free Language Modeling. <https://arxiv.org/abs/2406.02528>
- [V] Vaidhya et al. 2025, Spectra 1.1. <https://arxiv.org/abs/2506.23025>
- [V] Liu Z. et al. 2025, ParetoQ (NeurIPS). <https://arxiv.org/abs/2502.02631>
- [V] Nielsen et al. 2025, Continual QAT from 16-bit to 1.58-bit. <https://arxiv.org/abs/2502.11895>
- [V] Nielsen, Galke, Schneider-Kamp 2024, When are 1.58 bits enough? <https://arxiv.org/abs/2411.05882>
- [V] Nielsen, Schneider-Kamp 2024, BitNet b1.58 Reloaded. <https://arxiv.org/abs/2407.09527>
- [V] Panferov et al. 2025, QuEST. <https://arxiv.org/abs/2502.05003>
- [V] Huang et al. 2025, Tequila. <https://arxiv.org/abs/2509.23809>
- [V] Huang et al. 2026, Sherry. <https://arxiv.org/abs/2601.07892>
- [V] Xiao et al. 2025, PTQTP. <https://arxiv.org/abs/2509.16989>
- [V] Dettmers et al. 2022, 8-bit Optimizers (ICLR). <https://arxiv.org/abs/2110.02861>
- [V] Li B., Chen, Zhu 2023, Memory Efficient Optimizers with 4-bit States (NeurIPS). <https://arxiv.org/abs/2309.01507>
- [V] Suarez-Ramirez et al. 2021, A Bop and Beyond. <https://arxiv.org/abs/2104.05124>
- [V] Quist, Li, van Gemert 2023, weight-magnitude hyperparameters in binary networks (ICLR). <https://arxiv.org/abs/2303.02452>
- [V] Nguyen et al. 2024, B⊕LD: Boolean Logic Deep Learning (NeurIPS). <https://arxiv.org/abs/2405.16339>
- [V] Chen Z. et al. 2026, Noise-shaped Sampling and Annealing (Σ∆-Sampler). <https://arxiv.org/abs/2610.22621>
- [V] Eldeliği 2026, TTF: two-timescale threshold flips (repository; no paper yet). <https://github.com/oguzeldereli/ttf-ternary>

Determinism and verifiable training:

- [V] Zhuang et al. 2021, Randomness in Neural Network Training. <https://arxiv.org/abs/2106.11872>
- [V] Nagarajan, Warnell, Stone 2018, Deterministic Implementations for Reproducibility in Deep RL. <https://arxiv.org/abs/1809.05676>
- [V] Pham et al. 2020, Problems and Opportunities in Training DL Software Systems (ASE). <https://conf.researchr.org/details/ase-2020/ase-2020-papers/13/Problems-and-Opportunities-in-Training-Deep-Learning-Software-Systems-An-Analysis-of>
- [S] Demmel, Nguyen 2013, Fast Reproducible Floating-Point Summation (ARITH 21).
- [V] Demmel, Ahrens, Nguyen 2016, Efficient Reproducible Floating Point Summation and BLAS (UCB/EECS-2016-121). <https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-121.html>
- [V] Jia et al. 2021, Proof-of-Learning (IEEE S&P). <https://arxiv.org/abs/2103.05633>
- [V] Srivastava, Arora, Boneh 2024, Optimistic Verifiable Training by Controlling Hardware Nondeterminism (NeurIPS). <https://arxiv.org/abs/2403.09603>
- [V] Arun et al. 2025, Verde / RepOps. <https://arxiv.org/abs/2502.19405>
- [V] Xie, Zhang, Chen 2025, RepDL. <https://arxiv.org/abs/2510.09180>
- [V] Qiang et al. 2026, DASH: Deterministic Attention Scheduling (ICLR). <https://arxiv.org/abs/2601.21824>
- [V] Zhang Z. et al. 2025, Deterministic Inference across Tensor Parallel Sizes. <https://arxiv.org/abs/2511.17826>
- [V] Yuan et al. 2025, Numerical Sources of Nondeterminism in LLM Inference. <https://arxiv.org/abs/2506.09501>
- [V] Cooper et al. 2026, Mitigation of LLM Inference Nondeterminism Across GPU Architectures. <https://arxiv.org/abs/2609.25624>
- [V] Badash et al. 2026, Hawkeye: Reproducing GPU-Level Non-Determinism. <https://arxiv.org/abs/2603.20421>
- [V] Donaghy et al. 2026, OPEN-1B: A Fully Auditable Training Run. <https://arxiv.org/abs/2609.17380>

Diffusion LMs and hybrid objectives:

- [V] Austin et al. 2021, D3PM. <https://arxiv.org/abs/2107.03006>
- [V] Lou, Meng, Ermon 2023, SEDD (ICML 2024). <https://arxiv.org/abs/2310.16834>
- [V] Sahoo et al. 2024, MDLM (NeurIPS). <https://arxiv.org/abs/2406.07524>
- [V] Shi et al. 2024, MD4 (NeurIPS). <https://arxiv.org/abs/2406.04329>
- [V] Ou et al. 2024, RADD. <https://arxiv.org/abs/2406.03736>
- [V] Arriola et al. 2025, Block Diffusion (BD3-LM; ICLR). <https://arxiv.org/abs/2503.09573>
- [V] Nie et al. 2025, LLaDA. <https://arxiv.org/abs/2502.09992>
- [V] Ye et al. 2025, Dream 7B. <https://arxiv.org/abs/2508.15487>
- [V] Cheng et al. 2025, SDAR. <https://arxiv.org/abs/2510.06303>
- [V] Wu C. et al. 2025, Fast-dLLM. <https://arxiv.org/abs/2505.22618>
- [V] Sahoo et al. 2025, Esoteric Language Models (ICML 2026). <https://arxiv.org/abs/2506.01928>
- [V] Huang, Tang 2025, CtrlDiff. <https://arxiv.org/abs/2505.14455>
- [V] Liu J. et al. 2025, TiDAR. <https://arxiv.org/abs/2511.08923>
- [V] Samuel, Charpentier 2025, Dual-objective Language Models (ICLR 2026). <https://arxiv.org/abs/2512.14549>
- [V] Karami, Ghodsi 2026, Auto-Regressive Masked Diffusion Models (AISTATS). <https://arxiv.org/abs/2601.16971>
- [V] Gong S. et al. 2024, Scaling Diffusion LMs via Adaptation from AR Models (ICLR 2025). <https://arxiv.org/abs/2410.17891>
- [V] Chen B. et al. 2024, Diffusion Forcing. <https://arxiv.org/abs/2407.01392>
- [V] Chang et al. 2022, MaskGIT. <https://arxiv.org/abs/2202.04200>
- [S] Uria et al. 2014, A Deep and Tractable Density Estimator (orderless NADE; ICML).
- [V] Tay et al. 2022, UL2. <https://arxiv.org/abs/2205.05131>
- [V] Du Z. et al. 2021, GLM (ACL 2022). <https://arxiv.org/abs/2103.10360>
- [V] Yang Z. et al. 2019, XLNet. <https://arxiv.org/abs/1906.08237>
- [V] Raffel et al. 2019, T5. <https://arxiv.org/abs/1910.10683>
- [V] Bavarian et al. 2022, Fill in the Middle. <https://arxiv.org/abs/2207.14255>
- [V] Aghajanyan et al. 2022, CM3. <https://arxiv.org/abs/2201.07520>
- [V] Song K. et al. 2019, MASS (ICML). <https://arxiv.org/abs/1905.02450>

Growth and experts:

- [V] Ren et al. 2026, Rethinking Normalization Placement for LLMs: Post-Norm under Curriculum Depth Growing. <https://arxiv.org/abs/2608.13156>
- [V] Gong L. et al. 2019, Efficient Training of BERT by Progressively Stacking (ICML). <https://proceedings.mlr.press/v97/gong19a.html>
- [V] Wei T. et al. 2016, Network Morphism. <https://arxiv.org/abs/1603.01670>
- [V] Gesmundo, Maile 2023, Composable Function-preserving Expansions for Transformer Architectures (HTML read for the norm rescale). <https://arxiv.org/abs/2308.06103>
- [V] Samragh et al. 2024, Scaling Smart (HyperCloning). <https://arxiv.org/abs/2409.12903>
- [V] Pan Y. et al. 2024, Apollo. <https://arxiv.org/abs/2401.09192>
- [V] Reddi et al. 2023, Efficient Training of LMs using Few-Shot Learning (ICML). <https://proceedings.mlr.press/v202/j-reddi23a.html>
- [V] Unlu 2026, Preservation Is Not Enough for Width Growth. <https://arxiv.org/abs/2604.04281>
- [V] Komatsuzaki et al. 2022, Sparse Upcycling. <https://arxiv.org/abs/2212.05055>
- [V] Zhang Z. et al. 2022, MoEfication (Findings of ACL). <https://arxiv.org/abs/2110.01786>
- [V] Zhu T. et al. 2024, LLaMA-MoE. <https://arxiv.org/abs/2406.16554>
- [V] Pei et al. 2026, Analytical FFN-to-MoE Restructuring (ACL). <https://arxiv.org/abs/2502.04416>
- [V] Broveak et al. 2026, Spectral-MoE. <https://arxiv.org/abs/2610.19232>
- [V] Nakamura et al. 2025, Drop-Upcycling (ICLR). <https://arxiv.org/abs/2502.19261>
- [V] Sukhbaatar et al. 2024, Branch-Train-MiX. <https://arxiv.org/abs/2403.07816>
- [V] Jiang A. et al. 2024, Mixtral of Experts. <https://arxiv.org/abs/2401.04088>
- [V] Wang H. et al. 2025, MoTE: Mixture of Ternary Experts. <https://arxiv.org/abs/2506.14435>
- [V] Shravan 2026, Reversible Foundations (state-preserving scaling to a 120B MoE). <https://arxiv.org/abs/2606.07404>

Output layers:

- [V] Goodman 2001, Classes for Fast Maximum Entropy Training (ICASSP). <https://arxiv.org/abs/cs/0108006>
- [V] Morin, Bengio 2005, Hierarchical Probabilistic NNLM (AISTATS). <https://proceedings.mlr.press/r5/morin05a.html>
- [V] Mnih, Hinton 2008, A Scalable Hierarchical Distributed Language Model (NIPS 21). <https://papers.nips.cc/paper/3583-a-scalable-hierarchical-distributed-language-model>
- [V] Mikolov et al. 2011, Extensions of Recurrent Neural Network Language Model (ICASSP). <https://www.fit.vut.cz/research/publication/9658>
- [V] Grave et al. 2017, Efficient softmax approximation for GPUs (ICML). <https://arxiv.org/abs/1609.04309>
- [V] Chen W., Grangier, Auli 2015, Strategies for Training Large Vocabulary NLMs. <https://arxiv.org/abs/1512.04906>
- [V] Yang Z. et al. 2018, Breaking the Softmax Bottleneck (ICLR). <https://arxiv.org/abs/1711.03953>
- [V] Oda et al. 2017, NMT via Binary Code Prediction (ACL). <https://aclanthology.org/P17-1079/>
- [V] Vennam, Joishy, Kumaraguru 2024, LLM Vocabulary Compression for Low-Compute Environments. <https://arxiv.org/abs/2411.06371>
- [V] Wu Z. et al. 2026, Tree-Structured Diffusion Language Model. <https://arxiv.org/abs/2604.03537>
- [V] Reif, Kaplan, Schwartz 2026, CoBPE. <https://arxiv.org/abs/2610.05597>

Local / global attention and tile skipping:

- [V] Child et al. 2019, Sparse Transformers. <https://arxiv.org/abs/1904.10509>
- [V] Beltagy, Peters, Cohan 2020, Longformer. <https://arxiv.org/abs/2004.05150>
- [V] Zaheer et al. 2020, Big Bird (NeurIPS). <https://arxiv.org/abs/2007.14062>
- [V] Jiang A. et al. 2023, Mistral 7B. <https://arxiv.org/abs/2310.06825>
- [V] Gemma Team 2024, Gemma 2. <https://arxiv.org/abs/2408.00118>
- [V] Gemma Team 2025, Gemma 3. <https://arxiv.org/abs/2503.19786>
- [V] Dao et al. 2022, FlashAttention. <https://arxiv.org/abs/2205.14135>
- [V] Dao 2023, FlashAttention-2. <https://arxiv.org/abs/2307.08691>
- [V] Dong et al. 2024, Flex Attention. <https://arxiv.org/abs/2412.05496>
