# SAE research notes: the state of the art, and what it means for the TopK and ternary SAEs

**Status: provisional** — the measured options are from 2M training rows (200k distinct) at one seed; the doc itself notes the ranking may change at 50M rows, which has not been run. See [research_status.md](research_status.md).

A survey (October 2026) of sparse-autoencoder training and evaluation, and of sign / binary / ternary codes, for
`sae/` (docs/sae.md): a TopK baseline and the ternary-code SAEs `trit` (k signs, a per-token least-squares scale)
and `trit2` (levels ±1, ±2). The smoke-run problem it starts from: at m = 16384, k = 32 on layer 6 of the d768
hybrid LM, trit had FVU 0.115 with 29% dead latents against TopK's 0.070 and 4%. Measurements of the changes that
came out of it are at the end.

## The survey

### TopK and its recipe

- **Gao et al. 2024, "Scaling and evaluating sparse autoencoders"** ([arXiv:2406.04093](https://arxiv.org/abs/2406.04093)).
  z = TopK(W_enc (x − b_pre)), x̂ = W_dec z + b_pre. AuxK: the residual x − x̂ reconstructed from the k_aux ≈ d/2
  most active *dead* latents (no activation in 10M tokens), weight 1/32. Encoder initialized to the decoder's
  transpose, b_pre to the geometric median of a sample; unit-norm decoder rows renormalized each step with the
  gradient's parallel component removed; lr ∝ 1/√m; Adam ε 6.25e-10. Tied init and AuxK together are what brought
  dead latents down (7% at 16M latents). Multi-TopK (L(k) + L(4k)/8) for codes usable at other k.
  *Ours already had all of this except the geometric median (b_dec = the mean).*
- **BatchTopK** (Bussmann, Leask, Nanda 2024, [arXiv:2412.06410](https://arxiv.org/abs/2412.06410)). The B·k
  largest activations of the batch instead of k per row, so hard tokens get more latents and easy ones fewer;
  inference uses a threshold θ = the average over training batches of the smallest kept activation. Lower NMSE and
  CE degradation than TopK at the same mean L0 (GPT-2 small, Gemma-2-2B); about JumpReLU's level.
- **JumpReLU / Gemma Scope** (Rajamanoharan et al. 2024, [arXiv:2407.14435](https://arxiv.org/abs/2407.14435);
  Lieberum et al. 2024, [arXiv:2408.05147](https://arxiv.org/abs/2408.05147)). z·H(z − θ) with a learned per-latent
  θ and an L0 penalty, trained through a rectangle-kernel pseudo-derivative (bandwidth 0.001) that gives gradient
  only to pre-activations near the threshold. Inputs scaled to unit mean squared norm, unit-norm decoder, tied init.
  Matches or beats Gated / TopK at equal L0.
- **Gated SAEs** (Rajamanoharan et al. 2024, [arXiv:2404.16014](https://arxiv.org/abs/2404.16014)). Separates which
  latents fire (the gate) from how much (a magnitude path tied to the gate up to a per-latent exp(r_mag)); about half
  the L0 for the same reconstruction as a ReLU SAE. The per-latent magnitude is what a sign code lacks.
- **Matryoshka SAEs** (Bussmann et al. 2025, [arXiv:2503.17547](https://arxiv.org/abs/2503.17547); Nabeshima 2024,
  [post](https://www.alignmentforum.org/posts/zbebxYCqsryPALh8C/matryoshka-sparse-autoencoders)). The loss sums the
  reconstructions of nested prefixes of the dictionary (fixed groups, with BatchTopK). Absorption drops from 0.49
  to 0.05 at a ~2-point cost in explained variance; best on SAEBench's concept-detection metrics. For codes used as
  SDRs a prefix is a coarser code of the same row.

### Dead latents and the Anthropic recipe

- **Resampling** (Bricken et al. 2023, [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features/index.html)):
  dead neurons re-initialized to (normalized) inputs drawn with probability ∝ loss², encoder at 0.2 × the alive
  mean norm, Adam state reset; causes loss spikes. **Ghost grads** (Jan 2024 update) were retracted in March 2024.
  AuxK is the current standard.
- **Anthropic April 2024 update** ([link](https://transformer-circuits.pub/2024/april-update/index.html)): the
  penalty λ Σ |f_i| ‖W_d,i‖ with *unconstrained* decoder norms ("the most important change"), data scaled so
  E‖x‖ = √d, W_e = W_dᵀ, lr decayed linearly to 0 over the last 20%, gradient clipping 1; < 1% dead without
  resampling.

### Training against the model and evaluation

- **End-to-end SAEs** (Braun et al. 2024, [arXiv:2405.12241](https://arxiv.org/abs/2405.12241)): KL to the model's
  output (+ downstream-layer MSE): less than half the L0 for the same CE, worse local MSE. **KL+MSE finetune for the
  last few % of tokens** (Karvonen 2025, [arXiv:2503.17272](https://arxiv.org/abs/2503.17272)): 20–50% of the CE gap
  closed for ReLU and TopK SAEs. **LoRA on the model** (Chen et al. 2025, [arXiv:2501.19406](https://arxiv.org/abs/2501.19406)).
- **Transcoders** (Dunefsky et al. 2024, [arXiv:2406.11944](https://arxiv.org/abs/2406.11944)), **skip transcoders**
  (Paulo et al. 2025, [arXiv:2501.18823](https://arxiv.org/abs/2501.18823): a linear skip term lowers the loss at no
  interpretability cost), **crosscoders** (Anthropic, [Oct 2024](https://transformer-circuits.pub/2024/crosscoders/index.html)).
- **SAEBench** (Karvonen et al. 2025, [arXiv:2503.09532](https://arxiv.org/abs/2503.09532)): the sparsity–fidelity
  frontier does not predict the downstream metrics (absorption, probing, autointerp, unlearning...).
  **Feature absorption** (Chanin et al. 2024, [arXiv:2409.14507](https://arxiv.org/abs/2409.14507)). FVU conventions
  differ (Gao: over ‖x − mean‖², ours too; Anthropic's normalized MSE: over ‖x‖²); loss recovered against mean
  ablation (ours) is stricter than against zero ablation.

### Binary, ternary and sign codes

- **Binary Sparse Coding for Interpretability** (Quirke, Shabalin, Belrose 2025, [arXiv:2509.25596](https://arxiv.org/abs/2509.25596)):
  the closest prior work: TopK whose kept latents are set to 1, a sigmoid STE (temperature 2), no per-latent
  magnitude. FVU and CE clearly worse than continuous codes, many dead latents (no AuxK), and *ultra-high-frequency*
  latents (the top one on > 50% of tokens). Our symptoms, minus the high-frequency latents (our signs make a latent's
  two polarities two features, and the least-squares scale absorbs the norm).
- **Binary Autoencoder** (Cho et al. 2025, [arXiv:2509.20997](https://arxiv.org/abs/2509.20997)): 0/1 codes with a
  sigmoid surrogate gradient plus minibatch entropy and covariance penalties against dense and dead features.
- **Sign-aware Gated SAE / Bi-JumpReLU** (Wieciech et al. 2026, [arXiv:2605.28149](https://arxiv.org/abs/2605.28149)):
  a signed latent (± along one decoder direction) matches a full-width SAE at half the width with far fewer dead
  latents: supports signed codes.
- **Codebook features** (Tamkin et al. 2023, [arXiv:2310.17230](https://arxiv.org/abs/2310.17230)): a sum of the top
  k unit codes by cosine (our sign code without signs or scale), trained with the LM loss; many dead codes.
- **Sparse ternary codes** (Ferdowsi, Voloshynovskiy et al. 2017, [arXiv:1701.07675](https://arxiv.org/abs/1701.07675)):
  thresholded random projections to {−1, 0, +1}; at equal entropy ternary keeps more information than dense binary.
  **FlyHash** (Dasgupta et al., Science 2017) / **BioHash** ([arXiv:2001.04907](https://arxiv.org/abs/2001.04907)):
  sparse expansion + winner-take-all; **Kleyko & Rachkovskij** ([arXiv:2501.14741](https://arxiv.org/abs/2501.14741)).
  **Numenta** ([arXiv:1903.11257](https://arxiv.org/abs/1903.11257)): k-WTA with *boosting* (duty-cycle homeostasis)
  so every unit is used. **Rank-order N-of-M codes for SDM from SAE features** (Bose 2026,
  [arXiv:2607.02967](https://arxiv.org/abs/2607.02967)): graded codes help the memory, an argument for trit2.

### Straight-through estimators

STE (Bengio et al. 2013, [arXiv:1308.3432](https://arxiv.org/abs/1308.3432)), hard-tanh STE of BNNs
([arXiv:1602.02830](https://arxiv.org/abs/1602.02830)); **XNOR-Net** ([arXiv:1603.05279](https://arxiv.org/abs/1603.05279):
per-channel least-squares α = ‖W‖₁/n, our per-token s is the analogue); **LSQ** ([arXiv:1902.08153](https://arxiv.org/abs/1902.08153):
a learned step whose gradient is scaled by 1/√(N Q)); **BitNet b1.58** ([arXiv:2402.17764](https://arxiv.org/abs/2402.17764):
absmean ternarization); **DSQ** ([arXiv:1908.05033](https://arxiv.org/abs/1908.05033)) and **ReSTE**
([arXiv:2308.06689](https://arxiv.org/abs/2308.06689)): soft quantizers annealed to hard; **QuantNoise**
([arXiv:2004.07320](https://arxiv.org/abs/2004.07320)): quantize a random part each step; Gumbel-softmax
([arXiv:1611.01144](https://arxiv.org/abs/1611.01144)), relaxed subset sampling ([arXiv:1901.10517](https://arxiv.org/abs/1901.10517)),
OT top-k ([arXiv:2002.06504](https://arxiv.org/abs/2002.06504)); **ST meets sparse recovery**
([arXiv:2301.13584](https://arxiv.org/abs/2301.13584)).

## What applies to us

Why a ternary SAE loses latents: its forward does not depend on a latent's encoder norm (only the ranking of
|pre| and the sign do), so nothing in the reconstruction loss holds the encoder norms together. In TopK a latent
whose activation is too big is pushed down *and stays in contention with a small activation*; a ternary latent that
is selected always contributes its full ±s·d_i, so a marginal latent is harmful whenever it fires, is pushed out of
the top k, and then gets no gradient again. Three remedies follow, each an option now:

1. remove the free degree of freedom: select on |pre_i| / rms_i (a running RMS per latent; `--pre-norm`), a
   z-score-like selection that is also a form of usage homeostasis (Numenta's boosting);
2. let a marginal latent be weak: a learned per-latent gain g_i in the decoder (`--gain`; the Gated SAE's r_mag,
   Anthropic's free decoder norms, XNOR's per-channel α), the code itself staying ternary;
3. train first with graded codes and anneal to the levels (`--anneal F`: the forward's codes are
   α·level + (1 − α)·|pre|/t over the first F of training; DSQ / ReSTE-style), so early training behaves like a
   (signed) TopK SAE.

Plus resampling (`--resample-every N`), BatchTopK (`--select batch`, both kinds), the geometric-median b_dec
(`--b-dec median`) and Matryoshka prefixes (`--matryoshka 1024,4096`).

## Ranked changes

In the order of expected value (✓ implemented on this branch, with the smoke-run evidence below):

Ternary SAEs:

1. ✓ **Per-latent normalized selection** (`--pre-norm`): the dead-latent fix (29% → 8% alone, → 2% combined).
2. ✓ **Per-latent gain** (`--gain`): the largest FVU gain of a single option (0.115 → 0.103). Raises the overlap of
   unrelated codes on its own (some latents fire more); combined with pre-norm the codes are the most SDR-like.
3. ✓ **Magnitude → sign annealing** (`--anneal 0.5`): 0.115 → 0.108 alone; additive with 1 and 2.
4. ✓ **BatchTopK** (`--select batch`): slightly better FVU and spliced loss for trit at the cost of exactly-k codes
   (a triadic export takes the top p by |pre| anyway); default stays per-token for constant-density SDRs.
5. ✓ **Resampling** (`--resample-every`): helps alone (dead 13%), redundant once 1–3 are on.
6. **A short KL + MSE finetune** (Karvonen 2025) through the integer model, or LoRA of the model: 20–50% of the CE
   gap in the literature; needs gradients through the integer model's later layers (not implemented).
7. **A linear skip term** W_skip x (skip transcoders): lets the code spend its k signs on the nonlinear part; worth
   a try but it weakens the "the code is the representation" property the triadic memory relies on.
8. **JumpReLU-style selection gradient** (a kernel window around the k-th |pre|, so latents just outside the top k
   get gradient) and **LSQ-scaled STE**: principled replacements for the 1/t heuristic; untested.
9. Usage homeostasis by an entropy penalty (BAE) or Numenta boosting: pre-norm already gets the dead fraction to
   TopK's level, so lower priority.

TopK baseline:

1. ✓ **BatchTopK** (`--select batch`): the literature's main improvement at fixed L0; here dead 4% → 1.6% at an
   FVU within noise (+0.0014) after 500 steps. The papers' gains show over long runs; keep it for the 50M-row run.
2. ✓ **Geometric-median b_dec** (`--b-dec median`): no measurable effect (the residual stream's mean is not
   outlier-dominated after the input normalization).
3. ✓ **Matryoshka** (`--matryoshka`): costs 0.005 FVU as reported; worth it only for absorption / coarse-to-fine
   codes (it doubles the overlap of unrelated codes: the first latents are general).
4. Already had: AuxK, tied init, unit-norm decoder with gradient projection, lr ∝ 1/√m, input norm scaling, linear
   decay over the last 20%. Not done: gradient clipping, the KL finetune (as above), multi-TopK.

## Measurements

Smoke setup: layer 6 of `runs/mix-d768-l12/step_07324` (not decayed), 204800 training rows (data/mix train.bin,
i16s) and 32768 held-out rows (valid.bin, int32), m = 16384, k = 32, 500 steps × 4096 rows (10 passes: this
measures early training, not converged SAEs), `--dead-tokens 1000000`, seed 0. FVU / dead on the held-out rows; the
spliced loss over 16 windows of valid.bin (16384 tokens) in the integer model: clean 3.9334, mean ablation 8.0810.
Overlaps: mean shared active latents for random / adjacent / same-token / different-token row pairs (a random code
pair shares 0.06).

| SAE | options | FVU | dead | L0 | overlaps | spliced loss (Δ) | recovered |
|---|---|---|---|---|---|---|---|
| topk (old) | | 0.0699 | 0.040 | 32.0 | 1.01 / 2.28 / 23.2 / 0.88 | 3.9925 (+0.059) | 0.986 |
| topk | `--select batch` | 0.0714 | 0.016 | 32.1 | 0.76 / 1.82 / 23.1 / 0.66 | 3.9931 (+0.060) | 0.986 |
| topk | `--select batch --b-dec median` | 0.0716 | 0.015 | 32.2 | 0.79 / 1.80 / 23.2 / 0.68 | 3.9942 (+0.061) | 0.985 |
| topk | `--select batch --matryoshka 1024,4096` | 0.0760 | 0.024 | 32.4 | 1.24 / 2.48 / 22.8 / 1.15 | | |
| trit (old) | | 0.1154 | 0.294 | 32 | 0.42 / 0.87 / 26.7 / 0.23 | 4.0428 (+0.109) | 0.974 |
| trit | `--pre-norm` | 0.1157 | 0.076 | 32 | 0.30 / 0.61 / 26.4 / 0.12 | 4.0382 (+0.105) | 0.975 |
| trit | `--anneal 0.5` | 0.1077 | 0.173 | 32 | 0.43 / 0.96 / 26.3 / 0.25 | 4.0294 (+0.096) | 0.977 |
| trit | `--gain` | 0.1027 | 0.225 | 32 | 0.75 / 1.26 / 27.0 / 0.58 | 4.0226 (+0.089) | 0.978 |
| trit | `--resample-every 50` | 0.1042 | 0.130 | 32 | 0.34 / 0.77 / 26.8 / 0.16 | 4.0284 (+0.095) | 0.977 |
| **trit** | `--pre-norm --gain --anneal 0.5` | **0.0958** | **0.017** | 32 | 0.23 / 0.56 / 25.7 / 0.09 | 4.0176 (+0.084) | 0.980 |
| trit | the same + `--resample-every 50` | 0.0957 | 0.018 | 32 | 0.23 / 0.56 / 25.8 / 0.09 | | |
| trit | the same with `--anneal 0.8` | 0.0957 | 0.023 | 32 | 0.23 / 0.59 / 25.4 / 0.09 | | |
| trit | the same + `--select batch` | 0.0935 | 0.029 | 32.9 | 0.18 / 0.46 / 23.9 / 0.13 | 4.0113 (+0.078) | 0.981 |
| trit2 (old) | | 0.1001 | 0.258 | 32 | 0.49 / 1.02 / 26.6 / 0.30 | 4.0227 (+0.089) | 0.979 |
| **trit2** | `--pre-norm --gain --anneal 0.5` | **0.0885** | **0.015** | 32 | 0.25 / 0.57 / 25.9 / 0.09 | 4.0099 (+0.076) | 0.982 |

Noise: a second seed of the old configurations gives trit 0.1157 / dead 0.304 and topk 0.0700 / 0.038, so
seed-to-seed FVU differences are ~0.0003 here and the gains above (0.01–0.02) are well outside them; the spliced
loss is over 16k tokens only (differences below ~0.005 nats are not meaningful). All of this is 2M training rows
on 200k distinct rows (held-out FVU is ~0.015–0.02 above the training FVU); the ranking may change at 50M rows,
where TopK's BatchTopK gains are reported and where the dead-latent window is the default 10M tokens.

Summary: the ternary SAE's gap to TopK went from +0.046 to +0.026 FVU (trit) and +0.019 (trit2), and from +0.050 to
+0.025 / +0.017 nats of spliced loss; dead latents went from 29% to 2% (TopK's level); and the codes became more
SDR-like: unrelated tokens share 0.09 latents (was 0.23; a random pair 0.06) while a token's contexts still share
~26 of 32.
