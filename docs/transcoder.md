# Sparse triadic FFNs, tested as transcoders

Can the model's triadic FFN (docs/integer_hybrid.md) use **long sparse codes** instead of its dense 80-dim integer
codes? Per token the FFN computes h = mlp_norm(XM), codes x, y = two projections of h (F = 80 each, l2-normalized,
int8 on ±45 levels), the pair code x ⊗ y (6400 entries) and out[d] = √D Σ_ij x_i y_j C[i, j, d] with a cube C of
F × F × D (D = 768): 4.9M parameters and ~10M FLOPs per token, every cube row read by every token. A **sparse
triadic FFN** takes x, y as top-k of n codes (binary {0, 1} or ternary {−1, 0, +1}, SDR-like) and reads only the k²
active cells of an n × n × D cube: FLOPs fall to ~4nD + 2k²D while parameters grow as n²D, as in product-key memories.

The cheap test is a **transcoder** (Dunefsky et al. 2024): replace one existing FFN by a module trained to map that
FFN's input to its output, splice it into the integer model, and measure the LM loss. Everything below is one seed,
5M training tokens per transcoder (about 1 epoch of the dump; far from converged, see the train curves), on the
d768 12-layer checkpoint `runs/mix-d768-l12/step_21972` (mixed corpus, the WSD stable phase: not decayed).

| part | file |
|---|---|
| FFN dumps: `acts site=ffn_out` (X[L+1] − XM[L], with the FFN's input rows and XM[L]); `acts in=DIR` (start from injected residual rows) | `examples/hybrid_int_train.tern`; reader `sae/acts.py` |
| transcoders (MLX): `dense`, `sparse`, `mlp`; training, metrics, splicing, chains, interpretability peek | `sae/transcoder.py` |
| planted sparse bilinear data | `sae/synth.py` `planted_bilinear` |
| tests | `tests/test_transcoder.py` |

## Method

**Dumps.** `hybrid_int_train acts CK layer=L site=ffn_out` writes per row the FFN's contribution to the residual,
X[L+1] − XM[L] (Q16; i16s or int32), together with the FFN's input (ffn_in: mlp_norm's int8 rows and Q24 units,
`in_` / `ina_` shards) and, with `fmt=int32`, the FFN's residual input XM[L] (`mid_`), aligned row by row. Training
dumps: 8.4M rows of `train.bin` at layer 6 (18 GB, 12.9k rows/s with the pretraining run sharing the GPU), 4.2M rows
at layers 0, 4, 8, 11; held out: the first 64 windows (65536 rows) of `valid.bin`, int32, per layer. Exactness: the
reference (`sae/acts.py reference`, the spec forward of `tern/intref_hybrid.py`) == interpreter (tensor code and the
gpu kernels' simulation) == compiled CPU == GPU on a toy model, and mid + ffn_out == the dumped residual
(`tests/test_transcoder.py`).

**Splice.** The residual after block L with the FFN replaced is satc(XM[L] + round(2^16 ŷ)); written in a site-resid
layout, the existing `splice` mode runs layers L+1.. and the head of the integer model on it. Injecting the true FFN
output reproduces the clean loss **bit for bit** (3.7446591989 over 65536 valid tokens; tested on the toy model in the
interpreter and compiled CPU / GPU). Several layers: `acts in=RESID layer=L2 site=ffn_out` runs layers L1+1..L2 of the
integer model on the replaced residual, so the next transcoder sees the inputs the replaced model produces; a chain of
replacements stays exact (the toy test chains layer 0 → 2 and gets the direct dump's rows bit for bit).
`uv run python -m sae.transcoder splice --tc a.npz,b.npz --acts runs/transcoder/acts/lA-valid`.

**Transcoders** (`sae/transcoder.py`; inputs and targets scaled to unit mean square per dimension, loss = FVU of the
batch, Adam lr 1e-3, 2% warmup, linear decay over the last 20%, batch 1024):

- `dense` (**dense-tri**): the model's own form in float: x̂ = norm(W_x h), ŷ = norm(W_y h), out = (x̂ ⊗ ŷ) C + b,
  C (F², D). With F = 80 it is the FFN's shape: the ceiling of this training setup for the model's FFN. Sanity check:
  built from the checkpoint's own W_xy and cube (`init_from_ckpt`) it reproduces the dumped FFN output at FVU 0.0003
  (the 45-level code quantization).
- `sparse` (**sparse-tri**): pre_x = W_x h + b_x, pre_y = W_y h + b_y (n each); x, y = the top k (binary: largest pre
  → 1; ternary: largest |pre| → sign); out = s Uᵀ Σ_{a∈x, b∈y} g_a g_b x_a y_b C[a, b] + b_out with C (n, n, r) and an
  up-projection U (r × D) (r = 0: C is n × n × D, no U); only the k² active cells are gathered. The SAE tricks that
  fixed the ternary SAEs (docs/sae.md): straight-through backward (dz/dpre = 1/t on the selected entries), selection on
  pre / the latent's running RMS (`pre_norm`), per-latent gains g; optional annealing, dead-code resampling, a learned
  per-token scale, and `--pairs P`: product-key style, read only the P of the k² pairs with the largest |s_x| + |s_y|.
- `mlp` (**topk-mlp**, the literature's transcoder): z = TopK(ReLU(W_enc h + b_enc)) of m latents, out = z W_dec +
  b_dec; AuxK on dead latents; `--skip`: plus a linear skip h W_skip (skip transcoders, Paulo et al. 2025).

Parameters and FLOPs per token are the forward's (2 × multiply-adds; selection, norms and the pair products not
counted): dense 4FD + 2F²D; sparse 4nD + 2k²R (+ 2rD); mlp 2mD + 2kD (+ 2D²).

On planted data (h = sum of k atoms of two dictionaries plus noise, target = the planted cube's k² cells) the ternary
sparse transcoder with `pre_norm` and gains recovers the map (held-out FVU 1e-4 in 5000 steps of 256); without
`pre_norm` most codes die (FVU 0.91); binary codes reach only FVU 0.14–0.3 and drift up during training (the
straight-through gradient keeps moving pre of the selected binary latents although the forward does not depend on it;
the sign of a ternary code gives that gradient a forward effect). So the measurements use ternary codes.

## How much each FFN matters

Loss over the 65536 valid tokens with one layer's FFN zero / mean ablated (clean 3.7447;
`runs/transcoder/ablation.json`):

| layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Δloss zero / mean | +4.45 / +4.28 | +.035 / .042 | +.019 / .024 | +.032 / .034 | +.026 / .031 | +.028 / .033 | +.027 / .026 | +.046 / .043 | +.066 / .064 | +.061 / .060 | +.070 / .081 | +.33 / +.23 |
| \|ffn_out\| / \|XM\| | 70 | 0.48 | 0.35 | 0.33 | 0.27 | 0.26 | 0.23 | 0.24 | 0.22 | 0.21 | 0.23 | 0.37 |

Layer 0's FFN builds the residual (XM after layer 0's attention is tiny); the middle FFNs each matter only
0.02-0.08 nats, so a single middle layer's spliced Δloss separates the transcoders weakly. Hence the comparison at
layer 6 (FVU, the sweep), at layers 0 and 11 (FFNs that matter), and layers 4 + 6 + 8 replaced together.
"Recovered" below is (L_mean − L_spliced) / (L_mean − L_clean) with that layer's (or chain's) own mean-ablation gap.

## Results

All: one seed, batch 1024, held-out FVU on 32768 valid rows, spliced loss on 65536 valid tokens (64 windows), exact
integer splice. FLOPs are the forward's per token (the model's FFN: 10.1M); "rows read": cube cells (or decoder rows)
read per token. Dead: never active on the held-out rows (x / y code entries; for the mlp latents this undercounts
rare-but-alive latents: none was inactive for 2M training tokens).

### Layer 6: the sweep

| transcoder | params | FLOPs/token | rows read | tokens | FVU | dead | spliced Δloss | recovered |
|---|---|---|---|---|---|---|---|---|
| **dense-tri** F 80 (the FFN's shape) | 5.0M | 10.1M | 6400 | 5.0M | **0.165** | | +0.0080 | 0.69 |
| dense-tri F 24 (= FLOPs of sparse n256 k8) | 0.5M | 0.96M | 576 | 5.0M | 0.496 | | +0.0177 | 0.32 |
| dense-tri F 40 (≈ FLOPs of sparse n512 k16) | 1.3M | 2.6M | 1600 | 5.0M | 0.335 | | +0.0131 | 0.49 |
| dense-tri F 256 (= params of sparse n256 k8) | 50.7M | 101.5M | 65536 | 3.5M | **0.056** | | +0.0041 | 0.84 |
| **sparse-tri** n 256, k 8, full D | 50.7M | 0.88M | 64 | 5.0M | 0.285 | 0 / 0 | +0.0094 | 0.64 |
| sparse-tri n 512, k 16, full D | 202.1M | 1.97M | 256 | 4.5M | **0.188** | 0 / 0 | +0.0079 | 0.69 |
| sparse-tri n 1024, k 16, r 128 | 135.9M | 3.4M | 256 | 5.0M | 0.378 | 0 / 0 | +0.0117 | 0.55 |
| sparse-tri n 1024, k 16, r 128, **binary** | 135.9M | 3.4M | 256 | 5.0M | 0.392 | .06 / .04 | +0.0117 | 0.55 |
| sparse-tri n 1024, k 32, r 128, **P 256 of k² = 1024** (product keys) | 135.9M | 3.4M | 256 | 5.0M | 0.357 | 0 / 0 | +0.0115 | 0.55 |
| sparse-tri n 1024, k 32, r 64 | 68.7M | 3.4M | 1024 | 5.0M | 0.492 | 0 / 0 | +0.0146 | 0.44 |
| sparse-tri n 256, k 16, r 64 (= params of dense F 80) | 4.6M | 0.92M | 256 | 5.0M | 0.529 | 0 / 0 | +0.0160 | 0.38 |
| topk-mlp m 3264, k 32 (= params of dense F 80) | 5.0M | 5.1M | 32 | 5.0M | 0.356 | 0.81 | +0.0119 | 0.54 |
| topk-mlp + skip, m 2880, k 32 | 5.0M | 5.7M | 32 | 5.0M | 0.337 | 0.87 | +0.0107 | 0.59 |
| topk-mlp m 16384, k 32 | 25.2M | 25.2M | 32 | 5.0M | 0.311 | 0.94 | +0.0108 | 0.58 |

(The equal-parameter dense baseline for n512 k16 would be F ≈ 512: 202M parameters and 400M FLOPs per token, ~1.5k
tokens/s here, too slow for a 15-minute run; F 256 is the equal-parameter baseline of n256 k8. The timing runs
before this sweep, 60-150 steps, had FVUs of 0.5-0.9: unconverged, not results.)

Training curves (FVU on the training batches at 25% / 50% / 80% / 100% of the tokens; the lr decays over the last
20%): dense F 80 0.356 / 0.249 / 0.183 / 0.167; dense F 256 0.185 / 0.099 / 0.062 / 0.057; sparse n256 k8 0.339 /
0.300 / 0.292 / 0.289; sparse n512 k16 0.222 / 0.193 / 0.175 / 0.178; mlp m3264 0.444 / 0.391 / 0.374 / 0.363. The
dense transcoders are still improving fast at 5M tokens, the sparse ones much less (their cube cells are visited
by (k / n)² of the rows: 1/1024 at n256 k8, so each cell has seen ~5000 rows), so the gap at equal tokens would
likely widen with more training rather than close.

### FFNs that matter: layers 0 and 11, and 4 + 6 + 8 together

| layer(s) | mean-ablation gap | dense-tri F 80: Δloss (recovered) | sparse-tri n256 k8 | sparse-tri n512 k16 (3M tokens) | topk-mlp m3264 k32 |
|---|---|---|---|---|---|
| 0 | +4.281 | +0.023 (0.995), FVU 0.062 | +0.086 (0.980), FVU 0.111 | +0.031 (0.993), FVU **0.051** | +0.098 (0.977), FVU 0.133 |
| 11 | +0.227 | +0.018 (0.920), FVU 0.053 | +0.046 (0.797), FVU 0.215 | +0.032 (0.858), FVU 0.145 | +0.062 (0.729), FVU 0.256 |
| 4 | +0.031 | +0.007 (0.76), FVU 0.213 | +0.006 (0.80), FVU 0.207 | | +0.008 (0.75), FVU 0.240 |
| 6 | +0.026 | +0.008 (0.69), FVU 0.165 | +0.009 (0.64), FVU 0.285 | +0.008 (0.69), FVU 0.188 | +0.012 (0.54), FVU 0.356 |
| 8 | +0.064 | +0.012 (0.81), FVU 0.157 | +0.022 (0.66), FVU 0.350 | | +0.029 (0.55), FVU 0.489 |
| **4 + 6 + 8 chained** | +0.182 | **+0.032 (0.82)** | **+0.040 (0.78)** | | +0.058 (0.68) |

(Layers 0, 4, 8, 11: 4.2M training rows, so 5M tokens is 1.2 epochs. The chain runs layers 5.. and 7.. of the
integer model on the replaced residuals: each transcoder sees the inputs the replaced model gives it, which it was
not trained on; the chain's loss is close to the sum of the single-layer losses: 0.032 vs 0.027 for dense, 0.040 vs
0.037 for sparse.)

### Codes

Sparse-tri codes are well used: no dead entries in any ternary run (the planted-data finding: `pre_norm` is what
keeps them alive), usage entropy 7.8 / 8.9 / 9.9 bits of log2 n = 8 / 9 / 10, the most used entry on 8-16% of the
rows, 88-98% of the n² cells read on the held-out rows; + and − are balanced (48-50% positive). Overlaps (x side,
n512 k16; random pair k² / n = 0.5): random rows share 0.58 entries, adjacent tokens 1.32, the same token id in two
contexts 10.8 of 16 (different ids 0.51): the codes are mostly token identity plus context, as the SAEs' were. The
binary variant has 6% / 4% dead entries and a worse FVU at the same shape. The topk-mlp latents are very unevenly
used: a handful fire on 45% of the rows, 81% are never active on 32k held-out rows (they are not dead in training:
AuxK never triggered), which is part of why it trails.

Interpretability peek (`sae.transcoder peek`, 8 × 8192 rows of the per-source valid files, units = code entry ×
sign, ≥ 20 activations): sparse n512 k16: median token entropy 4.8 bits, top-token share 0.15, source purity 0.28
(base rate 0.125); n256 k8: 5.2 / 0.13 / 0.27; topk-mlp m3264: 6.0 / 0.13 / 0.24 (only 523 of 3264 latents with ≥ 20
activations). Hand-read units (n512 k16): the most frequent units are **source detectors** (three of the top four
fire 84-87% on TinyStories rows, on any token); others are morphology (+ "ism", "ing", "ed", "ical", "ly": suffixes),
a "we / I / our, -ism, -ists" opinion-text unit, a "'t, do, did" auxiliary unit; the mlp's most frequent latents fire
on 42-47% of all rows on punctuation and function words (no single meaning), its rarer ones are clean (`print`
in Python 61%; prepositions "in / for / on / from"; object pronouns "them / it / us / him"). Proxies only; no
LLM-scored interpretability.

## Cost on the integer kernels (Metal)

Per token and layer at D = 768, int8 cube cells (the model's C8):

| FFN | cells read per token | bytes read per token (int8 rows) | cube size | FLOPs per token |
|---|---|---|---|---|
| dense F = 80 (the model) | 6400 (all) | 4.9 MB, shared by the batch's tokens (a GEMM) | 4.9 MB | 10.1M |
| sparse n = 512, k = 16 | 256 | 197 KB, a gather (little reuse) | 201 MB | 2.0M |
| sparse n = 256, k = 8 | 64 | 49 KB | 50 MB | 0.9M |
| sparse n = 1024, k = 32, P = 256 (full D) | 256 | 197 KB | 805 MB | 3.3M |

- **Decoding** (one token per step, the decoder's matrix-vector path `cube_dec`): the dense FFN streams the whole
  4.9 MB cube per token per layer; a sparse read gathers 256 rows of 768 bytes = 197 KB, 25× less traffic. Contiguous
  768-byte rows are an ideal gather unit for Metal (a simdgroup per row, coalesced 16-byte loads), so decode-time
  FFN cost would drop by ~an order of magnitude; the encoders (2n × D int8 GEMV: 0.8 MB at n = 512) then dominate.
- **Training / prefill** (4096 tokens per step): the dense cube is one int8/half GEMM with the cube reused by all
  tokens (compute bound, ~40 GFLOP per layer). The sparse forward gathers 4096 × 256 rows = 805 MB per layer
  (bandwidth bound: ~3 ms at ~270 GB/s, comparable to the dense GEMM), with poor cache reuse since a 201 MB cube
  does not fit the SLC. Sorting the batch's (cell, token) pairs by cell (as EmbeddingBag backward kernels do) turns
  the backward's scatter of 4096 × 256 gradient rows into segmented reductions without atomics; integer SR updates
  touch only the visited cells, but the int8 cube plus int16 master and momentum (5 bytes per cell) is 1 GB per layer
  at n = 512, 12 GB for 12 layers: the cube's memory, not its FLOPs, is the cost. Sharing one cube between layers (as
  Memory Layers at Scale share values) or the product-key P-of-k² read with a smaller k² are the levers.
- k² weights are code products (±g_a g_b): the integer path needs no multiplications for the codes themselves (ternary
  codes: add / subtract rows, scaled by the two gains per row pair), which fits the ternary design of the model.

## Related work

- **Transcoders** (Dunefsky, Chlenski, Nanda 2024, [arXiv:2406.11944](https://arxiv.org/abs/2406.11944)): a wide
  sparse ReLU MLP trained to imitate an MLP sublayer (input → output), for circuit analysis through MLPs; judged by
  the spliced next-token loss. **Skip transcoders** (Paulo, Shabalin, Belrose 2025,
  [arXiv:2501.18823](https://arxiv.org/abs/2501.18823)) add an affine skip connection: lower reconstruction error at
  no interpretability cost (here: mlp 0.356 → skip 0.337 at matched parameters). Cross-layer transcoders and
  replacement models (Anthropic's circuit tracing, 2025) splice transcoders into every layer at once; their spliced
  losses are the multi-layer analogue of the chain below.
- **Bilinear layers** (Pearce et al. 2024, "Bilinear MLPs enable weight-based mechanistic interpretability",
  [arXiv:2410.08417](https://arxiv.org/abs/2410.08417)): out = W (Vx ⊙ Wx); the triadic FFN is the full
  outer-product version (x ⊗ y read through a cube), and a sparse triadic FFN is a bilinear layer whose two code
  vectors are k-sparse.
- **Product-key memory** (Lample et al. 2019, [arXiv:1907.05242](https://arxiv.org/abs/1907.05242)): a query is split
  into two halves, each scored against √N sub-keys; the top k of each half give k² candidate keys (the Cartesian
  product), whose score is the sum of the two half-scores; the top k of the k² are kept, softmax-weighted, and their k
  value vectors (dim D) summed; multi-head, batch-normed queries. Our sparse x ⊗ y is the same index structure: n
  sub-keys per side (n² cells = N slots), top k per side, k² candidate cells. Differences: (1) the weights: PKM uses
  softmax(s_a + s_b) over its top k, which gives every selected key a continuous, differentiable weight; our cells are
  weighted by the code product x_a y_b (±1 for ternary codes, times per-latent gains): a product, not a sum, and
  discrete, so the selection only learns through the straight-through gradient. (2) PKM reads only the top k of the
  k² candidates; we read all k². The `--pairs P` option is that PKM step on our codes (keep the P pairs of largest
  |s_x| + |s_y|): with k = 32 per side and P = 256 it beats k = 16 with all 256 pairs at the same reads and r
  (FVU 0.357 vs 0.378), i.e. more candidates and a selection among them is worth it. (3) values: PKM's are full D
  vectors (our r = 0); our low-rank r variants (cube n × n × r and U) are a value-sharing trick that costs a lot of
  FVU here (r 64 / 128 vs full D, below).
- **Memory Layers at Scale** (Berges et al. 2024, [arXiv:2412.09764](https://arxiv.org/abs/2412.09764)): PKM memory
  layers scaled to 128B memory parameters (1T tokens): a memory layer replaces the FFN in some layers, its values are
  **shared** between those layers (one pool), and an EmbeddingBag implementation (gather + weighted sum in one
  kernel; the backward a scatter-add of the k weighted gradient rows) parallelized over GPUs, with custom CUDA kernels
  reaching near the memory bandwidth limit; the paper reports
  memory-augmented models outperforming dense models with more than twice the compute (and MoE at matched compute and
  parameters). Its "Memory+" variant adds a SiLU-gated output and normalized query / keys. That is the trade our
  numbers show (sparse wins at equal FLOPs, loses at equal parameters), measured at scale.

## Verdict

- **At equal FLOPs, sparse triadic codes win clearly.** n256 k8 (0.88M FLOPs, 64 cell reads) reaches FVU 0.285
  where the dense triadic FFN with the same FLOPs (F 24) reaches 0.496; n512 k16 (2.0M FLOPs) 0.188 against dense
  F 40's 0.335 (2.6M), and at layer 6 it matches the model-shaped dense FFN (F 80, 10.1M FLOPs: FVU 0.165, spliced
  Δloss +0.0080 vs +0.0079) at a fifth of its FLOPs. n256 k8 beats the standard TopK transcoder at every layer tried
  (FVU and spliced loss) with a sixth of its FLOPs (and 10× its parameters).
- **At equal parameters, it loses badly.** Sparse n256 k8 has 10× the FFN's parameters (50.7M); a dense triadic
  FFN with those parameters (F 256) reaches FVU 0.056 and recovers 0.84 of the gap vs 0.64; at the FFN's own
  parameter count the sparse variant (n256 k16 r64, 4.6M) is at 0.529 vs 0.165. Each cell is read by (k/n)² of the
  tokens, so the cube learns slowly; and the low-rank cube (r 64 / 128 with an up-projection: the obvious way to save
  parameters) costs far more than the cell count saves (n1024 k16 r128: 0.378; n1024 k32 r64: 0.492).
- **Loss cost.** Where the FFN matters, the sparse transcoders recover less of it than the dense FFN shape trained
  the same way, and the larger code closes much of that: layer 0 (gap 4.28 nats) dense +0.023, sparse n512 k16
  +0.031 (FVU 0.051, better than dense's 0.062, on 3M tokens), n256 k8 +0.086; layer 11 dense +0.018 (0.92 of the gap),
  n512 k16 +0.032 (0.86), n256 k8 +0.046 (0.80); three middle layers chained: dense +0.032, n256 k8 +0.040, topk-mlp
  +0.058. So n512 k16 costs ~0.01-0.015 nats more than the dense FFN at the layers that matter and ~0 in the middle;
  extrapolated to all 12 layers that is a few hundredths to ~0.1 nats for transcoders trained on 3-5M tokens, well
  below the 0.1-0.4 the earlier ternary-code FFN attempts cost (triadic/README.md sections 13-16). The binary
  {0, 1} codes are worse than ternary (dead codes, unstable straight-through training); product-key selection (more
  candidates per side, read the best P) helps.
- **So: does it suggest pretraining a sparse triadic model?** Not as a replacement for the dense FFN at equal
  parameters. It is promising exactly where product-key memories are: as a **large, cheap-to-read memory** (FLOPs
  per token ~1/5-1/10 of the dense FFN for the same FVU, at 10-40× its parameters). A pretraining test worth doing
  is a hybrid: the dense triadic FFN kept, plus a sparse n512 k16 (or product-key n1024 k32 P256) cube in a few
  layers, possibly shared across layers (Memory Layers at Scale); compare at equal FLOPs, which is the regime where
  the sparse cube won here. A full sparse-only model would pay the per-layer gap above.
- **Caveat: budget.** Every number is a 3-5M-token transcoder. The model's own FFN reproduces itself exactly, while
  the same shape trained from scratch here recovers only 0.69-0.995 of each gap: the transcoder gaps measure this
  training budget as much as the architectures, and the dense runs were still improving fastest.


## Next steps

1. Pretrain the hybrid (dense triadic FFN + a sparse cube in 2-4 layers, shared values) at d384 10M tokens against
   the dense model at equal FLOPs; the integer path then needs the sparse cube's kernels (gather / sorted scatter).
2. A softer selection for training: PKM's softmax weights over the selected pairs (continuous weights give the
   selection a real gradient), or a sigmoid surrogate around the k-th score that also reaches unselected entries (the
   binary codes' failure mode); then quantize to ternary weights at the end, as the SAEs anneal.
3. Longer transcoder runs (the dense ones were still improving fast at 5M tokens) and the equal-parameter dense
   baseline for n512 k16 (F ≈ 512) on a free GPU.
4. Cells per token: read P of k² with larger k (k 32-64, P 256) and full-D values; and cube sharing between layers.

## In the chat inspector

The files `train` writes load into the chat inspector as `ffn.L` dictionaries: put them (or link them with
`uv run python -m chat.dictionaries add --model CKPT --tc l6.npz --text t.txt`, which also writes dashboards and
`delta_nll`) in `CKPT/dictionaries/`. chat/dictionaries.py reads them with numpy (no MLX) and feeds them the
hybrid's own FFN input, bit for bit sae/acts.py's ffn_in rows; tc-mlp features get dashboards and attribution graphs,
tc-sparse's x / y code units dashboards (no graphs), tc-dense splicing only ([dictionaries.md](dictionaries.md#transcoders-of-saetranscoderpy)).

## Commands

```sh
uv run python -m tern.compiler examples/hybrid_int_train.tern -o build/hybrid_int_train
B=./build/hybrid_int_train; CK=runs/transcoder/ckpt          # a copy of runs/mix-d768-l12/step_21972's parameters
$B acts $CK layer=6 site=ffn_out data=data/mix tokens=8388608 batch=2 out=runs/transcoder/acts/l6
$B acts $CK layer=6 site=ffn_out fmt=int32 bin=data/mix/valid.bin tokens=65536 batch=2 out=runs/transcoder/acts/l6-valid
T="uv run python -m sae.transcoder"
$T train --acts runs/transcoder/acts/l6 --eval-acts runs/transcoder/acts/l6-valid --kind sparse --n 512 --k 16 \
    --code trit --tokens 4500000 --out runs/transcoder/tc/tri-n512-k16.npz      # --kind dense --n 80 / --kind mlp
$T splice --tc runs/transcoder/tc/tri-n512-k16.npz --acts runs/transcoder/acts/l6-valid --batch 2
$T splice --tc l4.npz,l6.npz,l8.npz --acts runs/transcoder/acts/l4-valid --batch 2      # a chain
$T peek --tc runs/transcoder/tc/tri-n512-k16.npz --src runs/transcoder/acts/l6-src     # per-source dumps
```
