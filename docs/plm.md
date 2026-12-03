# Parallel Language Model steps in the integer hybrid (`dmode=plm`)

**Status: a first test, d64 / 2 layers, one seed, CPU.** It measures the cost to the next-token mode and the
decoder's reconstruction at a size far below the paper's (80M parameters and up). It settles nothing about
speed: no decoder path exists yet.

Parallel Language Models (Draxler, Geyer, … Mandt, arXiv:2610.26693, "Parallel Language Models via Variational
Decoding") train one network as an autoregressive encoder and a parallel decoder. The decoder reads the clean
prefix (the encoder's K/V) and, at each of the K positions of a block, an *auxiliary*: a random index drawn from
the token's cell under the encoder's distribution, so that the auxiliaries plus the prefix determine the block. The
loss is the encoder's next-token loss plus the decoder's block cross-entropy (their eq. 9). At inference the
auxiliaries are drawn, the block is decoded in one pass and verified by the AR mode (speculative decoding). They
report 1.8-2.5 reconstructed tokens per call from 80M to 3B parameters and a next-token cost that shrinks with
size: +0.087 nats at 80M and +0.03 at 1.3B for β = 1 (stride K: every position decoded once), +0.042 at 80M for
β = 2 (half the positions decoded).

## The integer version

`hybrid_int_train ... mixed=1 dmode=plm dlen= dblock= naux= aux0=` (`examples/hybrid_int_train.tern`, "parallel
language model steps"; CPU tensor code, flat head). The step reuses the bd3 doubled window of
[diffusion.md](diffusion.md): rows 0..L-1 are the clean tokens (causal), rows L..2L-1 the decoder copy, whose
block attends to the clean blocks before it and *causally* to itself (`HM.mask_ctx` mask 4; bd3's mask 3 is
bidirectional inside a block). Differences from bd3:

- The decoder row at position i reads an auxiliary token instead of MASK and is scored on x_i, weight 1, at every
  position (bd3: k ~ U{1..b} masked, weights min(b / k, 8)).
- The clean rows are scored on the next token, so every step trains the AR mode (bd3's clean rows carry no loss,
  and `mixed=2` spends half the steps without an AR loss).
- The auxiliary is **the integer sampler's own random number**. `sample()` (temp 1, all tokens) draws r of 24 bits
  and takes the token whose cell [lo, lo + w_y) of the weights w = rshr(iexp(l − max), 10) holds u = (r S) >> 24.
  The step runs a forward of the clean copies first (the encoder's logits at i − 1), draws r uniformly from the r
  that select x_i (no gradient through it), and feeds `aux0 + (r >> (24 − log2 naux))`. A draw is checked to land
  in its cell. The cells are exact integer intervals of the sampler's weights: the paper's mass matching holds
  exactly, where its Voronoi fit is within 0.3 %. At inference the same r draws the AR token and feeds the decoder,
  so self-speculative decoding (diffusion.md, "Generation on next6") would stay token-for-token exact at any
  temperature. Position 0 of a window, and a token whose cell holds no r, get the mask auxiliary `aux0 + naux`.
- The auxiliaries are vocabulary ids aux0 .. aux0 + naux (learned rows of the tied E: inputs only, never targets;
  the paper's are fixed random vectors outside the head). The encoder's distribution covers ids < aux0.
- `pbeta=2` scores the decoder on every other block (β = 2). `porder=id` orders the cells by token id (the PTP
  quantiles) instead of the sampler's order (logit descending); the inference sampler would then draw in id order,
  which is the same distribution.
- Diagnostics (eval): `plm_noaux=1` feeds the mask auxiliary everywhere, `plm_noaux=2` blanks the clean prefix
  after the draws; `plm_noar=1` trains the decoder alone. `eval STATE ... mixed=1 dmode=plm ...` prints the
  decoder's loss, R (the paper's reconstructed tokens per call: blocks after a window's first, 1 + the argmax
  prefix after the block's first position), its accuracy by block position, the AR accuracy, and "named-by-aux"
  (the share of auxiliaries whose whole bucket lies inside the target's cell, i.e. that name the token given the
  encoder's logits: the ceiling of the first position).

Each PLM step costs an extra forward of the doubled windows for the draws (the paper runs two passes as well).

## The test

`scripts/research_plm/run.sh`: the byte corpus of the d64 diffusion experiment (2.78M characters of `docs/*.md` and
READMEs, V 96 + 64 auxiliaries + 1), d64, 2 layers, 2 heads, F 12, windows of 256, 2560 steps, cos schedule, seed 1,
`TERN_DEVICE=cpu` on 4 x86-64 cores. Every arm sees the same 2.6M clean tokens in the same number of steps (AR and
bd3: batch 4; PLM: batch 8, decoding its first 4 windows, so 2048 rows per step). Validation: 65536 tokens.

| arm | next-token val | vs AR | decoder loss | R | decoder acc | first position | s / step |
|---|---:|---:|---:|---:|---:|---:|---:|
| AR only | **1.866** | — | — | 1 | — | — | 0.29 |
| `mixed=2` bd3 (as next6) | 2.100 | +0.234 | (bound 2.70) | — | — | — | 0.38 |
| PLM β = 1, sampler order | 1.921 | +0.055 | 3.076 | 1.244 | 0.184 | 0.222 | 1.12 |
| PLM β = 2, sampler order | **1.870** | **+0.004** | 3.136 | 1.222 | 0.184 | 0.212 | 1.11 |
| PLM β = 1, id order | 1.923 | +0.057 | **2.740** | **1.421** | **0.249** | **0.303** | 1.08 |

(s / step: train time over the run, 4 runs sharing 4 cores; the id-order run partly alone. AR accuracy of the PLM
β = 1 models: 0.46.)

- **The AR mode is cheap.** β = 2 matches AR-only (+0.004), β = 1 costs +0.055, the paper's numbers at 80M were +0.042
  / +0.087. The bd3 mixing the next pretraining used costs +0.234 at the same steps, as it spends half of them
  without a next-token loss. If a parallel mode goes into the next pretraining, PLM steps are the cheaper way to
  carry one.
- **The decoder barely works at this size in sampler order.** R = 1.24 against the paper's 1.84 at 80M / 3.75B
  tokens. Its accuracy is flat over the block (0.17-0.19 after the first position, about the unigram level) and
  at the first position 0.22, below the AR mode's 0.46, although the auxiliary names the token there 78 % of the
  time. Without auxiliaries the decoder loses 0.24 nats (3.32), with a blank prefix 0.54 (3.62): it uses both,
  weakly.
- **It is learnable, but loses the shared capacity.** With K = 1 (each decoder row a first position) the decoder
  reaches 1.96 against the AR mode's 2.52 (400 steps): it inverts the sampler's cells. Trained alone
  (`plm_noar=1`, 160 steps) at K = 16 it reaches R 1.36, first position 0.31, decoder 2.78. Joint with the AR loss
  at d64 / 2 layers the AR mode takes the capacity.
- **The order of the cells matters**, as the paper's ablation found (Voronoi > quantile > none). In token-id order a
  byte's bucket means roughly "a character in this range" in every context; in the sampler's order it means "this
  quantile of today's ranking", which the decoder must recompute. Id order, at the same next-token cost (+0.057):
  R 1.24 → 1.42, decoder 3.08 → 2.74, accuracy 0.18 → 0.25 at every block position (0.30 at the first two). Its
  decoder leans on the auxiliaries (without them 3.46) more than on the prefix (blank: 3.28): a bucket narrows the
  byte to a range in any context.

## What it would take

- Size. The paper's smallest model (80M) is ~1000x this one in parameters and in tokens; the gap to its R is
  expected. The next test is d192-d384 on the mixed corpus on the Mac's GPU, which needs the mask in the kernels
  (`allow`: mask 4 is mask 3 with j <= i inside the noisy block) and the draws on the GPU.
- Geometry-aware auxiliaries without Sinkhorn: the id order helps for bytes. For the 3^11 tokenizer, the two-level
  head's group order (similar tokens share a group) is the cheap analogue to test.
- Representation alignment (the paper's eq. 11, about half the compute to the same R) needs an integer form.
- Speed needs the decoder path (one pass of k auxiliary rows, verification as `Dec.speculate`) and the few-row
  pass cost of diffusion.md's verdict.

## Files

| part | file |
|---|---|
| the mask (4) | `examples/hybrid_int_model.tern` `mask_ctx`, `amask_rows` |
| the step, the draws, eval | `examples/hybrid_int_train.tern` `plm_batch`, `pstep`, `eval_plm` |
| the test | `scripts/research_plm/run.sh` |
