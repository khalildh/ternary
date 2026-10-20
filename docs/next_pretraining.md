# Design choices for the next pretraining

Changes that would alter the model's function, so they cannot be retrofitted bit for bit onto the current
checkpoints (runs/mix-d768-l12-v3-*), but that measurements so far say are worth deciding before the next pretraining
run. Each entry: the idea, the evidence, the cost, and how to test it. Add to it as results come in.

## Base-2 integer softmax exponent (exact single-pass attention)

The attention's integer softmax (tern/intref_hybrid.py `probs`) computes e_j = iexp(S_j − max) and rounds each
probability as p_j = round(e_j · 2^15 / Σ e). An online, single-pass ("FlashAttention") version keeps a running max
and rescales the running sums when the max grows; with iexp that rescale is not exact (iexp(a) · iexp(b) ≠ iexp(a + b)
after rounding), so today the exact streaming version has to recompute the scores in three passes (max, sum, output;
the decoder's `attn=recompute` work). With a **base-2 exponent and scores rounded to integers in the log₂ domain**,
e_j = 2^(S_j − max) for integer S_j, and the online rescale by 2^(m_old − m_new) is an exact bit shift: single-pass
attention with no stored scores becomes bit-exact, in inference and in training (forward without storing the
probabilities, backward recomputing them exactly).

- Evidence: at long context the attention's cost is the softmax and the score buffer, not q·k (batched prefill at
  8000 tokens: attention ≈ 2.7 of 3.5 s, mostly the softmax passes and score traffic; docs/integer_hybrid.md
  "Batched prefill").
- Cost: a coarser exponent (scores quantized to integer log₂ steps, or a fixed number of fractional bits whose table
  multiplications would again need care); needs training from scratch or a fine-tune; the temperature the model can
  express changes.
- Test: train d192 / d384 (the matched-float settings of docs/integer_hybrid.md) with base-2 integer scores against
  the current softmax at 10M tokens; then the streaming kernel's speed.

## Two-trit queries

Quantizing q per head vector like K (levels −4..4) costs 0.002–0.008 nats untrained (docs/integer_hybrid.md "Trit
queries"); trained in, likely ~0. Makes every score a small-int dot product (cheap recomputation, int8 / packed
kernels, multiplication-light hardware). Pure ternary q costs 0.46–1.02 nats untrained: worth a trained test.

## Softmax-free attention (sigmoid, ReLU / T)

Sigmoid attention (Ramapuram et al. 2024) and ReLU / sequence-length attention (Wortsman et al. 2023) match softmax
when trained in and need no row-wide max / sum, so they stream without recomputation; ReLU / T with T a power of two
is a comparison and a shift. Not a drop-in for trained softmax weights. Test like the base-2 exponent.

## Context length

YaRN extends the current model to 8× its 1024-token window without training at +0.02 / +0.06 / +0.10 nats short
range at 2× / 4× / 8× (docs/long_context.md). Pretraining with a longer window (or a final phase at 4k–8k) would
remove the short-range cost; it needs the training backward's T ≤ 1024 bound lifted (Cfg; the dK̂ sum) and an
attention that does not store T² probabilities (above).

## A trit vocabulary table (embedding / tied head)

A trit E (32768 x 768, the tied input embedding and output head; int8 rows today) would cut the export by ~20 MB and
the decoder's weight reads by ~15-18 % per token. Post-hoc conversions of the current model
(runs/mix-d768-l12-v3-decay100m/step_268556; requantized to int8 rows; held-out loss on data/mix, unedited 2.8129;
`runs/tritE/`):

| E | data/mix | data/sft-mix |
|---|---:|---:|
| the model (int8 rows) | 2.8129 | 1.9794 |
| the same requantized (control of the swap) | 2.8132 | 1.9794 |
| float, rank 512 / 384 (SVD) | 3.192 / 3.492 | 2.391 / 2.725 |
| trit code rank 512 / 384, per-row scale, B refit | 7.041 / 7.548 | 6.645 / 7.396 |
| **full-rank trits** (E itself, per-row scale; threshold 0.7 / 0.5 / 0.3 of mean abs) | **3.314** / 3.407 / 3.618 | 2.479 / 2.556 / 2.752 |

- Post-hoc conversion is not usable as is; nobody proposed it (the small-scale trit tables were trained from
  scratch, latent-free, as BitNet-style results need quantization in the loop).
- The trained E uses its full rank: E's energy at rank 128 / 256 / 384 / 512 is 0.68 / 0.78 / 0.85 / 0.91 of D = 768,
  and a float rank-384 E alone costs +0.68. The rank bound is D, not the vocabulary: the byte-level proxy's rank-128
  trit code was full rank at D = 128 (docs/byte_level.md, PR #41). So a trit E should be full rank, not factored.
- Most of the factored codes' +4 nats is the rank: full-rank trits post hoc cost +0.50 (threshold 0.7). A short
  latent-free recovery fine-tune from the full-rank trits (the trit update with frac F = 5 on E, the rest of the
  model as is) is the cheap test; the expensive one is a trit E trained from scratch at d192 / d384 against the int8
  table.
- First probe of that recovery (the float twin edit/model.FloatHybrid in MLX, within ~0.004 nats of the integer
  model; only E's trits train, phase0/optim.LatentFree with acc_frac 5, tau 0.05, row scales frozen; batches of
  8 x 256 data/mix tokens; val on 48 windows; original E 2.795, ternarized 3.285): gamma 5e-4 reaches 3.15-3.18 in 50
  steps and holds through 300 (~27 % of the gap, ~500 of 25M trits flipped per step); gamma 1e-3 gets to 3.236 then
  drifts back to 3.39; 3e-3 and 1e-2 diverge (3.9, 5.8); training the row scales with Adam at lr 1e-3 alone makes it
  worse (3.50 with no trit moved). Next: per-row gradient normalization (a batch touches few rows, the per-tensor
  normalizer inflates them), 10-50M tokens with a decaying gamma, scales at a lr matched to their size, the rest of
  the model adapting too.
- 2000 steps (~4M tokens, gamma 5e-4 cosine to 0.1x, scales frozen; ~11-18 min on the GPU): next-token loss with
  the per-tensor normalizer 3.285 -> 3.042 (50 % of the gap, still falling); a per-row normalizer 3.215 (14 %: the
  updates get too small, almost no flips); **distillation** (KL to the original model's next-token distribution)
  3.020 (54 %; ahead of the plain loss by ~0.03 from step 1000 on; KL 0.37 -> 0.23). runs/tritE/ft_t_*.npy.
  Order for a real model: fine-tune first, ternarize E and distill it last, against the final model (E is
  fitted to the rest of the network).

### Recipe sweep on runs/vlm3-s2mix/step_13917 (phase0/trit_e_distill.py)

The model we will use. Float twin: original E 3.0803, ternarized (threshold 0.7, per-row LS scale) 3.6740 on the
48 val windows; exact integer held-out (data/mix / data/sft-mix): original **3.1048 / 1.8040**, ternarized post hoc
3.6978 / 2.2620. `uv run python -m phase0.trit_e_distill key=value ...` (logs runs/tritE/distill/<tag>.jsonl);
`python -m phase0.trit_e_ckpt SRC T.npy S.npy DST` writes the checkpoint (E = t << 8 int16, E.e = round(s 2^32)).
Every run: 1.02M tokens, gamma 5e-4 (cosine to 0.1x unless said), tau 0.05, F = 5, scales frozen, KL to the original
model; "frac" = share of the 0.594 gap recovered (float twin). Wall-clock times are under heavy contention (other
GPU / CPU jobs), 0.45-1.3 s per 8 x 256 step; compare tokens, not seconds.

| run | 128k | 256k | 512k | 768k | 1.02M tokens | flips/step at end |
|---|---:|---:|---:|---:|---:|---:|
| base (B 8 x 256, cosine) | 3.624 | 3.523 | 3.474 | 3.451 | 3.437 (40 %) | 51 |
| constant gamma 5e-4 | 3.771 | 3.584 | 3.502 | 3.553 | 3.471 (34 %) | 627 |
| B 32 x 256 (same gamma, 4x fewer steps) | 3.589 | 3.634 | 3.523 | 3.501 | 3.487 (32 %) | 42 |
| **layers 8-11 train too** (Adam lr 1e-5, float) | 3.517 | 3.485 | 3.409 | 3.377 | **3.366 (52 %)** | 46 |
| top-k teacher, k 64 + tail (pool of 4000 windows, 1M positions) | TOPK |

For reference, the 3000-step (6.1M token) frozen-rest run above: 3.340 (56 %); its checkpoint
runs/tritE/vlm-trit/step_13917 (trits / scales runs/tritE/best_vlm_t.npy / best_vlm_s.npy) measures **3.3516 / 2.0584**
exact integer (+0.247 / +0.254 over the int8 E; post hoc +0.593 / +0.458), i.e. 58 % of the exact gap on data/mix.

- The schedule is the main lever: a constant gamma keeps flipping ~600 trits per step and its val oscillates
  (3.50-3.55); the cosine decay converts the same flips into gains as the flip rate falls. The gain comes late,
  when gamma is low: noise-limited, not step-limited.
- Larger batches at the same gamma are worse per token (4x fewer steps, same per-step pressure); per step they
  are better (125 steps of B 32: 3.487 vs base 3.474 at 250 steps). Bigger batches need gamma scaled with them.
- The rest of the model adapting is worth more than everything else tried: training layers 8-11 (float Adam lr 1e-5,
  same KL to the frozen original model) reaches the 6M-token frozen result's level in 1M tokens (3.366 vs 3.437 at
  1M; it leads from the first eval). In the real fine-tune the trit E trains with the rest of the model, so the
  frozen-rest numbers are a pessimistic bound.
- A warm restart from saved trits with fresh accumulators costs (3.340 -> 3.36-3.37 over the first 200-400 steps):
  the accumulators hold the half-way pressure of ~25M trits. The script now saves them (int8 levels, <tag>_acc.npy,
  and the normalizer + step, <tag>_g2.npy) and `init=<prefix>` restores them; `init=... warm=-1` restarts without
  them, `warm=N` ramps gamma over N steps.

Recommended setting for the integer trainer's etrit option (the E trits trained in the next fine-tune, teacher =
the pre-fine-tune model, or the same model in KD mode):
- init: t = sign(E) where |E| > 0.7 mean|E| of the row, s = per-row least squares (t . E) / (t . t), frozen
  (training s with Adam at 1e-3 was harmful; a refit is untested here).
- trit update F = 5, tau 0.05, per-tensor g^2 normalizer, gamma 5e-4 peak with a cosine (or any) decay to 0.1x over
  the run; no constant tail at 5e-4. ~8 x 256 tokens per step; with B x T 4x larger, try gamma ~1e-3 (untested).
- loss: KL(teacher || student) on the next-token distributions (ahead of plain CE by ~0.03 at 4M tokens on the
  d768 base model); top-k teacher: see the table.
- train the rest of the model at the same time (it is the fine-tune); budget >= 1M tokens for E, more as gamma decays.
- continuing from a saved trit E: restore the accumulators with the trits (they are the trainer's E state anyway);
  without them, start at a low gamma (the decayed end value) rather than the peak.

## A matched float baseline

Not a model change but the comparison a paper needs (docs/prior_art.md): the d768 architecture, data and token count
trained in float, to put a number on the integer training's cost at this scale (d192 / d384 matched runs exist).
