# Cheaper weight gradients for latent-free ternary training

**Question.** Every Phase 2 step computes the full weight gradient dW = Σ_t e_t ⊗ x_t for each
BitLinear. That is an int8×int8-style matmul and about 1/3 of the step's matmul work, yet only
about 0.04–0.1% of trits flip per step. Can dW be made much cheaper without hurting loss?

**Short answer.** The screen could not answer this. At 250k tokens the loss barely depends on
how the trits are updated, as long as the update is the baseline rule:

- Token subsampling and layer skipping finished level with the baseline, within 0.01.
- Updating each layer only every 4th step cut flips/step by 2.4× and the loss did not move.

So "within noise" here does not show that these variants are harmless. One variant did change
the loss a lot. Ternarizing e and x before the outer product gave a 0.50 lower loss with 10×
more flips. That is a change to the update rule (in effect a larger, more uniform step), not
evidence that a cheap dW is as good as an exact one. A control with the flip rate matched is
needed before acting on it (see "Next").

## Method

Trainer: `phase2/train_fused.py` (the fused latent-free step; the trit update runs inside each
BitLinear's backward pass). Settings: `--acc trit2`, 100m preset (91.3M parameters, 84.9M
ternary), batch 16×512, 250k tokens (31 steps, warmup 3), seed 0. Every run uses the same data
order and the same init. Evaluation uses 131k validation tokens. Each variant ran once, per the
user's request, so there is no measured noise floor; differences under about 0.02–0.03 count as
inconclusive. Only the BitLinear trits are affected. Embedding, head, norms and weight scales
train as before. In every variant, dx = Wᵀe uses the exact e, and dscale is exact: it is computed
as Σ(e·y)/scale from the forward output y, so it does not need dW.

Flags (defaults are the exact baseline; `tests/test_dw_variants.py` checks that bit for bit):

| flag | variant |
|---|---|
| `--dw-frac p` | dW from a fresh random subset of round(p·N) of the N tokens, independent per layer and per step, scaled by 1/p. The scaling does not matter: the trit rule divides g by its running RMS. |
| `--dw-tern thresh` | e and x (the int8-quantized activations) become ternary codes, sign(v)·[\|v\| > 0.5·mean\|v\|] with a per-tensor threshold and no scales, so dW is adds and subtracts only. (`stoch` = unbiased per-token stochastic ternary with absmax scales; implemented but not run.) |
| `--dw-every k` | layer i updates its trits, accumulator and running RMS only on steps with (t+i) % k = 0 (staggered). Other steps leave the state untouched and need no dW. γ is not rescaled. |

The variants are simulated in floats. In MLX the ternary dW is still a dense bf16 matmul, so
wall times say nothing about savings (the machine was shared as well). The work saved below is
theoretical.

## Results (250k tokens, seed 0, one run each)

| variant | dW work saved (theoretical) | final val loss | Δ vs base | flips/step | verdict |
|---|---|---|---|---|---|
| 0 baseline | — | 5.8575 | — | 0.039% | |
| 1 subsample p=0.5 | 50% of dW MACs | 5.8605 | +0.003 | 0.039% | inconclusive (level) |
| 1 subsample p=0.25 | 75% of dW MACs | 5.8599 | +0.002 | 0.039% | inconclusive (level) |
| 2 ternary e, x (thresh) | all multiplies; 63% of products are zero (skipped), the rest are ±1 adds | **5.3579** | **−0.500** | 0.378% | big change, confounded by 10× flips |
| 3 every k=2 | 50% of dW + trit update | 5.8680 | +0.011 | 0.035% | inconclusive (level) |
| 3 every k=4 | 75% of dW + trit update | 5.8569 | −0.001 | 0.016% | inconclusive (level) |
| 2+1 ternary + p=0.5 | 50% of tokens, then add/sub on 37% of products (≈82% of products skipped) | 5.3966 | −0.461 | 0.378% | like 2, slightly worse |

Since dW is about 1/3 of the step's matmul work, saving X% of dW saves about X/3 % of the
step's matmuls.

Density of the thresholded codes, measured on one training batch at init on the 100m model:
e is nonzero 55% of the time and x 67%, so 36–37% of the e_t·x_t products are nonzero.

Flips/step is the net fraction of trits that changed over the run, divided by 31 steps. For the
baseline, the per-layer rate over the whole run ranges from 0.1% to 5.9% of trits. For the
ternary variant it ranges from 7% to 22%. Raw logs: `runs/dw/<variant>/log.jsonl` and
`runs/dw/<variant>.out` (git-ignored). Script: `runs/dw/run_all.sh`.

## Reading the results

- **The budget is too short to separate variants 1 and 3 from the baseline.**
  - Flips are not zero: 0.039%/step, about 1.2% of trits over the run.
  - But every4 updates each layer only 8 times in 31 steps and makes 2.4× fewer flips, and it
    still ties the baseline. At 250k tokens with the baseline rule, the loss (5.86, down from
    9.17 at init) comes almost entirely from the float parameters.
  - So a 0.003 gap for subsampling only shows that subsampling does not break training in this
    regime. It does not show that subsampling is harmless once the trits matter. (At 1M tokens
    the baseline reaches 3.97 and flips about 0.065%/step; `runs/p2-trit2`.)
- **Why the ternary dW flips 10× more.** The trit rule normalizes g by its per-tensor RMS and
  flips a trit when the accumulated normalized gradient crosses τ.
  - With float e and x, g is heavy-tailed: a few tokens and channels with large errors or
    activations dominate the RMS. Most entries then sit far below τ, and per-layer flip rates
    differ by 60× (0.1% to 5.9%).
  - Ternary codes with no scales give every token and channel the same weight. That flattens g,
    so many more entries cross τ, and evenly across layers (7% to 22%).
  - Both effects together make it a different, much more aggressive update, a sign-like
    preconditioner. Whether it beats the baseline or only moves faster early cannot be told
    from this run. A baseline with a larger γ (or smaller τ) might close the gap.
- **The combined variant (2+1)** cost +0.04 against ternary alone, which is just over the
  inconclusive band. Halving the tokens made the ternary g noisier without changing the flip
  rate.

## Recommendation for the tern integer trainer (then `examples/train_int.tern`; now `examples/train_int_tensor.tern`)

- **Do not port anything yet on this evidence.**
- **Ternary codes for dW** are the most interesting lead, and the integer trainer already has
  half of it: `err_dw = 1` uses stochastic ternary errors (qerr3 → the trit update's `update_fused`,
  multiplication-free) with int8 x.
  - Ternarizing x as well (thresholded, as here) would make `outer_acc8` a pure trit-by-trit
    add/subtract over about 37% of the products, a natural fit for the tvec kernels.
  - It is worth trying only after the flip-matched control below shows that the gain is not
    just a larger effective step.
- **Token subsampling (p=0.5)** is the cheapest change to port: one random token subset per
  step and half of `outer_acc8`. Nothing here argues against it, but nothing here argues for
  it either.

## Next

1. **Flip-matched control.** Run the baseline with γ (or 1/τ) raised until its flips/step is
   about 0.38%, and compare with `--dw-tern thresh` at equal flips. Also run `--dw-tern stoch`
   (unbiased, keeps magnitudes). This decides whether ternary dW is a better rule or only a
   faster one.
2. **Rerun at ≥1M tokens**, where trits matter: base vs `--dw-frac 0.5` vs `--dw-every 2` with
   2 seeds, to get a noise floor.
3. For layer skipping, try γ·k on active steps, so each layer integrates the same total
   pressure.

## Matched-flip control

**Question.** Is the ternary-dW gain (5.358 vs 5.858) from ternary dW itself, or just from its
10× larger effective trit step (0.378% vs 0.039% flips/step)?

**Method.** Same trainer, settings and seed as the screen (`--acc trit2`, 100m, 250k tokens,
seed 0; the trainer has not changed since). The baseline (full float dW) ran with the trit
learning rate γ raised (`--gamma`; τ is left at 0.05 because it also sets the trit2
accumulator's quantization step). Flips are not linear in γ, so it took three runs to find the
setting:

| γ | flips/step | final val loss |
|---|---|---|
| 3e-3 (default, screen) | 0.039% | 5.8575 |
| 3e-2 | 0.177% | 5.8298 |
| 1e-1 | 0.742% | 5.8408 |
| **5.7e-2** (chosen) | **0.440%** | **5.8251** |

γ = 5.7e-2 gives 16% more flips than ternary dW, the closest of the three runs. Its per-layer
flip fraction over the run ranges from 8% to 44%, against 7% to 22% for ternary dW.

| run | flips/step | final val loss |
|---|---|---|
| baseline, γ = 5.7e-2 (flip-matched) | 0.440% | 5.8251 |
| ternary dW (`--dw-tern thresh`, γ = 3e-3) | 0.378% | **5.3579** |
| baseline, γ = 3e-3 (original) | 0.039% | 5.8575 |

**Conclusion: the gain is real.** At matched flips, ternary dW is still 0.467 lower than the
baseline, far beyond the 0.03 one-seed band. Raising γ buys the baseline at most 0.03, at any
flip rate from 0.18% to 0.74%. So the larger step explains almost none of the gap. What
helps is the shape of the update: equal-weight ternary codes flatten g, so flips spread evenly
across entries and layers. With float dW, a few heavy-tailed entries dominate.

Caveats: one seed and 250k tokens (31 steps). The effect could be an early-training one, so
the ≥1M-token rerun under "Next" should include `--dw-tern thresh` against the baseline.
Logs: `runs/dw/base-g*/` (git-ignored).

## 1M-token check (ternary dW vs baseline)

Same trainer and settings as the screen (`--acc trit2`, 100m, batch 16×512, seed 0, γ = 3e-3),
1M tokens (123 steps), warmup 12 (the screen's ~10% ratio; the default 200 exceeds the run). One
run each.

| step | baseline val | ternary dW val | baseline flips | ternary dW flips |
|---|---|---|---|---|
| 40 | 5.418 | **5.199** | 2.81% | 19.23% |
| 80 | **4.205** | 4.533 | 3.24% | 12.11% |
| 123 (final) | **4.013** | 4.310 | 0.04% | 0.15% |

(Flips: % of trits changed since the previous eval line.) Peak memory 7.69 GB (baseline) vs
9.50 GB (ternary; this prototype materializes the ternary codes, not optimized).

**Correction (noise).** `train_fused` is not bit-reproducible on the GPU (docs/reproducibility.md):
three identical SR baseline runs at these settings ended at 4.013 / 4.309 / 3.951
(docs/rounding.md). The 0.30 gap below is therefore within run-to-run noise: ternary dW's 4.310
equals one of the identical baseline runs. The same applies to the 250k-token screens above (their
noise was never measured). **Status: inconclusive.** A real answer needs several runs per variant,
or the comparison on a bit-reproducible trainer (`phase2/train_intparams.py` or tern's integer
trainer).

**Original conclusion (superseded by the correction above): the screen's gain was an
early-training effect.** Ternary dW leads at step 40 and
falls behind by step 80; at 1M tokens it is 0.30 worse, far outside one-seed noise. Spreading
flips evenly helps while the trits are far from good values and hurts once they need fine
adjustment: ternary dW keeps flipping 3–6× more trits than the baseline late in training.
Not worth porting to the integer trainer as is. Possible follow-ups (not run): ternary dW only
during the first ~30% of training, or ternary dW with γ decayed faster.
