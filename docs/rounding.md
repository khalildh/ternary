# Can balanced-ternary truncation replace stochastic rounding?

**Question.** In balanced ternary, dropping the low digits rounds to the nearest value. That is
unbiased on average over values, and it costs nothing. Binary truncation rounds toward −∞ and is
biased. Our trainers use stochastic rounding (SR) in two places: the trit accumulator
(`docs/integer_update.md`) and the integer rule for the non-ternary parameters
(`docs/integer_params.md`). SR needs one random number per element per step. Can deterministic
round-to-nearest (RTN) replace it? Can RTN plus error feedback (EF)?

**Short answer: no.** SR stays.

- **RTN stagnates.** An update smaller than half an LSB rounds to zero every time.
  - In the trit accumulator, 99.9–100% of the updates were lost, and trits stopped flipping
    (20× fewer flips than SR).
  - For the integer parameters, 80–99% of the embedding updates were lost. Val loss was 0.52
    worse, in a run that reproduces to the bit.
- **Binary truncation (floor) is far worse.** It costs 1.5–2.2 nats wherever it is used. Its bias
  pushes values one way: trit flips summed to 76% of the trits, and the embedding drifts.
- **RTN + EF works partly.** EF carries the rounding remainder to the next step. It is unbiased
  and removes the stagnation, but:
  - With a float32 residual it is just a wider accumulator. That costs +4 B/param, and +2 B/param
    in the integer trainer's Q16 format. The current trit and accumulator state is 0.59 B/param.
  - With a 4-bit residual (+0.5 B) it stagnates again.
  - For the integer parameters it was 0.26 worse than SR, reproducibly.
  - For the trits the result depends on the setup. With AdamW float params it tied SR, within the
    large rerun noise of that trainer. With integer SR params it was 0.7 worse on both seeds tried.

Saving a hash per element (a few integer ops, see "Cost" below) is not worth the stagnation, or
the 3–4× more state bytes per ternary parameter that EF needs.

## Method

The variants are behind flags. The defaults are the original rule, bit for bit:
`tests/test_rounding.py` checks this against a verbatim copy of the old `trit_update`. A one-off
comparison against the pre-change commit also matched for full fused, unfused and
`train_intparams` runs.

| flag | where | values |
|---|---|---|
| `--acc-rounding`, `--res-bits` | `phase2/train_fused.py`, `phase2/train_intparams.py` (trit accumulator, `trit2`) | `sr` (default), `rtn`, `floor`, `rtn-ef`. `--res-bits k` stores the EF residual in steps of 2⁻ᵏ of a level (0 = float32). |
| `--rounding`, `--param-res-bits` | `phase2/train_intparams.py` (non-ternary `sr` rule: embedding int8, gains Q16, scales Q24) | same four. The embedding row halving uses the same rounding; with EF, the residual is halved with the row. |

`round_levels` in `phase2/fused.py` defines the four modes. Here u is the unrounded value, in LSBs
(for the trits, in accumulator levels):

| mode | rounding | note |
|---|---|---|
| `sr` | floor(u + U), U ~ uniform[0, 1) | unbiased for every u; one random number per element |
| `rtn` | floor(u + ½) | what balanced-ternary truncation gives |
| `floor` | floor(u) | binary two's-complement truncation |
| `rtn-ef` | v = u + r; out = floor(v + ½); r ← v − out | r is the per-element residual, \|r\| ≤ ½. For the trits, r is reset with the accumulator when the trit flips. |

The integer parameters' `ef` *rule* in `train_intparams.py` is different. It is a 2-trit
accumulator with ±1 steps (docs/integer_params.md). `rtn-ef` here is a rounding mode of the `sr`
rule.

**Metrics.**
- Val loss on 131k tokens.
- Flips: the trits changed since the previous eval line, summed over the run. This is "cum flips";
  a trit that flips twice counts twice.
- Rounded to zero: the fraction of element updates whose stored integer did not change.
  - For the trits this is the accumulator level, over all weights and steps (`acc_same_frac`).
  - For the parameters it is the int8 embedding value and the Q16/Q24 gains and scales
    (`embed_same_frac`, `small_same_frac`).
  - The tables give it for steps 1–40 and for the last 3 steps.

**Settings.** 100m preset (91.3M params, 84.9M ternary), batch 16×512, 1M tokens (123 steps),
warmup 12, cosine schedules, γ = 3e-3, τ = 0.05, lr 1.5e-3, seed 0 unless noted. Script:
`runs/rounding/run_*.sh`; logs: `runs/rounding/<name>/` (git-ignored).

**Noise.** This turned out to be the main difficulty.

- `train_fused` (AdamW float params) is **not reproducible run to run on the GPU**; see also
  `docs/reproducibility.md`. Three SR runs with identical settings ended at **4.013, 4.309 and
  3.951**: 0.36 apart. A gap under about 0.3 between two of its runs means nothing.
- `train_intparams` reproduced exactly for `sr`: 4.0159 twice, identical at every eval. For
  `rtn-ef` two runs differed by 0.003.
- **The seed matters a lot more.** SR with seed 1 ended at 5.12, against 4.02 with seed 0. At
  1M tokens every run sits on a plateau near 5.8–6.0 for a while, and the final loss depends
  mostly on when it escapes.
- So final losses are compared only within a seed. The flip rates and the rounded-to-zero
  fractions show the mechanism more directly than the losses do.

## Results

### (a) Trit accumulator, everything else unchanged

The non-ternary params use AdamW (`train_fused`):

| rounding | final val | cum flips | acc rounded to zero, steps 1–40 / last | ternary state (ideal, B/param) |
|---|---|---|---|---|
| sr (3 runs) | 4.013 / 4.309 / 3.951 | 11.2% / 5.8%, 2 runs | 98.7% / 99.8% | 0.59 |
| rtn (2 runs) | 4.394 / 4.525 | 0.47% / 0.60% | **99.95% / 100%** | 0.59 |
| floor | **6.200** | 76% | 91% / 99% | 0.59 |
| rtn-ef, f32 residual (2 runs) | 4.136 / 4.120 | 1.1% / 1.2% | 99.6% / 99.7% | 4.59 |
| rtn-ef, 4-bit residual | 4.331 | 1.8% | 99.4% / 98.6% | 1.09 |

The non-ternary params use integer SR (`train_intparams`, the float-free trainer's setup):

| rounding | final val, seed 0 | seed 1 | cum flips, seed 0 | acc rounded to zero, steps 1–40 / last |
|---|---|---|---|---|
| sr (default) | **4.016** | **5.118** | 7.6% | 98.9% / 99.8% |
| rtn | 5.837 | — | 0.22% | 99.9% / 100% |
| floor | 5.841 | — | 28% | 94% / 99.8% |
| rtn-ef, f32 residual | 4.719 | 5.813 | 0.50% | 99.5% / 99.8% |
| rtn-ef, 4-bit residual | 5.823 | — | 0.28% | 99.1% / 99.2% |
| rtn-ef, f32, γ ×10 (3e-2) | 5.513 | — | 9.9% | 97.3% / 99.2% |
| sr, γ ×10 (control) | 5.250 | — | 11.4% | 97.1% / 99.1% |

### (b) Integer parameter rule

All runs use `train_intparams` with SR trits. The rule is `sr` for the embedding, gains and
scales; only its rounding changes.

| rounding | final val, seed 0 | embedding updates rounded to zero, steps 1–40 / last | gains + scales rounded to zero, steps 1–40 / last | extra state |
|---|---|---|---|---|
| sr (default, 2 runs) | **4.0159 / 4.0159** | 73% / 96% | 16% / 49% | — (1.04 B / non-ternary param) |
| rtn | 4.539 | 80% / 99% | 19% / 39% | none |
| floor | 5.508 | 52% / 51% | 13% / 34% | none |
| rtn-ef, f32 residual (2 runs) | 4.276 / 4.279 | 73% / 96% | 16% / 36% | +4 B / param (5.04 total) |

## Reading the results

- **Stagnation is real, and the trits show it most.** The accumulator update per step is
  γ·(T/τ)·ĝ = 0.12·ĝ levels at peak γ (less as γ decays). It reaches the half-level that RTN needs
  only when |ĝ| > 4. Under RTN:
  - accumulators almost never move (99.95%);
  - decay never takes effect, since (1 − γ)·A rounds back to A;
  - trits stop flipping after about step 40.

  RTN keeps the rounding unbiased on average over values, but not for a fixed small update, and
  a fixed small update is what each element sees step after step.
- **For the embedding, RTN loses less, but enough to matter.** At lr 1.5e-3 the step is about one
  int8 LSB, so even SR leaves 73% of the values unchanged. RTN loses another 7 points early and
  more as the cosine lr decays. The decoupled weight decay (lr·wd·P ≈ 0.02 LSB) is lost entirely.
  The run was 0.52 worse, and the trainer reproduces to the bit, so this gap is real for this
  seed.
- **Floor is biased in the direction the brief predicts.**
  - Parameters: every element with a positive update moves down at least one LSB. The embedding
    "rounded to zero" fraction stays at 51% instead of rising. Result: +1.5 nats.
  - Trits: floor((1 − γ)·A) drops a positive accumulator by one level every step, while negative
    levels hold. Pressure is pushed negative, so trits are pushed toward +. Flips summed to
    76% of the trits. Result: +2.2 nats in `train_fused`.
- **EF fixes the bias and the stagnation, at a memory cost.**
  - With a float32 residual, the trit accumulator plus residual is the unclipped fp32
    accumulator (clipped at ±4.5 levels). The older unfused `p2-fp32` run (4.128) matches
    acc-rtn-ef (4.136 / 4.120).
  - It integrates the true pressure, yet flips 5–15× fewer trits than SR. Most of SR's flips are
    therefore driven by noise: a random walk of the rounded accumulator across the threshold.
  - Whether those flips help depends on the setup. With AdamW float params EF tied SR (rerun
    noise 0.36). With integer SR params EF was worse on both seeds (+0.70, +0.70). There the
    low-flip runs sat on the ~5.8 plateau longer.
  - γ ×10 raised EF's flips to SR's level (9.9%) but did not fix it (5.51). It also hurt SR (5.25),
    so the flip count alone is not the explanation.
- **A 4-bit residual is not enough.** It rounds the remainder to nearest at 1/16 of a level, so
  pressure under 1/32 level per step is lost again. It trained like plain RTN (5.82). A residual
  that works needs roughly the Q16 low half: 16 bits.

## What a working variant would save in the integer trainer, and what it would cost

- **Saved (SR → RTN/EF):** the per-element `lowbias32((i + key) mod 2³²)` hash: 2 32-bit
  multiplies, 3 xor-shifts and an add per weight per step, in the trit update (examples/trit_update.tern) and in
  `param_update`.
  - RTN becomes `(u + 0x8000) >> 16`: one add and one shift. In balanced ternary it is a plain
    truncation.
  - The step would also stop depending on (seed, t, i). Order independence holds either way,
    because the rule is elementwise.
  - Next to the O(out·in·T) gradient, this is a small share of the step. The hash is O(out·in),
    independent of the token count.
- **Cost of EF:** the residual is the low 16 bits of `u`, the Q16 accumulator, so +2 B per ternary
  weight. The ternary state is 0.59 B/param ideal: 1.58 bits for the trit plus 3.17 for the
  2-trit accumulator. It would become about 2.6 B, against a brief target of ≤ 1–2 B. Fewer
  residual bits bring back the stagnation (4 bits: 5.82).
  - For the int8 embedding the residual would be at least int8 per value. That doubles the 1.04
    B per non-ternary parameter, and the rule was still 0.26 worse.
- **Verdict:**
  - Keep SR in both places.
  - Balanced-ternary truncation is a fine way to *round a result* (forward-pass requantization,
    `rshr`), where the value is used once.
  - It is the wrong way to accumulate many sub-LSB updates into the same state, which is what an
    optimizer does.

## Caveats

- One seed per configuration, except the repeats and the seed-1 pair above. At 1M tokens the
  seed spread (4.02 vs 5.12) is larger than most gaps here. Only these results are robust:
  - floor is bad;
  - RTN stagnates in the trits (flip and zero fractions);
  - parameter RTN and EF are worse than SR on a bit-reproducible trainer.

  The EF-trit result is not settled.
- The simulation is in float32 with MLX's PRNG. It is not the exact integer rule. The EF residual
  is float32, the best case.
- The cheap "half-stochastic" options were not tried: dithering with fewer random bits, or one
  random number shared across a row. They keep unbiasedness at lower cost and are the natural
  next step if the hash ever shows up in a profile.
