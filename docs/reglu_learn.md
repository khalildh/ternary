# Learning inside the ReGLU circuit: one training step as gates

The [recurrent ReGLU toy](tfs_flat_reglu_toy.md) is a trained transformer, its decoder loop and its tools in one fixed
program of gates

```
v[o] = (Σ ±v) · relu(Σ ±v)          (checked int64, ±1 edges, int64 constant cells)
```

run once per microtick on a state vector. Its weights are constant cells: the circuit infers but does not learn.
This experiment checks the other half on the smallest real case. It compiles **one integer training step of one
BitLinear layer** into the same kind of gates. The weights and the trainer's state are held as **circuit state**, so each tick is one
training step, exact to the bit against the repo's integer trainer.

Code: `tfs/reglu_learn.py` (spec, circuit, runner), `examples/reglu_learn_ref.tern` (the tern trainer's step for one
layer), `tfs/reglu_learn_eval.py` (exactness and scaling measurements, the proof export), `tfs/reglu_learn_trace.py`
(the trace of one weight's change), `tests/test_reglu_learn.py`. Results: `docs/results/reglu_learn/`.

## What one tick computes

The layer is a classifier: `m` outputs from an `n`-wide BitLinear input, `T` examples per step. Every operation is
the integer trainer's own, with its rounding, saturation, shifts and PRNG streams:

| Stage | Operation | Reference |
|---|---|---|
| forward | logits = sat32(rshr((q · Wᵀ) · scale · a, 32)), Q16 | `intref.bitlinear` (o / down: shift 32, 32 bits); `int_tensor.residual` |
| loss | dlogits = softmax − onehot, Q24: `iexp` of logit − row max (a degree-3 polynomial and a variable shift), one rounded division by the row sum | `intref_bwd.ice_bwd`; `int_tensor.loss` |
| dx | stochastic int8 errors `iqerr8`, `qe @ W` with the weights before the update, `ierr_rescale` | `intref_bwd`; `int_tensor.lin_bwd` |
| weight gradient | stochastic int8 errors with one global scale `iqerr8w` (bit length of the max, a variable rounded shift), G = qwᵀ @ q (err_dw = 0, the default) | `intref_bwd.iqerr8w`; `int_tensor.lin_bwd` |
| trit update | sum of squares; EMA normalizer (first step: this step's statistics first, then lagged); rĥ = (r2 ≪ 32) // c; rms = isqrt(rĥ ≪ 8); S = the largest S with (η ≪ (S+8)) // rms < 2³¹ and K; pressure floor(G K / 2^S); thresholds at level 2; trits saturate; reset where moved; stochastic rounding to the 2-trit accumulator | `intref_update.apply_update`; `trit_update.tern` `U.update` |
| PRNG | every draw is lowbias32((i + key) mod 2³²), key = lowbias32(seed_lo ⊕ lowbias32(ctr)) ⊕ seed_hi | `intref_bwd.rnd32`, `prng_key`; the update's key from its own step counter |

The seeds and counters are the trainer's for layer 0, site 0: seed_err = seed + 2³², ctr = 256 t (weight-gradient errors) and
256 t + 1 (dx errors), and the update's seed is seed + 2³³.

**State** (the feedback vector, one int64 per value): `W` (m×n trits), `acc` (m×n accumulators, levels −4..4), the
update's scalars `t` (the step counter), `flips`, `r2`, `c`, `rms`, `K`, `S`, the **batch slot** `q` (T×n int8), `a`
(T, Q24) and `tgt` (T class ids), and `dx` (T×n, the last step's input gradient, the output a previous layer would
consume). The host writes the next batch into the slot between ticks. Everything else is gates. Observers (outputs
outside the state) expose logits, dlogits, G, the step's flips and the quantized errors for checking.

**What the gates do with nonlinear arithmetic.** Every division, variable shift, bit length, square root and hash is
spelled out as fixed gates, as the toy's lowering does (`Builder` of `tfs/flat_reglu.py`; `tfs/reglu_learn.py`'s
`Ops` adds helpers on it, nothing in the shared lowering changed):

- comparisons are `relu(x − c + 1) − relu(x − c)`, and products are `a·relu(b) − a·relu(−b)` (one gate when `b ≥ 0`);
- divisions by a variable are restoring long division with as many quotient bits as the bounds need (7 for the
  int8 quantizers, 25 for the softmax, 22 for the pressure). rĥ = (r2 ≪ 32) // c streams r2's bits, so nothing
  passes 2⁶³;
- variable shifts are one-hot selections, built from threshold comparisons on the shared scalar (S, k) or from
  the quotient bits (`iexp`'s z, as 2^z = Π(1 + b_i(2^(2^i) − 1))). `rshr(y, z)` becomes floor((2y + 2^z) / 2^(z+1));
- (K, S) needs no search: with η a constant, "K < 2³¹ at S" is rms ≥ ⌊η 2^(S−23)⌋ + 1, a fixed threshold per S. S is
  the count of passed thresholds, and K is a 31-bit long division whose dividend bits are η's bits, picked by the
  one-hot of S;
- lowbias32 runs on bits: a xor is one gate, (a + b)·relu(2 − a − b). A product mod 2³² by a constant is a sum of
  bit·constant gates followed by a bit decomposition;
- two exact rewrites keep values inside int64, both proved equal on the outputs. The update's pressure is clamped
  at ±2²⁰ instead of the spec's int32 saturation: any |pressure| ≥ 2¹⁹ + 2¹⁸ already gives the same move and the
  clipped level, as `trit_update.tern`'s own ±2³⁰ clamp argues. `iexp`'s exponent is clamped at 32 ln 2: for z ≥ 32
  the rounded shift of y ≤ 2³⁰ is already 0.

Each decomposition needs a bound, so the circuit has a declared input domain: q is int8, 0 ≤ a < a_max with
scale · a_max ≤ 2⁴⁴ (`intref.irescale`'s own bound), classes lie in 0..m−1, and t < 2²⁰. The host refuses batches
outside it (`check_batch`). Every other bound follows from these and is computed when the circuit is built.

**Not in the circuit**: the host's data loading and input normalization (the batch slot holds the BitLinear input
(q, a) as the trainer's `inorm` gives it), the learning-rate schedule (η = 7864, γ = 197: the trainer's peak values,
as constants), the integer SR rule for the layer's scale (fixed), the loss value (only its gradient is needed), and every
other layer. One layer is shown, not the model.

## Exactness

The circuit's state after every step is compared to two references. One is the Python spec (`spec_step`), the
intref functions composed as `intref_trainstep.Trainer.lin` does for one BitLinear. The other is the tern trainer
(`examples/reglu_learn_ref.tern`), which calls `int_tensor.tern`'s `loss`, `qerr8`, `err_rescale`, `qerr8w` and
`trit_update.tern`'s `U.update`. Its few lines of `residual` and `lin_bwd` are written out because those functions
take records that only `int_tensor` can build. The comparison covers W, acc, t, flips, r2, c, rms, K, S, dx, and the
logits, dlogits, G and quantized errors of the step.

| Check | Result |
|---|---|
| circuit vs spec, d = 4, 8, 16, 32 (T = 4): 3 seeds × 12 steps each | **144/144 steps** equal in every port and observer |
| circuit vs spec, d = 64 (T = 4): 1 seed × 6 steps; d = 16 at T = 2 and T = 8: 3 × 12 | 6/6, 36/36, 36/36 |
| tern trainer vs spec, d = 16, 8 steps, interpreted and compiled (ternc) | 8/8 and 8/8 (13 flips) |
| edge cases (tests): η = 2²² and 2³⁰ (many flips, saturated trits, clipped levels), η = 1 (S = 44), γ = 0 and 65536, a = 0 (G = 0, rms = 0, K = S = 0), q = 0, the domain's extremes, non-square layers | equal |
| packed executor (`PackedNetwork`, the one the prover is checked against) vs the flat one | equal next states |

The flips start at steps 3 to 5, because the accumulators need two levels of pressure first. Over the 12 steps the
d = 16 runs flip 62 trits in total across the three seeds.

## Size and how it scales

Gates by kind: *affine* means G is the constant 1, *relu* means L is the constant 1, *constant product* means one
form is static, and *product* means both forms are dynamic. Step times come from one C executor tick on the shared
machine.

| d (m = n), T = 4 | gates | per weight | affine / relu / const. product / product | edges | program | state (typed / int64) | step |
|---:|---:|---:|---|---:|---:|---:|---:|
| 4 | 65,193 | 4,075 | 17,614 / 22,545 / 19,629 / 5,405 | 210,340 | 5.2 MiB | 232 / 632 B | 0.27 ms |
| 8 | 144,641 | 2,260 | 40,086 / 50,729 / 40,821 / 13,005 | 459,660 | 11.4 MiB | 408 / 1,656 B | 0.57 ms |
| 16 | 372,765 | 1,456 | 105,346 / 131,217 / 100,125 / 36,077 | 1,174,300 | 29.3 MiB | 952 / 5,240 B | 1.4 ms |
| 32 | 1,105,345 | 1,079 | 317,014 / 388,441 / 286,181 / 113,709 | 3,465,724 | 86.7 MiB | 2,808 / 18,552 B | 4.3 ms |
| 64 | 3,674,613 | 897 | 1,064,698 / 1,287,393 / 927,597 / 394,925 | 11,493,244 | 287.8 MiB | 9,592 / 69,752 B | 15.5 ms |

By stage at d = 16, T = 4: forward 9,924, loss 56,764, dx 58,727, weight gradient 65,503, normalizer 2,340, update
179,041. At d = 16 the batch size moves the per-example stages: T = 2 needs 278,939 gates and T = 8 needs 560,309.
The update stays at 179k.

A least-squares fit over the seven built shapes gives **gates ≈ 690 · m n + 7.2 · T m n + 2,815 · T m + 8,557**,
within 0.14 % on each of them. This is an in-sample fit; the terms follow from the construction:

- **≈ 690 gates per weight** for the update. Of those, ≈ 620 are its PRNG draw (one lowbias32 on bits is 640 gates,
  some of them pruned here) and ≈ 70 are the update arithmetic (pressure division, thresholds, clip, levels).
- **≈ 7 per multiply-accumulate** for the three matrix products: forward, dx and G, 2 gates per signed product.
- **≈ 2,800 per (example, output)** for the softmax (`iexp`, the division), the two error quantizers and their
  PRNG draws.
- **≈ 8.6k fixed**: the normalizer's scalars (EMA, rĥ, isqrt, K, S), the three PRNG keys, the global maximum and
  its shift.

**Extrapolation (from these fits alone, not built or run):** one step of a 4096 × 4096 BitLinear with T = 4,096
tokens would take ~12 G gates for the update, ~500 G for the matrix products and ~47 G for the per-(token, output)
work, ~0.55 T gates in all. As in any trainer, the matrix products dominate at large batches. The update's cost per
weight is fixed, and almost all of it is the hash. A cheaper PRNG gate design, or random bits supplied as committed
state, would cut the update's cost by up to ~10×. This is not a claim about full-model training cost: the norms, attention, SwiGLU,
the embedding and the SR rule are not lowered here.

## Proof of one training step

`tfs/reglu_learn_eval.py export` writes the d = 16 program in wire_stark's format (`tfs/reglu_stark_export.py`'s
`write_program`, unchanged) and one states file per tick (the input S_s with batch s in its slot, and the raw
output). The host overwrites the batch slot between ticks, so the run is proved tick by tick and the proofs are not
chained. Widths were calibrated like the toy's (`reglu-calibrate --slack 20`) on 21 real ticks: 3 seeds × 7 steps.

| | d = 16, T = 4 |
|---|---|
| program | 372,765 gates (all in the next state's cone); SHA-256 `a8e050fd…`, widths `2320fea4…` |
| calibration | 0 failing gates; 423,167 gate rows, 240,364 range rows (167,910 relu signs, 9,194 L, 62,605 outputs); 5 segments, 1,050,624 padded rows (the toy: 10.2 M) |
| setup | 4.3 s, 1.2 GB peak |
| prove step 7 of seed 0 (5 trits flip) | **36.7 s** (2 threads, the discovery sweep running beside it; commitments 4.8 s, gate segment 17.5 s, range 7.8 s, table 6.6 s), 2.5 GB peak RSS |
| proof | **1,424,092 bytes** |
| verify | **0.12 s**, 82 MB: `ACCEPT: program a8e050fdefe52bf7 maps S_0 65d907f5974efc63 to S_T ce420cb739f25c83` |
| wrong claims | the same proof with step 6's output as the final state: REJECT; from seed 1's step-7 input: REJECT |

The statement is: *the program with hash H, under widths H_w, takes the state committed by r_in (weights,
accumulators, normalizer, step counter and the batch) to the state committed by r_out (new weights, accumulators,
statistics, counter, dx).* The batch is part of the committed input. Whether that batch is the right data is a
claim about the host and lies outside the proof. Numbers: `docs/results/reglu_learn/proof.json`.

## Tracing a weight's change

Every intermediate is an exact integer wire, so a weight's change can be read off the wire bank of the proved
program. `tfs/reglu_learn_trace.py` evaluates every wire of one tick and checks the bank against the C executor's
outputs. It then follows the first weight that flips (`docs/results/reglu_learn/trace.json`, d = 16, seed 0).

**W[12, 3] goes 0 → +1 at step 3.** Its pressure: G[12, 3] = −1,180 = Σ_t qw[t, 12] · q[t, 3] over the four
examples, with terms **−20, −1,080, +30, −110**. With K = 1,883,872,307 and S = 30 this gives floor(G K / 2³⁰) =
−2,071. The accumulator arrived at −2 (−131,072 in Q16), decayed by (1 − γ) to −130,678. The sum u = −132,749 is
below the threshold of −131,072, so d = −1 and the trit moves up (descent on a negative gradient).

| example | class | q[t, 3] | dlogit[t, 12] (Q24) | qw | term | u without it | flips without it |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0 | 1 | −4 | 670,463 | 5 | −20 | −132,714 | yes |
| 1 | 6 | −45 | 2,917,188 | 24 | **−1,080** | −130,854 | **no** |
| 2 | 11 | 15 | 165,363 | 2 | +30 | −132,801 | yes |
| 3 | 13 | −110 | 194,776 | 1 | −110 | −132,556 | yes |

None of the four examples belongs to class 12. Every dlogit is the softmax probability the layer put on the wrong
class 12 (example 1: 2,917,188 / 2²⁴ = 0.17). Example 1 is the **only necessary one in this step**: remove its term,
hold every shared normalizer (k, m, K, S) at its value, and u stays at −130,854, 218 short of the threshold.
Removing any one of the other three moves u by at most 193, and the trit still flips.

Most of the pressure came earlier. The accumulator history of W[12, 3] is G = −13,736 at step 1 (acc 0 → −1),
−13,593 at step 2 (−1 → −2), then −1,180 at step 3, which moves the trit and resets the accumulator to 0.
Example 1 tipped a weight that the first two batches had already pushed to the edge. The stochastic rounding's draw
is part of the trace too (the step-1 level is −1, not 0, because of it).

The what-if holds every shared normalizer fixed. That is the exact counterfactual on G's terms, not a rerun of the
step without the example: a rerun would also change the global maximum of `iqerr8w`, its shift k, and from the
next step on the EMA.

## What is and isn't shown

Shown:

- a complete integer training step, with forward, loss gradient, backward and the trit update with its state and
  PRNG, as one fixed program of the circuit's single gate kind;
- the weights and the optimizer state are circuit state, not constant cells;
- the step is exact to the bit against the repo's Python spec and its tern trainer, at five sizes, several seeds
  and batch sizes, and the edge cases;
- a STARK proof of one training step by the existing per-tick prover, with the batch inside the commitment;
- an exact per-example account of one weight's flip.

Not shown:

- the whole model, or even one transformer block: RMSNorm with its backward, attention, SwiGLU, the embedding, and
  the integer SR rule for scales and gains are not lowered;
- the schedule (η and γ are constants);
- data loading: the host fills the batch slot and normalizes the inputs;
- a chain of proved steps. Each tick is proved alone, because the host writes the next batch between ticks. A
  chain would need the batch writes in the statement, for example a committed data stream;
- any speed advantage: the C executor's 1.4 ms per step at d = 16 compares with microseconds for the tensor
  trainer;
- the full-model cost: the extrapolation above comes from one layer's measured fits and covers the update and the
  three matrix products only.

The next section lifts the first two limits for a tiny block.

## A whole training step of a tiny block

`tfs/reglu_block.py` compiles **one complete training step of a one-block integer transformer** into the same gates:
embedding, RMSNorms, RoPE attention, SwiGLU, the tied head and loss gradient, the whole backward, the seven trit
updates, the integer SR rule for the embedding, gains and scales with global gradient clipping, and the schedule
computed from the step counter. Every parameter and all optimizer state are circuit state. The step is exact to the bit
against the repo's integer trainer, and one step is proved with wire_stark.

Code: `tfs/reglu_block_ops.py` (bounded integer ops on gates), `tfs/reglu_block_parts.py` (the trainer's ops, one
function per spec function), `tfs/reglu_block.py` (the composed step, the reference glue), `tfs/reglu_block_eval.py`
(measurements, export), `tests/test_reglu_block.py`. Results: `docs/results/reglu_block/`.

**Which trainer.** The reference is `tern/intref_trainstep.py`'s `Trainer` (the spec of `examples/train_int.tern` and
`examples/int_tensor_trainer.tern`). The BitLinear step of the previous sections came from this trainer, and the
pieces this step needs all live there: the trit update with η and γ, RMSNorm gains, SwiGLU, RoPE and the tied int8
embedding. The integer hybrid's trainer (`tern/intref_hybrid.py`) is a different model. It uses int16 master weights
under the momentum SR rule, a triadic FFN and ternary K/V, and it has no trit update, so it is not what is lowered here.
Its FFN is SwiGLU-free; this block's is the trainer's SwiGLU, with the SiLU and SiLU′ tables. The hybrid's step is
lowered in [its own section](#the-integer-hybrids-training-step) below.

**The tiny model.** One layer, V = 5, D = 4, H = 2 (head dim 2), F = 4, one window of T = 3 tokens per step, all
`HP` defaults (err_dw = 0, the integer SR rule with nolag, clipping, scale_group = 1). The schedule runs 20 steps with
a warmup of 3, so the checks cover the warmup and the cosine decay. The host writes only the batch (tokens, targets)
into the state's slot. Everything else is gates:

| Stage | Operations (each mirrors one spec function) | Spec |
|---|---|---|
| schedule | s = t; sc = sched(s) (warmup ramp, then the 65-entry cosine table with interpolation); γ, η, lr = ⌊peak · sc / 2¹⁶⌋; lrwd = ⌊lr / 10⌋ | `intref_trainstep.sched` |
| forward | iembed (token one-hot); 5 × inorm (`intref_train.inorm`: bit length, variable shift, isqrt, two divisions); 7 BitLinears; irope on q, k; causal integer softmax attention (iexp, row sums, rounded divisions); SiLU table; imul; tied int8 head | `intref`, `intref_train.forward` |
| loss | dlogits = p − onehot (Q24) | `intref_train.loss` |
| backward | ihead_bwd; 5 × inorm_bwd (reciprocal 2⁶²/r, three variable shifts, rdivs, bit lengths); iattn_bwd; irope_bwd; SiLU′ table; imul_bwd; 7 × (iqerr8, ierr_rescale, iqerr8w, G = qwᵀ q) with their PRNG streams; iembed_bwd; the scale dots (idot) | `intref_bwd`, `Trainer.step` |
| trit updates | 7 × `apply_update` with η and γ as wires: (K, S) now compare η · 2^(S+8) with rms · 2³¹ for every S (η is no longer a constant) | `intref_update` |
| SR rule | isat_shr, scale_grad (a division by the scale), clip_gmul (isqrt of the summed squares), then `update` ("sr", lag off) for the embedding (a normalizer per row; row scales doubled or halved), 5 gains and the grouped scales (clamped to [1, 2²⁴ − 1]) | `intref_params.update`, `intref_trainstep` |

**State** (334 int64 values; 810 bytes at their natural widths): t, the domain counter, E8 (V × D) and its row
scales, five gains, seven trit matrices with their accumulators and their r2, c and flips, the scales, the SR
normalizers (r2 per group as two 36-bit limbs, c), and the batch slot.

### How the lowering stays exact

Every value is a wire array with one static interval. The ops in `reglu_block_ops.py` size every bit decomposition,
long division, variable shift (a one-hot of the shift and a divisor ladder) and comparison from those intervals. The
intervals are computed when the circuit is built, and a bound past ±2⁶² refuses to build. Three devices cover what
intervals can't see:

- **`assume(x, lo, hi)`** clips x and adds [x outside] to the state's **domain counter** `dom`. The assumptions are
  the spec's own limits: a BitLinear input unit a < 2³¹ (`iqerr8w`), scale · a < 2⁴⁴ (`irescale` raises), the head's
  a < 2²⁴ (`ihead_bwd` raises), the embedding's SR step < 2³¹ (`update` raises). They also cover structural bounds
  the spec relies on: |zx| ≤ 2²⁴, r ≥ r_min, |x̂| ≤ 2²³, |u′| ≤ 2³⁰, the softmax sum ≥ iexp(0), c ≥ 2²⁵ after the
  fold, and the bounds of three products in `inorm_bwd`. The next state is also held to the state's domain: gains
  |g| ≤ 2²⁴ (256.0), row scales < 2³⁸, t < 2²⁰. While `dom` stays 0, every value equals the spec's. A step that
  leaves the domain is counted in the proved state, not silently wrong. In all the runs below `dom` stayed 0.
  `test_domain_counter_flags_a_violation` checks that a step where `irescale` would raise is counted.
- **`fact(x, lo, hi)`** narrows an interval without gates where the construction proves it: one-hot bits, softmax
  probabilities ≤ 2^F (e ≤ S), quantized errors ≤ 127, gmul ≤ 2¹⁶, the interpolated cosine, and long-division
  remainders. The exactness tests check them.
- **No intermediate near 2⁶².** The spec computes some values up to 2⁶² in int64: m ≪ 31 in inorm, 2⁶² // r and
  u · (Rc ≫ t₂) in inorm_bwd, and the SR rule's G · K. The prover's soundness check (C5 in
  `wire_stark/src/reglu_air.rs`) needs every partial sum of every gate form below 2⁶³ under the calibrated widths.
  The first lowering failed it on 5,515 gates at any slack. The final one streams those divisions over the
  numerator's bits, so the remainder stays below twice the divisor (`udiv_shl`, `recip_pow2`). It takes the RMS
  square root digit by digit (`isqrt_shl`) and splits u · R into a 12-bit low part and a high part, using sh ≥ 12.
  The clamped shift of G · K becomes a 32-bit restoring division that saturates by itself. Each rewrite is exact and
  is checked like the rest.

### Exactness

| Check | Result |
|---|---|
| composed step vs `Trainer.step`, every parameter and optimizer state after every step | **18/18** steps (3 seeds × 6) and **30/30** (1 seed through the whole 20-step schedule and past it: η from 2,621 up to 7,864, then down to 786), 25 trit flips in all, `dom` = 0 |
| parts vs their spec functions on random inputs (60 trials at the middle size, ≥ 10 at the others; extreme magnitudes, zeros, saturations) | norm (fwd + bwd), attention (q/k/v + RoPE + fwd + bwd), SwiGLU (fwd + bwd), embedding / head / loss (fwd + bwd), BitLinear backward: **0 mismatches** at every size |
| trit update with η, γ as wires (η = 0 included) | 3 sizes × 32 steps, 0 mismatches |
| SR rule, fixed point (n = 4, 7, 16) and embedding (3, 5, 8 rows; saturated ±(2³¹ − 1) and zero gradients; rows that double and halve their scale) | 6 × 32 steps, 0 mismatches |
| schedule | every step of three schedules (1,150 values), 0 mismatches |
| packed executor (the prover's) vs the flat one | equal next states on all 12 exported ticks |

### Size

Composed step (V = 5, D = 4, H = 2, F = 4, T = 3): **962,341 gates** (affine 215,345 / relu 375,829 / constant
product 320,108 / product 51,059), 3.28 M edges. By stage: schedule 1,128, forward 138,859, loss 13,983,
backward 544,317, trit updates 110,885, SR rule 152,659. One C-executor tick takes 4.4 ms; the build takes 12 s and
825 MB.

Parts at a few sizes (gates; fits are least squares over these sizes, **in sample**. With as many sizes as terms a fit
is exact by construction, so only the per-unit costs are informative):

| Part | sizes → gates | fit |
|---|---|---|
| RMSNorm fwd + bwd, (rows N, width D) | (2, 4) 25,817; (3, 4) 38,723; (3, 8) 63,204; (4, 8) 84,269 | ≈ 4,745 N + 2,040 N D |
| attention + q/k/v + RoPE, fwd + bwd, (T, D, H) | (2,4,2) 22,757; (3,4,2) 39,075; (4,4,2) 58,363; (3,8,2) 59,015 | ≈ 1,485 per causal score + 1,852 per (token, channel) |
| SwiGLU gate/up + tables, fwd + bwd, (N, D, F) | (3,4,4) 198,049; (3,4,8) 396,061; (4,4,8) 528,081 | ≈ 16,500 per hidden unit (N F), the SiLU (4,561 breakpoints) and SiLU′ (11,052) tables |
| embedding + head + loss, fwd + bwd, (N, D, V) | (3,4,5) 46,213; (3,4,8) 64,207; (4,8,8) 104,681 | ≈ 1,390 per logit + 4,860 per row |
| BitLinear backward, (N, out, in) | (3,4,4) 30,931; (3,8,4) 56,423; (4,8,8) 78,018 | ≈ 1,980 per (token, output): two PRNG draws each |
| trit update, η and γ wires | (4,4) 16,210; (4,8) 27,666; (8,8) 50,586 | ≈ 716 per weight + 4,750 (max error 0.01 %) |
| SR rule | fixed n = 4, 7, 16: 12,903 / 18,000 / 33,291; embedding 3, 5, 8 rows × 4: 38,294 / 62,966 / 99,974 | ≈ 5,710 per normalizer group + 1,680 per parameter (max error 1.5 %) |
| schedule | 712–822 | constant |

The SiLU and SiLU′ lookups are the largest per-element cost. Each table is a sum of c_j · relu(x − j) over its
nonzero second differences, one gate each, and that comes to ~15.6k gates per hidden unit. In the tiny block they
make ~19 % of the step. The PRNG draws (one lowbias32, ~640 gates) dominate the BitLinear backward and the updates,
as in the one-layer case.

### Proof of one full step

`tfs/reglu_block_eval.py export` writes the program and 12 real ticks (3 seeds × 4 steps). Widths were calibrated
with `reglu-calibrate --slack 4` on those ticks. Slack 4, not the toy's 20, keeps the largest honest values
provable; widths only decide which honest runs can be proved, not soundness.

| | tiny block, one full step |
|---|---|
| program | 962,341 gates, all in the next state's cone; program id `00f623a10b8183bf`, widths `bdb8c043…` |
| calibration | 0 failing gates; 1,145,638 gate rows, 856,751 range rows; 6 segments, **2,491,392 padded rows** (#408's layer: 1.05 M) |
| setup | 10.8 s, 2.1 GB peak |
| prove seed 0, step 4 (after warmup, one trit flip) | **89 s** on 2 threads (commitments 12.0 s, gate segments 35.2 + 4.3 s, range 31.1 s, table 6.2 s), **4.2 GB** peak RSS |
| proof | **1,824,940 bytes** |
| verify | **0.24 s**, 202 MB: `ACCEPT: program 00f623a10b8183bf maps S_0 ec64569136f3ebbf to S_T 4d5c814d6f242677` |
| wrong claims | step 3's output as the final state: REJECT; seed 1's step-4 input as the initial state: REJECT |

The statement is: *the program with hash H, under widths H_w, takes the committed state to the committed next state.*
That state holds every parameter, every optimizer state, the step counter (and with it η, γ and lr), the domain
counter and the batch. As before, the batch is the host's claim, and the ticks are proved one at a time, not
chained. Numbers: `docs/results/reglu_block/proof.json`.

### The PRNG's cost

The task allowed cutting the hash cost if it stayed bit-exact. **This was not done.** These are estimates only, not
built. The draw's 33-bit input decomposition (~5 gates per bit) could become a constant-add ripple on the key's
bits, which `key` already has (~2.5 gates per bit). The bit extractions could feed later forms without materializing
each bit (4 instead of 5 gates per bit). Together that would take a draw from ~640 to roughly 450–500 gates with the
same stream. A larger cut needs random bits supplied as committed state, which changes the statement rather than the
gates.

### What is and isn't shown

Shown: a complete training step of a one-block transformer: forward, loss gradient, backward, all seven trit
updates, the SR rule for every non-ternary parameter with clipping, and the schedule. All of it runs as one fixed
ReGLU program over a state that holds the whole model and its optimizer. It is exact to the bit against the repo's
integer trainer for 48 steps over 3 seeds, its parts are exact on random inputs, and one step is proved and verified.

Not shown:

- **larger shapes**: only V = 5, D = 4, H = 2, F = 4, T = 3, one layer and one window were composed (parts at a few
  more sizes). The fits above are in sample. A d = 768 block is not extrapolated here, because the SiLU tables and the
  per-row norm costs scale differently from the matrix products;
- **the loss value**: `iln` is not lowered, because only the gradient enters the step. The trainer's saturation
  counts, `max_flips`, the SR rule's clip and renormalization counters and evaluation are diagnostics and are not
  state;
- **other configurations**: the `HP` options not taken: err_dw = 1 (ternary errors), sign-SGD, scale_group = 0,
  acc_frac > 0, lag on;
- **the hybrid**: `intref_hybrid.py`'s trainer (int16 masters with momentum, triadic FFN, ternary K/V) is not lowered
  here; the next section does it;
- **the domain**: exactness holds while `dom` = 0, that is, gains within ±256, row scales below 2³⁸ and the spec's
  own limits. The runs never left it, but nothing shows that long training stays inside;
- **data and chaining**: the host writes the batch; the proof is one tick, and widths calibrated on 12 ticks may not
  cover other runs.

## The integer hybrid's training step

`tfs/reglu_hybrid.py` compiles **one complete training step of the integer hybrid** (`tern/intref_hybrid.py`'s
`Trainer`: the model family the agents train) into the same gates. It covers the embedding, the RMSNorms, attention
with ternary K and V, the triadic FFN (codes, pair code, cube), the tied head and loss gradient, the whole backward with
the hybrid's own error quantizers, global clipping, the schedule, and the `srm` rule for every tensor (int16 masters with
per-row scales, momentum, renormalization). Every parameter and all of the rule's state are circuit state. The step is
exact to the bit against the Trainer, and one step is proved with wire_stark.

Code: `tfs/reglu_hybrid_parts.py` (the hybrid's ops, one function per spec function), `tfs/reglu_hybrid.py` (the
composed step, the reference glue), `tfs/reglu_hybrid_eval.py` (measurements, export),
`tests/test_reglu_hybrid_train.py`. Results: `docs/results/reglu_hybrid_train/`.

**The tiny model.** One layer, V = 5, D = 4 (D0 = D), H = 2 (head dim 2), F = 2 (a cube of 4 pairs), one window of
T = 3 tokens per step (B = 1). It uses the `Trainer`'s defaults throughout: rule `srm` without lag, clipping on, peak
lr 2e-3 with weight decay lr / 10 on the matrices and none on the gains, KVQ = 1 (ternary K / V), CQ = 127, no
code gate, no output gates, no LoRA, global heads, integer RoPE tables, Q15 probabilities. The schedule runs 20 steps
with a warmup of 3. No option is changed for the lowering. The host writes only the batch (tokens, targets) into the
state's slot.

| Stage | Operations (each mirrors one spec function) | Spec (`intref_hybrid`) |
|---|---|---|
| schedule | sc = sched(t − 1) (shared with #411), lr = ⌊LR sc / 2¹⁶⌋, lrwd = ⌊lr / 10⌋ | `Trainer.update` |
| forward | W8 = rshr(P, 8) for every matrix; embed; 3 × inorm (n = D0); `lin` (rshr(acc rshr(a e, 24), s2), clamped, with the residual); RoPE (Q14, clamped to ±(2²⁰ − 1)); `ternary` k^, v^ (S1, the keep test, s = (2 S1 + dh) // 2dh); causal softmax attention at Q12; `quant` (absmax int8); `codes` (c8, n = isqrt(Σp² + 4295), ac); `pair`; `cube` | `embed`, `lin`, `rope`, `ternary`, `attend`, `quant`, `codes`, `pair`, `cube` |
| loss | dlogits = p − onehot (Q24) | `masked_loss` (all targets kept) |
| backward | 5 × `lin_dx` (per-row k = bitlen − 30, a variable rounded shift, iqerr8, c, rshr by 40 − k) and 5 × `lin_dw` (per-channel k, SR int8 against M_r, G = q8ᵀ X8, the shift k + 20 − A − 24 either way, rdivs by 127), the cube's √D0 variants; `codes_bwd` with the l2 norm's backward; `attn_bwd`, `rope_bwd`, straight through the ternary quantizers; 3 × inorm_bwd; the embedding's scatter | `lin_dx`, `lin_dw`, `codes_bwd`, `_l2_bwd`, `attn_bwd`, `rope_bwd`, `Trainer.backward` |
| clipping | S2 = Σ_matrices (ΣG²) ≫ 24 + Σ_gains (ΣG²) ≫ 32 on the gradients' 16-bit halves; gmul | `clip_s2`, `clip_of` |
| srm rule | per matrix row (per gain vector) the normalizer folded first: r2 as two 36-bit limbs, rms, (K, S) at η = 2¹⁶ (#411's pieces); z = sat32(G K ≫ S); zq; momentum m + ((zq − m + h₃) ≫ 3) with 3 bits of the step hash; L = min((lr ≪ 24) // e, 2³¹ − 1); v; stochastic rounding; the rows' scale doubling and halving; clip to ±32512 | `intref_params.update` ("srm", lag off) |

**State** (365 int64 values; 1,246 bytes at their natural widths): t, the domain counter, and for each of the five
matrices (E, Wqkv, Wo, Wxy, C) its int16 master, row scales, int16 momentum, the per-row r2 (two limbs) and c. For the
three gains: the Q16 values, momentum, r2 and c. Then the batch slot.

### What is reused, and what is new

The parts of #411 whose integers are the hybrid's are used unchanged: `inorm` and `inorm_bwd` (the hybrid calls
`intref_train.inorm` and `intref_bwd.inorm_bwd` with n = D0), the embedding, the attention forward and backward, RoPE
and its backward, the loss gradient, `iqerr8`, the schedule, and the SR rule's normalizer pieces (`msq_bits`,
`ema_bits`, `rms_stream`, `ks_const`, `clamp_shr`). Four keyword arguments were added to `reglu_block_parts.py`, with
defaults that keep #411's program bit for bit (its program hash is unchanged): `fh` on `attend` and `iattn_bwd` (the
hybrid's q, k, v are Q12, not Q11, so the score, output and gradient shifts move by one or two bits), `lim` on `irope`
(the hybrid's clamp is ±(2²⁰ − 1), not int16), and `amax` on `inorm` (a tighter assumed bound on the unit a).

New in `reglu_hybrid_parts.py`: `lin`, `quant`, `ternary`, `codes`, `pair`, `cube`, `lin_dx`, `lin_dw`, `codes_bwd`
with `l2_bwd`, the embedding's gradient, the clipping norm and `srm_update`.

How it stays exact (the devices of #411, plus three more):

- **Domain.** The gains are held to |g| ≤ 2²⁰ (16.0 real; `intref_hybrid.Cfg`'s bounds assume |g| < 2⁴), and the
  row scales to 1 ≤ e < 2²⁹ (the Trainer raises at 2²⁹). From the gain bound, the norms' unit a is assumed below
  2 (√D + 1) 2²⁰ 2⁸ / 127 (m / rms ≤ √n |g|). That keeps u = dY a well inside int64, where the spec's own bound is
  2⁶². A violation is counted in `dom`. In every run below, `dom` stayed 0.
- **Facts the construction proves** (no gates; the tests check them): |rshr(w, k)| ≤ 2³⁰ and |rshr(u, k)| ≤ 2²²
  after the quantizers' shifts, ac ≤ 2³² / CQ (max |p| ≤ n), and |xh| ≤ 2²⁸.
- **No product near 2⁶².** The l2 norm's backward has two: xh = rshr(p (2⁶² // n), 34), where |p| ≤ n makes the
  product reach 2⁶² on a dominant coordinate, and dp = rshr(u (Rn ≫ t2), 46 − t2), where t2 is chosen to bring the
  product just below 2⁶². Both are taken on a 12-bit split of the large factor, as #411's `inorm_bwd` does, so the
  split products stay below 2⁵¹. Calibration at slack 4 finds no failing gate.
- **A saturating division.** L = min((lr ≪ 24) // e, 2³¹ − 1) is a 31-bit restoring division with no comparison. When
  the true quotient is 2³¹ or more, every trial subtraction succeeds and the bits come out all ones, which is the
  minimum itself.

### Exactness

| Check | Result |
|---|---|
| composed step vs `Trainer.step`, every parameter and rule state after every step | **48/48** steps: 3 seeds × 6, and one seed through the 20-step schedule and 10 steps past it (lr 2,863,267 in the warmup up to 8,589,935, then down to 859,045); `dom` = 0; every step clipped (gmul 6,382 to 35,544) |
| components vs their spec functions on random inputs, 3 sizes each (40 trials at the first size, 10 at the others; zeros, extreme magnitudes, saturations) | embedding (fwd + E's scatter), norm (fwd + bwd), attention (qkv lin, RoPE, ternary k^ / v^, softmax, O; attn_bwd and rope_bwd), lin (quant, lin with residual, lin_dx, lin_dw), triadic FFN (lin, codes, pair, cube; the cube's lin_dx and lin_dw, codes_bwd, the xy lin_dx and lin_dw), head (logits, loss gradient, dh, E's gradient), clipping: **0 mismatches** |
| srm rule over 4 runs × 8 steps with its state carried, gains (1 × 4, 1 × 12) and matrices (4, 5, 12 rows × 4; zero and ±(2³¹ − 1) gradients, rows that double and halve their scale: 26 doublings and 6 halvings) | 160 steps, 0 mismatches |
| schedule | three schedules, 1,120 values, 0 mismatches |
| packed executor (the prover's) vs the flat one | equal next states on all 12 exported ticks |

### Size

Composed step (V = 5, D = 4, H = 2, F = 2, T = 3): **998,990 gates** (affine 283,334 / relu 363,922 / constant product
289,571 / product 62,163), 3.25 M edges. By stage: schedule 1,030, forward 90,119, loss 13,983, backward 444,066,
clipping 11,836, srm rule 437,457. One C-executor tick takes 4.4 ms. The build takes 12 s and 771 MB. #411's block
with the `intref_trainstep` trainer is 962,341 gates at a similar shape (F = 4 SwiGLU).

Components (gates, each with the forward pieces it needs; `docs/results/reglu_hybrid_train/parts.json`):

| Component | sizes → gates |
|---|---|
| embedding + E's scatter (N, D, V) | (3,4,5) 5,778; (4,4,8) 9,192; (3,8,5) 11,454 |
| RMSNorm fwd + bwd (N, D) | (3,4) 37,572; (4,4) 50,089; (3,8) 61,283 |
| attention: qkv lin, RoPE, ternary, softmax, fwd + bwd (T, D, H) | (3,4,2) 51,513; (4,4,2) 74,531; (3,8,2) 85,949 |
| a matrix: quant, lin, lin_dx, lin_dw (N, out, in) | (3,4,4) 53,351; (4,4,4) 66,742; (3,8,4) 97,406 |
| triadic FFN fwd + bwd, both matrices (N, D, F) | (3,4,2) 135,506; (4,4,2) 172,403; (3,4,3) 178,028 |
| head + loss gradient + dh, dE (N, D, V) | (3,4,5) 70,824; (4,4,5) 89,974; (3,4,8) 109,086 |
| clipping (tensors) | 6 tensors, 128 values: 11,658 |
| srm rule, gains (1 × n) | n = 4: 14,305; n = 12: 31,345 (≈ 2.1k per value) |
| srm rule, matrix rows (g × 4) | g = 4: 55,223; 5: 68,707; 12: 163,095 (≈ 13.5k per row of 4) |
| schedule | 735–812 |

The two big stages have the same cause as in #411: one lowbias32 draw (~640 gates) per element. The backward
quantizes 174 error elements, twice per matrix. The rule hashes each of the 128 parameters once. In this rule the
normalizer is per row, not per tensor. Each of its 32 groups (29 matrix rows, 3 gains) streams a 72-bit r2 through a
division and a square root (#411's fit: ~5.7k gates per group). By that estimate the normalizers take ~180k of the
rule's 437k gates and its hashes ~82k.

### Proof of one full step

`tfs/reglu_hybrid_eval.py export` writes the program and 12 real ticks (3 seeds × 4 steps). Widths were calibrated with
`reglu-calibrate --slack 4` on those ticks, as #411's were.

| | the hybrid's step |
|---|---|
| program | 998,990 gates, all in the next state's cone; program id `a9870500fb4eb0c0`, widths `db98a8a5…` |
| calibration | 0 failing gates; 1,119,549 gate rows, 755,209 range rows; 6 segments, **2,491,392 padded rows** (the same padding as #411's block) |
| setup | 10.1 s |
| prove seed 0, step 4 (after the warmup, lr at its peak, clipped) | **100 s** on 2 threads (commitments 12.1 s, gate segments 41.4 + 4.4 s, range 33.8 s, table 8.0 s), **3.4 GB** max RSS (5.6 GB peak footprint) |
| proof | **1,824,940 bytes** |
| verify | **0.26 s**, 207 MB: `ACCEPT: program a9870500fb4eb0c0 maps S_0 7e8335a24e1bf965 to S_T 55efb96fed348f40` |
| wrong claims | step 3's output as the final state: REJECT; seed 1's step-4 input as the initial state: REJECT |

The statement is the same as #411's: *the program with hash H, under widths H_w, takes the committed state (every
parameter, every rule state, the step counter, the domain counter, the batch) to the committed next state.* The batch
is the host's claim, and ticks are proved one at a time. Numbers: `docs/results/reglu_hybrid_train/proof.json`.

### What is and isn't shown

Shown: a complete training step of the integer hybrid as one fixed ReGLU program. That covers ternary K / V attention,
the triadic FFN with its codes and cube, the hybrid's two error quantizers, clipping, the schedule, and the `srm` rule
with int16 masters, row scales, momentum and renormalization. The whole model and its optimizer are the state, with
the Trainer's default options. The step is exact to the bit for 48 steps over 4 seeds, its components are exact on
random inputs at three sizes each, and one step is proved and verified.

Not shown:

- **larger shapes or more layers**: one layer, B = 1, V = 5, D = 4, H = 2, F = 2, T = 3 composed (components at two
  more sizes each);
- **masked targets**: the batch slot holds targets in 0..V − 1, so SFT's IGNORE rows are not lowered;
- **other options**: KVQ > 1, CQ < 127, the code gate, output gates, LoRA, local windows, the two-level head,
  qlevels, teacher / KL losses, mixed diffusion steps, etrit / ttrit, lr multipliers, gain_wd = 1. The Trainer's
  `attn=recompute` computes the same integers as the stored attention lowered here;
- **diagnostics**: the loss value, the saturation counters, and the rule's clip and renormalization counts are not
  state;
- **the domain**: exactness holds while `dom` = 0, that is gains within ±16.0 and row scales below 2²⁹. The runs
  stayed inside, but nothing shows that long training does;
- **data and chaining**: as for #411's block.

## Reproduce

```sh
export TERN_NO_GPU=1 TERN_THREADS=2
uv run pytest -q -n 2 tests/test_reglu_learn.py                         # exactness on small cases, both tern modes
uv run python -m tfs.reglu_learn_eval scale --sizes 4,8,16,32 --T 4 --steps 12 --seeds 3 --out scale.json
uv run python -m tfs.reglu_learn_eval trace --d 16 --steps 12 --seed 0
for s in 0 1 2; do uv run python -m tfs.reglu_learn_eval export --d 16 --steps 7 --seed $s --out build/reglu_learn/d16s$s; done
cd wire_stark && cargo build --release && cd ../build/reglu_learn
W=../../wire_stark/target/release/wire_stark
$W reglu-calibrate d16s0.rprog d16s*/tick*.states --out d16.widths --slack 20
$W reglu-setup d16s0.rprog d16.widths --out d16.setup
WIRE_STARK_THREADS=2 $W reglu-prove d16s0.rprog d16.widths d16.setup d16s0/tick6.states --from 0 --to 1 --dir proof6
$W reglu-verify d16s0.rprog d16.widths d16.setup proof6/tick_0000.proof --initial d16s0/tick6.states:0 --final d16s0/tick6.states:1
```

The block step:

```sh
uv run pytest -q -n 3 tests/test_reglu_block.py
uv run python -m tfs.reglu_block_eval parts --out parts.json                  # parts: exactness, gates, fits
uv run python -m tfs.reglu_block_eval block --k 6 --seeds 3 --out block.json  # the composed step vs the Trainer
uv run python -m tfs.reglu_block_eval export --k 4 --seeds 3 --out build/reglu_block/b
cd build/reglu_block && W=../../wire_stark/target/release/wire_stark
$W reglu-calibrate b.rprog b/s*_tick*.states --out b.widths --slack 4
$W reglu-setup b.rprog b.widths --out b.setup
WIRE_STARK_THREADS=2 $W reglu-prove b.rprog b.widths b.setup b/s0_tick3.states --from 0 --to 1 --dir proof3
$W reglu-verify b.rprog b.widths b.setup proof3/tick_0000.proof --initial b/s0_tick3.states:0 --final b/s0_tick3.states:1
```

The hybrid's step:

```sh
uv run pytest -q -n 3 tests/test_reglu_hybrid_train.py
uv run python -m tfs.reglu_hybrid_eval parts --out parts.json                 # components: exactness, gates
uv run python -m tfs.reglu_hybrid_eval block --out block.json                 # the composed step vs the Trainer
uv run python -m tfs.reglu_hybrid_eval export --k 4 --seeds 3 --out build/reglu_hybrid/h
cd build/reglu_hybrid && W=../../wire_stark/target/release/wire_stark
$W reglu-calibrate h.rprog h/s*_tick*.states --out h.widths --slack 4
$W reglu-setup h.rprog h.widths --out h.setup
WIRE_STARK_THREADS=2 $W reglu-prove h.rprog h.widths h.setup h/s0_tick3.states --from 0 --to 1 --dir proof3
$W reglu-verify h.rprog h.widths h.setup proof3/tick_0000.proof --initial h/s0_tick3.states:0 --final h/s0_tick3.states:1
```
