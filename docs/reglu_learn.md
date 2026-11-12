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
