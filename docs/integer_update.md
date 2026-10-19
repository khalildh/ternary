# Integer latent-free trit update

The float rule in `phase2/train.py` (`trit_update`, accumulator format `trit2`: levels −4..4,
threshold at level 2), restated with integers only. It is implemented once, in tern:
`examples/trit_update.tern` (tensor code on `ptrit` weights and int8 accumulators, interpreted and compiled;
the tensor trainer's and the data-parallel step's update: tern/README.md "Stage C", docs/data_parallel.md), plus
its GPU kernels behind `tgpu_trit_update` (tern/gpu/iops.tern `tu_*`, in GPU batches). The spec is
`tern/intref_update.py` (numpy / Python ints): `tests/test_train_kernels.py` checks it against a scalar Python
transcription of this page and against the float rule, tests/test_ptrit.py and tests/test_data_parallel.py
check the tern update against it after every step. (The C builtins `train_state`, `trit_update`,
`trit_update_fused`, `trit_update_into`, `acc_ints`, `train_stats` and their NEON kernel `update_col64` were
deleted in October 2026, once nothing used them: tern/README.md "Retiring builtins".)

## The float rule being replaced

Per tensor, with gradient g, step t, accumulator level A, trit w, q = τ/T, T = 2, L = 4:

    r2 ← β r2 + (1 − β) mean(g²)
    ĝ  = g / sqrt(r2 / (1 − βᵗ))
    a  = (1 − γ) A q + γ ĝ                      in level units: u = a/q = (1 − γ) A + (γ T/τ) ĝ
    w' = clip(w − sign(u), −1, 1)  if |u| > T,  else w
    u  = 0 where w' ≠ w                          (reset after a step)
    A' = clip(floor(u + U), −L, L),  U ~ uniform[0, 1)

## Integer state (per tensor)

| field | type | meaning |
|---|---|---|
| `acc` | int8 per weight, −4..4 | the 2-trit accumulator (9 levels; could pack 2 per byte, 81 ≤ 256); with `frac` F > 0, units of 2⁻ᶠ levels ("Finer accumulators") |
| `t` | int64 | steps taken |
| `r2` | u128, Q8 | running mean square of the gradient, EMA without bias correction |
| `c` | u64, Q32 | the same EMA applied to the constant 1 (bias-correction weight, `1 − βᵗ` in Q32) |
| `seed` | u64 | PRNG seed |

Inputs per step: the integer gradient G (int32 per weight: `Σ_t s_t e_t[o] x_t[c]`), and two
integer hyper-parameters:

- `gamma` ∈ [0, 65536]: γ in Q16 (accumulator decay rate).
- `eta` ∈ [0, 2³¹): the pressure gain γ·T/τ in Q16 (e.g. γ = 3e-3, τ = 0.05, T = 2: η = 0.12 → 7864).
  The caller passes both, so schedules (cosine γ) stay outside the kernel.

Constants: `ONE = 2^16` (level units are Q16), `TH = 2·ONE` (threshold at level 2), `L = 4`,
β = 1 − 2⁻⁷ (0.9921875, close to the float default 0.99; `BETA_SHIFT = 7`).

## One step

All divisions are floor divisions of non-negative integers; `>>` on signed values is an
arithmetic shift (floor); `sat32(v)` clamps to [−2³¹, 2³¹ − 1].

1. **Mean square of this step** (exact): `S2 = Σ G²` (u128), `msq = (S2 << 8) / N` (Q8, N = rows·cols).

2. `t ← t + 1`. **Normalizer lag.** The fused kernel never holds the whole gradient, so it cannot
   know this step's mean square before updating. The integer rule therefore normalizes step t
   with the running estimate through step t − 1, and folds step t's `msq` in afterwards. At t = 1
   there is no estimate: step 1 folds its own `msq` in *first* (the fused kernel runs the gradient
   kernel twice on step 1 only: a statistics pass, then the update pass). The EMA update is

       r2 ← r2 − (r2 >> 7) + (msq >> 7)
       c  ← c  − (c  >> 7) + (2^32 >> 7)

3. **Normalizer → multiplier and shift** (once per tensor per step):

       r̂2  = (r2 << 32) / c                (bias-corrected mean square, Q8; 0 if c = 0)
       rms = isqrt(r̂2 << 8)                (root mean square, Q8)
       if rms = 0 or eta = 0:  K = 0, S = 0
       else: S = the largest s in 62..0 with (eta << (s + 8)) / rms < 2³¹;  K = (eta << (S + 8)) / rms

   so that `(G·K) >> S ≈ eta·G/rms`: the normalized pressure γ(T/τ)ĝ in Q16 level units. The
   normalization is a power-of-two shift S plus a 31-bit multiplier K that carries the mantissa
   of 1/rms and the gain; no per-weight division.

4. **PRNG key** for the step: `key = lowbias32(seed_lo32 ^ lowbias32(t_lo32)) ^ seed_hi32`, with
   lowbias32 (C. Wellons) on uint32:

       x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; x ^= x >> 16

5. **Per weight** (o, c), flat index i = o·cols + c, accumulator A, trit w:

       Δ   = sat32((G·K) >> S)                 (G·K < 2⁶² fits int64)
       u   = sat32(A·(ONE − gamma) + Δ)        decayed accumulator plus pressure, Q16 levels
       d   = [u > TH] − [u < −TH]
       w'  = clip(w − d, −1, 1)
       if w' ≠ w:  u = 0                        (reset only when the trit actually moved)
       r   = lowbias32((i + key) mod 2³²) >> 16            uniform in [0, 2¹⁶)
       A'  = clip(floor((u + r) / 2¹⁶), −4, 4)             stochastic rounding

   `floor((u + r)/2¹⁶)` is computed as `(u >> 16) + (((u & 0xFFFF) + r) >> 16)` so it cannot
   overflow. The random number depends only on (seed, t, i): the result is independent of the
   order the kernel visits weights, which is what makes the interpreted, compiled, GPU and
   multicore (`TERN_THREADS`) versions bit-identical: the tensor pass splits into chunks fixed by the
   shape (a ptrit store's chunks own whole index bytes), and `sumsq` / flip counts are exact integer
   sums (int128 / int64), so no thread count changes a bit.

6. After the per-weight pass (t ≥ 2 only): fold `msq` into `r2`, `c` as in step 2.

**Passes over the weights.** Because of the lag, step t's update needs nothing from step t's own
gradient statistics: `S2 = Σ G²` is only folded in after the per-weight pass. So from step 2 on the
whole step is **one pass**: read w, A and G per weight, apply 5., write w and A, and accumulate `S2`
(and the flip count) as the pass goes; step 1 alone needs a statistics pass first (step 2's "fold
its own msq in first"), then the update pass. `examples/trit_update.tern` does this: one `fused` block
per step that reads the
packed trits, the int8 accumulators and G, writes the new trits (re-encoded in place) and levels, and
returns per-row max(G, −1 − G) (the int32 range check, after the update: a failure stops the program),
the int128 Σ G² and the flip count. Its u is clamped to ±2³⁰ instead of int32 (any |u| ≥ 2³⁰ moves the
trit and rounds to the clip either way), so the level arithmetic stays in 32 bits.

`update` / `update_fused` return the number of trits that moved; `stats(st)` returns
`[t, total flips, rms (Q8), K, S]` of the last step, `acc_ints(st)` the levels row-major.

## Finer accumulators (`frac`)

`state_frac(W, seed, F)` (spec: `TrainState(rows, cols, seed, frac=F)`), with F in 0..5, keeps the
accumulator at F fractional bits: A counts 2⁻ᶠ of a level, in the same int8. The rule is unchanged; only
step 5's first and last lines change:

    u   = sat32(floor(A·(ONE − gamma) / 2ᶠ) + Δ)
    r   = lowbias32((i + key) mod 2³²) >> (16 + F)              uniform in [0, 2¹⁶⁻ᶠ)
    A'  = clip(floor((u + r) / 2¹⁶⁻ᶠ), −4·2ᶠ, min(4·2ᶠ, 127))     stochastic rounding to 2⁻ᶠ of a level

- **F = 0** is the 2-trit format above, bit for bit (`state` is `state_frac(W, seed, 0)`).
- **F = 5** spans −4…3.97 levels in steps of 1/32.
- The tern update gives F > 0 its own fused pass, so the F = 0 pass is the same code as before.
- `queue` passes F to the GPU kernel (`tgpu_trit_update`'s P[5]; tern/gpu/iops.tern `tu_update` and the
  hand-written tern/metal/iops.metal take it in the parameter block's former padding word, so F = 0 is the old
  kernel bit for bit). `tests/test_gpu_tu.py` pins the kernel to the CPU update step after step at F = 0, 2, 3, 5:
  in the interpreter's simulation and the PTX simulator (any machine), and compiled with Metal, plus the batch path
  `queue` / `finish`, on Apple Silicon. **Until those Metal tests have run on a Mac, treat the Metal side as
  unverified** (it was written on Linux, docs/research_q1_fine_accumulator.md).
- `acc_ints` returns the stored values, in units of 2⁻ᶠ levels.
- `tests/test_ptrit.py` checks F = 5 and F = 2 against the spec: interpreted, and compiled at 1 and 8 threads.

**Why.** In the gradient-free study (docs/neuroevolution.md, round 9), all-trit integer MLPs trained by
readout credit or by straight-through backprop:

| accumulator | val, 3 trit layers, 1,290 steps |
|---|---|
| whole levels (F = 0) | 95.3% |
| F = 5 | 96.1%, the float optimizer's level |

That gain survived retuning, and it costs no memory: the tern update already stores one byte per weight.
With floor rounding instead of stochastic rounding, 3–5 fractional bits collapse, because increments
smaller than a step round away.

**On the LLM trainer.** `HP.acc_frac` (cfg[21], `check_train_int train --acc-frac`) passes F to every
BitLinear's state. The default is 0. With F > 0 the GPU batch path queues the same kernels with F.

The run that tested it:
- **Model and data:** the `micro` preset (dim 64, 2 layers, 4,096-token BPE) on a 1.3M-token story corpus
  from public-domain books (`phase0/books_data.py`; TinyStories was not reachable).
- **Training:** batch 8 × 128 tokens, 1,000 steps, the trainer's default settings, compiled tern, one
  thread on x86-64.
- **Score:** validation loss on 64 windows.

| | F = 0 (2-trit) | F = 5 | trit flips (F = 0 / F = 5) |
|---|---|---|---|
| seed 0 | 5.196 | **5.076** | 318k / 36k |
| seed 1 | 5.164 | **5.059** | 317k / 34k |
| seed 0, η / 2 | 5.200 | 5.098 | 187k / 11k |
| seed 0, 2η | 5.170 | 5.084 | 521k / 112k |

- **F = 5 is better by 0.11 nats on both seeds,** at the same time per step: 3–4 times the seed-to-seed
  difference.
- **It flips 9× fewer trits.** With whole levels, the stochastic rounding regularly carries an accumulator
  sitting below the threshold across it, so many flips are noise.
- **Fewer flips alone do not explain it.** F = 0 at half the gain still flips 5× more and is no better. Its
  best gain, 2η (5.170), still trails F = 5 at the default η (5.076), which is also F = 5's best of the three.

**Not yet tested:**
- larger presets and longer runs;
- the MLX float trainer's `trit2` rule, which has the same whole-level rounding (docs/rounding.md);
- the GPU kernel for F > 0 on a real Metal device (it exists, see above; checked here only in simulation).
  F = 0 stays the default until the Metal tests pass on a Mac and a larger run confirms the gain.
- The float MLX rule with quantized accumulators (`phase0/optim.LatentFree(acc_frac=F)`, `--set acc_frac=F`)
  exists for the merge experiment (docs/research_q1_fine_accumulator.md); `phase2/train.py`'s `trit2` is unchanged.

## Where it differs from the float rule

- **Normalizer lag** (step 2): step t uses the mean square through t − 1. With β ≈ 0.992 the
  EMA moves < 1% per step, so this is a small effect, but a sudden gradient spike is not
  damped on the step it happens. It is what makes a one-pass fused kernel possible.
- **β = 1 − 2⁻⁷** instead of 0.99, so the EMA is shift-and-subtract.
- **Truncations**: Δ is floored at 2⁻¹⁶ of a level (bias < 2⁻¹⁶ level per step); `msq` and the
  EMA terms are floored in Q8 (the gradient is an integer ≫ 1 in practice, so relative error is
  tiny); rms is floored in Q8.
- **Saturation**: Δ and u saturate at int32 (≈ ±32768 levels, far beyond the clip at ±4, so
  the visible result is unchanged).
- **PRNG**: a counter-based hash instead of MLX's generator; deterministic given the seed.

`test_integer_update_tracks_float_math` checks that with the same normalizer the integer step
makes the float rule's decisions except within 10⁻³ of a level of the threshold, and that the
rounded accumulator is unbiased.

## Cost

Per weight per step: one 32×32→64 multiply (G·K), one small multiply (A·(ONE − γ), |A| ≤ 4,
could be a 9-entry table), a hash with two 32-bit multiplies, and compares / adds. All of it is
O(out·in) per step, independent of the token count T; the O(out·in·T) gradient itself is
multiplication-free (table lookups, see `tern/rt_train.c`). The tern update's pass is one native fused
kernel over the weights (4 lanes; the ptrit operand's trits are decoded from and re-encoded into the
forward layout's index bytes in place), so the forward kernel sees the new weights with no repacking; it
took ~1.6× the time of the deleted NEON kernel (`update_col64`, 16 weights per iteration) on the trainer's
shapes, a small part of a step (tern/README.md "Stage C").
