# Integer training of the non-ternary parameters

The ternary BitLinear weights are trained by the integer trit rule (`docs/integer_update.md`).
This page covers everything else: the tied int8 embedding / head, the RMSNorm and subln gains,
and the per-layer BitLinear scales. Until now `phase2/train_fused.py` trained these with fp32
AdamW (12 bytes per parameter: weight, m, v). Here they are trained with integer state and
integer updates only.

- Simulation (MLX): `phase2/train_intparams.py`. It compares the candidate rules (formats,
  ranges and rounding simulated, update arithmetic in float32), and with `--exact` it drives
  the tensors with the integer reference below on the CPU.
- Exact reference: `tern/intref_params.py`.
- tern builtins: `pstate` / `param_update`, in the interpreter (`tern/intops_params.py`) and
  compiled (`tern/rt_int_params.c`). They match the reference bit for bit
  (`tests/test_int_params.py`).
- tern tensor code: `examples/int_params.tern` (the normalizers' 128-bit sums as int128 tensors,
  docs/LANGUAGE.md §31), used by the tensor trainer `examples/train_int_tensor.tern` instead of the
  builtins; bit for bit the reference too (`tests/test_int_params_tensor.py`,
  `phase2.check_train_int exact --prog tensor`).

## Formats

| tensor | storage | real value | count (100m preset) |
|---|---|---|---|
| embedding / tied head | int8 `E[r, i]` ∈ [−127, 127] + per-row scale `e_r` (int, Q32) | `E · e_r / 2^32` | 6.29 M |
| RMSNorm / subln gains | int32 Q16 | `G / 2^16` | 52 k |
| BitLinear per-layer scales | int32 Q24 | `W / 2^24` | 84 |
| 2-trit momentum (Lion rule only, not chosen) | levels −4..4 (log2 9 = 3.17 bits; int8 in the reference) | `m · q` normalized-gradient units | one per parameter |

These are the forward-pass formats of `docs/integer_spec.md` (embedding int8 + Q32 row scale,
gains Q16), so the trained values go straight into the integer forward pass. The BitLinear
scale is Q24, the same as `W` in the spec.

**Row renormalization.** A row whose update would leave the int8 range is halved: the int8
values are halved (stochastically rounded, in the same rounding as the update) and `e_r` is
doubled. A row whose new max |E| is 1..31 is doubled (`E <<= 1`, `e_r >>= 1`, which keeps the
value exactly when `e_r` is even and otherwise rounds it down by less than 2⁻³²·|E|). The row
scale is a power-of-two block exponent on top of the offline absmax scale, so the forward
pass's `e_t · E8` product stays in range (`e_r < 2^40` is checked).

## Update rule (chosen: "sr", normalized SGD with stochastic rounding, no momentum)

Per tensor, the integer gradient `G` (int32; its unit does not matter) is normalized by the
trit rule's running mean square. It uses the same EMA (β = 1 − 2⁻⁷), the same bias weight `c`
and the same multiplier/shift `(K, S)`, so that `(G·K) >> S ≈ eta·G/rms`. Two normalizer timings:

- **lagged** (the trit rule's; the default of `update` and of a 7-entry `hp`): step t is normalized
  by the mean square of steps < t (step 1 folds its own mean square in first);
- **no lag** (`lag=False`, `hp[7] = 1`; what the float-free trainer uses): this step's mean square is
  folded in first, as MLX's AdamW / the simulation do. Then |ĝ| ≤ 1/√(1 − β) ≈ 11.3 however large
  G is. With the lag, a gradient spike after quiet steps passes through unnormalized: on the
  smoke run at lr 1.5e-3 the one-element BitLinear scales jumped by 10–40 × lr per step and
  collapsed to the 1-LSB clamp within 40 steps (then the backward pass saturated and the run
  diverged); without the lag the same run trains (docs/integer_trainer.md).

An optional global multiplier `gmul` (Q16, ≤ 2¹⁶; `hp[8]`) scales the gradient first,
`G = rshr(G·gmul, 16)`: the caller's global gradient-norm clipping factor. For the embedding the mean square is kept **per row**
(8192 values). Per-tensor normalization of the embedding was much worse in the smoke runs
(5.97 vs 5.05). Rows differ by orders of magnitude, because rare tokens get almost no gradient.

Hyper-parameters per step (schedules stay outside the kernel, as for the trit rule):

| name | meaning | default |
|---|---|---|
| `lr` | step size in Q32 (lr · 2³²) | 1.5e-3 · 2³² peak, same cosine schedule as AdamW had |
| `lrwd` | lr · weight decay in Q32 (decoupled, embedding only) | lr · 0.1 · 2³² |
| `eta` | fixed at 2¹⁶ for sr (z = ĝ in Q16) | — |
| `nolag` (hp[7], optional) | 1: the normalizer includes this step | 0 |
| `gmul` (hp[8], optional) | Q16 gradient multiplier (global clipping) | 2¹⁶ |

Per element (flat index `i`), with `h = lowbias32((i + key) mod 2³²)` and `key` the trit
rule's per-step key `lowbias32(seed_lo ^ lowbias32(t)) ^ seed_hi`:

    z   = sat32((G·K) >> S)                          ĝ = g / rms in Q16
    d   = (z · L) >> 16                              lr·ĝ in Q16 LSBs of the parameter
    v   = (P << 16) − d − ((P · lrwd) >> 16)         new value, Q16 LSBs
    P'  = (v + (h & 0xFFFF)) >> 16                   stochastic rounding (16 random bits)

The step size in Q16 LSBs is `L = lr << (f − 16)` for a Qf tensor (gains f = 16, scales f = 24)
and `L_r = (lr << 16) // e_r` for embedding row r. Both must be < 2³¹. Embedding rows: if
`max |v| > 127·2^16` the row is halved in the same rounding, `P' = (v + (h & 0x1FFFF)) >> 17`,
`e_r <<= 1`. If the new `max |P'|` is in 1..31 the row is doubled. Fixed-point values saturate
at ±(2³¹ − 1). The result depends only on (seed, t, i), so it is independent of the visiting
order, as for the trit rule.

Bounds: |G| < 2³¹ and K < 2³¹, so |G·K| < 2⁶². |z|, L < 2³¹, so |z·L| < 2⁶². |P| < 2³¹, so
|P·lrwd| < 2⁶². Per-row mean squares and `r2` are u128 (Python ints in the reference).

### With momentum: `srm` (the integer hybrid trainer's rule)

`rule = "srm"` (`tern/intref_params.py`; tern: `examples/int_params.tern` `update_m` / `embed16m`) adds momentum on
the normalized gradient, kept per parameter as int16 in Q11 normalized-gradient units:

    M'  = clamp(M + floor((clamp(rshr(z, 5), +-32767) - M + ((h >> 16) mod 8)) / 8), +-32767)   (momentum 7/8)
    d   = floor(M' L / 2^11)                     instead of floor(z L / 2^16)

The 3 random bits for the momentum's rounding are bits 16..18 of the same hash whose low 16 bits round P. The
integer hybrid trainer (docs/integer_hybrid.md) uses it on every tensor, with int16 master rows (`qmax` 32512,
`ebits` 40 in the reference; `embed16m` in tern) for its weight matrices: on the hybrid, normalized SGD without
momentum trails AdamW by 0.15 nats at 2M tokens (in float as well), with momentum it matches (docs/integer_hybrid.md
"The rule").

### The Lion variant (implemented, not chosen)

`rule = "lion"` in the reference and builtins keeps a 2-trit momentum `m` ∈ −4..4 (level
q = 1/eta normalized-gradient units, eta = 2¹⁷ ⇒ q = 0.5) with β1 = 0.9, β2 = 0.99 in Q16:

    c   = b1·m·2^16 + (2^16 − b1)·z ;  vm = b2·m·2^16 + (2^16 − b2)·z      (Q32)
    m'  = clip((vm + (h >> 17 << 17)) >> 32, −4, 4) ;  d = sign(c) · L

and the same `v`, `P'` as above. The value and momentum roundings use disjoint bits of one hash.

## State bytes per non-ternary parameter (100m preset, 6.34 M non-ternary parameters)

| rule | per parameter | per row / tensor | total per non-ternary parameter |
|---|---|---|---|
| fp32 AdamW (phase 2 now) | 4 + 4 + 4 | — | 12 |
| **integer SR (chosen)** | int8 (embedding) / int32 (gains, scales) | e_r (8 B) + r2 (16 B) per row | **1.04** |
| ef (trit-rule generalization) | int8 + 2-trit accumulator | same | 1.44 ideal |
| integer Lion | int8 + 2-trit momentum | same | 1.44 ideal (2.04 with the momentum in an int8) |

## Results

100m preset (91.3 M parameters, 6.34 M non-ternary), 1M tokens (123 steps), batch 16 × 512,
seed 0, same data and schedules as the other phase 2 runs. Ternary weights use the fused trit2
rule in every run. Val loss is on 131 k tokens. "Stability" is NaNs, saturated or clipped values,
and embedding rows halved by renormalization.

| rule (embedding / gains+scales) | val loss @ 1M | state B / non-ternary param | stability |
|---|---|---|---|
| d) fp32 AdamW / fp32 AdamW (baseline) | **4.007** | 12 | no NaN |
| a) int8 SR, per-row normalizer / Q16, Q24 SR | **4.016** | 1.04 | no NaN, 0 clipped, 7403 row halvings, 0 doublings |
| c) int8 Lion, 2-trit momentum / Lion | 4.405 | 1.44 ideal (2.04 as stored) | no NaN, 0 clipped, 14657 row halvings |
| b) ef (±1 step, 2-trit accumulator) / SR | not run at 100m (stopped to keep runs short) | 1.44 ideal | — |
| c) int16 Lion | not run at 100m | 2.44 ideal | — |

For reference, the unfused phase 2 trit2 run (`p2-trit2`, fp32 AdamW) reached 3.965. Seed-to-seed
spread at 1M tokens in earlier runs is 0.05–0.3 nats (lf-gamma3e-3: 4.05 vs 4.37 across seeds),
so SR and AdamW are indistinguishable here, while Lion's gap (0.4) is larger than that spread.
Lion trailed for the whole run (4.70 vs 4.26 at step 80).

The smoke preset (1.5 M parameters) was too noisy to rank rules: the same rule moved by up to
1 nat across seeds and lr multipliers. With `--exact`, the integer reference trained like the
float simulation there (sr: 5.053 exact vs 5.054 simulated, seed 0). Not run at 100m: the
`--exact` check, ef, int16 Lion, Lion lr ×0.5, and the SR lr sweep.

## Where the simulation differs from the reference

`phase2/train_intparams.py` (without `--exact`) does the update arithmetic in float32 with
MLX's PRNG, uses the bias-corrected mean square of *this* step (no lag), keeps `e_r` as a
float, and rounds a halved row twice (update, then halving). The reference does one rounding,
lags the normalizer by one step and uses integer `e_r`. `--exact` runs the reference itself
(the MLX gradient is converted to int32 with a per-tensor power-of-two unit, max |G| ≈ 2²⁴,
standing in for the integer backward pass).

## Caveats

- The gradient fed to the rule comes from MLX's float backward pass; the integer backward
  pass is separate work. The rule only needs *some* integer gradient with a consistent unit
  per tensor (or per row), since it normalizes.
- Global gradient-norm clipping is the caller's (the float-free trainer computes one integer
  factor for all non-ternary gradients, `clip_gmul`, and passes it as `gmul`). The per-tensor /
  per-row normalizer bounds the step size only without the lag.
- The cosine lr schedule is computed outside the kernel (as γ for the trit rule).
