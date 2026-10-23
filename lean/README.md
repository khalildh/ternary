# TernaryProofs: machine-checked integer mathematics of the integer-only ternary trainer

Lean 4 + Mathlib proofs about the integer arithmetic of the float-free trainer (`tern/intref*.py`, the spec, and its
GPU kernels in `examples/hybrid_int_kernels.tern` and `tern/gpu/iops.tern`). There are 173 theorems, none with
`sorry`. Every theorem depends only on Lean's standard axioms `propext`, `Classical.choice` and `Quot.sound`
(`Axioms.lean` prints them).

The proofs serve two purposes:
1. verified statements for the paper `docs/paper/integer_ternary_training.md` (PR #141);
2. speed: bounds that let kernels use narrower types or drop clamps, fallbacks and correction loops without
   changing a single output integer. See the [speed report](#speed-report).

## Build

```sh
cd lean
lake exe cache get                     # Mathlib's prebuilt .olean files (do not build Mathlib from source)
LEAN_NUM_THREADS=2 nice lake build     # clean build of the 15 files: ~16 min CPU, peak RSS 5.2 GB (35 min wall
                                       # beside the training run and a check.py)
lake env lean Axioms.lean              # every theorem's axioms: no sorryAx
```

The toolchain is pinned in `lean-toolchain` (`leanprover/lean4:v4.29.0-rc2`). Mathlib is pinned to tag
`v4.29.0-rc2` in `lakefile.toml`, and `lake-manifest.json` locks the revisions. The `.lake/` build directory is
git-ignored.

## Modelling conventions

- Every value is a Lean `Int`. Python's `//`, numpy's `>>` and Metal's arithmetic shift of a signed value are all
  floor division, which is Lean's `Int` `/` (Euclidean division, equal to floor division for a positive divisor).
  `Int.shiftRight_eq_div_pow` connects the two.
- `rshr v s = v` for `s = 0`, and `(v + 2^(s-1)) / 2^s` otherwise.
- Fixed width. `wrap w x` is the `w`-bit two's-complement value of `x`. A statement about code that relies on a bound
  proves the exact result is in range, which makes `wrap` the identity (`wrap_eq_self`, `wrap_eq_self_iff`).
  `iexpGpu` models the GPU's `int32` casts, `int32` adds and `int64` products this way.
- Floats appear only as hypotheses. A float estimate is a real number `x̂` with a stated error bound, and the code's
  float → int conversion is `truncR` (truncation toward zero). For example, `GoodEst b δ est` says every estimate
  truncates some `x̂` within a relative `δ` of `r / b`.
- Each definition carries the source file and line range it transcribes.

## Theorems and the code they are about

All names are in namespace `Ternary`. "Paper" gives the numbering in `docs/paper/integer_ternary_training.md`.

### T1 Rounding shifts (`Rshr.lean`, `Basic.lean`)

| theorem | statement | code |
|---|---|---|
| `rshr_spec`, `rshr_err` | `2^s r ≤ v + 2^(s-1) < 2^s (r+1)`; `-2^(s-1) < 2^s r - v ≤ 2^(s-1)` | `tern/intref.py:88-93` `rshr` |
| `rshr_eq_round`, `rshr_abs_err_real` | `rshr v s = ⌊v/2^s + 1/2⌋`, `|rshr v s - v/2^s| ≤ 1/2` (paper Lemma 2.2) | same |
| `rshr_mono`, `rshr_zero`, `rshr_mul_pow`, `abs_rshr_le` | monotone; `rshr 0 = 0`; `rshr (k 2^s) s = k`; `|v| ≤ B → |rshr v s| ≤ B/2^s + 1` | same |
| `rshr_eq_shiftRight` | `rshr v s = (v + 2^(s-1)) >>> s` | `examples/hybrid_int_kernels.tern:21-24`, `tern/gpu/iops.tern:20-23` |
| `rshr_rshr` | `rshr (rshr x a) b = rshr (x + 2^(a-1)) (a+b)` (`a, b ≥ 1`): two roundings always fuse into one add and one shift | (fusion rule) |
| `rshr_rshr_eq_iff` | double = single rounding `⟺ (x + 2^(a+b-1)) mod 2^(a+b) + 2^(a-1) < 2^(a+b)` | |
| `rshr_rshr_bounds`, `rshr_rshr_ne_example` | double rounding lies in `[single, single + 1]`; the two differ for `x = 1, a = b = 1` | |
| `rshr_sum` | `rshr (Σ P_b) s = Σ (P_b >> s) + (Σ (P_b mod 2^s) + 2^(s-1)) >> s`, exact for any parts (paper Lemma 2.7) | `tern/intref_hybrid.py:771-779` `rshr_sum`, `colsum_dk` 782-786, the GPU's 1024-row folds |
| `rshr_sum_parts_bound` | `|P| < 2^62 → |P >> s| ≤ 2^(62-s)`, `0 ≤ P mod 2^s < 2^s` (the folds' int64 headroom) | same |
| `w8_bound`, `w8_extreme` | `|P| ≤ 32512 → |rshr P 8| ≤ 127`, and the bound is attained | `tern/intref_hybrid.py:443-445` `w8` |
| `rshr64_eq` | the GPU's int64 `rshr` equals the spec whenever `v + 2^(s-1)` fits int64 | `examples/hybrid_int_kernels.tern:21-24` |
| `wrap_eq_self(_iff)`, `wrap_inW`, `wrap_add_wrap` | two's complement: wrap is exact exactly on representable values and is compatible with `+` | (model) |

### T2 Division and square root by float estimate plus integer correction (`Udiv.lean`, `Isqrt.lean`, `Div127.lean`)

| theorem | statement | code |
|---|---|---|
| `udiv_contract` | one round on an out-of-range remainder leaves `|r'| ≤ δ|r| + b` | `examples/hybrid_int_kernels.tern:51-69` `udiv` |
| `udiv_end_pos`, `udiv_end_neg`, `udiv_end2` | within `(-2b, 2b)/(1+δ)` a round adds or subtracts exactly `b`, and two rounds finish | same |
| `udiv_rounds` | `|a| < 2^62`, `b ≥ 1`, estimates within relative `δ ≤ 2^-21` → in range after **at most 5 rounds** (the comment says 6) | same |
| `udiv_eq` | the capped loop (16) returns `a / b` and never reaches `gpu_fail(1)` | same |
| `clamp_keeps` | the code's clamp to `±2^62` preserves the estimate hypothesis | `udiv`'s `min(max(.))` |
| `trunc_near_floor`, `divr_exact` | an estimate within 1 of `num/den` plus one correction each way gives `num / den`; the `udiv` fallback is unreachable when the quotient is below `2^20 - 1` | `examples/hybrid_int_kernels.tern:154-166` `divr`; `divp` 171-177 (softmax's: no fallback) |
| `softmax_quot_small` | the softmax's quotients are at most `2^15` | the `softmax` kernel, 711-769 |
| `levq_exact` | the K/V level quotient: two one-step corrections are exact, the fallback ("not reached") is unreachable, and all products are below `2^31` | `examples/hybrid_int_kernels.tern:469-476` `levq` (the fallback removed) |
| `isqrtSpec_eq`, `isqrtSpec_spec` | the spec's Newton-from-above returns `⌊√a⌋`: `r² ≤ a < (r+1)²` (paper Lemma 2.9) | `tern/intref.py:112-122` `isqrt` |
| `nloop_eq_sqrt` | Newton from **any** start `x ≥ ⌊√a⌋` returns `⌊√a⌋` | `tern/gpu/iops.tern:39-52` `isqrt64` (raised float start) |
| `sqrt_le_newton`, `newton_lt` | a Newton step from any `x ≥ 1` stays `≥ ⌊√a⌋`, and above `⌊√a⌋` it decreases | |
| `newton_one_step_le`, `isqrt64_straight` | after one step from an estimate `x0` with `(x0 - s - 1)² < 2 x0`: `x1 ∈ {s, s+1}`, the kernel's up-loop never runs, its down-loop runs at most once, and `x1 - [x1² > a] = s` | `examples/hybrid_int_kernels.tern:87-106` `isqrt64` |
| `estimate_cond` | `|x0 - √a| ≤ E` and `(E+1)² < 2 x0` give that condition | |
| `div127_telescope`, `div127_rem`, `mul4129_shift` | `a = 127 q + (base-128 digit sum) + a / 128^n`; the remainder is in `[0, 1143]`; `(4129 r) >> 19 = r / 127` for `r < 4096` | `examples/hybrid_int_kernels.tern:73-82` `div127` |
| `div127_eq` | `div127 a = a / 127` for `0 ≤ a < 2^63` | same |
| `div127c_clamp` | 5 shift-adds and one compare give the same `min(·, 2^31-1)` as the 9-term `div127` for every `a ≥ 0` | `dw_conv` / `dw_convg` / `egrow` |
| `rdivs127_eq` | the kernels' `sgn(z) div127(|z| + 63)` is the spec's `rdivs(z, 127)` | `tern/intref_bwd.py:54-58`, `tern/intref_hybrid.py:882` |

### T3 Accumulator and headroom bounds (`Accum.lean`, `AttnBwd.lean`)

| theorem | statement | code |
|---|---|---|
| `wrapping_sum`, `wrapping_sum_exact`, `wsum_perm` | a `w`-bit wrapping accumulation (in any order) equals the wrap of the exact sum, so it is exact when the **final** sum fits; partial sums may overflow (paper Theorem 5.2 core) | every int32 / int64 accumulator |
| `dot_bound`, `dot_partial_bound` | `|Σ a_k b_k| ≤ K A B`, and every partial sum too | GEMMs |
| `int8_f32_exact` | `127² · 1040 < 2^24 < 127² · 1041`: int8 × int8 GEMMs with `K ≤ 1040` are exact in **one** float32 accumulation | `immh`, `examples/hybrid_int_kernels.tern:279-349` |
| `int8_i32_exact` | int32 accumulators are exact for `K ≤ 133144`; the flat head's dX at V = 177147 is **not** (`127² · 177147 > 2^31`) | same |
| `cube_bounds` | pair-code terms `≤ 2025 · 127`: a flush every 65 terms is exact (66 is not), and the int32 sums over `F² = 6400` and over 8192 rows fit | `immh` `fl = 8`, cube GEMMs |
| `lin_dw_shift_bound` | `|u| < 2^(22+k) → |rshr u k| ≤ 2^22`: the channel maximum `M ≤ 2^22` | `tern/intref_hybrid.py:868-869` |
| `cube_mc_bound` | `M' = rshr(M · SQD, 14) ≤ 2^27` for `SQD ≤ 2^19` (`D0 ≤ 1024`) | `tern/intref_hybrid.py:877` (`Mc`) |
| `dw_G_int32`, `dw_operands_int32` | `G = q8ᵀ X8` over at most 8192 rows fits int32 for int8 inputs and for the pair code: `127 · 2025 · 8192 < 2^31` | `dw_conv` 2392-2420, `dw_convg` 1965-1990, `egrow` 2758-2823 |
| `dS_prime_int32` | the softmax backward's stored `dS' = rshr(rshr(p (dP - rd), 15) isq, 15)` satisfies `|dS'| ≤ 2040774656 < 2^31` for `T ≤ 8192` keys and `isq ≤ 14654` (`DH ≥ 5`) | `dsoft` 2541-2571 (`DS: buf[int64]`), `attn_r` 1073-1264; spec `tern/intref_hybrid.py:887-898` |
| `mass_le_of_keys`, `isq_dh96` | the mass hypothesis from `softmax_mass`; `isqrt(2^30 / 96) = 3344` | |

### T4 Integer exponential and softmax (`Exp.lean`, `Softmax.lean`)

| theorem | statement | code |
|---|---|---|
| `iexp_zero` | `iexp 0 = 1073682383 = 2^30 - 59441` | `tern/intref.py:190-198` |
| `ipoly_steps`, `ipoly_range` | on `r ∈ [-45425, 0]` the Horner steps stay in `[4.27e8, C1]`, `[7.13e8, C2]` and `[3.31e8, C3]`, all positive and int32 | same |
| `iexp_range` | `0 ≤ iexp d ≤ 1073682383` for `d ≤ 0` | same; the `softmax` kernel sums the exps in int64 and takes them again for `P` (749-766) |
| `iexp_eq_zero` | `iexp d = 0` once `-d ≥ 1408206 = 31 LN2_S` | `examples/hybrid_int_kernels.tern:183` (cutoff 1862466) |
| `iexp_pos` | `iexp d > 0` for `-d < 1362780` | |
| `iexpGpu_eq` | the GPU's 32-bit `iexp` (int32 casts and adds, int64 products and shifts, modelled with `wrap`) equals the spec for **every** `d ≤ 0` | `examples/hybrid_int_kernels.tern:181-191` |
| `rdivp_spec`, `rdivp_nonneg`, `rdivp_le`, `rdivp_err` | `p = (e 2^f + S/2) / S`: `0 ≤ p ≤ 2^f` for `0 ≤ e ≤ S`, and `|pS - e 2^f| ≤ S/2` up to one unit (paper Lemma 2.5) | `tern/intref.py:211`, `tern/intref_hybrid.py:726`, `tern/intref_train.py:215`, `tern/intref_head2.py:35` |
| `rdivp_eq_zero_iff`, `rdivp_zero` | `p = 0 ⟺ e 2^f + S/2 < S`; zero exps have zero probability | same |
| `softmax_mass` | `2^(f+1) - n ≤ 2 Σ p_j ≤ 2^(f+1) + n` over `n` keys, i.e. `|Σp - 2^f| ≤ n/2`, with no other condition (paper Corollary 2.6) | same |
| `row_sum_bounds` | `1073682383 ≤ Σ iexp(s_j - m) ≤ n · 1073682383` when the max is attained | same |
| `masked_sum`, `zero_terms_sum` | masked exps sum to the allowed keys' sum; dropping zero terms leaves a sum unchanged (paper Lemma 8.1) | `mask_block`, `probs` 716-726 |
| `tile_skip`, `blocks_sum`, `blocks_max` | over disjoint tiles, the sum equals the sum over the tiles with a nonzero term; blockwise sums and maxima equal the row's (paper Theorem 8.2) | window / diffusion tile skipping (PRs #101, #111, #115), `attend_3pass` 741-768 |
| `dead_key_prob` | a key at least `1408206` (21.49 nats in Q16) below the row max has `p = 0` | |
| `attn_bwd_zero` | `p = 0 → dS' = 0` | `tern/intref_hybrid.py:893-894` |
| `head2_prod_le_group`, `head2_prod_fits` | `rshr(pg pt, 30) ≤ pg` for `pt ≤ 2^30`; the product fits int64 (paper Proposition 6.2) | `tern/intref_head2.py:35-46` |

### T5 Dense to experts (`Experts.lean`)

| theorem | statement | code |
|---|---|---|
| `partition_sum`, `experts_exact` | over disjoint expert groups, the sum of partial sums is the dense sum, so one scale / round / clamp after the sum reproduces the dense cube (paper Theorem 9.6) | `tern/intref_hybrid.py:828-835` `cube`; `scripts/research/moe_split.py` `cube_experts` |
| `experts_round_each_ne` | rounding each expert separately is not exact: `rshr(2^21, 22) + rshr(2^21, 22) = 2`, but `rshr(2 · 2^21, 22) = 1` | `moe_split.py`'s `round_each=True` |
| `upcycle_exact` | `Σ_e g_e = 2^f → rshr(Σ_e g_e y, f) = y` (paper Theorem 9.8) | |

### T6 Function-preserving growth (`Grow.lean`)

| theorem | statement | code |
|---|---|---|
| `zero_layer_identity` | zero masters give `W8 = 0` and `acc = 0`, so `satc(x + clamp(rshr(0 · m)))` and the cube's epilogue return `x` for every residual value `x` (paper Theorem 9.1) | `grow/core.py` depth growth; `lin` 541-548, `cube` 828-835 |
| `inorm_pad` | zero-padding a row, with any new gains and the divisor kept at D0, leaves `q` on the old dims and the unit `a` unchanged and gives `q = 0` on the new dims | `tern/intref_train.py:136-152` `inorm` with `n = D0`; docs/grow.md "Residual width" |
| `codes_pad` | zero projections leave a half's absmax, l2 norm `n` and unit `ac` unchanged, the old codes unchanged and the new codes 0 | `tern/intref_hybrid.py:789-803` `codes`; docs/grow.md "FFN width" |
| `absmax_perm`, `absmax_append_le`, `absmax_pad` | a shuffled row, or a row with new entries drawn from it, keeps its max (and so its scale) | `grow/core.py` `--init shuffle` and widening |

### T7 Two-level head (`Head2.lean`, over ℝ, plus integer greedy)

| theorem | statement | code |
|---|---|---|
| `head2_normalized` | `Σ_v p(g(v)) p(v | g(v)) = 1` for any group scores and token scores, when every group is nonempty | `tern/intref_head2.py:1-47`, `loss2` 128-141 |
| `head2_log` | `log p(v) = log p(g(v)) + log p(v | g(v))` | `loss2`, `logprobs` |
| `head2_flat` | with group scores `log Σ_{v∈g} exp l_v`, the two-level product is the flat softmax exactly | |
| `greedy_certified` | if `best` bounds every scored token and every unscored group has `pg < best`, then `best` bounds every token (paper Theorem 6.3) | `tern/intref_head2.py:419-433` `greedy` |

### T8 Trit update (`TritUpdate.lean`)

| theorem | statement | code |
|---|---|---|
| `trit_P_bound`, `trit_GK_fits` | `|(A (2^16 - γ)) >> F| ≤ 2^18`; `|G K| < 2^62` | `tern/intref_update.py:104-132` |
| `trit_acc_int8` | the new accumulator is in `[-128, 127]` (`F ≤ 5`) | same |
| `trit_flip_iff` | a trit stays a trit, moves by at most 1, and moves iff `u > 2^17 ∧ t > -1` or `u < -2^17 ∧ t < 1` | same |
| `trit_flip_resets` | after a flip the accumulator is exactly 0 | same |
| `trit_noclip` | for `|u| ≤ 2^17` the accumulator's clip is inactive; only a saturated trit pushed further is clipped | same |
| `trit_nosat_eq` | both `sat32` clamps of the spec are redundant (same `t'` and `A'` for every gradient) | spec lines 115-116 |
| `trit_clamp30_eq` | `etrit_row`'s single `±2^30` clamp equals the unclamped update, and hence the spec | `examples/hybrid_int_kernels.tern:3396-3424` (`nar`: no clamp, 3415; else the clamp, 3423) |
| `trit_A_decay_int32`, `gmul_rescale_int32` | `|A · decay| ≤ 2^23`; the clipped gradient `rshr(G gmul, 16)` stays int32 | `etrit_row` |

### T9 Packing 5 trits per byte (`Pack5.lean`)

| theorem | statement | code |
|---|---|---|
| `pack5_range` | a packed group is in `0..242` | `tern/storage.py:58-68` `pack` |
| `unpack_pack`, `pack_unpack` | unpacking inverts packing, and every byte in `0..242` unpacks to trits that pack back to it | `tern/storage.py:51` `_UNPACK`, 71-83 `unpack` |
| `pack5_balanced` | `byte - 121 = Σ t_i 3^i` | module doc, lines 12-13 |
| `tritsEquiv`, `tritsEquiv_val` | an equivalence `(Fin 5 → Fin 3) ≃ Fin 243`, equal to the packing | |

### Stochastic rounding and the error quantizer (`Stochastic.lean`)

| theorem | statement | code |
|---|---|---|
| `sr_unbiased`, `sr_expectation` | Hermite's identity `Σ_{u<m} ⌊(v+u)/m⌋ = v`: stochastic rounding is unbiased (paper Lemma 2.14) | the trit update's `(u + rnd) >> (16 - F)`; `intref_params` SR |
| `quantizer_count`, `ceil_bounds`, `quantizer_bias` | `#{r < N : r m < X} = ⌈X/m⌉`; the int8 quantizer's round-up probability exceeds `rem/m` by less than `2^-32` (paper Lemma 2.16) | `tern/intref_bwd.py:251-264` `iqerr8`, `tern/intref_hybrid.py:870-876` |
| `relu_gate` | `g ∈ {0,1}, |y| ≤ B → g y = relu(y + B(g-1)) - relu(-y + B(g-1))` (paper Lemma 9.9) | `examples/wire/` |

## Not proved

These are outside the verified set, and the paper should not cite them as machine-checked.
- **Paper Theorem 7.2** (the clean rows of the bd3 mask depend only on the clean rows): not attempted. It needs a
  model of the whole layer stack.
- **Whole-model assembly**: determinism of the full step, stored = recomputed attention, gathered = dense head, and
  growth of a whole checkpoint. Lean proves the per-operation lemmas they rest on (`wrapping_sum`, `blocks_sum` /
  `blocks_max`, `rdivp_*`, `inorm_pad`, `codes_pad`, `zero_layer_identity`); the induction over the model is a paper
  proof.
- **Float-error hypotheses.** The estimate bounds are hypotheses, not theorems about IEEE floats: relative error
  `δ ≤ 2^-21` for `udiv`, `|x̂ - X| < 1` for `divr` / `levq`, and `(x0 - s - 1)² < 2 x0` for the one-step `isqrt64`.
  The comments state how float32 meets them (round-to-nearest conversions, a few-ulp division). A proof about the
  Metal float model itself is out of scope.
- **iexp accuracy.** Its accuracy against `exp`, and its monotonicity (it is not monotone; it steps down by about
  3e-5 relative at each octave, per the paper agent's exhaustive check), are not proved.

## Findings in the code's comments

- `tern/intref.py:210` says the softmax row sum is `>= 2^30`. It is `≥ iexp(0) = 2^30 - 59441` (`iexp_zero`,
  `row_sum_bounds`). No code depends on the stronger claim.
- `udiv`'s comment (`examples/hybrid_int_kernels.tern:45-50`) says "at most 6 rounds". The bound is 5 (`udiv_rounds`).
- `iexp`'s early exit `-d >= 1862466` (z > 40) is conservative: the value is already 0 from `-d ≥ 1408206`
  (`iexp_eq_zero`).
- `etrit_row`'s single `±2^30` clamp (in place of the spec's two `sat32`) had no stated proof. `trit_clamp30_eq`
  proves it exact, and shows it can be removed (now removed where its hypotheses hold: the speed report's status).

## Speed report

Each candidate is a proven code change that keeps every output integer. Profile shares are of the profiled GPU time
of runs/next6's configuration (docs/gpu_training.md "The GEMMs at the next pretraining's shapes": 4 layers;
docs/integer_hybrid.md: 2 layers, attention ~30%). next6's configuration is d768, L12, H8 (DH 96), F80, CQ 45, KVQ 4,
qlevels 4, V = 3^11 with the two-level head 243 × 729, etrit=1, mixed=2 (dlen 1024), batch 4 × 1024 (N = 4096 rows
for both the AR and the diffusion steps), and T = 1024 (2048 keys in the doubled diffusion window). PR #113 measured
64-bit integer ops on Metal at about 30 32-bit ALU ops (the 64 × 64 multiply 2450 ns versus 160 ns for a widening
32 × 32 → 64 multiply, per 2^20) and 64-bit division at about 1000. The line numbers are those of the current kernels
(PR #PRNUM); the [status](#status-implemented-and-measured) says which changes are in the trainer.

| # | location | now → proposed | theorem | assumptions (hold for next6?) | where it matters |
|---|---|---|---|---|---|
| 1 | `dsoft` (`examples/hybrid_int_kernels.tern:2553-2583`) writes, `attn_r` / `attn_r_ld` (1045-1276) read: `DS: buf[int64]` | store `dS'` as **int32** | `dS_prime_int32`, `mass_le_of_keys`, `rdivp_le` | `T ≤ 8192` keys, `DH ≥ 5` (isq ≤ 14654), `|dP| ≤ 2^31 - 1` (satc). Yes: 1024 / 2048 keys, DH 96 (`|dS'| < 4.7e8`) | Halves the T×T `DS` traffic and memory (B·H·T² · 4 bytes saved per layer: 128 MB at 4 × 8 × 1024²). `attn_r` is 14-15% of the step; docs/integer_hybrid.md names "attn_r's loads of the int64 dS' / P" as its real cost. `dsoft` 1.6% |
| 2 | `softmax` / `attn_v` / `dsoft` / `attn_r` mode 0, 3: `P: buf[int32]` | store final probabilities as **uint16** (`0..32768`; not int16: `2^15` is attained) | `rdivp_le`, `rdivp_nonneg` | none beyond `e ≤ S`. Caveat: `softmax` modes 0 and 1 use `P` as int32 scratch for the exps (`iexp ≤ 2^30`, `iexp_range`), so those passes need the exps elsewhere or recomputed | halves the `P` reads of `attn_v` (6.4%), `attn_r` dV (part of 15%) and `dsoft` |
| 3 | `dw_conv` (2408), `dw_convg` (1977), `egrow` (2785): `G * KM[3r+2]`, `int64(PG) * KM[...]` | **int32 × int32 widening** multiply (keep `G`, `M'` typed int32 and cast at the product) | `dw_G_int32`, `lin_dw_shift_bound`, `cube_mc_bound`, `dw_operands_int32`, `wrapping_sum_exact` (the int32 split sums) | `N ≤ 8192` rows (next6: 4096), CQ ≤ 45, `D0 ≤ 1024`. Yes | the 64 × 64 multiply costs ~15× the widening one (2450 vs 160 ns per 2^20). `dw_convg` 6.9% (14.7% at 2 layers), `dw_conv` 3.6% |
| 4 | same kernels: `div127(abs(z) + 63)` (9 int64 shift-adds) then `clamp(±(2^31-1))` | `div127c`: 5 shift-adds and one compare against `127 · 2^31` | `div127c_clamp`, `div127_eq`, `rdivs127_eq` | `|z| + 63 ≥ 0`. Always | removes 4 of 9 int64 shift-add pairs per element in the same 10.5% (more at 2 layers) |
| 5 | `softmax` (711-769) and `divr` (154-166): fallback `if r < 0 \| r >= den \| q >= 2^20 { return udiv(...) }` | drop the check and the inlined `udiv` (a 16-round loop) | `divr_exact`, `softmax_quot_small` | the estimate `float32(num) · rinv` within 1 of the quotient (a relative `2^-22` gives `< 2^-7` at quotients `≤ 2^15`). Yes | `softmax` 4.5% (3% at 2 layers): smaller code and fewer registers in a kernel with 2 divisions per element |
| 6 | `iexp` (183): early exit `0 - d >= 1862466` | `0 - d >= 1408206` | `iexp_eq_zero` | none | skips the polynomial for keys 21.5 to 28.4 nats below the max: a small part of `softmax` |
| 7 | `attn_v`, `dsoft`, `attn_r` tiles | skip key tiles whose probabilities are all 0 (e.g. every score `≤ m - 1408206`, or `e 2^15 + S/2 < S`): `P v`, `dV`, `dS'`, `dQ`, `dK` get only zero terms from them | `tile_skip`, `zero_terms_sum`, `dead_key_prob`, `rdivp_eq_zero_iff`, `attn_bwd_zero` | needs a per-tile flag or max from `softmax`. Data-dependent: the fraction of zero tiles has not been measured | potentially large in the attention (~30%) when heads are peaked; measure first |
| 8 | `isqrt64` (87-106): one Newton step, then two capped correction loops (8 each) | `x1 - (x1 * x1 > a ? 1 : 0)` | `isqrt64_straight`, `sqrt_le_newton` (the up-loop is dead for any estimate), `estimate_cond` | float32 `sqrt` within `E` with `(E+1)² < 2 x0`: holds with margin for `a < 2^62`. Yes | `norm_fwd`, `norm_bwd`, `codes`, `dn_*`: per row, ~2.5% (RMSNorm) in all; removes divergent loops |
| 9 | `udiv` (51-69): `while ... & n < 16` plus a post-check | cap 5, or 5 rounds unrolled as straight-line code; the post-check is dead | `udiv_rounds`, `udiv_eq`, `clamp_keeps` | `|a| < 2^62`, estimates within `2^-21` relative (float32 conversions + Metal division with ≤ 8 ulp in all). Yes | per-row divisions in `norm_fwd`, `quant`, `codes`, `rope_tern_sg`: small, but every caller inlines the loop |
| 10 | `levq` (469-476): the "not reached" range check and `udiv` fallback | drop them | `levq_exact` | `1 ≤ M < 2^20`, `1 ≤ L ≤ 127`: the code checks them on entry. Yes (L = 4) | `rope_tern_sg` 2% |
| 11 | `etrit_row` (3390): `clamp(P + D, ±2^30)` | drop the clamp (compute `u` in int64) | `trit_clamp30_eq`, `trit_nosat_eq`, `trit_GK_fits` | `|A| ≤ 4 · 2^F`, `F ≤ 5`, `0 ≤ γ ≤ 2^16`. Yes (F = 5) | `etrit_row` 2.3% (7.9% at 2 layers): runs over all of E (177147 × 768) every step |
| 12 | `etrit_row`: `int64(A[i]) * decay`, `g * g`, `g * K`, `g * wt` with `g` int64 | `A · decay` as an **int32** multiply; keep `g` int32 so the other three are widening products | `trit_A_decay_int32`, `gmul_rescale_int32` | `|A| ≤ 128`, `0 ≤ decay ≤ 2^16`, `|G| ≤ 2^31 - 1`, `0 ≤ gmul ≤ 2^16`, `0 ≤ K < 2^31`. Yes | the same kernel: 4 of its per-element 64-bit products |
| 13 | `tu_update` (`tern/gpu/iops.tern:460-502`): `sat32` of delta and of `u` | one clamp to `±2^30` (as `etrit_row`), or none in int64 | `trit_clamp30_eq`, `trit_nosat_eq` | as #11 | the tern-level trit update (`examples/trit_update.tern`) |
| 14 | `immh` with `K ≤ 1040` (qkv / o / xy forward and o / xy / cube dX at K = 768 or 160; the gathered head dX K = 729; group dX K = 243) | no int32 flush (one float32 accumulation) | `int8_f32_exact` | int8 operands. Yes | measured before at 1-3% of those GEMMs (docs/gpu_training.md); the proof sets the limit at 1040, not 1024 |

These numbers verify existing code rather than change it:
- the GPU's int32 `iexp` (`iexpGpu_eq`);
- the cube's flush every 64 terms, with 65 the largest exact count (`cube_bounds`);
- the int32 cube accumulators (`cube_bounds`);
- the 1024-row int64 folds of dK^ (`rshr_sum`, `rshr_sum_parts_bound`);
- `levq`'s int32 arithmetic (`levq_exact`);
- `etrit_row`'s single clamp (`trit_clamp30_eq`).

Candidates 1-3 are the largest. Candidates 1 and 2 cut memory traffic in the attention backward, which
docs/integer_hybrid.md identifies as `attn_r`'s real cost. Candidates 3 and 4 make the dW rescale kernels, about 10%
of next6's profiled GPU time, use 32-bit products and fewer 64-bit ops.

### Status: implemented and measured

PR #PRNUM built and timed candidates 1-6 and 8-12 (docs/gpu_training.md "The Lean-proved speedups, measured": each
against the previous source's Metal, interleaved in one process, with runs/next6 sharing the GPU; new / old ratios of
the minima) and kept those that were faster. Every kept change gives the same integers (the trainer's test suites;
12 steps of a 2-layer model with next6's options, stored and recomputed attention, byte-identical checkpoints to
main's).

| # | status | where | new / old |
|---|---|---|---|
| 1 | dropped: slower | | dsoft 0.73-0.84, but attn_r's dQ / dK 1.03-1.12: the int32 loads make attn_r slower |
| 2 | kept | `softmax` / `attn_v` / `dsoft` / `attn_r`: `P: buf[uint16]`; the GPU's `PH`, `PCH` int16 tensors (examples/hybrid_int_model.tern); softmax's modes 0 / 1 take the exps twice | the four kernels 0.92-0.95 (softmax 1.11-1.25, the readers 0.78-0.98); half the probabilities' memory |
| 3, 4 | dropped: not faster | | dw_conv 0.97-1.03; dw_convg / egrow memory-bound, unchanged |
| 5 | kept | `divp` (171-177), softmax's division | softmax 0.89-0.90 causal, 0.93 bd3 |
| 6 | dropped: not faster | | softmax 1.01-1.17 |
| 8 | dropped: not faster | | norm_fwd / norm_bwd / codes 0.87-1.09 |
| 9 | dropped: not faster | | rope_tern_sg 1.00 |
| 10 | kept | `levq` (469-476) | rope_tern_sg 0.92-0.94 |
| 11, 12 | kept | `etrit_row` (3377-3424): with `nar` (0 ≤ gmul ≤ 2^16, 0 ≤ K < 2^31, 0 ≤ decay ≤ 2^16, F ≤ 5, checked per launch) no clamp and 32-bit / widening products; otherwise the clamp and 64-bit products | 0.91 (the clamp alone 0.96) |
| 7, 13, 14 | not attempted | | |

All of it together: the attention kernels 0.95-0.98 (causal) and 0.97-0.99 (bd3) of main's, about 1% of a next6 step.

### Follow-up: implement and test (the plan PR #PRNUM followed)

A separate change, not part of this PR. Each step must be bit-exact: every candidate should give the same integers
(tests/test_hybrid_int.py, tests/test_gpu_iops.py, and byte-identical checkpoints after a few steps of the run's
configuration at 2 layers, stored and recomputed attention, as docs/gpu_training.md does for kernel changes).
1. `DS` as int32. Change `dsoft`'s store and `attn_r_ld`'s loads, and allocate `DS` as int32 in
   `examples/hybrid_int_model.tern`. Time `attn_r` / `dsoft` with `examples/hybrid_int_attn_bench.tern`.
2. `dw_conv`, `dw_convg` and `egrow`: int32-typed `G` and `M'` with an `int64(.) * int64(.)` product, and
   `div127c`. Time them with the batch profiler.
3. Remove the `softmax` / `divr` fallback, lower the `iexp` cutoff, and the `isqrt64` / `udiv` / `levq`
   straight-line forms (tests/test_hybrid_int.py runs these helpers through `int_helpers*`).
4. `etrit_row`: drop the clamp and use 32-bit products.
5. The P-as-uint16 storage, after deciding how `softmax` keeps the exps between its passes.
6. Measure the zero-probability tile fraction on next6 checkpoints before building tile skipping (candidate 7).
