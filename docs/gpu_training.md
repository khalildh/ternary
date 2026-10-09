# The float-free trainer on the Apple GPU

`examples/train_int.tern` (docs/integer_trainer.md) can use the GPU with **bit-identical**
results: every value is an integer and every GPU kernel computes the same integer formula as the
CPU, so the order of summation cannot change a bit (integer addition is associative; int32 /
int64 sums wrap modulo 2^32 / 2^64 on both sides). Switch:

```sh
TERN_DEVICE=auto ./train_int ...   # what is measured to win goes to the GPU (recommended)
TERN_DEVICE=gpu  ./train_int ...   # every routed product and tern GPU op on the GPU, any size (tests)
TERN_DEVICE=cpu  ./train_int ...   # default: CPU only
```

`TERN_METAL_LOG=1` prints one line per GPU product (wall, encode and GPU time);
`TERN_GPU_LOG=1` one per tern `gpu parallel for`. `TERN_PARALLEL=cpu` runs the tern GPU loops on
the CPU cores instead (same bits).

## What runs where

| op (per step) | on the GPU as | written in | `auto` uses the GPU from |
|---|---|---|---|
| `ibitlinear_seq` (BitLinear forward) | `mm_*` ternary matmul (tern/metal/matmul.metal) + the CPU rescale | hand-written Metal | 2^30 multiply-adds (91M: yes; smoke: no) |
| `matvec_t` (dx = Wᵀe) | `transpose_idx` + `mm_*` (`rt_matmul_t_gpu`) | hand-written Metal | 2^26 |
| `outer_acc8` (int8 dW = Σ_t e_t ⊗ x_t) | `gemm_i8` (tern/metal/igemm.metal; int32 sums like the CPU's SDOT) | hand-written Metal | 2^27 |
| `ihead_loss` (head + loss + dlogits, fused; the trainer's call) | `head_logits_i32` (int8 GEMM on the 8 × 8 simdgroup float matrices, exact integer partial sums < 2^24; rescale + saturation in the kernel) into a GPU-only int32 scratch, then `head_loss` (one threadgroup per row: max, sum, loss, dlogits), **one command buffer** | hand-written Metal (tern/metal/ihead.metal) | 2^26 |
| `ihead_seq` (tied int8 head logits) | `head_logits_i64` (as above, int64 logits) | hand-written Metal | 2^26 |
| `ihead_bwd` (dh and dE) | `head_bwd_b8` + `head_bwd_b64`: the scaled terms in three 13-bit pieces on the simdgroup float matrices, int64 sums per slice of 16, K split over threadgroups; dlogits range-checked in the kernels; terms ≥ 2^38: `gemm_s_b8` + `gemm_s` (int64) | hand-written Metal | 2^26 |
| `iqerr8`, `iqerr8w` (stochastic int8 error quantizers, lowbias32 PRNG streams) | `gpu parallel for` / `gpu parallel max` | **tern** (examples/int_gpu.tern) | 2^20 elements |
| `imul_bwd`, `ierr_rescale` (saturating elementwise) | `gpu parallel for` / `gpu parallel sum` | **tern** | 2^20 elements |
| `iattend_seq` (attention forward) | fused tiled kernel: 16 × 16 tiles in threadgroup memory, causal tiles skipped, three passes (row max, row sum, outputs), no T × T array | hand-written Metal (tern/metal/iattn.metal) | 2^22 causal q·k multiply-adds |
| `iattn_bwd` (attention backward) | two fused kernels in one command buffer (dQ per query tile; dK, dV per key tile), probabilities recomputed from q, k and the row stats | hand-written Metal (tern/metal/iattn.metal) | 2^20 causal q·k multiply-adds |
| `iaddc`, `isilu`, `isilu_bwd`, `inorm_bwd` | tern versions exist and are bit-exact (examples/int_gpu.tern), but not faster: **CPU** | C | never |
| trit update, RMSNorm forward, RoPE, parameter rule, idot; `iloss_seq` alone (NEON iexp, reciprocal division) | CPU (C, partly multicore) | C | — |

The routed builtins decide inside the C runtime (`rt_gpu_route`, tern/rt_metal.m), so the tern
program is unchanged for them; their argument checks (int8 ranges, accumulator bounds) and
error messages stay the CPU's. The tern-written ops are chosen in train_int.tern (`tg(n)`, from
`TERN_DEVICE`); they return their saturation counts, which the program adds to `isat_count()`.

## Bit-exactness evidence

- `tests/test_gpu_training.py`: every routed builtin on awkward shapes (T = 5, 77, 130; widths
  24, 40, 52, 64, 70, 176; vocab 40, 67, 131: none a multiple of the 64-row / 3-column /
  16-token / 64 x 64 GEMM tiles) with `TERN_DEVICE=gpu` == `TERN_DEVICE=cpu` == the interpreter,
  and the Metal log shows the GPU ran them; the 9 tern ops == the C builtins (on the GPU and with
  `TERN_PARALLEL=cpu`) on 4 shapes, attention backward included; the bit builtins on edge values
  (±INT_MAX, ±2^62, the 2^31 boundary of the multiply fast path, shifts 0..63) interpreter == CPU
  == GPU; and 3-step micro-model trainings (int8 and ternary dW errors) with `TERN_DEVICE=gpu` and
  `cpu`: log (losses, flips, saturations, changes, evals), all 71 model arrays and all 28
  trit-state arrays identical to tern/intref_trainstep.py.
- The head and loss kernels (tests/gpu_head_loss.tern): `ihead_seq`, `ihead_loss` (== `iloss_seq`
  of `ihead_seq`, every field) and `ihead_bwd` with `gpu` == `auto` == `cpu` == the interpreter on
  vocab 40, 67, 131, N = 5 … 130, D = 24 … 1056; int8 extremes, targets 0 and V − 1, logits
  saturated at ±2^31, head dot products beyond 2^24 with odd partial sums (D = 1056: a missing
  flush of the float sums is caught), `ihead_bwd` terms near 2^37 and beyond 2^38 (its int64
  fallback), its range errors in the CPU's order. Bit-exact also at 4096 × 8192 × 128 and × 768.
- Smoke preset (dim 128, 2 layers, vocab 8192, B × T = 16 × 256), 5 steps, `cpu` vs `auto` vs
  `gpu`: same log; model 71/71 and trit states 28/28 arrays identical.
- 91M preset (dim 768, 12 layers, ffn 2048, vocab 8192, 16 × 256), 3 steps, `cpu` vs `auto` vs
  `gpu`: same log (losses 2462177730, 2454190665, 2445046516; flips 0, 2323, 104296); model
  391/391 and trit states 168/168 arrays identical.

## Speed

Apple M4 Pro (14 cores), shared with other agents' jobs: load average 43–81 during these runs
and other processes on the GPU, so absolute numbers are pessimistic and noisy; two rounds each,
both shown. Steps of 4096 tokens (16 × 256); the time includes step 1's statistics pass.

| model | `cpu` s/step | `auto` s/step | `gpu` s/step | speed-up `auto` | steps/s cpu → auto |
|---|---:|---:|---:|---:|---|
| smoke (0.4M ternary weights + 1M embedding) | 2.37 / 3.95 | 0.94 / 1.03 | 0.77 (1.10*) | 2.5–3.8x | 0.25–0.42 → 0.97–1.07 |
| 91M | 28.2 / 50.6 | 15.5 / 26.1 | 26.8 (21.7*) | 1.8–1.9x | 0.020–0.035 → 0.038–0.065 |

(*) the first round's `gpu` mode also ran the attention backward as tern GPU loops; that made a
91M step ~6 s slower than `auto` in place (400 MB of score / gradient temporaries per call, see
below), so it was dropped from the trainer. The `gpu` 91M figure of the second round has every
op forced to the GPU at the same load as `auto`.

**91M projection.** At 15.5–26 s per 4096-token step (`auto`, this load), phase2's 5M-token
budget (1221 steps) takes 5.3–8.9 h on the GPU path vs 9.6–17 h on the CPU; 100M tokens (24,400
steps) 4.4–7.4 days vs 8–14 days. Chinchilla-scale (~1.8B tokens) stays out of reach (~80+ days)
until the remaining CPU parts move (gaps below). On an idle machine both paths are faster; the
ratio is the stable part.

**What remains on the CPU** (91M, `auto`, sampled before the fused attention kernels): attention
backward (multicore C) was the largest item; it now runs on the GPU (below). Then `inorm_bwd` (single-threaded), zeroing fresh tern arrays (`ints_zeros`, page
faults under memory pressure), waits on tern GPU loops and reductions, `idot`, `iaddc`, `isilu`.

**Fused attention** (examples/bench_gpu_attn.tern, B = 16, T = 256, D = 768, 12 heads of 64, one
call, best of 3, load average 39–69): forward 33–55 ms CPU → 11–16 ms GPU (3–5x), backward
129–476 ms → 30–46 ms (4–10x). Bit-exact: the integer softmax can't be rescaled online exactly,
so each query tile recomputes q·k in three passes instead; only per-row stats (3 per row and head)
are stored. Inputs outside int16 (q, k, v) or int32 (dO) and head dims above 128 fall back to the
CPU code. Tests: tests/gpu_attn.tern via tests/test_gpu_training.py (10 shapes, edge values,
fallback). The 91M step time with these kernels has not been measured yet.

**Per op, tern GPU vs C** (examples/bench_gpu_ops.tern, T = 4096 rows, best of 3, µs; C = the
C builtin, single-threaded unless noted; tern = the `gpu parallel for` version; every one
bit-exact):

| op | n = 128: C / tern | n = 768 | n = 2048 | used |
|---|---|---|---|---|
| iqerr8 | 1126 / 2820 | 7147 / 4849 | 14978 / 11643 | tern from 2^20 |
| iqerr8w | — | 18403 / 11326 | 33815 / 30653 | tern from 2^20 |
| imul_bwd | 9430 / 6522 | 39109 / 14761 | 150814 / 57987 | tern from 2^20 |
| ierr_rescale | 5801 / 5116 | 17124 / 8004 | 45421 / 21725 | tern from 2^20 |
| iaddc | 331 / 1788 | 4042 / 5029 | 7096 / 16090 | C |
| isilu | — | 1743 / 2729 | 17890 / 17201 | C |
| isilu_bwd | — | 5890 / 6606 | 7557 / 24631 | C |
| inorm_bwd | — | 9613 / 34647 | 69617 / 79514 | C |
| iattn_bwd (C multicore; 16 × 256, 12 heads of 64) | — | 150431 / 171264 | — | C |

The tern versions win where the C builtin is a single-threaded loop with real arithmetic per
element (quantizers with the PRNG, products with rshr); they lose on pure memory traffic (iaddc,
isilu), where the dispatch (~0.23 ms per `gpu parallel for`, ~0.56 ms per GPU reduction here)
and zero-filling the result (`ints_zeros`) cost more than the work, and on row-serial work
(inorm_bwd: one GPU thread per row, 3 passes over the row). Attention backward in tern needs
8 stages over the B·H·T² scores (each thread writes one element), ≈ C's multicore speed in
isolation, slower inside the trainer (the 4 × 100 MB of zeroed temporaries per call).
Writing `dv` (division by a power of two as a shift) cut it from 283 ms to 171 ms: 64-bit
division is slow on the GPU.

**Head and loss** (examples/bench_head_loss.tern, N = 4096, V = 8192, best of 3–5 per call, `auto`,
load 17–27; before = separate `ihead_seq` (GEMM + CPU rescale) and `iloss_seq` (CPU), int64
`ihead_bwd` GEMMs plus a CPU range pass over the dlogits):

| D | head + loss before → `ihead_loss` | `ihead_bwd` before → after | GPU time after (head+loss / bwd) |
|---|---|---|---|
| 128 (smoke) | 37–104 ms → 18–27 ms | 78–190 ms → 40–50 ms | 6–8 ms / 21–27 ms |
| 768 (91M) | 291–302 ms → 72–117 ms | 648–728 ms → 192–223 ms | — / 150 ms |

The gap between wall and GPU time is queueing behind other GPU work on this shared machine.
Smoke steps (40 steps, `auto`, A/B alternated, load 10–15): 0.44–0.45 s → 0.38–0.39 s per step
(≈ 9,200 → 10,700 tokens/s); at load 60–100 the same pair measured 1.7–3.2 s → 0.7–2.6 s.

**Products, GPU vs multicore CPU** (one 2048 × 768 BitLinear, µs, GPU incl. submission):

| T | fwd CPU / GPU | matvec_t CPU / GPU | outer_acc8 CPU / GPU |
|---|---|---|---|
| 16 | 142 / 777 | 282 / 371 | 344 / 405 |
| 64 | 243 / 374 | 1034 / 595 | 779 / 684 |
| 256 | 1026 / 1267 | 3729 / 929 | 2531 / 1527 |
| 1024 | 3714 / 3740 | 19385 / 2770 | 9543 / 5312 |
| 4096 | 11831 / 13183 | 85162 / 10382 | 52427 / 15999 |

Hence the `auto` thresholds: matvec_t from ~2^26 multiply-adds, outer_acc8 from ~2^27; the
BitLinear forward's NEON table-lookup kernel keeps up with the GPU in isolation, but inside the
91M step (CPU busy with everything else) the GPU forward measured faster, hence 2^30. The int64
head GEMMs replace scalar CPU loops and win by far at vocabulary 8192 (smoke: the head was ~70 %
of the CPU step).

## Dispatch overhead and batching

One GPU product costs ~0.15–0.25 ms of submission + wait on a quiet GPU (TERN_METAL_LOG: encode
~0.08 ms), and several ms when other processes use the GPU: in the 91M step, the 84 matmul_t
calls took 0.89 s wall for 0.38 s of GPU time, the 84 forward matmuls 1.15 s for 0.45 s — about
1.2 s of overhead in a 20 s step (6 %). `rt_gemm_gpu(jobs, n)` and `rt_matmul_gpu_many` encode
several products into **one** command buffer (one submission, one wait); `ihead_bwd` uses it for
its two GEMMs. Batching per layer further (q/k/v forward; dx and dW of one BitLinear) would save
at most those 6 %: the tern program consumes each result before issuing the next product (dx is
rescaled before dW's errors are quantized), so it needs an asynchronous result type or fused
builtins, not done. A tern `gpu parallel for` is one command buffer each (~0.23 ms), a GPU
reduction ~0.56 ms (it reads back per-threadgroup partials).

## Language extensions (general, documented in docs/LANGUAGE.md §14)

- `bit_and`, `bit_or`, `bit_xor`, `bit_shl`, `bit_shr`: binary operations on the 64-bit two's
  complement value of an int, results wrapped into the 40-trit range like `+`; shifts take 0..63
  (else `bit_shl: shift 64 out of range 0..63`, with a hint). Pure, so allowed in parallel and GPU
  bodies (tern/parallel.py PURE_BUILTINS, tern/msl.py, tern/rt_par.c, the interpreter). With
  them, lowbias32 / prng_key are 15 lines of tern (examples/int_gpu.tern), multiplying 16-bit
  halves so every product stays below 2^48, and `rshr`, `bitlen`, `isqrt`, power-of-two division
  are cheap.
- GPU `*` fast path (tern/msl.py `t_mul`): when both operands are below 2^31 in magnitude the
  product is one 64-bit multiply (it cannot wrap); otherwise the exact 3^20-split as before. Integer
  kernels written in tern then multiply at native speed on the GPU.

## Gaps

- **Trit update on the GPU**: the weights live in the packed forward layout (3 trits per index
  byte, rows interleaved in blocks of 64), updated in place by the multicore NEON `update_col64`,
  and the per-tensor normalizer needs a u128 sum of squares. A tern GPU version needs byte access
  to `trits` values (a thread may only write its own element) and two-limb sums. It is ~1–3 % of
  a step; kept on the CPU.
- `inorm_bwd`: a tern version exists but is not faster; the next win is multithreading the C
  `inorm_bwd`.
- tern GPU loops cannot be grouped into one submission, and every result is a fresh zero-filled
  array; a loop writing two outputs, or reusing a buffer, would help the elementwise ops.
- Timings were taken on a heavily shared machine; rerun `examples/bench_gpu_ops.tern` and
  `TERN_DEVICE=cpu|auto ./train_int` on an idle one before tuning the thresholds further.
