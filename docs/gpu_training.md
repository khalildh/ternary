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

`TERN_METAL_MMA=0` runs the BitLinear products on the older integer kernels (`mm_*`, `gemm_i8`)
instead of the matrix units (same bits; for A/B timing). `TERN_METAL_MMA_SPLIT=n` caps
outer_acc8's split of the tokens over threadgroups (tests use 1).

`TERN_METAL_FUSE=0` makes the trainer run the unfused ops instead of the fused BitLinear builtins
(and the fused builtins their unfused composition): same bits, for A/B timing.

`TERN_GPU_BATCH=0` makes the trainer run op by op instead of queuing each step into a GPU batch
(below, "Batches"): same bits. `TERN_GPU_BATCH_PROF=1` runs every queued op in its own command buffer
and prints the GPU time per builtin at exit; `TERN_GPU_BATCH_MB` (1024) caps the results queued
before a batch waits.

`TERN_GPU_KERNELS=metal` uses the hand-written Metal kernels (tern/metal/*.metal) instead of the same
kernels written in tern (tern/gpu/*.tern; below, "Kernels written in tern"), `TERN_GPU_KERNELS=tern` the
tern ones everywhere (the default: all but the head's): same bits, for A/B timing.

`TERN_METAL_LOG=1` prints one line per GPU product (wall, encode and GPU time; for the matrix-unit
kernels also the time from commit to the GPU start and from its end to the wake-up);
`TERN_GPU_LOG=1` one per tern `gpu parallel for`. `TERN_PARALLEL=cpu` runs the tern GPU loops on
the CPU cores instead (same bits).

## What runs where

| op (per step) | on the GPU as | written in | `auto` uses the GPU from |
|---|---|---|---|
| `ibitlinear_seq` (BitLinear forward) | `mma_rs`: trits × int8 on the 8 × 8 simdgroup matrix units (half inputs, float sums flushed into int32 before 2^24), the rescale + saturation in the kernel (tern/gpu/imma.tern) | **tern** gpu kernels (tern/gpu/imma.tern) | 2^27 multiply-adds (91M: all; smoke: gate / up / down) |
| `matvec_t` (dx = Wᵀe) | `mma_i64` on the matrix units (W decoded to half in the needed orientation; no transpose kernel) | **tern** gpu kernels (tern/gpu/imma.tern) | 2^24 |
| `outer_acc8` (int8 dW = Σ_t e_t ⊗ x_t) | `mma_i64_km` / `mma_part_km` + `mma_sum` on the matrix units: int32 sums wrapping like the CPU's SDOT, flushed every 1024 tokens; T split over threadgroups when the output has few tiles | **tern** gpu kernels (tern/gpu/imma.tern) | 2^25 |
| `ihead_loss` (head + loss + dlogits, fused; the trainer's call) | `head_logits_i32` (int8 GEMM on the 8 × 8 simdgroup float matrices, exact integer partial sums < 2^24; rescale + saturation in the kernel) into a GPU-only int32 scratch, then `head_loss` (one threadgroup per row: max, sum, loss, dlogits), **one command buffer** | hand-written Metal (tern/metal/ihead.metal; in tern with TERN_GPU_KERNELS=tern) | 2^26 |
| `ihead_seq` (tied int8 head logits) | `head_logits_i64` (as above, int64 logits) | hand-written Metal (in tern with TERN_GPU_KERNELS=tern) | 2^26 |
| `ihead_bwd` (dh and dE) | `head_bwd_b8` + `head_bwd_b64`: the scaled terms in three 13-bit pieces on the simdgroup float matrices, int64 sums per slice of 16, K split over threadgroups; dlogits range-checked in the kernels; terms ≥ 2^38: `gemm_s_b8` + `gemm_s` (int64) | hand-written Metal (in tern with TERN_GPU_KERNELS=tern) | 2^26 |
| `ibitlinear_res` (forward + residual add; the trainer's o and down) | `mma_rs_res`: `mma_rs` with sat32(x + y) in the epilogue | **tern** gpu kernels (tern/gpu/imma.tern) | as `ibitlinear_seq` |
| `ibitlinear_glu` (gate, up and imul(isilu(gate), up, 6); the trainer's call) | h converted once; `mma_rs` (gate), then `mma_rs_glu` (up; the SiLU table gathered and the product formed in the epilogue), **one command buffer** | **tern** gpu kernels (tern/gpu/imma.tern) | as `ibitlinear_seq` |
| `ibitlinear_bwd` (the trainer's BitLinear backward: iqerr8 → matvec_t → ierr_rescale [+ iaddc], iqerr8w → outer_acc8) | `qe_rows` / `qe_global` / `qe_quant` (both quantizers, the CPU's PRNG draws, straight into the half operands), `mma_er` (dx with its rescale, saturation counts and the sum), the dW kernels, **one command buffer** (see "Fused epilogues") | **tern** gpu kernels (tern/gpu/imma.tern) | 2^24 multiply-adds |
| `iqerr8`, `iqerr8w` (stochastic int8 error quantizers, lowbias32 PRNG streams), called alone (`TERN_METAL_FUSE=0`) | `gpu parallel for` / `gpu parallel max` | **tern** (examples/int_gpu.tern) | 2^20 elements |
| `imul_bwd`; `ierr_rescale` alone (saturating elementwise) | `gpu parallel for` / `gpu parallel sum` | **tern** | 2^20 elements |
| `iattend_seq` (attention forward) | fused tiled kernel: 16 × 16 tiles in threadgroup memory, causal tiles skipped, three passes (row max, row sum, outputs), no T × T array | **tern** gpu kernels (tern/gpu/iattn.tern) | 2^22 causal q·k multiply-adds |
| `iattn_bwd` (attention backward) | two fused kernels in one command buffer (dQ per query tile; dK, dV per key tile), probabilities recomputed from q, k and the row stats | **tern** gpu kernels (tern/gpu/iattn.tern) | 2^20 causal q·k multiply-adds |
| `inorm_seq`, `inorm_bwd`, `irope_seq`, `irope_bwd`, `iadd`, `iaddc`, `isilu`, `isilu_bwd`, `imul`, `imul_bwd`, `idot_into`, `trit_update_into` | in a GPU batch (the trainer's step): tern/gpu/iops.tern kernels (one simdgroup per row for the norms, 128-bit sums for idot and the trit update's sum of squares, one thread per (row, index byte) for the update); outside a batch: C | **tern** gpu kernels (tern/gpu/iops.tern) | always, in a batch |
| parameter rule (`param_update`), `idot`; `iloss_seq` alone (NEON iexp, reciprocal division); `iembed_bwd` | CPU (C, multicore) | C | — |

The routed builtins decide inside the C runtime (`rt_gpu_route`, tern/rt_metal.m), so the tern
program is unchanged for them; their argument checks (int8 ranges, accumulator bounds) and
error messages stay the CPU's. The tern-written ops are chosen in train_int.tern (`tg(n)`, from
`TERN_DEVICE`); they return their saturation counts, which the program adds to `isat_count()`.

### The trainer written with tensors (examples/train_int_tensor.tern)

Where the builtin trainer has a fused GPU builtin, the tensor trainer calls the **same Metal kernels**
through tensor-typed entry points (`tgpu_*`, tern/rt_tensor_gpu.c; tern/tgpu.py in the interpreter;
docs/LANGUAGE.md §19). Each one routes like the builtin (`rt_gpu_route` with the builtin's break-even
size, `TERN_METAL_FUSE` for the fused BitLinear ones), widens the narrow tensors the kernels read as
int64 (one vectorized pass; int64 dense tensors in place), calls the rt_metal.m host function, and
narrows the int64 results to the trainer's dtypes. When the GPU does not take the call (cpu, `auto`
below the break-even size, shapes the kernels don't take, any kernel range flag) it returns "not
done" (0 rows) and examples/int_tensor.tern computes the same integers with tensor ops, so the
semantics never depend on the device. Tensor data lives in the collector's heap, which the Metal
runtime maps once, so nothing is copied for the GPU besides the widening.

| op (per step) | entry point (kernels, as the builtin) | `auto` uses the GPU from |
|---|---|---|
| q / k / v / gate / up forward | `tgpu_bitlinear` (`mma_rs`) | 2^27 multiply-adds (smoke 16 × 256: gate / up / down) |
| o / down forward + residual | `tgpu_bitlinear_res` (`mma_rs_res`) | 2^27 |
| gate, up and the SwiGLU product | `tgpu_bitlinear_glu` (`mma_rs`, `mma_rs_glu`, one command buffer) | 2^27 |
| attention forward / backward | `tgpu_attend` / `tgpu_attn_bwd` (iattn.metal) | 2^22 / 2^20 causal q·k multiply-adds |
| head + loss + dlogits | `tgpu_head_loss` (`head_logits_i32`, `head_loss`; dlogits int64, for the head backward) | 2^26 |
| head backward | `tgpu_head_bwd` (`head_bwd_b8`, `head_bwd_b64`) | 2^26 |
| BitLinear backward | `tgpu_bitlinear_bwd` (`qe_*`, `mma_er`, the dW kernels; dW handed to `trit_update` as ints, no `to_ints`; the dx of q / k / v and of gate / up summed in int64 through `prev`) | 2^24 |

The BitLinear inputs' int8 values are widened once per norm (`Norm.q64`, only under gpu / auto).
What is not routed this way stays as before: tensor `@` (`t_matmul_gpu`: `tmm`, `rt_matmul_gpu`) and
fused integer chains (`rt_t_gpu_fused`) choose the GPU themselves; norms, RoPE, SwiGLU backward,
idot, reductions, `scatter_add`, the trit update and the parameter rule run on the CPU (multicore).
New GPU primitives (norms, RoPE, ...) get an entry point the same way and one `if GPU { ... }`
attempt at the top of the tensor op they replace. Every entry first finishes an open GPU batch
(`rt_batch_sync`, a weak no-op until the batch runtime is linked).

`uv run python -m phase2.check_train_int exact --prog tensor --devices cpu,gpu,auto` (and
`--err-dw 1`, `--modes interp` with `TERN_DEVICE=gpu`, `TERN_TGPU_SKIP=k` to hand every k-th call to
the tensor ops mid-run, `TERN_METAL_FUSE=0`): same log, model 71/71 and trit states 28/28 arrays as
the reference (tests/test_train_int_tensor.py runs these). 91M, 3 steps: builtin cpu / auto and
tensor cpu / auto all identical (log, 391/391 model and 168/168 trit-state arrays). Speed:
tern/README.md "Tensors", stage A.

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
- The matrix-unit products (tests/gpu_mma.tern; tern/metal/imma.metal): `ibitlinear_seq`,
  `matvec_t`, `outer_acc8`, `matmul`, `matmul_t` with `gpu` == `cpu` == `gpu` with the older
  kernels (`TERN_METAL_MMA=0`) == the interpreter on T = 33 … 515, widths 40 … 1056, ffn 52 … 333
  (none a multiple of the 64 × 64 tiles or 32-term K slices); extremes (rows of ±127 / −128, the
  rescale saturating); long sums: `matvec_t` over 140000 rows (> 131072 = 2^24 / 128 terms per float
  accumulator) and `outer_acc8` over 1100 and 140000 tokens (> 1024 = 2^24 / 2^14 per flush; odd
  127² products; (−128)² sums landing exactly on 2^24; at 140000 tokens the int32 sums wrap, checked
  against the wrapped closed forms), with and without the K split (`TERN_METAL_MMA_SPLIT=1`).
  Disabling either flush (made 100x longer) fails these tests: the matrix unit rounds past 2^24.
  Range errors (int8 inputs, the rescale's |acc| < 2^19) are the CPU's, in its order. On hardware,
  all 65536 int8 × int8 products through `simdgroup_half8x8` → float are exact (half holds every
  8-bit integer; the products are formed and summed in float), so half inputs are used.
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

**Matrix-unit products** (examples/bench_mma.tern, T = 4096, first layer's q / gate / down, best of
7 calls, µs, `TERN_DEVICE=gpu`, old = `TERN_METAL_MMA=0` (the `mm_*` / `gemm_i8` kernels, the
forward's rescale on the CPU), two alternated rounds, load average 24–32; GPU = kernel time from
`TERN_METAL_LOG`, conversions to half included):

| shape (out × in) | fwd old → new (GPU) | matvec_t old → new (GPU) | outer_acc8 old → new (GPU) |
|---|---|---|---|
| 768 × 768 | 5034–7252 → 2238–2310 (2.5 → 0.92 ms) | 4203–4314 → 2355–2993 (2.2 → 0.91 ms) | 7617–8351 → 2468–2580 (5.0 → 1.05 ms) |
| 2048 × 768 | 12448–14368 → 4022–4435 (6.8 → 2.15 ms) | 11205–11554 → 4389–4502 (6.4 → 2.4 ms) | 17200–17586 → 5050–5282 (11.8 → 2.57 ms) |
| 768 × 2048 | 12333–13153 → 3967–4517 (7.1 → 2.4 ms) | 10198–10935 → 5438–5721 (6.2 → 2.13 ms) | 18214–19229 → 4700–5042 (11.8 → 2.57 ms) |
| 128 × 128 (smoke) | 1207–1251 → 530–667 (0.07 → 0.06 ms) | 674–841 → 578–692 (0.065 → 0.067 ms) | 1968–2197 → 454–528 (1.32 → 0.08 ms) |
| 352 × 128 | 1698–1912 → 709–794 (0.17 → 0.12 ms) | 1324–1393 → 934–969 (0.165 → 0.17 ms) | 2265–2437 → 796–848 (1.32 → 0.18 ms) |
| 128 × 352 | 1380–2170 → 738–783 (0.19 → 0.15 ms) | 779–1374 → 958–1832 (0.16 → 0.12 ms) | 2535–2764 → 958–1069 (1.32 → 0.19 ms) |

At 91M the GEMM runs at ~6 TFLOPS-equivalent (6.4 G multiply-adds in 2.1 ms); the kernel time drops
2.7–3x (ternary) and 4.6x (dW), and the wall time per call ~3x; the rest of each call is submission
and queueing on the shared GPU (~1.5–3 ms here). At smoke sizes the ternary kernels were already
latency-bound; dW gains 7–16x on the GPU. New `auto` thresholds from short per-call timings against
the multicore CPU (bench_mma at T = 64 … 4096; break-even ~2^27.5 forward, ~2^24 matvec_t,
~2^24.5–2^26 outer_acc8): 2^27, 2^24, 2^25 (were 2^30, 2^26, 2^27).

Training steps (`phase2.check_train_int train`, `TERN_DEVICE=auto`, old = main before this change,
alternated back to back; logs, final models and trit states identical old vs new):

| preset | old s/step | new s/step | load average |
|---|---|---|---|
| smoke (40 steps, 16 × 256) | 0.428*, 0.218, 0.220 | 0.201, 0.185, 0.186 | 52 → 29 |
| 91M (3 steps incl. step 1's statistics pass) | 12.6, 18.3, 12.0, 9.8, 10.3 | 18.7, 8.7, 7.2, 7.7, 10.0 | 30 → 8 |

(*) first run, at load 52. Smoke: ~15 % faster (≈ 18,700 → 22,000 tokens/s). 91M: medians 12.0 → 8.7
s/step (~1.4x), with a large spread from other jobs on the machine.

**Products, GPU vs multicore CPU** (before the matrix-unit kernels) (one 2048 × 768 BitLinear, µs, GPU incl. submission):

| T | fwd CPU / GPU | matvec_t CPU / GPU | outer_acc8 CPU / GPU |
|---|---|---|---|
| 16 | 142 / 777 | 282 / 371 | 344 / 405 |
| 64 | 243 / 374 | 1034 / 595 | 779 / 684 |
| 256 | 1026 / 1267 | 3729 / 929 | 2531 / 1527 |
| 1024 | 3714 / 3740 | 19385 / 2770 | 9543 / 5312 |
| 4096 | 11831 / 13183 | 85162 / 10382 | 52427 / 15999 |

Hence the former `auto` thresholds (matvec_t 2^26, outer_acc8 2^27, forward 2^30); the
matrix-unit kernels above moved them down. The int64
head GEMMs replace scalar CPU loops and win by far at vocabulary 8192 (smoke: the head was ~70 %
of the CPU step).

## Fused epilogues

What follows each BitLinear product in the trainer runs inside the product's kernels, in the same
command buffer: no round trip of the product's result, no separate CPU pass or tern GPU loop. Three
builtins, each defined as the unfused builtins in order (tern/intops_fused.py: the interpreter's
version; the compiled CPU path and the fallback for `TERN_METAL_FUSE=0`, sizes the kernels don't
take and every argument error are that same composition):

| builtin | = | on the GPU (tern/metal/imma.metal, tern/rt_metal.m `rt_bl_*_gpu`) |
|---|---|---|
| `ibitlinear_res(L, h, x)` | `iadd(x, ibitlinear_seq(L, h))` | `mma_rs_res`: the rescale, then sat32(x + y) per element |
| `ibitlinear_glu(Lg, Lu, h, table, s)` → `{a: gate, b: up, c: g}` | gate, up = `ibitlinear_seq`; g = `imul(isilu(gate, table), up, s)` | h converted to half once; `mma_rs` writes gate, `mma_rs_glu` writes up and g (reads gate back, gathers the SiLU table at sat16(gate), rshr, sat32) |
| `ibitlinear_bwd(L, dy, h, seed, ctr, dw, prev)` → `{a: dx, b: dW}` | `(q, m) = iqerr8(dy, T, seed, ctr + 1)`; dx = `ierr_rescale(matvec_t(L.w, q), m, L.scale)`, then `iaddc(prev, dx)` if prev is not empty; dW = `outer_acc8(iqerr8w(dy, h.a, seed, ctr), h.q, out)` if dw ≠ 0 | `qe_rows` (one simdgroup per token: max \|e\|, ierr_rescale's c_t, the maxima iqerr8w needs), `qe_global` (iqerr8w's shift k and scale), `qe_quant` (both stochastic roundings, written straight into the zero-padded half operands), W → half, `mma_er` (dx: satc(rshr(acc c_t, 16)), counted, + prev, counted), h.q → half, the dW kernels |

The trainer (examples/int_trainer.tern, with `TERN_DEVICE=gpu` / `auto`) uses `ibitlinear_res` for
o and down, `ibitlinear_glu` for gate / up, and `ibitlinear_bwd` for every BitLinear backward (then
`trit_update` on dW; with `--err-dw 1` dx only, then `iqerr3` + `trit_update_fused`). The dx of
q, k, v (and of gate, up) are summed through `prev` as each is computed, in the old `addc` order.
With `TERN_DEVICE=cpu` it runs the unfused ops as before.

**Exactness.** Every element is the same integer formula as on the CPU:
- the PRNG draws are the CPU's counter-based ones, lowbias32((uint32)(t·n + i) + key), with the keys
  prng_key(seed, ctr + 1) (iqerr8) and prng_key(seed, ctr) (iqerr8w) computed on the host: per
  element, so the order of the threads is irrelevant;
- stochastic rounding needs q0 = floor(127 |x| / m) and the remainder; since |x| ≤ m, q0 ≤ 127, so a
  float estimate corrected by whole steps in int64 is the exact floor (no 64-bit division on the
  GPU); the test r·m < rem·2^32 is int64 (< 2^62) as on the CPU;
- iqerr8w's scale is max |rshr(u, k)| over all u = e·a_t after a global shift k. |rshr(u, k)| is
  monotone in |u| for each sign, and with a_t ≥ 0 the per-sign maxima of u are a_t times those of
  e, so per-token maxima (reduction one) and a global max (reduction two) give k and the scale
  without a pass over the shifted values;
- saturations are counted per thread and added atomically: the same total;
- range errors: the kernels flag |e| ≥ 2^31 (iqerr8), |acc| ≥ 2^22 (ierr_rescale), h.q outside int8
  (outer_acc8), and in the forward int8 / |acc| ≥ 2^19; the host raises the CPU's message for the
  first in the CPU's order. Argument errors (weight scale ≥ 2^24, units outside [0, 2^31), lengths,
  imul shift outside 0..62) take the unfused composition, which raises them as before.

**Evidence.** tests/test_gpu_training.py: `tests/gpu_fused.tern` (each fused builtin against its
unfused composition, residual adds at ±(2^31 − 1), errors at ±(2^31 − 1), zero rows, single values,
large scales making the dx rescale and the dx sum saturate, seeds above 2^32, imul shifts 0 / 6 / 13)
on 6 awkward shapes (T = 5 … 515, widths 40 … 1056) with `gpu` == `auto` == `cpu` == `gpu` with
`TERN_METAL_FUSE=0` == the interpreter, saturation counts equal, the Metal log showing the fused
kernels ran; the range errors (9 cases, including two errors at once) equal to the CPU's; the 3-step
micro trainings (int8 and ternary dW errors) with `gpu`, `auto`, `gpu` + `TERN_METAL_FUSE=0`, `cpu`
and the interpreter with `TERN_DEVICE=gpu` (the Python fused builtins) all identical to
tern/intref_trainstep.py (log, 71/71 model and 28/28 trit-state arrays), with no unfused product left
in the gpu run's log. `uv run python -m phase2.check_train_int exact --devices gpu,auto` (and
`--err-dw 1`): bit-exact. Smoke, 40 steps: the binary before this change (`auto`) == fused `auto` == `gpu` == `cpu`
(log, 71/71, 28/28). 91M, 3 steps: the same four runs identical (log, 391/391 model and 168/168
trit-state arrays).

**Speed** (load average 9–14; old = the unfused trainer path with the same runtime: the tern GPU
quantizers / err_rescale from 2^20 elements, the C builtins below; `auto`).

Per call (examples/bench_fused.tern, T = 4096, first layer, old and new alternated, median of 9 / 15
calls, µs, two runs):

| op | 91M (D 768, F 2048): old → new | smoke (D 128, F 352): old → new |
|---|---|---|
| residual add after o | 4765 / 4296 → 1851 / 1750 | CPU both (2^26 < 2^27): 507 → 565 |
| gate, up, SwiGLU product | 18928 / 17901 → 5029 / 5020 | 2835 / 2614 → 940 / 591 |
| backward q (iqerr8, matvec_t, ierr_rescale, iqerr8w, outer_acc8) | 9047 / 9079 → 2371 / 2365 | 3290 / 3173 → 378 / 399 |
| backward gate | 17324 / 17388 → 5676 / 5691 | 3464 / 3664 → 631 / 654 |
| backward down | 13839 / 14161 → 5100 / 5230 | 4381 / 4046 → 516 / 557 |

Training steps (`phase2.check_train_int train`, 16 × 256, `auto`, main's binary vs this one,
alternated back to back; logs identical):

| preset | main s/step | fused s/step | load |
|---|---|---|---|
| smoke (40 steps) | 0.158, 0.146, 0.157, 0.147, 0.146 (`TERN_METAL_FUSE=0`: 0.147, 0.210, 0.149, 0.147, 0.146) | 0.105, 0.104, 0.114, 0.105, 0.105 | 9–14 |
| 91M (3 steps incl. step 1's statistics pass) | 7.16, 8.54, 9.09 | 5.70, 3.67, 6.28 | 6–10 |

Smoke: 146 → 105 ms per step (1.4x; ≈ 28,000 → 39,000 tokens/s; MLX: ~15.5 ms). 91M: medians 8.5 →
5.7 s per step (1.5x), noisy. Before the matrix-unit kernels and the heap windows the smoke step
was ~0.29 s here.

**What still forces a round trip** (per BitLinear the product's inputs are still converted from int64
tern arrays and its outputs written back as int64; the CPU then works on them):
- RMSNorm forward (`inorm_seq`: the activation quantization of every BitLinear input) after the
  residual adds and the SwiGLU product, and `inorm_bwd` after every dx: per-row reductions on the CPU
  (`inorm_bwd` single-threaded: the largest CPU item at 91M, ~23 % of the main thread);
- RoPE on q and k (`irope_seq`, `irope_bwd`), attention between them (its own fused kernels);
- the trit update on dW (`trit_update`: its sum-of-squares pass and the update, multicore NEON) —
  dW comes back as int64;
- the scale gradients `idot(dy, y)` (single-threaded saturating sums: ~13 % at 91M), `isilu` of the
  tape's gate recomputed in the backward and `isilu_bwd` / `imul_bwd`, `iaddc` of the residual
  gradients;
- a command buffer per call: ~0.2–0.4 ms from commit to the GPU start even back to back, more under
  load (TERN_METAL_LOG prints it as "to start").
All of these now run in the step's GPU batch (below).

## Batches

`gpu_batch_begin()` … `gpu_batch_end()` (tern/rt_gpu_batch.m; LANGUAGE.md §19) queue the trainer's
builtins into shared command buffers. examples/int_trainer.tern wraps each step's forward and backward
(and each evaluation's forward) in one batch with `TERN_DEVICE=gpu` / `auto`; the CPU waits once per
step, before the parameter rule, where it needs the gradients (and to print the loss).

**What is queued.** Every builtin of the step: `inorm_seq`, `ibitlinear_seq`, `ibitlinear_res`,
`ibitlinear_glu`, `irope_seq`, `iattend_seq`, `iadd`, `isilu`, `imul`, `ihead_loss`, `ihead_bwd`,
`inorm_bwd`, `ibitlinear_bwd`, `imul_bwd`, `isilu_bwd`, `iaddc`, `iattn_bwd`, `irope_bwd`, `matvec_t`,
`outer_acc8`, and two new builtins that write their results into arrays instead of returning ints:
`idot_into(dst, k, a, b, shift)` (the scale gradients' dots: dst[k] = idot(a, b, shift)) and
`trit_update_into(W, S, G, eta, gamma, cnt, k)` (the trit update, its flips added to cnt[k]); the
trainer sums them after the batch. Inside a batch they always use the GPU (no per-call overhead to
amortize); the parameter rule, `iembed_bwd` and the data loading stay on the CPU (multicore).
A smoke step is ~100 queued ops (a 91M step ~580, in chunks: see below).

**How.** Each queued builtin checks its arguments' shapes on the CPU as before, allocates its results,
opens an op (a status slot of 8 words and the return addresses of its call site) and encodes its
kernels into the batch's command buffer: one compute encoder (concurrent dispatch, a buffer barrier
before every dispatch, so every kernel sees all earlier writes); every 8 ops the command buffer is
committed without waiting, so the GPU starts while the CPU encodes the rest. The batch waits only
when the CPU needs a value: `gpu_batch_end`, any other builtin of the trainer runtimes (`isat_count`,
`idot`, `param_update`, `iembed_bwd`, `train_stats`, …), a `gpu parallel for`, an error, a full status
table (4096 ops) or 1 GB of queued results (`TERN_GPU_BATCH_MB`: every object a queued kernel uses
stays alive until the wait, through `rt_gc_extra_roots`, and a 91M step would otherwise hold all its
temporaries: the GPU ran out of memory with one command buffer for the whole step, and with chunks
but no cap the step took 3 s instead of 1.8 s). The program must not read or write the elements of
a queued result before `gpu_batch_end` (compiled code reads memory directly).

**Errors.** The kernels set flag bits in their op's slot where the CPU builtin raises (int8
activations, accumulators, rescale multipliers, units, dlogits, errors beyond int32, idot values
beyond ±2^31, gradients beyond int32, q/k/v beyond int16, the head's units); range checks that the
CPU does before the product (multipliers, units, q) are separate `check_range` kernels in the same
op. At the wait, the first op in program order with an error bit raises the CPU's message for its
first bit in the CPU's order of checks, at that op's position (`rt_error_traced`): the CPU's error,
in the CPU's order. Any other runtime error first waits for the batch (`rt_error_hook` in tern/rt.c),
so an earlier queued op's error wins, also over a later CPU check in the same builtin (e.g. a
trit update's out-of-range gradient before its eta check). Output printed between the failing op and
the wait stays printed. Cases where a GPU kernel would need a CPU fallback after the fact are decided
before queuing: `iattn_bwd` is queued only when q, k, v are int16 and dO int32, by the bound of the
queued op that wrote them (RoPE: 16 bits, BitLinear: its bits, norms' gradients: 32) or by a CPU check
of the others; `ihead_bwd`'s int64 products for terms too wide for the float split are queued after
the split kernels and skip themselves unless those flagged a wide term (`gemm_s*_g` in
tern/metal/igemm.metal); the trit update's first step (which needs that step's sum of squares for its
normalizer) and a state with a queued update run the CPU path after a wait. Saturation counts are
summed per op and added to `isat_count`'s counter at the wait; the trit update's flips and running mean
square are applied at the wait, in order.

**Exactness.** The new kernels compute the CPU's integer formulas element by element: the norms'
per-row maxima and sums (int64, wrapping like the CPU's) by simdgroup shuffles, the row scalars
(isqrt from a float estimate refined by integer Newton steps from above, which ends at the exact floor;
divisions once per row; a zero divisor gives 0 like arm64's `sdiv`) by every lane alike; shift counts
modulo 64 like arm64; the norm backward's gain gradient as per-row terms summed by column in int64;
idot and the trit update's sum of squares as two 64-bit limbs per partial sum, reduced in two kernels,
clamped to ±2^62 for idot; the trit update with the same K, S, key and decay as the CPU (computed on
the host from the state, which does not depend on this step's statistics after step 1), one thread per
(row, index byte), so no two threads write one byte.

**Evidence** (tests/test_gpu_training.py):
- `tests/gpu_batch.tern`: every batch-aware builtin queued in one batch (a forward and backward like the
  trainer's on one layer, plus `matvec_t`, `outer_acc8`, three trit updates, idot sums beyond 2^62),
  checksums of every result `gpu` == `auto` == `cpu` (no batch) == the interpreter, on 5 shapes (T = 5,
  33, 70, 77, 130; widths 40 … 1056; ffn 52 … 176; vocab 40 … 131; head dims 10, 16, 20, 132: the last
  takes the CPU attention inside the batch), mode 1 with residuals at ±(2^31 − 1), errors at
  ±(2^31 − 1), zero rows, an attention gradient from outside the batch (saturation counts compared);
  also under `TERN_GC_STRESS=1`; the Metal log shows ≥ 25 ops in one batch.
- 11 range-error programs: each queued op's error (multiplier, idot values, gradient beyond int32 —
  also before a later eta error of the same call —, head units, dlogits, q/k/v int16, int8
  activations, errors beyond int32) is the CPU's message at the same line:column, before the iaddc
  length error that follows it, for `cpu`, `gpu`, `auto` and the interpreter.
- The 3-step micro trainings (int8 and ternary dW errors) with `gpu` / `auto` / `gpu` +
  `TERN_METAL_FUSE=0`, each with and without batches, `cpu` and the interpreter: identical to
  tern/intref_trainstep.py (log, 71/71 model and 28/28 trit-state arrays); the batched gpu run logs no
  op of the step on its own.
- `uv run python -m phase2.check_train_int exact --devices cpu,gpu,auto`: bit-exact. Smoke (16 × 256,
  5 steps) and 91M (16 × 256, 3 steps): `auto` and `gpu` identical to `cpu` (log; 71/71 and 391/391
  model arrays; 28/28 and 168/168 trit-state arrays).

**Speed** (Apple M4 Pro, 24 GB, shared with other agents; ms per step from the trainer's `train_ns`,
`auto`, 20 steps for smoke and 3 for 91M including step 1's statistics pass; main = main's binary with
the fused epilogues, alternated back to back; MLX = `phase2.train_fused --acc trit2 --preset smoke
--bench 30` at the same batch size, in the same rounds; medians, runs in brackets):

| | main | batched | MLX | load average |
|---|---|---|---|---|
| smoke 8 × 128 | 44.6 [44.6, 41.4, 66.2] | 22.4 [20.8, 22.4, 30.5] | — | 9 |
| smoke 16 × 256 | 110.7 [140.8, 110.7, 108.7] | 61.2 [69.9, 61.1, 61.2] | — | 10–11 |
| smoke 8 × 128, second session | 49.0 [50.5, 49.0, 44.3] | 35.6 [35.6, 36.0, 30.0] | 13.7 [13.7, 13.7, 10.5] | 4.4 |
| smoke 16 × 256, second session | 127.4 [127.4, 135.6, 110.3] | 80.9 [80.9, 103.4, 74.1] | 26.2 [26.2, 14.0, 30.0] | 5 |
| 91M 16 × 256 (s/step) | 6.28 [10.09, 5.88, 6.28] | 3.97 [4.52, 3.97, 3.18] | — | 5–8 |

Run alone (no other job of mine), 91M: main 6.1 s/step with 13.1 GB maximum resident size, batched 3.5
s/step with 2.5 GB (an earlier quiet run: 1.8 s/step). The machine has 24 GB, so the 91M timings swing
with memory pressure.

Where the batched smoke step goes (16 × 256; `TERN_GPU_BATCH_PROF=1`, GPU ms per step): `ihead_bwd` 21,
`iattn_bwd` 9.4, `ihead_loss` 6.3, `ibitlinear_bwd` (7 calls per layer) 4.5, `iattend_seq` 3.3,
`inorm_bwd` 2.9, `inorm_seq` 1.7, idots 0.85, the rest < 1 each: ~53 ms of GPU work, the CPU
(parameter rule, data, encoding) ~5–8 ms, mostly overlapped. At 8 × 128: 13.4 ms of GPU work. So the
step is now bound by the GPU kernels, above all the head's backward (two 4096 × 8192 × 128 products in
three 13-bit pieces with int64 flushes every 16 terms) and the attention backward; MLX does the same
products in float32. A variant of the head backward with half digits and flushes every 128 terms was
slower (its loads, which convert every dlogit, dominate), so it was dropped.

## Kernels written in tern

The trainer's GPU kernels are written in tern as `gpu kernel`s (docs/LANGUAGE.md §32), in `tern/gpu/*.tern`,
compiled ahead of time by `uv run python -m tern.gpuk_msl` into `tern/metal/*_tern.metal` (checked in; a
test fails when one is stale). They keep the hand-written kernels' names and bindings (each run of scalar
parameters is the host's params struct), so rt_gpu_batch.m and rt_metal.m (and the `tgpu_*` entry points
that call them) only choose which library to load. `TERN_GPU_KERNELS=metal` loads the hand-written
originals (kept for A/B timing), `TERN_GPU_KERNELS=tern` the tern ones everywhere; the default is tern
except the head (below: its backward is still ~10% slower).

| hand-written | tern source | kernels | constructs used |
|---|---|---|---|
| iops.metal | iops.tern | `check_range`, `ew` (iadd, iaddc, imul, isilu, isilu_bwd, imul_bwd, rshr), `rope`, `norm_fwd`, `norm_bwd`, `colsum_part`, `colsum`, `dot_part`, `dot_final`, `tu_part`, `tu_final`, `tu_update` | int64 wrapping arithmetic, `bit_shl` / `bit_shr` (arm64 shift semantics), one simdgroup per row with 64-bit `simd_max` / `simd_sum`, `quot`, 128-bit sums as two limbs in a `barrier()` tree, saturation counts by `simd_sum` + one `atomic_add` per simdgroup, uint8 / int8 buffers |
| imma.metal | imma.tern | `mma_to_half`, `mma_trits`, `mma_i64`, `mma_i64_km`, `mma_part_km`, `mma_sum`, `mma_rs`, `mma_rs_res`, `mma_rs_glu`, `mma_er`, `qe_rows`, `qe_global`, `qe_quant` | `shared` tiles, `mats` of 8 × 8 matrices, `mat_load` / `mat_load_t` / `mat_mma`, the flush (`int32(mat_elem(c, e))` into a `local` array), the lane layout (`mat_row()`, `mat_col()`); one gpu fn holds the main loop of all GEMM variants |
| ihead.metal | ihead.tern | `head_logits_i32`, `head_logits_i64`, `head_loss`, `head_bwd_b8`, `head_bwd_b64`, `head_sum` | matrices spilled through threadgroup memory under `simdgroup_barrier()`, `mulhi` (the 32-bit iexp, 64-bit products from 32-bit pieces), exact division from a float estimate |
| iattn.metal | iattn.tern | `attn_fwd_64/128`, `attn_rows_64/128`, `attn_cols_64/128` | padded int16 / int32 tiles, threadgroup atomics (saturation counts, the wide-product switch), widening products by `mulhi`; one kernel per head-dim bound sharing gpu fns |
| tmm.metal | tmm.tern | `tmm_8_8`, `tmm_8_64`, `tmm_64_8`, `tmm_64_64`, `tmm_sum` | int64 operands split into exact float pieces per slice, batch strides, K split |
| igemm.metal | igemm.tern | `gemm_i8`, `gemm_i8_b8`, `gemm_s_b8`, `gemm_s`, `gemm_s_b8_g`, `gemm_s_g` | plain tiled int32 / int64 GEMM; guarded variants |

**Exactness evidence.**
- Interpreter == Metal == a reference: every kernel launched directly on awkward shapes and extremes, in
  the interpreter (the reference semantics, which also reports races, divergent barriers, inactive lanes
  and matrix sums that could leave the exact range) and compiled, against the CPU builtins or tensor
  ops: tests/test_gpu_iops.py (norms with the column sums, RoPE, every `ew` op, idot, range checks,
  saturation counts; values ±(2^31 − 1), ±2^40, zero rows; shifts 0 … 70), tests/test_gpu_imma.py (the
  BitLinear forward with flushes every 1, 2, 4096 slices, dx and its error rescale, dW whole and split, the
  fused epilogues, the quantizers), tests/test_gpu_ihead.py (logits, dlogits, row statistics, the backward
  products whole and split, range flags), tests/test_gpu_iattn.py (forward and backward against
  iattend_seq / iattn_bwd, odd head dims, both tile sizes, saturations), tests/test_gpu_tmm.py (every dtype
  pair, strided operands, a broadcast batch axis, a K split, int64 values up to 2^62 with wrapping sums),
  tests/test_gpu_igemm.py.
- Through the runtime, tern == hand-written == CPU: tests/test_gpu_training.py runs every routed product,
  the fused epilogues, the GPU batches and their range-error programs, the attention and head tests and
  the 3-step micro trainings; the mma / batch / attention / head tests and tests/test_tensor_gpu.py also
  with the other kernel set (`TERN_GPU_KERNELS=metal` / `tern`).
- The flush rule as a spec: with operands of 2047 the float accumulators pass 2^24 after 8196 terms.
  mma_rs with one flush per 300 slices is an error in the interpreter ("the float accumulator could leave
  the exact range"), and on the hardware it really gives 19652604 for the exact 19651200; with a flush
  every 100 slices both give the exact sums (tests/test_gpu_imma.py test_flush_rule).
- Trainers: `phase2.check_train_int exact --devices cpu,gpu,auto` (also `--err-dw 1` and `--prog
  tensor`), with the default kernels and with `TERN_GPU_KERNELS=tern`: bit-exact. Smoke (16 × 256, 60
  steps, `auto`) and 91M (16 × 256, 3 steps): tern kernels == hand-written (log, 71/71 and 391/391 model
  arrays, trit states).

**Speed** (GPU time per op, µs, `examples/bench_iops.tern`, every op in its own command buffer under
`TERN_GPU_BATCH_PROF=1`; tern and hand-written alternated, medians of 6 runs; the GPU shared with other
agents' jobs, so differences under ~5% are noise; 91M shapes: D 768, F 2048, T 4096):

| op (kernels) | tern | hand-written | ratio |
|---|---|---|---|
| iadd + imul / iaddc (`ew`) | 669 / 409 | 664 / 376 | 1.01 / 1.09 |
| inorm_seq / inorm_bwd (`norm_fwd`; `norm_bwd`, `colsum_*`) | 484 / 944 | 415 / 915 | 1.17 (fastest runs 392 / 384) / 1.03 |
| irope_seq / irope_bwd (`rope`) | 324 / 324 | 323 / 323 | 1.00 |
| isilu / isilu_bwd / imul_bwd (`ew`) | 858 / 971 / 1301 | 858 / 963 / 1309 | 1.00 / 1.01 / 0.99 |
| idot_into, trit_update_into | 257, 140 | 254, 135 | 1.01, 1.03 |
| ibitlinear_seq (`mma_to_half`, `mma_trits`, `mma_rs`) | 2235 | 2248 | 0.99 |
| ibitlinear_res, ibitlinear_glu | 1000, 4361 | 1004, 4485 | 1.00, 0.97 |
| ibitlinear_bwd (`qe_*`, `mma_er`, dW) / matvec_t (`mma_i64`) | 5738 / 2475 | 5672 / 2462 | 1.01 / 1.01 |
| iattend_seq / iattn_bwd (smoke shapes; 12 runs, fastest) | 3161 / 4914 | 3221 / 5081 | 0.98 / 0.97 |
| ihead_loss / ihead_bwd (smoke shapes; 10 runs, fastest) | 3620 / 12437 | 3401 / 11216 | 1.06 / 1.11 |

Training, smoke 16 × 256, `auto`, 60 steps, alternated: with iops / imma in tern 60.2 ms/step against 59.3
(4 runs each, medians); with the default set (all but the head) the fastest runs were 107.5 against
100.7 ms/step on a busier GPU (6 runs, medians 121.5 / 107.8: too noisy to separate a few percent).

Getting there took two changes to the tern code that the Metal compiler does not do by itself: hoisting a
uniform branch out of the attention's innermost loops (as the hand-written kernel does; 1.16 → parity)
and `_Pragma("unroll")` on loops with constant trip counts (emitted by gpuk_msl.py). The head backward's
remaining gap is not explained yet (same tiles, loads and spills as the hand-written kernel); it stays
opt-in until it is.

**What remains hand-written:**
- `tern/metal/matmul.metal` (`mm_*`, `transpose_idx`): the table-lookup BitLinear kernels behind
  `TERN_METAL_MMA=0` (the older path, kept for A/B). Expressible today (uint8 buffers, int16 tables in
  threadgroup memory), but its 9 instances differ in 4 compile-time tile parameters that size the
  threadgroup arrays: without generics (compile-time constant parameters of gpu fns and array sizes) that
  is 9 copies of the kernel's declarations. Not ported, since nothing runs it by default.
- The kernels generated at compile / run time: `gpu parallel for` bodies (tern/msl.py, 40-trit ints) and
  fused tensor expressions (rt_gpu_lang.m, from a fused op program). They are code generators already;
  they could emit gpu kernels (and run in the simulation) instead of Metal text, sharing one backend.
- What the language would still need for nicer ports: generics over buffer element types and
  compile-time constants (tmm's 4 dtype pairs, iattn's two tile sizes, matmul's 9 configurations are
  separate kernels sharing gpu fns today), vector loads (`short2`, `uint4`: the tiles are copied element
  by element; the Metal compiler merges most of them), and struct / array-valued scalar parameters
  (tmm's `bshape[4]` are 4 scalars).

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

**Keeping data on the GPU is not needed**: memory is unified, and every array was already read
and written in place (no copies, no round trips). What a call did pay was *mapping*: a fresh
`newBufferWithBytesNoCopy` buffer per call and operand costs ~25 µs per MB at its first use (a
standalone test: 64 MB in + 64 MB out, 3-7 ms per call with fresh buffers vs ~1 ms with one
persistent buffer, same 0.6 ms of GPU time). The runtimes now map the collector's heap in
persistent 512 MB windows (tern/rt_metal.m `heap_view`, shared with tern/rt_gpu_lang.m), so only
memory outside the heap (model weights, mmap'd files) is mapped per call. Waits poll the command
buffer for up to `TERN_GPU_SPIN_US` (20 ms) before blocking, since a blocked thread wakes late
when every core is busy.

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

- The trit update and the norms run on the GPU only inside batches (tern/metal/iops.metal); outside
  a batch they stay C. The parameter rule (u128 normalizers, one per embedding row) stays on the CPU,
  now multicore (~2 ms at smoke).
- The tensor trainer (examples/train_int_tensor.tern) is not batched: its tensor ops are not
  batch-aware (its GPU entry points sync a batch first).
- Speed is now bound by the GPU kernels of the head backward and the attention backward (Batches).
- tern GPU loops cannot be grouped into one submission, and every result is a fresh zero-filled
  array; a loop writing two outputs, or reusing a buffer, would help the elementwise ops.
- Timings were taken on a heavily shared machine; rerun `examples/bench_gpu_ops.tern` and
  `TERN_DEVICE=cpu|auto ./train_int` on an idle one before tuning the thresholds further.
