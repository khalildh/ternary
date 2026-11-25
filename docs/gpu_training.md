# The float-free trainer on the Apple GPU

The integer trainer (`examples/train_int_tensor.tern`, the trainer itself `examples/int_tensor_trainer.tern`;
docs/integer_trainer.md) can use the GPU with **bit-identical** results: every value is an integer and every
GPU kernel computes the same integer formula as the CPU, so the order of summation cannot change a bit
(integer addition is associative; int32 / int64 sums wrap modulo 2^32 / 2^64 on both sides). Switch:

```sh
TERN_DEVICE=auto ./train_int_tensor ...   # what is measured to win goes to the GPU (recommended)
TERN_DEVICE=gpu  ./train_int_tensor ...   # every GPU entry point on the GPU, any size (tests)
TERN_DEVICE=cpu  ./train_int_tensor ...   # default: CPU only (the tensor ops, multicore)
```

The forward, loss and backward are tensor ops (`examples/int_tensor.tern`); where a GPU kernel does an op, the op
first tries its tensor-typed entry point (`tgpu_*`, `tern/rt_tensor_gpu.c`; `tern/tgpu.py` in the interpreter;
LANGUAGE.md §19), which returns the result or "not done" (0 rows), and then the tensor ops compute the same
integers. With `gpu` / `auto` each step's forward and backward (and each evaluation's forward) is one **GPU
batch** (below): the entry points queue their kernels and the CPU waits once per step.

`TERN_GPU_BATCH=0` runs the entry points one by one instead of in batches (same bits; `auto` then routes each by
size). `TERN_METAL_MMA=0` runs the BitLinear products on the older integer kernels (`mm_*`, `gemm_i8`) instead of
the matrix units (same bits; for A/B timing). `TERN_METAL_MMA_SPLIT=n` caps outer_acc8's split of the tokens over
threadgroups (tests use 1). `TERN_METAL_FUSE=0` makes the fused BitLinear entries "not done" (the tensor ops run
instead): same bits, for A/B timing. `TERN_TGPU_SKIP=k` (tests) makes every k-th entry call "not done", so the
tensor-op fallbacks run in the middle of a GPU run and of a batch.

`TERN_GPU_BATCH_PROF=1` runs every queued op in its own command buffer and prints the GPU time per entry point at
exit (`=2`: per gpu kernel and grid; `=3`: per gpu kernel, grid and the source lines of the three innermost tern
call sites, e.g. `immh[100x64x1]@1094<1244<1304`). The same variable and the same keys work on the CUDA path, for
gpu kernels, where a pair of CUDA events brackets each launch instead (docs/cuda.md "Host runtime"); `TERN_GPU_BATCH_WHY=1` prints each batch wait with its tern call
site, the ops queued and the MB of results; `TERN_GPU_BATCH_MB` (1024) caps the results queued before a batch waits;
`TERN_GPU_BATCH_FIRST` (2) / `TERN_GPU_BATCH_CHUNK` (8): ops in a batch's first / later command buffers.

`TERN_GPU_KERNELS=metal` uses the hand-written Metal kernels (tern/metal/*.metal) instead of the same
kernels written in tern (tern/gpu/*.tern; below, "Kernels written in tern"), `TERN_GPU_KERNELS=tern` the
tern ones everywhere (the default: all but the head's): same bits, for A/B timing.

`TERN_METAL_LOG=1` prints one line per GPU product or batch (wall, encode and GPU time; for a batch the CPU's
encoding time, the wait, and the GPU's busy time and span); `TERN_GPU_LOG=1` one per tern `gpu parallel for`.
`TERN_PARALLEL=cpu` runs the tern GPU loops on the CPU cores instead (same bits).

## What runs where

| op (per step) | entry point | on the GPU as | `auto` (op by op) uses the GPU from |
|---|---|---|---|
| q / k / v / gate / up forward | `tgpu_bitlinear` | `mma_rs`: trits × int8 on the 8 × 8 simdgroup matrix units (half inputs, float sums flushed into int32 before 2^24), the rescale + saturation in the kernel (tern/gpu/imma.tern) | 2^27 multiply-adds |
| o / down forward + residual add | `tgpu_bitlinear_res` | `mma_rs_res`: `mma_rs` with sat32(x + y) in the epilogue | 2^27 |
| gate, up and the SwiGLU product | `tgpu_bitlinear_glu` | h converted once; `mma_rs` (gate), then `mma_rs_glu` (up; the SiLU table gathered and the product formed in the epilogue), one command buffer | 2^27 |
| BitLinear backward (error quantizers, dx with its rescale and the dx sums, the int8 dW) | `tgpu_bitlinear_bwd` | `qe_rows` / `qe_global` / `qe_quant` (both quantizers, the CPU's PRNG draws, straight into the half operands), `mma_er` (dx with its rescale, saturation counts and the sum), the dW kernels (`mma_i64_km` / `mma_part_km` + `mma_sum`: int32 sums wrapping like SDOT, flushed every 1024 tokens), one command buffer (see "Fused epilogues") | 2^24 |
| attention forward | `tgpu_attend` | fused tiled kernel: 16 × 16 tiles in threadgroup memory, causal tiles skipped, three passes (row max, row sum, outputs), no T × T array (tern/gpu/iattn.tern); head dims ≤ 128 | 2^22 causal q·k multiply-adds |
| attention backward | `tgpu_attn_bwd` | two fused kernels in one command buffer (dQ per query tile; dK, dV per key tile), probabilities recomputed | 2^20 |
| head + loss + dlogits | `tgpu_head_loss` | `head_logits_i32` (int8 GEMM on the simdgroup float matrices, exact integer partial sums < 2^24) into a GPU-only scratch, then `head_loss` (one threadgroup per row: max, sum, loss, dlogits), one command buffer (tern/metal/ihead.metal; tern/gpu/ihead.tern with TERN_GPU_KERNELS=tern) | 2^26 |
| head backward (dh and dE) | `tgpu_head_bwd` | `head_bwd_b8` + `head_bwd_b64`: the scaled terms in three 13-bit pieces on the simdgroup float matrices, int64 sums per slice of 16, K split over threadgroups; terms ≥ 2^38: `gemm_s_b8` + `gemm_s` (int64) | 2^26 |
| RMSNorm forward + int8 quantization; its backward | `tgpu_norm`, `tgpu_norm_bwd` | tern/gpu/iops.tern `norm_fwd` / `norm_bwd` (one simdgroup per row), `colsum_part` / `colsum` (the gains' gradient) | in a batch only |
| RoPE, its backward; saturating adds; the SwiGLU backward; int32 narrowing | `tgpu_rope`, `tgpu_rope_bwd`, `tgpu_addc`, `tgpu_glu_bwd`, `tgpu_sat32` | iops.tern `rope`, `ew` (`EW_ADDC`, `EW_SILU`, `EW_MUL_BWD`, `EW_SILU_BWD`) | in a batch only |
| the scale gradients' dots | `tgpu_idot`, `tgpu_idot16` | `dot_part` / `dot_final`: two 64-bit limbs per partial sum, clamped to ±2^62 | in a batch only |
| the trit update (steps ≥ 2) | `tgpu_trit_update` (examples/trit_update.tern `queue` / `finish`) | `tu_part` / `tu_final` (the exact 128-bit sum of squares), `tu_update` (one thread per (row, index byte) of the ptrit storage; row-major int8 accumulators) | in a batch only |
| the parameter rule (examples/int_params.tern), `scatter_add` of the embedding gradient, the data | — | CPU (tensor ops, multicore) | — |

The kernels are written in tern (tern/gpu/imma.tern, iattn.tern, igemm.tern, tmm.tern, iops.tern, compiled to
tern/metal/*_tern.metal: "Kernels written in tern"), except the head's, hand-written until its tern version
matches (`TERN_GPU_KERNELS=tern` / `metal` picks one set everywhere: same bits).

The entry points route like the builtins they replaced (`rt_gpu_route` with the measured break-even sizes) when
called one by one; inside a batch they always queue. Their argument checks are on the CPU; values a kernel
can't take make the call "not done" when op by op (the tensor ops then compute them) and are an error at a
batch's end ("Batches"). The int8 BitLinear inputs are widened to the int64 the kernels read once per norm
(`Norm.q64`); in a batch the norm kernel writes them as int64 directly. Tensor data lives in the collector's
heap, which the Metal runtime maps once, so nothing is copied for the GPU besides those widenings.

## Bit-exactness evidence

- `tests/gpu_tensor_ops.tern` (tests/test_gpu_training.py): a forward and backward of one layer like the
  trainer's step (norms, every BitLinear with its epilogues and its backward with the dx sums, RoPE, attention,
  the SwiGLU backward, adds, idots, head + loss, head backward) plus attention on given inputs, through
  examples/int_tensor.tern: `cpu` (the tensor ops) == `gpu` op by op == `gpu` in one batch == `auto` (batched and
  op by op) == `gpu` with every 3rd entry call left to the tensor ops == the interpreter (tensor ops; and
  tern/tgpu.py, the specs) on 11 shapes (T = 5 … 130, widths 24 … 1056, ffn 52 … 176, head dims 10 … 132: none a
  multiple of the kernels' tiles), with edge values: residuals at ±(2^31 − 1), int16 extremes for q / k / v,
  gradients near ±2^31 (saturations counted alike), every q·k pair product 2^30, targets 0 and V − 1, logits
  saturated at int32 and the head backward's int64 fallback (embedding scales × 2^18), terms near 2^37 (× 2^7),
  head dot products beyond 2^24 (D = 1056); the Metal log shows the kernels ran and the batch held the step.
  `test_batch_range_flags`: a rescale multiplier beyond 2^44 is computed by the tensor ops op by op and is an
  error at the batch's end; an accumulator bound the kernels can't take (127 · 4160 ≥ 2^19) is decided before
  queuing.
- The matrix-unit products (tests/gpu_mma.tern; tern/metal/imma.metal): the BitLinear forward
  (`tgpu_bitlinear`, `tgpu_bitlinear_res`), `matvec_t`, `outer_acc8`, `matmul`, `matmul_t` with `gpu` == `cpu` ==
  `gpu` with the older kernels (`TERN_METAL_MMA=0`) == the interpreter on T = 7 … 515, widths 40 … 1056, ffn
  52 … 333 (none a multiple of the 64 × 64 tiles or 32-term K slices); extremes (rows of ±127 / −128, the
  rescale saturating); long sums: `matvec_t` over 140000 rows (> 131072 = 2^24 / 128 terms per float
  accumulator) and `outer_acc8` over 1100 and 140000 tokens (> 1024 = 2^24 / 2^14 per flush; at 140000 tokens
  the int32 sums wrap, checked against the wrapped closed forms), with and without the K split. Disabling either
  flush (made 100x longer) fails these tests. On hardware, all 65536 int8 × int8 products through
  `simdgroup_half8x8` → float are exact, so half inputs are used.
- The tern GPU loops of examples/int_gpu.tern == the tensor ops (examples/bench_gpu_ops.tern on 4 shapes, on the
  GPU and with `TERN_PARALLEL=cpu`); the bit builtins on edge values (±INT_MAX, ±2^62, the 2^31 boundary of the
  multiply fast path, shifts 0..63) interpreter == CPU == GPU.
- 3-step micro-model trainings (int8 and ternary dW errors) with `gpu` / `auto` (batched and op by op), `gpu` with
  `TERN_METAL_FUSE=0`, `cpu` and the interpreter with `TERN_DEVICE=gpu`: log (losses, flips, saturations,
  changes, evals), all 71 model arrays and all 28 trit-state arrays identical to tern/intref_trainstep.py; the
  batched run logs no entry point on its own (tests/test_gpu_training.py, tests/test_train_int_tensor.py).
- `uv run python -m phase2.check_train_int exact --devices cpu,gpu,auto` (and `--err-dw 1`, `--steps 5`):
  bit-exact. Smoke (16 × 256) and 91M (16 × 256, 3 steps): `auto` and `gpu` identical to `cpu`, and (while it
  existed) to the builtin trainer (log; 71/71 and 391/391 model arrays; 28/28 and 168/168 trit-state arrays).

## Speed

The measurements in this section, "Fused epilogues" and the first part of "Batches" were taken with the earlier
builtin trainer (examples/int_trainer.tern, deleted) and its per-builtin benchmarks (examples/bench_gpu_attn,
bench_head_loss, bench_mma, bench_fused.tern, replaced by examples/bench_tgpu.tern, which times the same kernels
through the `tgpu_*` entries): the kernels and their speed are the same; the builtin names are those of the time.
The tensor trainer's own numbers: "Batches", at the end.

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
command buffer: no round trip of the product's result, no separate CPU pass or tern GPU loop. Now the
entry points `tgpu_bitlinear_res`, `tgpu_bitlinear_glu` and `tgpu_bitlinear_bwd` (their tensor-op
definitions: examples/int_tensor.tern `residual`, `glu`, `lin_bwd` + the dx sums; tern/tgpu.py computes
them from the specs); first written as three builtins, defined as the unfused builtins in order:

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

`gpu_batch_begin()` … `gpu_batch_end()` (tern/rt_gpu_batch.m; LANGUAGE.md §19) queue GPU work into shared
command buffers. The trainer (examples/int_tensor_trainer.tern `grads`) wraps each step's forward and backward
(and each evaluation's forward) in one batch with `TERN_DEVICE=gpu` / `auto`; the CPU waits once per step, at
`gpu_batch_end`, before the parameter rule, which needs the gradients (and to print the loss).

**What is queued.** Every `tgpu_*` call of the step (the table in "What runs where": the BitLinears and their
backward, the norms, RoPE, attention, adds, the SwiGLU backward, the head, idots, the trit updates of steps ≥ 2)
and, from other code, `matvec_t` and `outer_acc8`, and every `launch` of a tern `gpu kernel` (LANGUAGE.md §32;
the float32 hybrid trainer, examples/hybrid_train.tern, queues its whole step this way). Inside a batch every entry uses the GPU
(no per-call overhead to amortize); the parameter rule, `scatter_add` and the data stay on the CPU (multicore). A
smoke step is ~96 queued ops (a 91M step ~580, in chunks: see below).

**How.** Each queued entry checks its arguments' shapes on the CPU, allocates its results, opens an op (a status
slot of 8 words and the return addresses of its call site) and encodes its kernels into the batch's command
buffer: one compute encoder (concurrent dispatch, a buffer barrier before every dispatch, so every kernel sees
all earlier writes); the first command buffer is committed after 2 ops and then every 8, without waiting, so the
GPU starts while the CPU encodes the rest. The kernels compute in int64; a narrow result (int8 / int16 / int32)
is *pending*: it carries its int64 values (the entries read those), and a tensor op that reads its elements
narrows them on the CPU first, in place when the int64 buffer is private (tern/rt_tensor.c `t_ready`), so the
tape, read only by later kernels, is never converted. The batch waits only when the CPU needs a value:
`gpu_batch_end`, a tensor op that reads an element queued work writes (results and in-place updates, by address
range: `rt_batch_writes`) or that writes elements, another builtin of the trainer runtimes (`isat_count`,
`save_ragged`, …), a `gpu parallel for`, an error, a full status table (4096 ops) or 1 GB of queued results
(`TERN_GPU_BATCH_MB`: everything a queued kernel uses stays alive until the wait, through `rt_gc_extra_roots`;
a 91M step would otherwise hold all its temporaries). Inside a batch the program must not index a queued result
or ints a queued call writes (compiled element access reads memory directly); passing them on, `len` and `shape`
are fine.

**Errors.** The kernels set flag bits in their op's slot where they cannot compute a value exactly (a rescale
multiplier scale · a ≥ 2^44, int8 activations, an accumulator beyond the rescale's bound, head units ≥ 2^24 or
dlogits beyond int32, errors beyond int32, a trit-update gradient beyond int32); range checks that need values
before the product are separate `check_range` kernels in the same op (skipped for a queued norm's int8 output).
At the wait, the first op in program order with an error bit raises its message at its call site
(`rt_error_traced`). Op by op these calls are "not done" and the tensor ops compute the values; in a batch they
are errors — none occurs in the trainer's formats in practice, and `TERN_GPU_BATCH=0` runs op by op. Shapes the
kernels don't take (attention head dims above 128, a rescale accumulator bound 127 · cols ≥ 2^19, sizes beyond
2^31 elements) are decided before queuing: the call finishes the batch and is "not done". Any other runtime
error first waits for the batch (`rt_error_hook` in tern/rt.c), so an earlier queued op's error wins. Saturation
counts are summed per op and added to `isat_count`'s counter at the wait; the trit update's flips and sums of
squares are copied into the trainer's ints at the wait (examples/trit_update.tern `finish` folds them in).

**Exactness.** The iops.metal kernels compute the specs' integer formulas element by element: the norms' per-row
maxima and sums (int64, wrapping like the CPU's) by simdgroup shuffles, the row scalars (isqrt from a float
estimate refined by integer Newton steps from above, which ends at the exact floor; divisions once per row; a
zero divisor gives 0 like arm64's `sdiv`) by every lane alike; shift counts modulo 64 like arm64; the norm
backward's gain gradient as per-row terms summed by column in int64; idot and the trit update's sum of squares as
two 64-bit limbs per partial sum, reduced in two kernels, clamped to ±2^62 for idot; the trit update with the K,
S, key and decay its state gives from the earlier steps (the first step, whose normalizer needs its own sum of
squares, runs as tensor ops after the batch), one thread per (row, index byte) of the ptrit storage, so no two
threads write one byte.

**Evidence**: "Bit-exactness evidence" above (tests/gpu_tensor_ops.tern batched and op by op; the micro
trainings; `phase2.check_train_int exact --devices cpu,gpu,auto`, also `--err-dw 1`).

**Speed: the tensor trainer batched vs the builtin trainer batched** (Apple M4 Pro, 24 GB, shared with other
agents' jobs; ms per step from the trainer's `train_ns`, `auto`; smoke 20 / 10 steps, 91M 3 steps including step
1's statistics pass; the builtin trainer = its last build before its deletion, the tensor trainer = this
branch, alternated back to back; medians, runs in brackets; every run's log, model and trit states identical):

Speed (both trainers compiled, `auto`, alternated back to back on the shared M4 Pro; ms per step, medians with
the runs in brackets; every run's log, model and trit states identical across the two trainers):

| preset | load | builtin (batched) | tensor before batching | tensor batched |
|---|---|---:|---:|---:|
| smoke 8 × 128, 20 steps | 3.6 | 24.5 | 41.0 | — |
| smoke 8 × 128 (pending results, lazy weights) | 4 | 20.5 | | 20.7 [20.3, 20.7, 21.4] |
| smoke 8 × 128 (+ conditional syncs, GPU trit update) | 7.6 | 22.2 | | 21.7 (1 round) |
| smoke 8 × 128 | 14–16 | 55.3 [66.1, 66.6, 55.3, 29.8, 30.0] | | **31.5** [80.5, 72.7, 30.1, 29.9, 31.5] |
| smoke 16 × 256, 10 steps | 3.5–3.8 | 73.8 | 118.8 | — |
| smoke 16 × 256 | 16–20 | 142.5 | | **132.1** |
| 91M 16 × 256, 3 steps (s/step) | 3.4–4 | 2.68 | 2.70 | — |
| 91M 16 × 256, 3 steps (s/step) | 12–20 | **3.88** | | 6.00 |

At smoke sizes the batched tensor trainer is at parity with the builtin one (both are bound by the same GPU
kernels: 13–14 ms of GPU work per 8 × 128 step, the head backward and the attention backward first) and ahead
under load. At 91M it was still behind in the last full measurement (taken before the first step's trit
updates moved to the GPU: that step's 14 CPU updates cost ~0.9 s of the 3-step average, and the int64
buffers of the GPU results raised the step's page faults, `sys` time 6–18 s vs 2–9 s); the 91M comparison after
that change could not be measured on the loaded machine (load 25–58). To do: re-measure 91M on a quiet machine.

**History** (the builtin trainer, when batches were added to it; main = main's binary with the fused epilogues;
MLX = `phase2.train_fused --acc trit2 --preset smoke --bench 30` at the same batch size):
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

## Profiling the hybrid trainer

The integer hybrid (examples/hybrid_int_train.tern, docs/integer_hybrid.md) runs a step as gpu kernels in one batch.
Profile of one fine-tuning step of the d768 model (V 32768, 12 layers, 8 heads of 96, F 80, codeq 45; 4 × 1024 tokens;
`runs/mix-d768-l12-v3-decay100m/step_268556` on data/sft-mix; M4 Pro, idle GPU; `TERN_GPU_BATCH_PROF=3`, 5 steps,
GPU ms per step, before the changes below; the per-kernel times add up to the batch's GPU busy time, 986 ms):

| phase | ms | % |
|---|---:|---:|
| cube C: forward GEMM (xy16 C^T, K = F^2 = 6400) / dX GEMM / dW GEMM | 79 / 77 / 77 | 24 |
| attention backward: dQ / dK / dV (`attn_r`, int64 sums on the ALUs) | 76 / 67 / 69 | 21 |
| attention backward: dP (`attn_s`), softmax backward (`dsoft`) | 29 + 15 | 4.5 |
| attention forward: P v (`attn_v`) / scores (`attn_s`) / softmax / RoPE + K, V quant (`rope_tern`) | 59 / 25 / 17 / 16 | 12 |
| head: forward GEMM / dX / dW (V 32768) + cross-entropy | 33 / 33 / 32 + 9 | 11 |
| qkv GEMMs fwd / dX / dW | 29 / 28 / 28 | 8.6 |
| o, xy GEMMs (all) | 39 | 3.9 |
| error quantizers (dX `qrow`; dW `ucol*` / `uquant`) and the dW rescale (`dw_conv`) | 18 + 21 + 23 | 6.3 |
| the rule (srm): `rule16` / `rule32` updates; sums of squares, clip, normalizers | 34 + 2.5 | 3.7 |
| RMSNorm forward / backward | 5 / 20 | 2.5 |
| codes, pair code, l2 backward, RoPE backward, embedding, attn output quant | 21 | 2.1 |

Host side: 838 kernel launches per step, encoded in ~4 ms (overlapped); the CPU's work between steps (data, schedule,
logging) < 1 ms. The GPU was busy ~97% of the step: the rest were the batch's waits. The GEMMs (immh, 8 × 8 matrix
units) run at ~3.1 T multiply-adds/s, ~75% of the M4 Pro's half-precision peak; the attention kernels at ~0.3 T/s.

**What changed** (all bit-identical; checkpoints after 40 steps byte for byte equal to main's, full fine-tuning and
`freeze=1`; tests/test_hybrid_int.py):
- One batch per step. The default cap (1 GB of queued results) split a step into ~45 batches, each wait draining the
  GPU; and `load_u16` (the next batch's tokens, read while the GPU runs the step) waited for the batch, so the data
  reading ran with the GPU idle (for `freeze=1` also `fill_img`'s image rows). Now `load_u16` / `u16_len` don't wait (a
  file into a fresh result: no memory a kernel uses) and the trainer sets `TERN_GPU_BATCH_MB` high (its buffers are
  allocated once; peak RSS unchanged); the first step's `rule_push` moved before the weights' half copies (its tensor
  writes waited for them).
- `attn_r`: a slice of 32 keys whose sums can't leave int32 (32 max |A| max |B| < 2^31) is summed in int32 and added to
  the int64 sums once; dQ reads k^ = s t as QKV holds it instead of scaling dS' by s per element (the same integer
  sum, and dS' fits the int32 slices): dQ 6.3 → 5.3 ms, dK 5.6 → 4.9 ms per layer.
- `rope_tern_sg`: RoPE and the K / V levels with one simdgroup per head vector (was one thread): 1.3 → 0.8 ms per layer.

Speed (same command, `stop=40`, back to back, idle GPU): full fine-tuning 4084 → 4246 tokens/s (+4.0%), `freeze=1`
(data/vlm/stage1) 5285 → 5854 tokens/s (+10.8%).

**Remaining opportunities** (estimates):
- The attention products on the matrix units: the ALU int64 sums of `attn_r` (~190 ms) and the piecewise `attn_v`
  (~59 ms) run at a tenth of the GEMMs' rate. Experiments: a 96-column tile (A loaded once) and widening products
  (mulhi) gave nothing; removing the inner loop leaves 2-3 ms of the 5-6 (loads, the int64 dS' and P reads). An
  exact matrix-unit version needs pieces on both operands for dK / dV (q, dO are wide): 4-6 passes; with a
  flash-style fused kernel (dP, dS and the three products per tile, no T × T arrays) perhaps 2x on the 37% the
  attention takes: ~15-20% of the step.
- The GEMMs are near the hardware (~75% of peak): a better tiling (128 × 64 tiles, double-buffered loads) ~10% of
  their 45%: ~4%. (Tried in 2026-10, below: neither gained.)
- The rule: `rule16` one threadgroup per row, 34 ms: fusing `rowsq` / the dW rescale into it, ~2%.
- `softmax` / `dsoft` (iexp and an exact division per element): ~3% together; fusing them into `attn_s` saves the
  T × T writes and reads.
- Between steps the GPU now idles < 1%; queuing step s + 1 before step s's wait would save that.

### The GEMMs at the next pretraining's shapes (2026-10): measured, no change

The config of `runs/next6` (d768, 8 heads, F 80, codeq 45, V 177147 with the two-level head, etrit=1, qlevels=4,
mixed=2, 4 × 1024 tokens), at 4 layers (memory, alongside the run) from scratch, 6 steps, `TERN_GPU_BATCH_PROF=3`,
the GPU shared with the 12-layer run. Shares of the profiled GPU time: `immh` 25.0%, `attn_r` 15.2, `dw_convg` 6.9,
`attn_v` 6.4, `attn_s` 6.1, `softmax` 4.5, `dw_conv` 3.6, `uquant` 3.0, `etrit_row` 2.3, `rope_tern_sg` 2.0, `immg`
2.0 (at 2 layers: `immh` 20.2, `dw_convg` 14.7, `attn_r` 10.2, `etrit_row` 7.9). On a shared GPU the profile inflates
small kernels most (each op in its own command buffer): `uquant` of the qkv dW profiles at 3.1 ms, alone 0.5 ms. So
the GEMMs' own times come from `examples/hybrid_int_gemm_bench.tern` (each GEMM of one layer alone, blocks of launches
interleaved, the minimum of 12 blocks; same GPU sharing; two runs, ranges):

| GEMM (M × N × K) | immh µs | G MAC/s | ceiling µs |
|---|---:|---:|---:|
| qkv fwd 4096 × 2304 × 768 | 2296-2483 | 2900-3160 | 1890-1930 |
| o fwd 4096 × 768 × 768 | 801-810 | 2980-3010 | 662-666 |
| xy fwd 4096 × 160 × 768 | 239-248 | 2030-2100 | 185-198 |
| cube fwd 4096 × 768 × 6400 (flush every 64 terms) | 6652-6687 | 3010-3030 | 5213-5248 |
| qkv dX 4096 × 768 × 2304 | 2365-2378 | 3050-3060 | 1918-1928 |
| o dX / xy dX 4096 × 768 × 768 / 160 | 812-819 / 214-222 | 2950-2980 / 2270-2350 | 660 / 184 |
| cube dX 4096 × 6400 × 768 | 6287-6782 | 2970-3200 | 5133-5299 |
| qkv dW 2304 × 768 × 4096 | 2407-2445 | 2960-3010 | 1911-1990 |
| o dW / xy dW (5 splits) 768 / 160 × 768 × 4096 | 953-997 / 243-254 | 2420-2530 / 1980-2070 | 712-788 / 185-194 |
| cube dW 768 × 6400 × 4096 (flush every 64 terms) | 6568-7069 | 2850-3070 | 5171-5622 |
| one layer's forward + backward | 29860-31160 | | 23893-24435 |

The ceiling is `mma_ceiling` (immh's grid, tiles and products with the operand loads hoisted out of the loop): the
matrix units' rate in the same conditions, 3.6-3.9 T multiply-adds/s. MLX's float16 matmul on the same shapes and
conditions: 5.4-6.0 ms (cube fwd), 2.0-2.6 (qkv fwd), 2.1-2.4 (qkv dX), 0.69-0.71 (o), and a hand-written MSL kernel
of immh's design without the int32 accumulators 6.0 / 2.15 / 2.2 / 0.80 ms. So immh runs at ~80% of the ceiling and
within ~5-10% of MLX's GEMM; every GEMM reads each operand as one half piece already (int8 values, and codeq ≤ 45:
the one-pass pair code), so there are no passes to remove. At 12 layers the GEMMs are ~12 × 30 ms ≈ 360 ms of the
run's ~970 ms step (~37%), the largest family; the loads' 20% is the only real headroom.

Tried, timed against immh in the same blocks (min of interleaved blocks; differences under ~5% are noise here):

| variant | result |
|---|---|
| k unrolled by 2 (16 loads, then 32 products) | 0-3% faster: noise |
| the next k step's loads before this step's products (registers double-buffered) | 0-7% slower |
| k unrolled by 4 (32 blocks loaded at once) | 2× slower (registers spill) |
| 64 × 32 or 32 × 64 per simdgroup (32 accumulators) | ~20× slower (spills): 16 accumulators is the limit |
| 128 × 64 threadgroups (8 simdgroups) | ±3% |
| threadgroup memory staging (k slices of 32, element copies) | 10-20% slower (in MSL with half4 copies, k slices of 16 / 32 / 64, padded: ±5% of the direct loads) |
| A read transposed (a k-major copy: whole cache lines per k step, `mat_load_t`) | 25-30% slower |
| threadgroups swizzled in bands of 2-16 row tiles (L2 reuse) | noise |
| no int32 accumulators when a split's K is one float accumulation (K ≤ 1024 for int8 × int8) | 1-3% (cube dX 6.27 → 6.11 ms) |
| the cube's flush every 1024 terms instead of 64 (timing only, inexact) | 2-4% on the cube fwd / dW: the bound 64 · 2025 · 127 < 2^24 is tight (72 terms exceed it), so fewer flushes are not exact |
| more K splits for o dW (144 tiles) | noise |
| `uquant`'s transposed stores through 64 × 64 threadgroup tiles (coalesced) | 517 → 454 µs (qkv), 178 → 116 µs (cube): ~0.2 ms per layer, < 0.3% of a step |

None pays above the noise of a shared GPU (together perhaps 2% of a step), so the kernels stay as they are. The larger
costs left are the attention backward on the ALUs (`attn_r`, above) and the trit-E head's path (`dw_convg`, `etrit_row`).

### What the generated Metal costs (2026-10)

Whether tern/gpuk_msl.py's Metal (and the tc port's, byte for byte the same) leaves speed that hand-written Metal would
get. Tools: `TERN_GPU_MSL_DUMP=f` writes a program's generated Metal, `TERN_GPU_MSL_LOAD=f` compiles a hand-edited copy
instead (same kernels and bindings), and `TERN_GPU_MSL_VARIANT=0` (read at every launch) switches back, so one process
can alternate the two (with `TERN_GPU_BATCH_PROF` the kernels are profiled as `NAME#generated` / `NAME#edited`).
`examples/gpuk_ops_bench.tern` times single operations; `examples/hybrid_int_attn_bench.tern` times the attention
kernels (rope_tern_sg, attn_s, softmax, attn_v, dP, dsoft, attn_r's dQ / dK / dV) on one layer's shapes (d768, 8 heads,
T 1024, 2 sequences, causal or bd3 mask; inputs made by the chain itself) and, with a loaded copy, checks that both give
the same integers. Interleaved in one process, the minimum over blocks: the 12-layer run shared the GPU for most of
this (2-4x slower medians), so differences under ~3% are noise.

Single operations (gpuk_ops_bench, quiet GPU; ns per 2^20 thread steps over a chain of 64-bit adds; 2^20 32-bit ALU
operations take ~250 ns here):

| operation | generated Metal |
|---|---:|
| `int64(a) * int64(b)`, a, b int32 | 160 (the compiler emits a widening multiply; the same product built from `*` and `mulhi`: 1200) |
| int64 × int64 (low 64 bits) | 2450 |
| uint32 `floordiv` by a loop-invariant run-time divisor (`allow`, `kend`) | 390 (as cheap as a shift: Metal hoists a reciprocal) |
| int64 `floordiv` by a run-time divisor | 276000 (none in the trainer's hot kernels: `udiv` / `divr` use float estimates) |
| `bit_shr(v + bit_shl(1, k - 1), k)` (rshr), variable k | 2780 |
| float32 → int32 | 660 |
| float32 → int64 | Metal's 7775, now 3207 |
| int64 → float32 | Metal's 9182, now 6130 (the same for values that fit in 32 bits) |

The one clear inefficiency was the 64-bit conversions, which Metal does in ~30-36 operations. The prelude now has them in
32-bit operations (`w_i2f` / `w_u2f`: the top 32 bits after a `clz` normalization with a sticky bit, converted with
round to nearest even and scaled by a power of 2; `w_f2i` / `w_f2u`: the high word from `a 2^-32`, the low word from
the exact remainder): the same values (tests/gpu_kernels.tern's conversions section: every bit position with the ties
both ways, random values, both signs; a dropped sticky bit fails it). Their users: `divr` (softmax, twice per element),
`udiv` (rope_tern_sg's levels, qrow), `isqrt64`. Kernel effects (hybrid_int_attn_bench against the previous generator's
Metal, quiet GPU): softmax 887 → 835 µs (causal; with local / global attention's window parameters 961 → 890) and
709 → 679 µs (bd3), rope_tern_sg -2-4%, the others unchanged. At 12 layers softmax is ~4.5% of the step's GPU time, so
~0.3% of a step. Same integers: 4 steps of the run's config at 2
layers give byte-identical checkpoints with the old and the new Metal (only `state.npy`'s training time differs), so the
running training picks it up by resuming with a rebuilt trainer.

Tried by hand-editing the generated Metal, timed in the same process, no gain (so the generator stays as it is):

| pattern | result |
|---|---|
| `half(x)` instead of `half(float(x))` for the int → half staging stores (attn_s, attn_v) | ±1% |
| attn_r's int32 slice loop: the 4 B values of a row as two `int2` threadgroup loads | ±1.5% |
| attn_r's slice loop with plain `int` multiply-adds instead of the `as_type` wrapping helpers | ±2% |
| the iexp products as explicit `mulhi` widening products | slower (as above: the compiler already widens) |

Elsewhere the generated code is what one would write by hand: no bounds checks, read-only buffers `device const`,
loops of a constant trip count up to 64 unrolled (local arrays stay in registers), scalar parameters in `constant`
structs. What does cost is a kernel's own structure, not the code generator: attn_s stages its 32 × 32 tiles of q / dO
and of the levels m one element per lane (8 rows per thread, each with its index arithmetic, two bounds tests and up to 4
half stores); without its device loads (timing only) it is 27% faster. Rewritten by hand so that thread t stages 8
consecutive d of row t / 4 (one bounds test per run of 8): scalar loads and stores, as tern can write it today, attn_s
1209 → 985 µs (-18%) and dP 1388 → 1238 µs (-11%); with `int4` / `char4` loads and `half4` stores 1174 → 888 µs (-24%)
and 1378 → 1125 µs (-18%); the same integers. That is ~1% of a step from the rewrite (attn_v stages its `Bt` tile the
same way), and vector memory operations in gpu kernels (not in the language) would add ~0.4%: worth it once attn_s /
attn_v are rewritten, not before.

The rewrite is now in the kernel source (examples/hybrid_int_kernels.tern): attn_s's thread t stages the 8 consecutive
d from 8 (t mod 4) of row t / 4 (its row test and index arithmetic once per run), attn_v's thread t the 16 consecutive
d of key row t / 4 of `Bt`. hybrid_int_attn_bench against the previous source's Metal (TERN_GPU_MSL_LOAD of its dump),
interleaved in one process, d768 / 8 heads / T 1024 / 2 sequences, with the 12-layer run sharing the GPU (absolute
times ~2x the quiet ones above, medians up to 2x the minima, so only the ratios of the minima mean anything): attn_s
-16% to -21% causal and -7% to -16% bd3 over 3 rounds; dP and attn_v within that GPU's noise (dP -10% to +3% in 4
rounds, one at +18%; attn_v ±10%: its time is in the P pieces' passes, not the `Bt` staging), to be timed again on a
quiet GPU. The same integers (the bench's check, causal and bd3; 4 steps of the run's config at 2 layers, stored and
recomputed attention, give byte-identical checkpoints).

### The Lean-proved speedups, measured (2026-10)

lean/README.md's speed report lists 14 kernel changes that its theorems prove give the same integers. Each was built and
timed against the previous source's Metal (TERN_GPU_MSL_LOAD of its dump), interleaved in one process:
`examples/hybrid_int_attn_bench.tern` (d768, 8 heads, T 1024, 2 sequences, causal and bd3) and
`examples/hybrid_int_dw_bench.tern` (dw_conv of the qkv and the one-pass cube dW, dw_convg / egrow at V = 3^11, etrit_row
on 32768 rows of E, norm_fwd / norm_bwd / codes on 4096 rows). runs/next6 shared the GPU throughout (medians 2-4x the
minima), so the figures are ratios of the minima, new / old, over 2-6 rounds; under ~5% is noise. Kept only what was
faster:

| change | theorem | new / old (minima) | |
|---|---|---|---|
| softmax: `divp`, divr without the udiv fallback | `divr_exact`, `softmax_quot_small` | softmax 0.89-0.90 causal, 0.93 bd3 | kept |
| P (the probabilities) as uint16, the GPU's `PH` / `PCH` | `rdivp_nonneg`, `rdivp_le` | softmax 1.11-1.25 (its exps taken twice), attn_v 0.90-0.98, dsoft 0.78-0.89, attn_r dV 0.86-0.92; the four 0.92-0.95 causal, 0.96 bd3 | kept |
| levq: no "not reached" check / udiv fallback | `levq_exact` | rope_tern_sg 0.92-0.94 | kept |
| etrit_row: no ±2^30 clamp, 32-bit / widening products (where gmul, K, decay, F are in range) | `trit_clamp30_eq`, `trit_nosat_eq`, `trit_GK_fits`, `trit_A_decay_int32`, `gmul_rescale_int32` | 0.91 (gmul 2^16 and a clipped 40000); the clamp alone 0.96 | kept |
| dS' (DS) as int32 | `dS_prime_int32` | dsoft 0.73-0.84, but attn_r dQ / dK 1.03-1.12 (10 rounds, causal and bd3; also with attn_r's int64 A tile written only in mode 0) | dropped: slower overall |
| dw_conv / dw_convg / egrow: widening G M', `div127c` | `dw_G_int32`, `cube_mc_bound`, `div127c_clamp` | dw_conv 0.97-1.03; dw_convg, egrow equal in the quiet rounds (memory-bound: 0.3 ms of a 64-bit product in a ~45 ms pass) | dropped |
| iexp's cutoff 1862466 → 1408206 | `iexp_eq_zero` | softmax 1.01-1.17, 1.05 with 8x / 32x wider scores | dropped |
| isqrt64 straight-line | `isqrt64_straight` | norm_fwd 0.98-1.09, norm_bwd 0.99-1.01, codes 0.87-1.02 | dropped |
| udiv capped at 5 rounds, no post-check | `udiv_rounds`, `udiv_eq` | rope_tern_sg 1.00 | dropped |

All the attention kernels against main's (the chain of hybrid_int_attn_bench, 3 rounds each): the sum of the minima
0.95-0.98 causal, 0.97-0.99 bd3; at next6's profile shares (attention ~36% of the GPU time, etrit_row 2.3% at 4 layers)
about 1% of a step (0.5-1.5%). The uint16 P also halves the stored attention's probabilities: a 2-layer d768 run of
next6's options peaks at 12.7 GB of memory footprint against main's 14.9 GB. Same integers: the trainer's suites, and 12
steps of a 2-layer model with next6's options (head=two, etrit=1, qlevels=4, rope=yarn, mixed=2) give byte-identical
checkpoints to main's (stored and recomputed attention at d192, stored at d768).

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

- The norms, RoPE, adds, idot, the SwiGLU backward and the trit update run on the GPU only inside batches
  (tern/metal/iops.metal); outside a batch they are tensor ops on the CPU. The parameter rule
  (examples/int_params.tern, int128 normalizers) and `scatter_add` stay on the CPU (multicore), after the
  batch: ~4 ms per smoke step the GPU idles.
- Values a queued kernel flags are an error in a batch where op by op the tensor ops compute them
  ("Batches": none occurs in the trainer's formats).
- Speed is bound by the GPU kernels of the head backward and the attention backward (Batches).
- tern GPU loops cannot be grouped into one submission, and every result is a fresh zero-filled
  array; a loop writing two outputs, or reusing a buffer, would help the elementwise ops.
- Timings were taken on a heavily shared machine; rerun `examples/bench_gpu_ops.tern` and
  `TERN_DEVICE=cpu|auto ./train_int_tensor` (and examples/bench_tgpu.tern) on an idle one before tuning the thresholds further.
