# Data parallelism for the BitLinear training step

`bitlinear_backward_dp(W, S, E, s, X, eta, gamma, workers)` → dX: one BitLinear layer's
backward step and integer trit update, with the batch split across `workers` CPU threads.
`bitlinear_backward_dp_gpu(...)` (same arguments) adds the GPU as one more worker.
`ints_trits(v, cols)` builds a trits matrix from −1/0/1 ints (the inverse of `trits_ints`),
so programs can make error matrices.

**Definition** (tern/dp.py, the interpreter): `dX = matvec_t(W, E)` with the weights *before*
the update, then `trit_update_fused(W, S, E, s, X, eta, gamma)`. `workers` must be in
[1, 256] and does not change the result. The compiled runtime (tern/rt_dp.c) is
**bit-identical** to this for every worker count, with or without the GPU: trits,
accumulators, `train_stats` and dX (tests/test_data_parallel.py).

## How it is computed

1. The T tokens are cut into contiguous shards `[T·w/W, T·(w+1)/W)` (uneven sizes are fine;
   with T < W some shards are empty and those workers only help with the update).
2. Each worker computes its shard's rows of dX = Wᵀe (matvec_t kernel) and prepares its
   shard for the outer-product kernel (Eᵀ packed, digit tables of s·x).
3. Columns are processed in **panels**. Per panel, every worker writes its shard's gradient
   `dW_w = Σ_{t∈shard} s_t e_t ⊗ x_t` (outer_acc tiles, int32) into its own buffer. Barrier.
   Then the workers split the panel's columns (in whole groups of 3: three columns share one
   index byte of W) and, per column, add the shards' contributions and apply the fused
   integer update (`update_col64`) to that column.
4. Exactness: all sums are integer. Every partial sum is bounded by `max|s·x| · T`, which is
   checked `< 2³¹` up front (the same check as `trit_update_fused`), so int32 never
   overflows and addition order is irrelevant. The normalizer's Σg² is a u128 per worker,
   added at the end. K, S and the PRNG key are computed once per step (on one thread), and
   the update's random number depends only on (seed, t, weight index) — so the per-weight
   arithmetic is the single-worker one.
5. Step 1 has no running mean-square estimate (docs/integer_update.md): a statistics pass
   (gradient + reduction, no update) runs first; with one panel the shard buffers are kept
   and reused, with several the gradient is recomputed (as the fused kernel does).

**GPU worker.** The last shard (an equal share, T/(W+1) tokens) goes to the GPU through
tern/rt_metal.m's public `rt_matmul_t_gpu` (its dX rows) and `rt_matmul_gpu` (its gradient:
dWᵀ = Xᵀ·E as a matmul with the shard's Eᵀ as the ternary matrix and the columns of s·x as
int8 vectors; when some s·x is not int8, three balanced base-32 digits, one matmul each,
recombined exactly). rt_metal.m is unchanged. The GPU work runs on the calling thread
while the CPU workers run on GCD threads; the CPU side waits for it only before the first
reduction. Worker threads never allocate from the garbage collector (only the calling thread
does, for the GPU's inputs and outputs), and every heap object they touch is rooted in a
stack-allocated record of the calling thread. While it waits for the workers, the calling
thread is GC-safe (`rt_gc_enter_safe` / `rt_gc_leave_safe`), so other tasks (tern/rt_conc.c)
can allocate and collect meanwhile: the collector does not move objects, and the objects the
workers write (W's index bytes, accumulators, dX) hold no pointers. Tested with a concurrently
allocating task, also under `TERN_GC_STRESS=1`.

## Memory (peak extra, beyond the inputs and the dX result)

| what | size |
|---|---|
| panel gradient buffers (all workers) | ≤ `TERN_DP_PANEL_MB` (default 32 MiB), but at least 3 columns × 64·⌈out/64⌉ × 4 B per worker |
| per worker: shard prep | `out·⌈T_w/3⌉` B (packed Eᵀ) + `in·⌈T_w/3⌉·8·D/2` B (digit tables, D = 2 or 4) + `T_w·out` B (matvec_t) |
| per worker: one column | `64·⌈out/64⌉ · 4` B |
| shared | E as int8 (`T·out` B), X as int8 (`T·in` B) |
| GPU worker | its dWᵀ as int64 (`in·out·8` B) plus one matmul result of the same size, its E/V as ints |

Example 2048×2048, T = 512, 8 CPU workers: ≈ 32 MiB of panel buffers (2 panels of 1024
columns) + ≈ 0.5 MiB per worker + 2 MiB shared; the GPU worker adds 2 × 32 MiB. So never more
than one layer's gradient per worker, and with the default budget much less: the panel
buffers stay at 32 MiB whatever the layer size.

## Interaction with kernel threading (TERN_THREADS)

Kernels may also be multi-threaded internally (tern/rt.c `rt_kernel_par`). Data parallelism
runs the serial inner loops (the `rt_train_*` hooks at the end of tern/rt_train.c) and calls
`rt_kernel_serial(1)` at the start of every worker item, so a kernel called from a worker
never spawns threads of its own: one level of parallelism, no oversubscription. (rt_dp.c has
a weak no-op `rt_kernel_serial` for runtimes without it.)

## Benchmark

`uv run python -m tern.bench_dp [T] [reps]` — steps/s for one layer at T = 512 (best of 10
steps), 1..10 CPU workers and CPU + GPU, against the single-threaded matvec_t +
trit_update_fused. Measured on a 14-core M-series machine (10 P + 4 E) under heavy load from
other jobs (load average 60+), so the figures are noisy and understate scaling:

| out x in | ref | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 1+gpu | 4+gpu | 8+gpu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 768x768 | 32.3 | 31.9 | 60.4 | 63.1 | 71.3 | 97.4 | 127.2 | 140.1 | 148.2 | 139.6 | 151.6 | 51.6 | 114.1 | 123.8 |
| 2048x768 | 11.1 | 10.7 | 23.0 | 39.0 | 46.4 | 54.1 | 54.0 | 14.5 | 16.8 | 14.8 | 13.6 | 14.3 | 10.9 | 16.0 |
| 768x2048 | 4.4 | 2.8 | 11.0 | 9.7 | 21.4 | 27.1 | 22.5 | 21.1 | 24.4 | 54.1 | 22.5 | 20.8 | 32.5 | 36.4 |
| 2048x2048 | 4.7 | 4.7 | 10.5 | 15.5 | 15.7 | 16.6 | 17.0 | 20.7 | 19.3 | 18.7 | 15.3 | 6.5 | 3.5 | 19.5 |

One worker matches the reference (same kernels); scaling is near-linear to ~4–6 workers
where the machine had free cores, then limited by the competing load. The GPU worker gives
a modest gain at best here: it takes an equal shard, and the shared GPU was busy too.

## Demo

`examples/dp_train_layers.tern` trains a 3-layer ternary student (48→96→96→24, ReLU) to
match a fixed random ternary teacher with integer errors (sign of the output difference;
hidden errors sign(Wᵀe) where the ReLU was active), 100 steps of T = 128, with 1, 2, 4, 8
workers and 2 workers + GPU. The loss (mean |y − target|) falls from 51 to ≈ 28 and every run
prints the same final checksum.
