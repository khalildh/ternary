# Data parallelism for the BitLinear training step

One BitLinear layer's backward step with the batch split across CPU workers (and the GPU):

```tern
import trit_update as U                            # examples/trit_update.tern
let r = bitlinear_grad_dp(W, E, s, X, workers)     # {dx: E W (T x in), g: G (out x in)}, both int64
let flips = U.update(W, st, r.g, eta, gamma)       # the integer trit update, in place on W
```

`bitlinear_grad_dp(W, E, s, X, workers)` takes the weights W as `tensor[ptrit, 2]` (out × in, the
whole matrix: its storage is the kernels' packed layout), the errors E as `tensor[trit, 2]` (T × out),
the per-token scales s as `tensor[int64, 1]` and the activations X as `tensor[int8, 2]` (T × in). It
returns dX = E·W (with the weights as they are, i.e. before the update) and the weight gradient
G = Σ_t s_t e_t ⊗ x_t, computed by `workers` CPU threads and reduced exactly.
`bitlinear_grad_dp_gpu(...)` (same arguments) adds the GPU as one more worker. The update is the
trainer's tern code, `examples/trit_update.tern` `update` (docs/integer_update.md: one fused pass over the
ptrit weights and int8 accumulators, two on step 1), on the same W: so the update is written once, in tern,
for the trainer and the data-parallel step alike. `ints_trits(v, cols)` builds a trits matrix from −1/0/1
ints (the inverse of `trits_ints`).

**Definition** (tern/dp.py, the interpreter): `dx = E @ W`, `g = Eᵀ @ (s·X)` (int64), after the range
checks below. `workers` must be in [1, 256] and does not change the result. The compiled runtime
(tern/rt_dp.c) is **bit-identical** to this for every worker count, with or without the GPU: dX and G, and
so the trits, accumulators and statistics after the update (tests/test_data_parallel.py, against the
update's spec tern/intref_update.py after every step).

## How it is computed

1. The T tokens are cut into contiguous shards `[T·w/W, T·(w+1)/W)` (uneven sizes are fine;
   with T < W some shards are empty and those workers only help with the reduction).
2. Each worker computes its shard's rows of dX = Wᵀe (matvec_t kernel) and prepares its
   shard for the outer-product kernel (Eᵀ packed, digit tables of s·x).
3. Columns are processed in **panels**. Per panel, every worker writes its shard's gradient
   `dW_w = Σ_{t∈shard} s_t e_t ⊗ x_t` (outer_acc tiles, int32) into its own buffer. Barrier.
   Then the workers split the panel's columns (in whole groups of 3) and, per column, add the
   shards' contributions in shard order (then the GPU shard's) and store the column of G.
4. Exactness: all sums are integer. Every partial sum is bounded by `max|s·x| · T`, which is
   checked `< 2³¹` up front, so int32 never overflows and addition order is irrelevant: G is
   the same for every worker count, and the update (a function of W, its state and G only)
   gives the same trits, levels and statistics.

Until October 2026 the reduction fed each reduced column straight into the C update kernel
(`update_col64`, with a statistics pass first on step 1); it now stores the column, and the tern
update takes the whole G. The results are the same bits: `examples/dp_train_layers.tern` prints the
same losses, flip count (5965) and checksum (367983293) for 1, 2, 4, 8 workers and 2 + GPU as with
the C update.

**GPU worker.** The last shard (an equal share, T/(W+1) tokens) goes to the GPU through
tern/rt_metal.m's public `rt_matmul_t_gpu` (its dX rows) and `rt_matmul_gpu` (its gradient:
dWᵀ = Xᵀ·E as a matmul with the shard's Eᵀ as the ternary matrix and the columns of s·x as
int8 vectors; when some s·x is not int8, three balanced base-32 digits, one matmul each,
recombined exactly). rt_metal.m is unchanged. The GPU work runs on the calling thread
while the CPU workers run on GCD threads; the CPU side waits for it only before the first
reduction. Worker threads never allocate from the garbage collector (only the calling thread
does, for the GPU's inputs and outputs and the results), and every heap object they touch is rooted in a
stack-allocated record of the calling thread. While it waits for the workers, the calling
thread is GC-safe (`rt_gc_enter_safe` / `rt_gc_leave_safe`), so other tasks (tern/rt_conc.c)
can allocate and collect meanwhile: the collector does not move objects, and the objects the
workers write (dX, G) hold no pointers. Tested with a concurrently
allocating task, also under `TERN_GC_STRESS=1`.

## Memory (peak extra, beyond the inputs)

| what | size |
|---|---|
| the results | dX (`T·in·8` B) and G (`out·in·8` B), int64 tensors |
| panel gradient buffers (all workers) | ≤ `TERN_DP_PANEL_MB` (default 32 MiB), but at least 3 columns × 64·⌈out/64⌉ × 4 B per worker |
| per worker: shard prep | `out·⌈T_w/3⌉` B (packed Eᵀ) + `in·⌈T_w/3⌉·8·D/2` B (digit tables, D = 2 or 4) + `T_w·out` B (matvec_t) |
| per worker: one column | `64·⌈out/64⌉ · 4` B |
| GPU worker | its dWᵀ as int64 (`in·out·8` B) plus one matmul result of the same size, its E/V as ints |

Example 2048×2048, T = 512, 8 CPU workers: ≈ 32 MiB of panel buffers (2 panels of 1024
columns) + ≈ 0.5 MiB per worker, and the 32 MiB G the update reads; the GPU worker adds 2 × 32 MiB.
(The C update consumed each column as it was reduced, so G was never stored; the tern update reads it in one
pass, as the trainer's update does.)

## Interaction with kernel threading (TERN_THREADS)

Kernels may also be multi-threaded internally (tern/rt.c `rt_kernel_par`). Data parallelism
runs the serial inner loops (the `rt_train_*` hooks at the end of tern/rt_train.c) and calls
`rt_kernel_serial(1)` at the start of every worker item, so a kernel called from a worker
never spawns threads of its own: one level of parallelism, no oversubscription. (rt_dp.c has
a weak no-op `rt_kernel_serial` for runtimes without it.) The update after it is a tensor pass, split
across `TERN_THREADS` like every fused tensor op (fixed chunks: the same bits for any thread count).

## Benchmark

**C update vs tern update** (the change of October 2026): one step (gradient + update) at T = 512, the
same compiled program before (bitlinear_backward_dp: the C update fused into the reduction) and after
(bitlinear_grad_dp, then `U.update`), the two binaries alternated 7 times, medians of 15 steps per run (step 1
excluded), load average 3.2-4.2 on the 14-core M4 Pro (10 P-cores); the last column is the tern update's part
of the "after" step (TERN_THREADS default):

| shape | workers | C update (ms) | tern update (ms) | ratio | the update alone (ms) |
|---|---|---:|---:|---:|---:|
| 768x768 | 1 | 15.90 | 15.64 | 0.98 | 0.40 |
| 768x768 | 4 | 4.70 | 4.71 | 1.00 | 0.34 |
| 768x768 | 8 | 2.85 | 2.85 | 1.00 | 0.34 |
| 768x768 | 4+gpu | 4.03 | 4.07 | 1.01 | 0.34 |
| 2048x2048 | 1 | 91.82 | 96.93 | 1.06 | 2.17 |
| 2048x2048 | 4 | 26.00 | 28.27 | 1.09 | 2.12 |
| 2048x2048 | 8 | 15.90 | 17.13 | 1.08 | 2.06 |
| 2048x2048 | 4+gpu | 22.03 | 24.05 | 1.09 | 2.11 |

The same at 768², 6-9% slower at 2048²: the C update ran inside the reduction (each column updated while in
cache), while now G (32 MiB at 2048²) is stored and read back by the update's own pass (~0.5 ns per weight). The
first version stored each reduced column with one strided store per element and was 2x slower at 2048²;
the workers now store their columns into G's rows in blocks (rt_dp.c).

`uv run python -m tern.bench_dp [T] [reps]`: steps/s (ms per step) for one layer at T = 512, the median of 10
steps, for 1..10 CPU workers and CPU + GPU, against the same step with tensor ops (`dx = E @ W`,
`G = transpose(E) @ (cast(X, "int64") * s)`: the multicore SDOT products) and the same update. Load average 4:

| out x in | ref | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 1+gpu | 4+gpu | 8+gpu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 768x768 | 578.7 (1.7) | 64.3 (15.6) | 117.3 (8.5) | 166.4 (6.0) | 212.2 (4.7) | 249.0 (4.0) | 290.7 (3.4) | 314.0 (3.2) | 338.2 (3.0) | 353.0 (2.8) | 374.7 (2.7) | 117.1 (8.5) | 249.9 (4.0) | 373.8 (2.7) |
| 2048x768 | 270.3 (3.7) | 24.5 (40.8) | 45.8 (21.9) | 64.9 (15.4) | 82.3 (12.2) | 96.6 (10.4) | 114.1 (8.8) | 128.4 (7.8) | 142.2 (7.0) | 151.3 (6.6) | 148.1 (6.8) | 45.7 (21.9) | 96.3 (10.4) | 156.0 (6.4) |
| 768x2048 | 257.8 (3.9) | 26.8 (37.2) | 49.8 (20.1) | 70.1 (14.3) | 91.1 (11.0) | 103.1 (9.7) | 117.4 (8.5) | 128.7 (7.8) | 140.4 (7.1) | 143.1 (7.0) | 150.0 (6.7) | 49.1 (20.4) | 105.8 (9.5) | 152.8 (6.5) |
| 2048x2048 | 106.6 (9.4) | 10.2 (98.0) | 19.4 (51.6) | 28.5 (35.1) | 35.4 (28.2) | 42.4 (23.6) | 48.3 (20.7) | 54.5 (18.3) | 58.0 (17.2) | 62.8 (15.9) | 41.2 (24.3) | 18.4 (54.5) | 42.4 (23.6) | 56.0 (17.8) |

Scaling is near-linear to ~4-6 workers. **The tensor-op reference is faster than every worker count** (1.6-1.7x
the best at T = 512): the threaded int8 SDOT products on the decoded weights beat the multiplication-free
per-shard kernels (`matvec_t` walk ~5x slower than a forward pass, see tern/README.md "Training kernels") plus
the reduction. So for speed on one machine, `E @ W` and `transpose(E) @ (s X)` are the better route; this
step remains the exact data-parallel formulation (shards, per-worker gradients, a fixed-order integer
reduction, a GPU shard), e.g. for splitting a batch across devices.

## Demo

`examples/dp_train_layers.tern` trains a 3-layer ternary student (48→96→96→24, ReLU) to
match a fixed random ternary teacher with integer errors (sign of the output difference;
hidden errors sign(Wᵀe) where the ReLU was active), 100 steps of T = 128, with 1, 2, 4, 8
workers and 2 workers + GPU. The loss (mean |y − target|) falls from 51 to ≈ 28 and every run
prints the same final checksum.
