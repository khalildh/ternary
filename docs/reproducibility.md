# Reproducibility: integer (tern) vs float (MLX) training

Claim: tern's integer trainer gives bit-identical results whatever the device, thread count or
data-parallel split, and float frameworks usually do not. Both sides were measured on the
same model shape, data and seed, under pairs of conditions that are mathematically equivalent.
Script: `phase2/repro.py`. Outputs go to `runs/repro/` (git-ignored).

```sh
uv run python -m phase2.repro mlx-all --steps 100          # 7 MLX conditions x {lf, float}, pairwise comparison
uv run python -m phase2.repro tern --steps 100             # the trainer under 6 device/thread settings + dp demo
uv run python -m phase2.repro tern --steps 500 --warmup 50 --name tern_long --conds 2,3,1 --dp 0
uv run python -m phase2.repro mlx --kind lf --device gpu --steps 500 --warmup 50 --out runs/repro/x.npz
uv run python -m phase2.repro compare runs/repro/a.npz runs/repro/b.npz
```

## Setup

Both sides use the smoke preset (dim 128, 2 layers, 4 heads, ffn 352, vocab 8192). The data is
TinyStories, B × T = 8 × 128, with the integer trainer's LCG batch starts (so both sides see the
same batches). Seed 0, 100 steps (warmup 10, cosine), plus 500-step runs (warmup 50). MLX 0.32.3,
Apple M4 Pro, machine shared with other jobs.

- **MLX, latent-free ternary (`lf`)**: phase2's latent-free trainer. It uses a trit2 accumulator
  with stochastic rounding (seeded `mx.random`), gamma 3e-3 and tau 0.05. The float parameters are
  trained with AdamW 1.5e-3 and clip_grad_norm 1.0, computed in f32. It is written as
  phase2/fused.py's unfused step, so the gradient can be accumulated over micro-batches: the
  step averages the micro-batches' mean-loss gradients, which equals the full-batch gradient in
  exact arithmetic. It is not run under `mx.compile`, so every condition runs the same ops apart
  from the split.
- **MLX, float (`float`)**: the same transformer with no ternary layers and AdamW on every
  parameter. It serves as a reference for an ordinary float model.
- **tern**: the compiled `examples/train_int.tern` (the builtin trainer of the time; `phase2.repro tern` now runs
  examples/train_int_tensor.tern, which computes the same integers; docs/integer_trainer.md, int8 dW errors,
  integer SR rule) from `tern/intref_init.py`'s init. The comparison covers the per-step log
  (loss sum, flips, saturations, changed parameters, eval), all 71 model arrays (1,558,124
  values) and all 28 trit-update state arrays (accumulators, t, flips, rms, K, S).
- The trainer has no gradient-accumulation option, so the batch-split comparison on the tern
  side uses the data-parallel BitLinear step (`bitlinear_grad_dp` + the tern trit update, docs/data_parallel.md).
  It is run through `examples/dp_train_layers.tern`: a 3-layer ternary net, 100 steps of
  T = 128, with the batch sharded over 1, 2, 4 or 8 CPU workers, and 2 workers plus the GPU.
  Each shard's gradient is summed into the update.

## Results (100 steps)

Divergence is shown as the maximum over the 100 steps of the per-step loss difference |Δloss|
(and |Δloss|/loss), and as the state at step 100. "floats differ" counts the non-ternary
parameters that differ in any bit. "rel" is ‖Δw‖/‖w‖ over those parameters. "trits differ"
counts BitLinear trits (401,408 in total).

| condition pair | MLX latent-free ternary | MLX float model | tern integer trainer |
|---|---|---|---|
| CPU vs GPU | loss max \|Δ\| 0.129 (rel 2.3e-2), first at step 1; floats 1,050,189/1,050,190 differ, max \|Δ\| 0.037, rel 2.7e-2; **trits 65,988 / 401,408 (16 %) differ** | loss max \|Δ\| 4.0e-3 (rel 7.7e-4); 1,450,588/1,450,624 differ, max \|Δ\| 8.2e-3, rel 1.7e-3 | `cpu` vs `gpu` vs `auto`: log identical, model 71/71, states 28/28, **0 / 1,558,124 values differ** |
| 1 pass vs 2 micro-batches (GPU) | loss 0.144 (rel 2.6e-2); trits 56,998 (14 %); floats rel 2.3e-2 | loss 6.2e-6 (rel 1.2e-6); 1,418,825 differ, rel 3.6e-6 | data-parallel 1 vs 2 vs 4 vs 8 workers: identical checksum 367983293, flips 5965, identical loss trace |
| 1 pass vs 4 micro-batches (GPU) | loss 0.320 (rel 5.5e-2); trits 54,017 (13 %); floats rel 2.4e-2 | loss 3.8e-6 (rel 7.4e-7); 1,389,416 differ, rel 2.0e-6 | (same as above) |
| 1 pass vs 4 micro-batches (CPU) | loss 0.178 (rel 3.2e-2); trits 67,418 (17 %); floats rel 2.6e-2 | loss 1.9e-6 (rel 3.6e-7); 1,375,322 differ, rel 1.2e-6 | CPU workers + GPU worker (2 + GPU): same checksum |
| same run twice, GPU | loss 0.281 (rel 4.9e-2), first at step 3; trits 63,168 (16 %); floats rel 2.6e-2 | loss 1.9e-6 (rel 3.5e-7); 1,345,646 differ, rel 1.1e-6 | `gpu` twice: identical (log, 71/71, 28/28, 0 values) |
| same run twice, CPU | **identical** (0 values, 0 trits) | **identical** | `cpu` twice: identical |
| thread count | (MLX does not expose one) | | `TERN_THREADS=1` vs `10`: identical (log, 71/71, 28/28, 0 values) |

The tern rows cover 100 steps of the smoke trainer. The loss goes from 9.054 to about 5.3 per
token, with 101,184 trit flips in total and every flip at the same place in every condition.
Wall time was 45 s at 1 thread, 23 s at 10 threads, 18 s with `auto`, and 35–60 s with `gpu`
(every op forced onto the GPU), under load average 25–48.

### Divergence over steps (MLX, latent-free, 100 steps)

The table gives |Δloss| at the step, the relative float-weight difference, and the trits that differ.

| step | GPU vs CPU | GPU 1 vs 2 micro | GPU 1 vs 4 micro | GPU run vs rerun | float model, GPU vs CPU | float model, GPU run vs rerun |
|---:|---|---|---|---|---|---|
| 1 | 1.9e-6 / 2.0e-5 / 0 | 0 / 1.6e-8 / 0 | 1.9e-6 / 2.3e-5 / 0 | 0 / 6.9e-11 / 0 | 0 / 2.5e-7 | 0 / 9.8e-11 |
| 2 | 7.6e-6 / 3.6e-5 / 0 | 0 / 1.8e-8 / 0 | 5.3e-5 / 4.3e-5 / 0 | 0 / 3.7e-9 / 0 | 9.5e-7 / 2.5e-7 | 0 / 7.6e-9 |
| 5 | 1.4e-4 / 2.0e-4 / 4 | 3.2e-5 / 8.8e-5 / 2 | 1.4e-4 / 2.8e-4 / 9 | 4.1e-5 / 1.1e-4 / 5 | 9.5e-7 / 3.0e-7 | 0 / 1.9e-8 |
| 10 | 4.0e-4 / 1.0e-3 / 198 | 2.6e-4 / 6.2e-4 / 138 | 6.8e-4 / 1.9e-3 / 309 | 1.9e-6 / 7.1e-4 / 143 | 2.4e-6 / 1.7e-6 | 4.8e-7 / 3.8e-8 |
| 20 | 1.2e-4 / 4.4e-3 / 2,220 | 1.6e-4 / 3.4e-3 / 1,917 | 1.8e-3 / 5.7e-3 / 2,608 | 5.0e-3 / 3.6e-3 / 2,005 | 3.1e-5 / 1.6e-5 | 0 / 6.6e-8 |
| 50 | 8.4e-2 / 1.7e-2 / 33,146 | 6.9e-4 / 1.4e-2 / 26,672 | 1.5e-3 / 1.7e-2 / 27,842 | 7.8e-3 / 1.9e-2 / 28,517 | 1.7e-4 / 2.7e-4 | 4.8e-7 / 3.6e-7 |
| 100 | 1.6e-2 / 2.7e-2 / 65,988 | 2.3e-2 / 2.3e-2 / 56,998 | 5.4e-2 / 2.4e-2 / 54,017 | 1.7e-2 / 2.6e-2 / 63,168 | 1.3e-3 / 1.7e-3 | 4.8e-7 / 1.1e-6 |

The tern column would read 0 / 0 / 0 on every row.

### Longer runs (500 steps, warmup 50)

MLX latent-free. Columns give |Δloss| at the step, the relative float-weight difference, and the trits that differ:

| step | GPU run vs GPU rerun | GPU vs CPU |
|---:|---|---|
| 10 | 7.3e-5 / 7.6e-5 / 6 | 1.7e-4 / 1.4e-4 / 6 |
| 20 | 2.2e-4 / 7.9e-4 / 321 | 7.0e-4 / 8.4e-4 / 258 |
| 50 | 6.3e-4 / 1.2e-2 / 8,873 | 1.3e-3 / 1.3e-2 / 9,223 |
| 100 | 0.326 / 3.9e-2 / 80,884 | 0.115 / 4.4e-2 / 92,268 |
| 200 | 0.393 / 0.24 / 141,775 | 1.2e-2 / 0.15 / 144,726 |
| 300 | 0.096 / 0.24 / 181,880 | 4.3e-4 / 0.22 / 182,154 |
| 500 | 0.058 / 0.26 / **197,250 (49 %)** | 4.9e-4 / 0.24 / **198,368 (49 %)** |

- Final train loss for GPU / GPU rerun / CPU: 4.117 / 4.174 / 4.117. The mean over the last 50
  steps is 4.176 / 4.248 / 4.186.
- Each run changed about 197k trits from the init. Only 37–38 % of those changes are common to
  the two runs. At step 100 it is 41 %, and at step 20 it is 89–90 %.

tern, 500 steps (`auto` vs `gpu` vs `cpu`, 10 threads): see the table below.

| condition | wall | log (500 step lines + evals) | model arrays | trit states | values differing |
|---|---:|---|---|---|---|
| `auto`, 10 threads (reference) | 61 s | — | — | — | — |
| `gpu`, 10 threads | 187 s | identical | 71/71 | 28/28 | 0 / 1,558,124 |
| `cpu`, 10 threads | 572 s | identical | 71/71 | 28/28 | 0 / 1,558,124 |

The train loss went from 9.054 to 3.974 at step 500, with 567,657 trit flips in total, the same
in all three runs. The divergence curve is 0 at every step: each step's log line (loss sum,
flips, saturations, changed parameters) is identical. The CPU run's wall time reflects a load
average of about 40 from other jobs.

## Where MLX's differences come from

- **GPU vs CPU.** These are different kernels: matmul tiling, reduction trees and the fused
  softmax/attention, so the sums are added in different orders. They already differ at step 1
  (163k of the floats, max 3e-4).
- **Micro-batches.** The sums are split differently: Σ over 8 rows vs (Σ over 4) + (Σ over 4).
  The mean of the micro-batch means is also a different rounding of the same number. At step 1
  this is ≈1e-8 relative (2 micro-batches).
- **GPU run-to-run.** After step 1 the only parameter that differs between two identical GPU runs
  is `embed.weight` (15–22 values by ~2e-9). It is the backward of the embedding lookup: a
  scatter-add into the rows of repeated tokens, done with float atomics on the GPU, so the
  addition order depends on thread scheduling. A direct check confirms it: 20 GPU evaluations of
  the gradient of `E[idx]` with repeated indices gave 20 distinct results, the CPU gave 1, and a
  plain matmul gradient was identical every time. From step 2 on, the difference spreads to every
  parameter.
- **MLX on the CPU is deterministic** run to run, for both the float and the latent-free
  trainer: 0 differing values after 100 steps. MLX is therefore reproducible as long as nothing
  changes: same device (CPU), same batch split, same build.

## Why ternary amplifies it

In the float model the differences stay at rounding level: 1e-6 relative after 100 steps for a
split or a rerun, and 2e-3 for GPU vs CPU, which drifts more because the kernels differ at every
step. In the latent-free ternary trainer the same 1e-8–1e-5 perturbations grow by four to five
orders of magnitude within 50 steps:

- A trit flips when the accumulator crosses tau, and the stochastic rounding of the trit2
  accumulator is a floor. Both are discontinuous, so a 1e-9 difference that lands near a
  threshold becomes a whole trit or a whole accumulator level.
- A flipped trit changes the forward pass, so the next step's gradients differ by O(1) in that
  layer.

The number of differing trits grows by about 10x per 10 steps early on (5 → 200 → 2,000 →
30,000) and then saturates near half of the trits that training moves. After 500 steps, two
identical GPU runs share only 37 % of their trit changes. The loss stays statistically the same
(within 0.06 nats here, inside the ±0.1-nat seed-to-seed noise of this preset, docs/integer_trainer.md), but the weights are a different model.
Reproducing a latent-free MLX run bit for bit is not possible on the GPU, even on the same
machine.

## Conclusion

- **tern**: bit-identical in every condition tried. That covers CPU vs GPU vs `auto`, 1 vs 10
  threads, reruns on CPU and GPU, and data-parallel splits over 1/2/4/8 workers or 2 workers +
  GPU. The check is 100 and 500 steps on the smoke preset: every log line, all 71 model arrays
  (1.56M values) and all 28 trit-state arrays. This follows from the design: every sum is an
  integer sum that cannot overflow (or wraps the same way on both sides), so the order does not
  matter, and the PRNG draws are keyed by (seed, step, index) rather than by visiting order.
- **MLX float model**: not bit-reproducible on the GPU (atomics) or across devices or batch
  splits, but the drift is benign: 1e-6 relative for splits and reruns, 2e-3 for CPU vs GPU
  after 100 steps.
- **MLX latent-free ternary**: the same tiny differences are amplified by the trit thresholds
  into a different model. 13–17 % of the trits differ after 100 steps and 49 % after 500, under
  every non-identical condition: GPU vs CPU, micro-batching, and simply rerunning on the GPU. The
  loss curves agree only statistically.
- **What was deterministic in MLX**: rerunning on the CPU (both trainers), and the first one or
  two steps of a rerun on the GPU or of a 2-way split. Steps 1–2 have identical losses; only
  the embedding gradient differs. So the claim "float frameworks usually aren't" holds for the
  GPU, for changes of device and for changes of batch split, not for a fixed CPU setup.
- Caveats: one seed, the smoke preset only, MLX not compiled (`mx.compile` was not measured), and
  a shared machine (which affects timings only, not results).
