# The float-free trainer on the Apple GPU

`examples/train_int.tern` (docs/integer_trainer.md) can use the GPU with **bit-identical**
results: every value is an integer and every GPU kernel computes the same integer formula as the
CPU, so the order of summation cannot change a bit (integer addition is associative; int32 /
int64 sums wrap modulo 2^32 / 2^64 on both sides). Switch:

```sh
TERN_DEVICE=auto ./train_int ...   # products large enough to win go to the GPU, + the tern GPU ops
TERN_DEVICE=gpu  ./train_int ...   # every routed product on the GPU (what the tests use)
TERN_DEVICE=cpu  ./train_int ...   # default: CPU only
```

`TERN_METAL_LOG=1` prints one line per GPU product (wall, encode and GPU time);
`TERN_GPU_LOG=1` one per tern `gpu parallel for`. `TERN_PARALLEL=cpu` runs the tern GPU loops on
the CPU cores instead (same bits).

## What runs where

| op (per step) | GPU kernel | written in | auto threshold (multiply-adds) |
|---|---|---|---|
| `ibitlinear_seq` (BitLinear forward, T tokens) | `mm_*` ternary matmul (tern/metal/matmul.metal) + CPU rescale | hand-written Metal | 2^34 (the multicore NEON kernel keeps up, see below) |
| `matvec_t` (dx = Wᵀe) | `transpose_idx` + `mm_*` (`rt_matmul_t_gpu`) | hand-written Metal | 2^26 |
| `outer_acc8` (int8 dW = Σ_t e_t ⊗ x_t) | `gemm_i8` (tern/metal/igemm.metal), int32 sums like SDOT | hand-written Metal | 2^27 |
| `ihead_seq` (tied int8 head logits) | `gemm_i8_b8` + CPU rescale | hand-written Metal | 2^26 |
| `ihead_bwd` (dh and dE) | `gemm_s_b8` + `gemm_s` (int64, the rshr pre-scale applied while loading tiles), **one command buffer** | hand-written Metal | 2^26 |
| `iqerr8`, `iqerr8w` (stochastic int8 error quantizers, lowbias32 PRNG) | `gpu parallel for` / `gpu parallel max` | **tern** (examples/int_gpu.tern) | with auto / gpu |
| `iaddc`, `imul_bwd`, `ierr_rescale` (saturating elementwise) | `gpu parallel for` / `gpu parallel sum` | **tern** | with auto / gpu |
| trit update, RMSNorm fwd/bwd, attention, RoPE, SiLU, loss, param rule | CPU (C, partly multicore) | — | — |

The routed builtins decide inside the C runtime (`rt_gpu_route`, tern/rt_metal.m), so the tern
program is unchanged for them; their argument checks (int8 ranges, accumulator bounds) and
error messages are the CPU's. The tern-written ops are selected in train_int.tern (`TG`, from
`TERN_DEVICE`); they return their saturation counts, which the program adds to `isat_count()`.

## Bit-exactness evidence

- `tests/test_gpu_training.py`: every routed builtin on awkward shapes (T = 5, 77, 130; widths 24,
  40, 64, 52, 70, 176; vocab 40, 67, 131: none a multiple of the 64-row / 3-column / 16-token
  tiles) with `TERN_DEVICE=gpu` == `TERN_DEVICE=cpu` == the interpreter, and the log proves the GPU
  ran them; the tern ops == the C builtins (GPU and `TERN_PARALLEL=cpu`) on 3 shapes; the bit
  builtins on edge values (±INT_MAX, ±2^62, 2^31 boundaries of the multiply fast path, shifts
  0..63) interpreter == CPU == GPU; and 3-step micro-model trainings (int8 and ternary dW errors)
  with `TERN_DEVICE=gpu` and `=cpu`: log (losses, flips, saturations, changes, evals), all 71
  model arrays and all 28 trit-state arrays identical to tern/intref_trainstep.py.
- Smoke preset (dim 128, 2 layers, vocab 8192, B = 16, T = 256), 5 steps: CPU and GPU runs give
  the same log and identical model / accumulator files.
- 91M preset (dim 768, 12 layers, vocab 8192, B = 16, T = 256): see the table below.

## Speed

Measured on an Apple M4 Pro (14 cores) shared with many other jobs (load average 40–60, other
processes using the GPU too), so absolute numbers are noisy; the ratios are the useful part.

RESULTS_TABLE

**Per op** (examples/bench_gpu_ops.tern, T = 4096 tokens, best of 5, µs; C = the single-threaded
C builtin, tern = the `gpu parallel for` version; all bit-exact):

| n (width) | iqerr8 C / tern | iaddc | imul_bwd | ierr_rescale |
|---|---|---|---|---|
| 128 | 1126 / 2820 | 331 / 1788 | 9430 / 6522 | 5801 / 5116 |
| 768 | 12740–29736 / 5453 | 3430–7770 / 8743–9170 | 35637 / 9473 | 14112–15190 / 12086–17725 |
| 2048 | 16236 / 11008 | 27004 / 23762 | 141162 / 62725 | 70743 / 36883 |

At these sizes the tern GPU ops are 1–4x faster than the single-threaded C (the GPU wins by
parallelism, not by kernel quality: one thread per element, each launch ~0.2–1 ms of overhead
here); at small widths the C builtin wins (n = 128: iqerr8 and iaddc). Used only with
`TERN_DEVICE=auto` / `gpu`, where the trainer's tensors are large.

**Products** (one 2048 x 768 BitLinear, µs, CPU = multicore NEON kernels, GPU = Metal, incl.
the ~0.2 ms submission):

| T | fwd CPU / GPU | matvec_t CPU / GPU | outer_acc8 CPU / GPU |
|---|---|---|---|
| 16 | 142 / 777 | 282 / 371 | 344 / 405 |
| 64 | 243 / 374 | 1034 / 595 | 779 / 684 |
| 256 | 1026 / 1267 | 3729 / 929 | 2531 / 1527 |
| 1024 | 3714 / 3740 | 19385 / 2770 | 9543 / 5312 |
| 4096 | 11831 / 13183 | 85162 / 10382 | 52427 / 15999 |

Hence the auto thresholds: matvec_t from ~2^26 multiply-adds, outer_acc8 from ~2^27, and the
BitLinear forward stays on the CPU (its table-lookup NEON kernel matches the GPU kernel here).
The int64 head GEMMs replace scalar CPU loops and win by far at vocabulary 8192.

## Dispatch overhead and batching

A GPU call costs ~0.15–0.25 ms of submission + wait on an idle GPU (TERN_METAL_LOG: encode
~0.08 ms, the rest is the command buffer round trip), several ms when other processes use the
GPU. `rt_gemm_gpu(jobs, n)` and `rt_matmul_gpu_many` encode several products into **one**
command buffer; `ihead_bwd` uses it for its two GEMMs (one submission instead of two). For the
tiny model a step makes ~45 GPU calls (forward 15, backward 30), for the 91M ~255, i.e. 10 ms
and 50 ms of overhead per step at 0.2 ms each — 1–2% of a step, so per-layer batching (q/k/v
forward, dx + dW of one BitLinear) would save little today; the hooks are there.
The tern GPU loops are one dispatch each (`rt_gpu_lang.m` waits after each); a reduction plus
a loop over the same data is two.

## Language extensions (general, documented in docs/LANGUAGE.md section 13)

- `bit_and`, `bit_or`, `bit_xor`, `bit_shl`, `bit_shr`: binary operations on the 64-bit two's
  complement value of an int, results wrapped into the 40-trit range like `+`; shifts take 0..63
  (else `bit_shl: shift 64 out of range 0..63`). Pure, so allowed in parallel and GPU bodies
  (tern/parallel.py PURE_BUILTINS, tern/msl.py, tern/rt_par.c, interpreter). With them,
  lowbias32 / prng_key are 15 lines of tern (examples/int_gpu.tern), multiplying 16-bit halves
  so every product stays below 2^48.
- GPU `*` fast path (tern/msl.py `t_mul`): when both operands are below 2^31 in magnitude the
  product is one 64-bit multiply (it cannot wrap); otherwise the exact 3^20-split. This makes
  integer kernels written in tern run at native multiply speed on the GPU.

## Gaps

- **Trit update on the GPU**: the weights live in the packed forward layout (3 trits per index
  byte, rows interleaved in blocks of 64) and the per-tensor normalizer needs a u128 sum of
  squares; a tern GPU version would need byte access to `trits` and 128-bit (or two-limb)
  sums. Kept on the CPU (the NEON `update_col64`, multicore).
- RMSNorm forward / backward, RoPE, SiLU, attention and the loss stay on the CPU (C, partly
  multicore); RMSNorm needs a per-row isqrt and bit lengths — expressible now with the bit
  builtins, not done yet.
- tern GPU loops copy nothing (zero-copy views) but each is a separate command buffer; there is
  no way yet to group several `gpu parallel for` loops into one submission.
- The BitLinear forward on the GPU is not faster than the multicore CPU kernel here; a GPU
  forward fused with the rescale and the next op would be needed to gain there.
