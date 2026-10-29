# The Apple Neural Engine for the integer hybrid: a feasibility study

Can the Neural Engine (ANE) of the M4 Pro speed up next6-l8's integer inference and still return the exact
integers? Can tern drive it? Everything below was measured on this Mac: M4 Pro, macOS 26.1, coremltools 9.0, Core
ML through a C shim, with a GPU training job running at the same time (except where a short GPU hold is noted).

**Summary.**

- **Access.** Core ML is the only public way to reach the ANE. MLComputePlan reports where each op will run. tern
  can drive it through its FFI and a small ObjC shim.
- **Arithmetic.** The ANE's int8 path (int8 weights and int8 activations, W8A8) accumulates integers exactly; the
  probes reach 2^25.6. The output is always fp16, so a result is exact only when |y| ≤ 2047. The fp16 path has a
  wide accumulator, but every partial sum must stay below 2^15.
- **Per op.** Only the score product fits that window as it is: |n_q·n_k| ≤ 16·96 = 1536. It is exact provably, and
  a prototype checks it bit for bit from tern.
  - The projections need 4 pieces plus a per-element fallback. That lands at GPU parity.
  - The cube can't be split cheaply.
  - P·v̂ would need about 40-bit sums.

| op | exact on the ANE? | speed against the GPU | verdict |
|---|---|---|---|
| FFN cube (xy16 · C8, K = 6400) | only with ≥ 12 pieces, and even then 75–80 % of the elements need a fallback | far slower | **no-go** |
| projections qkv / o / xy (int8 · int8, K = 768) | checked scheme: 4 pieces (base-16 digits of x and W); 99.9 % of elements exact, the rest recomputed. A provable scheme needs 24 pieces | 4 pieces: qkv 2.2 ms vs immh 2.4 ms, o 1.07 vs 0.81, xy 0.42 vs 0.24 (4096 rows), plus recombination | **no-go**: about 4 % of a 32K prefill at best, only if fully overlapped |
| scores n_q · n_k (levels −4..4, DH 96) | **yes, provably, in one product** (bit-identical: prototype + test) | products alone 2.6–2.8 TMAC/s vs GPU `ps_qk` ~1.0 TMAC/s with its epilogue; bound by the fp16 score output (~55 GB/s) | **exactness go; speed conditional**: only if overlapped with `ps_pv`, upper bound ~10 % of prefill |
| P·v̂ | no (p·s′ needs ~40 bits; an fp16 output holds 11) | — | **no-go** |
| decode (any op) | — | 0.13 ms floor per call, ×36 calls per token, against 5.6 ms per token today | **no-go** |

## Access

**Core ML** (public): `MLModel` from an `.mlpackage` written by coremltools (or compiled on device by
`MLModel compileModelAtURL:`), compute units `CPU_AND_NE`. The ANE runs only the ops Core ML's planner gives it.
Everything else falls back to the CPU silently, so every model here is checked with **MLComputePlan** (macOS 14.4+:
the preferred device of every op, from Python via `coremltools.models.compute_plan` and from C via the shim's
`ane_plan_count`).

The planner's choices are not monotone in size. `scripts/research/ane/probe_threshold.py` gave these placements
for the W8A8 conv:

| shape | placement by M (rows) |
|---|---|
| K 768, N 2304 | M = 1 CPU; 8 ANE; 32–128 CPU; ≥ 256 ANE |
| K 768, N 768 | ANE from 512 rows |
| K 768, N 160 | CPU up to 1024 rows; ANE at 4096 |

A 2-D `matmul` of 256 × 768 × 768 goes to the CPU. The score matmul goes to the CPU up to 1 × 1024 × 1024 and
8 × 128 × 1024, and to the ANE from 8 × 512 × 2048.

Timing confirms the placement. The same 16384 × 768 × 2304 W8A8 model takes 2.36 ms with CPU+ANE, 18.0 ms CPU-only
and 14.5 ms CPU+GPU. The score model takes 1.25 ms with CPU+ANE and 5.8 ms CPU-only. `powermetrics` (the ANE power
counter) needs root and was not used.

**MPSGraph, BNNS**: MPSGraph runs on Metal devices (the GPU), and BNNS / BNNSGraph is Accelerate on the CPU. Neither
documents an ANE path. This was not measured further, since Core ML is the documented route to the ANE.

**Private APIs** (`AppleNeuralEngine.framework`: `_ANEClient`, `_ANEModel`, `_ANERequest`; reverse-engineered by
e.g. tinygrad's ANE work) would skip Core ML's planner and allow hand-built programs. They are undocumented and
change between OS releases, and some paths need entitlements. They would not change the arithmetic below: the
hardware's tensors are fp16 or int8, and there is no int32 output. Not pursued.

**From tern**: `examples/ane/ane_shim.m` is a ~420-line ObjC shim with a C ABI of int64 / pointer / C-string
arguments only, so tern's `extern` (LANGUAGE.md §16) calls it directly, interpreted and compiled. It does the
following:

- Loads an `.mlmodelc`, or compiles an `.mlpackage` on device first.
- Keeps IOSurface-backed fp16 input and output buffers. A `CVPixelBuffer` `OneComponent16Half` is Core ML's
  zero-copy path; plain `MLMultiArray`s cost 1.4–3× the time below.
- Passes the output buffer as `outputBackings`, so predictions write into it.
- Moves whole tensors as `.npy` files (`save_tensor` / `load_tensor`), because tern's FFI passes no buffers.
- Reports, per element, whether an output is an exact integer.

A real integration would want a runtime builtin that hands a tensor's storage to the shim instead of files.

## Arithmetic

The probes (`scripts/research/ane/probe_arith.py`, `probe_acc2.py`, `probe_int8.py`, `probe_acc32.py`,
`probe_random.py`) run rows of known integers through a 1×1 conv (= a matmul, the ANE's native op). The shapes are
large enough that the plan says Neural Engine, and the results are compared with exact numpy products.

**fp16 path** (fp16 activations, fp16 or int8 weights dequantized in the graph):

- Inputs are fp16, so they are exact integers only for |v| ≤ 2048. Products are exact.
- The accumulator is wider than fp16. 1024 + 2^−10 − 1024 = 2^−10 exactly, so it keeps at least 21 significant
  bits. 2048 + 1 → 2049 internally.
- But a partial sum ≥ 2^15 overflows: 16384 + 16383 − 16384 − 16382 gives inf, and 2^15 + 1 − 2^15 gives a silent 0.
  24576 + 1 − 24576 is still exact.
- The output is fp16: 2049 comes out as 2050 and 4097 as 4096. Outputs ≥ 2^15 come out as inf (65504 → inf).
- A `cast` to fp32 at the end changes nothing: the conv has already rounded.

**int8 path (W8A8)** (`quantize` → int8 activations, int8 `constexpr` weights, both on the ANE):

- The accumulation is exact past 2^24. 127² · 3190 = 51.5M (2^25.6), then −127² · 3190, then + 127·rem: all 24
  remainders exact. This is consistent with an int32 accumulator. The model's worst partial is 127² · 6400 = 2^26.6.
- The output is still fp16: 17 · 127 = 2159 → 2160, and 260096 → inf.
- **The check "finite and |r| ≤ 2047 ⇒ r is the true integer" is sound here.** 3 distributions × 3.1M elements
  (uniform ±127, digits ±8, Gaussian σ 30), plus adversarial rows with 6.1M partial sums: 0 claimed-but-wrong and 0
  small-but-not-exact.
- In the fp16 path, the same check has 0 claimed-but-wrong in those runs, but it is unsound in principle (the silent
  0 above).

**CPU fallback is not exact either.** Core ML's CPU fp16 kernel accumulates in fp16: 2^11 + 1 − 2^11 = 0, and 2049
ones sum to 2048. An op the planner moves to the CPU loses exactness above 2048. It does not raise an error.

So the exact window of an ANE product is:

- **int8 path**: int8 operands, any K tested (≤ 6400), and the output **|y| ≤ 2047**.
- **fp16 path**: integer inputs ≤ 2048, every partial sum < 2^15, and the output ≤ 2047. A worst-case bound Σ|x||w|
  ≤ 2047 covers all three, and also covers a CPU fallback.

## Exact schemes per op

The real operands (`scripts/research/ane/acts.py`) come from the reference decoder (`tern/intref_hybrid_decode.py`)
on 256 tokens of `data/next-pile-val32k`, layers 0 / 5 / 11. The weights are **int8**, W8 = rshr(P, 8) with
|W8| ≤ 127. The checkpoint's matrices are not ternary.

Typical sizes at layer 5:

| product | mean \|x\| | mean \|W\| | mean \|y\| | max \|y\| |
|---|---|---|---|---|
| qkv | 26 | 10 | 14.6k | 159k |
| o | 19 | 10 | 12k | 126k |
| xy | 29 | 11 | 16k | 115k |
| cube | 189 (\|xy16\| ≤ 2025) | 11 | 305k | 5.3M |

A piece is x's digit d_x times W's digit d_w. Its output must be ≤ 2047.

| product | split (pieces) | pieces exact | elements with every piece exact | worst case |
|---|---|---|---|---|
| qkv / o / xy | none (1) | 4–12 % | 4–12 % | 12.3M |
| qkv / o / xy | x base 16 (2) | 65–96 % | 41–93 % | 774k |
| qkv / o / xy | x and W base 16 (4) | 99.93–100 % | **99.70–100 %** (qkv / o 99.9) | 49152 |
| cube | xy16 base 64, C8 base 16 (4) | 71–73 % | 14–15 % | 1.6M |
| cube | xy16 base 8, C8 base 8 (12) | 92–93 % | 20–24 % | 102k |

- **Projections.** Use the int8 path with base-16 digits of x and W: x = 16x_h + x_l and W = 16W_h + W_l, every
  digit within −8..8. The result is y = 256 y_hh + 16 (y_hl + y_lh) + y_ll. One ANE call does all four: x's digits
  stacked along the rows, W's along the outputs (2M × K × 2N, 4× the MACs).
  - The 0.1 % of elements with a piece over 2047 are recomputed (768 MACs each, about 1.3M elements over a 32K-token
    prefill's 12 layers).
  - A **provable** split needs |d_x|·|d_w|·768 ≤ 2047. That is x in base-5 digits (4) times W in trits (6), 24
    pieces, which is 24× the MACs.
- **Cube.** xy16 is int16, and 6400 terms of it per output leave no cheap split: at 12 pieces, three quarters of the
  elements still need the fallback. No-go.
- **Scores.** q̂ and k̂ are levels −4..4 (qlevels = KVQ = 4), so |n_q · n_k| ≤ 16 · 96 = 1536, and every partial sum
  is too. One fp16 matmul is exact by that bound alone, on the ANE and even on Core ML's CPU fallback. The GPU then
  applies the epilogue S = rshr(d q_s k_s isq, 23) as today.
- **P·v̂.** O = Σ_j p_j s′_j n_j with p up to 2^26 (pbits) and s′ an int32 scale. The GPU already needs 17-bit
  pieces in fp32 matrix units. An int8 piece carries 7 bits, and its output is limited to 2047, which allows at most
  4 keys per output (127 · 4 · L_c ≤ 2047). That means thousands of partial outputs per element. No-go.

## Speed

`scripts/research/ane/bench_c.py` builds the models and times them through the shim (`bench_ane.c`). Each time is
20 predictions after a warm-up, with IOSurface buffers, output backings and no Python on the path. The GPU numbers
are immh from docs/gpu_training.md and MLX float16 (`mlx_gemm.py`, during a short GPU hold).

**GEMMs, ANE**:

| M × K × N | fp16 | W8A8 | W8A8, plain arrays |
|---|---:|---:|---:|
| 8 × 768 × 2304 | 0.140 ms | 0.127 ms | 0.127 ms |
| 512 × 768 × 2304 | 0.283 ms (3.2 TMAC/s) | 0.188 ms (4.8) | 0.317 ms |
| 2048 × 768 × 2304 | 0.618 (5.9) | 0.437 (8.3) | 0.792 |
| 4096 × 768 × 2304 | 1.020 (7.1) | 0.759 (9.6) | 1.568 |
| 16384 × 768 × 2304 | 3.607 (8.0) | 2.504 (11.6) | 5.247 |
| 4096 × 768 × 768 | 0.489 (4.9) | 0.396 (6.1) | 0.739 |
| 4096 × 768 × 160 | 0.272 (1.9) | 0.275 (1.8) | 0.463 |
| 4096 × 6400 × 768 | 10.12 (2.0) | 3.497 (5.8) | 4.986 |

- The ANE's raw int8 rate is 4× the GPU's: 11.6–12.3 TMAC/s against immh's ~3.0 and MLX's 2.8 TMAC/s.
- The fixed cost is ~0.13 ms per call, so a prediction needs thousands of rows to pay off.

**The exact 4-piece projections** (one W8A8 call of 2M × 768 × 2N):

| product (4096 rows) | ANE 4 pieces | GPU immh | MLX fp16 |
|---|---:|---:|---:|
| qkv 4096 × 768 × 2304 | 2.21 ms (3.3 TMAC/s of the exact product) | 2.30–2.48 ms | 2.57 ms |
| qkv at 8192 rows | 4.15 ms (3.5) | | |
| o 4096 × 768 × 768 | 1.07 ms (2.3) | 0.80–0.81 ms | 1.04 ms |
| xy 4096 × 768 × 160 | 0.42 ms (1.2) | 0.24–0.25 ms | 0.50 ms |

These ANE times are before the recombination: four fp16 outputs per element, 8 bytes against the GPU's 4, about
0.6 ms of GPU traffic per 4096 rows for all three products. They are also before the fallback. **Parity at best.**

**The score product, ANE** (8 heads, 2.6–2.8 TMAC/s; bound by writing the fp16 scores):

| H × Tq × Tk (DH 96) | IOSurface | plain arrays |
|---|---:|---:|
| 8 × 512 × 2048 | 0.507 ms (1.6 TMAC/s, 33 GB/s of scores) | 1.19 ms |
| 8 × 1024 × 4096 | 1.278 ms (2.5, 53 GB/s) | 4.03 ms |
| 4 × 2048 × 8192 | 2.287 ms (2.8, 59 GB/s) | 6.32 ms |
| 1 × 4096 × 16384 | 2.620 ms (2.5, 51 GB/s) | 5.96 ms |

MLX's fp16 batched matmul on 8 × 1024 × 96 × 4096 takes 1.28 ms (2.5 TMAC/s), the same rate.

**Concurrency** (a short GPU hold, the ANE benchmark and `mlx_gemm.py` at once): the ANE kept its rates while MLX ran its GEMMs. The qkv W8A8 call
took 2.35 vs 2.37 ms, and the scores 1.20 vs 1.20 ms. The GPU slowed only where both streamed large outputs: MLX's
score matmul went from 1.28 to 1.68 ms while the ANE wrote scores. The other ANE numbers above were taken with the
training job on the GPU.

### End to end (estimates from the measurements above)

32K prefill today is 7.77 s: `ps_qk` 1.91 s, `ps_pv` 3.10 s, the rest 2.76 s. 256K prefill is 382 s. next6-l8 has
36 global and 60 local (W 512) heads.

- **Projections on the ANE.** At 32K, the GPU's qkv + o + xy take 3.45 ms per 4096 rows per layer, 0.33 s in all
  (the cube is another 0.64 s). The ANE's 4-piece version takes about as long. The GPU saves at most 0.33 s − 0.06 s
  of recombination ≈ **0.27 s (3.5 %) at 32K and ~2.2 s (0.6 %) at 256K**, and only if the ANE work is fully hidden.
  Hiding it needs a wavefront schedule over chunks and layers: within a layer, qkv, attention, o and the FFN depend
  on each other in sequence. Not worth it.
- **Scores on the ANE.**
  - Work: 1.95·10¹² MACs at 32K and 1.2·10¹⁴ at 256K. On the ANE that is ~0.75 s and ~46 s, or 41 GB and 2.5 TB of
    fp16 scores at ~55 GB/s.
  - The GPU's `ps_qk` spends "about half" of its time on the products. The other half (the int64 epilogue, the
    stores) stays. The GPU then reads the fp16 dots, which adds ~0.2 s at 32K and ~12 s at 256K.
  - If the ANE computes head pass g + 1's dots while the GPU runs pass g's `ps_st` / `ps_pv`, the bound is a saving
    of ~0.75 s of 7.8 s at 32K and ~35–50 s of 382 s at 256K (**≤ ~10 %**). The ANE would just keep pace at 256K.
  - That needs a `ps_qk` epilogue kernel over precomputed dots, IOSurface-backed Metal buffers shared with Core ML,
    a static-shape model per pass shape (the ANE takes enumerated shapes only), and DRAM contention, which was
    measured at ~30 % on the GPU's side when both stream.
  - Worth a follow-up only if `ps_qk` is restructured anyway.
- **Decode.** Each token needs 36 GEMM calls (the cube can't go). At the 0.13 ms floor that is 4.7 ms of fixed cost
  alone, against today's 5.6 ms per token for everything. The score matvec reads fp16 K (2 bytes) where the GPU
  reads 4-bit K. **No-go.**

## Prototype

`examples/ane/ane_scores.tern` computes one chunk's score product on the ANE and compares it with tern's own int64
`@`. The chunk is 8 heads × 512 queries × 2048 keys at DH 96, with random levels −4..4 plus the ±1536 worst cases.

```sh
clang -fobjc-arc -dynamiclib -O2 -framework Foundation -framework CoreML -framework CoreVideo \
      -o build/ane/libane_shim.dylib examples/ane/ane_shim.m
uv run python -m tern examples/ane/ane_scores.tern            # or: python -m tern.compiler ... --run
# ops on the Neural Engine: 1 elsewhere: 0
# scores: 8388608 not exact: 0 different from tern's @: 0
# max |d|: 1536 d[0][0][0..2]: 1536 -1536
# ANE scores bit-identical
```

- The model, `examples/ane/scores_h8_q512_k2048.mlpackage`, holds no weights. `examples/ane/make_models.py` writes it
  with coremltools, and the shim compiles it on device, so running needs no coremltools.
- `tests/test_ane.py` runs the program interpreted and compiled, both bit-identical and with the same output. It
  skips without macOS on Apple Silicon, Core ML, clang, or a compute plan that puts the product on the ANE.

## Files

- `examples/ane/`: the shim, the prototype, the model and its builder.
- `scripts/research/ane/`: the probes and benchmarks behind the tables.
  - `anelib.py`: helpers.
  - `probe_place.py`, `probe_threshold.py`: placement.
  - `probe_arith.py`, `probe_acc2.py`, `probe_int8.py`, `probe_acc32.py`, `probe_random.py`: arithmetic.
  - `probe_scores.py`: the score product.
  - `acts.py`: the real operands' piece statistics, run with uv.
  - `bench_py.py`, `bench_c.py` + `bench_ane.c`: speed.
  - `mlx_gemm.py`: the GPU reference.
- The probes need coremltools, which the project's environment doesn't have. Run them with
  `uv run --with coremltools python ...`, or from a venv with `coremltools numpy`. They write their models to
  `build/ane/`.
