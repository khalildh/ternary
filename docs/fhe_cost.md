# Encrypted inference: a cost model, GPT-2 vs the integer hybrid

Question: could this repo's models run encrypted inference faster than the
[Perseus speedrun](https://github.com/gladia-research-group/perseus/tree/speedrun)? That benchmark runs GPT-2 (124M)
under CKKS at 128-bit security on one RTX PRO 6000. Its records (2026-10-26) are Prefill-128 12.20 s and Decode-8
2.325 s/token, with KL bounds against float64 GPT-2. Its weights are fixed, so our models can't enter. The question here
is whether our architecture would be cheaper under encryption, answered by counting before writing any FHE code.

`examples/fhe_cost.tern` counts both models the same way:

```sh
uv run python -m tern examples/fhe_cost.tern                  # defaults below; key=value to change any of them
uv run python -m tern examples/fhe_cost.tern lb=12 kvq=0 sweep=0
```

## The model

**CKKS.** Each op is given a multiplicative depth in levels and the number of ciphertexts it reads and writes
(ceil(values / slots), slots = 2^15 at N = 2^16; `cplx=2` for Perseus's complex packing). A greedy placer bootstraps
an op's inputs when the op would exceed `lb` (the levels left after a bootstrap), and bootstraps inside any op deeper
than `lb`. Bootstraps dominate CKKS latency (Perseus: two to three orders of magnitude above any other op), so the
bootstrap ratio is used as the time ratio. Rotations and key switching are not counted.

Depths (defaults, all options): LayerNorm 15, RMSNorm 14 (square 1, inverse square root 12, product 1), softmax 17
(exp 6, reciprocal 10, product 1), GELU 7 (Perseus fits Chebyshev series of degree 63-255, i.e. depth 6-8), a
plaintext matrix product 1, a ciphertext product 1, a sign (comparison) 10.

What folds away:
- Norm gains and biases, every per-channel weight scale, and RoPE fold into the plaintext matrices. RoPE folds because
  positions are public.
- The hybrid's int8 roundings (`inorm`'s absmax quantization, `quant(O)`, the codes' CQ levels) become identity. This
  is the real-valued model the integer one approximates. Its KL cost is not measured here.
- The hybrid's MLP RMSNorm drops out. The triadic FFN normalizes each half of its code projection p = W x to unit
  length, so x's scale cancels. The FFN is then p = W x, the outer product of the halves (one ciphertext product), the
  ternary cube, and a row scalar 1 / (|p_x| |p_y|) from one inverse square root on a parallel branch.

Circuits per block (critical path):

| | attention | FFN | block |
|---|---|---|---|
| GPT-2 | LN 15, qkv 1, scores 1, softmax 17, PV 1, o 1 = 36 | LN 15, fc 1, GELU 7, proj 1 = 24 | **60** |
| hybrid as trained (`kvq=1`) | RMS 14, qkv 1, ternary K / V 23, scores 1, softmax 17, PV 1, o 1 = 58 | p 1, rsqrt branch 14, scale 1 = 16 | **74** |
| hybrid with real K / V (`kvq=0`) | 35 | 16 | **51** |

The ternary K / V quantization (`intref_hybrid.ternary`: sign(z) [2 dh |z| > Σ|z|] · scale) needs |z| and a threshold:
two comparisons, 23 levels on the path to the scores.

**TFHE.** This counts the exact integer model as specified, with every nonlinear elementwise op as at least one
programmable bootstrap (wide ops, at 16-32 bits, cost many). It also counts what trit queries (`qlevels=1`) move onto
2-bit lookups.

**Calibration.** At `lb=9` the GPT-2 circuit gives 130 bootstraps per decode token and 393 per prefill. Perseus's own
plans have 120 refreshes per token (FittedDecode) and 460 per prefill (BabyStepPrefill). The model is in the right
range, so the ratios below are meaningful, but the absolute values are not predictions.

## Results (defaults: prompt 128, GPT-2 vs the d768 hybrid: 12 layers, 8 heads, F 80, vocab 32768)

| lb | decode/token: GPT-2 / hybrid / real-KV | prefill: GPT-2 / hybrid / real-KV |
|---|---|---|
| 6 | 179 / 259 / 163 | 645 / 548 / 260 |
| 8 | 178 / 210 / 138 | 537 / 428 / 212 |
| 9 | 130 / 209 / 137 | 393 / 437 / 221 |
| 10 | 118 / 187 / 115 | 357 / 369 / 153 |
| 12 | 90 / 168 / 99 | 213 / 361 / 152 |
| 14 | 88 / 147 / 99 | 213 / 321 / 177 |

Projected from Perseus's records at `lb=9`:

| | GPT-2 | hybrid | hybrid with real K / V |
|---|---|---|---|
| decode | 2325 ms/token | 3738 ms/token | 2451 ms/token |
| prefill | 12.2 s | 13.6 s | 6.9 s |

The placer is greedy, so counts are not monotone in `lb`. Read the ranges, not single cells.

TFHE: about 2.7M nonlinear ops per token for both models (`prompt=128`). Most of them are the d·T products of the
scores and of P V. Matching 2.325 s/token would need about 1.1M ops/s. Published GPU TFHE throughput is in the range of
10^4-10^5 small-precision bootstraps per second, and wide ops cost several each. Trit queries move 45% of the hybrid's
ops onto 2-bit lookups, but the wide remainder still needs about 640k/s. The exact-integer route is not competitive.

## Findings

1. **Ternary weights buy no CKKS depth.** In slot-packed CKKS a matrix product multiplies by plaintext diagonals. A
   diagonal of ±1 / 0 still has to be encoded at a scale and rescaled, because the encoding's rounding noise sets the
   scale, not the weights' precision. The per-channel scales fold into it anyway. Linear layers cost one level in both
   models. A possible exception, not modeled: a coefficient-encoded ternary product (integer coefficients, no rescale)
   placed where a bootstrap already has the message in coefficient form, between SlotToCoeff and ModRaise.
2. **The triadic FFN is the real win.** It has no activation function, and its normalization makes the MLP norm
   redundant: 16 levels against GPT-2's 24. With 8 heads instead of 12 (smaller score tensors), the hybrid with real
   K / V needs **0.4-0.85× GPT-2's prefill bootstraps** across `lb` 6-14 (0.56× at 9).
3. **The ternary K / V quantization erases the win.** It needs two comparisons under encryption, 23 levels per block.
   As trained, the hybrid needs 1.2-1.9× GPT-2's decode bootstraps and 0.85-1.7× its prefill bootstraps.
4. **Decode is at parity at best** (real K / V: 0.8-1.1× GPT-2). In decode every tensor fits in one ciphertext, so the
   count follows depth, and 51 levels against 60 is not enough to change it much.

So: not faster on Perseus's benchmark, which fixes GPT-2. A hybrid trained with real-valued K / V could prefill
encrypted in roughly half GPT-2's bootstraps, with decode about even. Whether that is worth it depends on that model's
quality (not measured) and on a real backend.

## Test: switching the K / V quantization off (d192, 1M tokens)

The question for the next pretraining: can one model keep the two-trit K / V cache in plaintext and skip the
quantization under encryption? `hybrid_int_train` `kvdrop=P` (CPU path, `TERN_DEVICE=cpu`) uses raw K / V on P% of
the steps, and its evaluations also report the loss with raw K / V (`valraw`; `valraw=1` adds it at `kvdrop=0`). Three
runs on TinyStories (the default shape: d192, 4 layers, 4 heads, F 40, KVQ 4, batch 8 × 256, seed 1, 1M tokens, on a
4-core x86 container):

```sh
TERN_DEVICE=cpu ./build/hybrid_int_train train runs/kv-base tokens=1000000 seed=1 valraw=1
TERN_DEVICE=cpu ./build/hybrid_int_train train runs/kv-drop25 tokens=1000000 seed=1 kvdrop=25
TERN_DEVICE=cpu ./build/hybrid_int_train train runs/kv-drop100 tokens=1000000 seed=1 kvdrop=100
```

| run | val, quantized K / V | val, raw K / V |
|---|---|---|
| baseline (quantized every step) | 3.1091 | 3.1049 |
| kvdrop=25 | 3.1120 | 3.1065 |
| kvdrop=100 (raw every step) | 3.0960 | 3.0892 |

- A model trained only with quantized K / V evaluates **0.004 nats better** with raw K / V. The quantization is a
  noisy stand-in for the values the straight-through gradient trains, so removing it costs nothing here.
- Dropout buys nothing: 25% is within 0.003 of the baseline in both modes. Raw throughout is 0.013 ahead (one seed:
  within noise).
- So at this scale, no training change is needed: train as now, drop the quantization when running encrypted.
- Not shown at scale. A larger model trained longer might come to rely on the quantization (ternary K zeroes small
  entries). The test is an evaluation of an existing d768 checkpoint with and without it. That needs an eval-only
  switch (`valraw` is in the training loop only) and the GPU kernels' support (the CPU path only for now).

A measured block: [fhe_block.md](fhe_block.md) (one d192 block under CKKS: 10 bootstraps, as this model predicts).

## Not modeled / next

- An optimal bootstrap placer (a DP over the block DAG) in place of the greedy one. Rotation and key-switch counts.
  Sparse-slot bootstraps (cheaper when few slots are used). Perseus's last-block-last-position trick.
- The KL cost of dropping the hybrid's int8 roundings, and the quality of a hybrid trained without K / V quantization
  (`kvq` off in training).
