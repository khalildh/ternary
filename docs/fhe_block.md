# One integer-hybrid block under CKKS

The measurement behind [fhe_cost.md](fhe_cost.md)'s estimates: block 0 of a trained hybrid (d192, 4 heads, F 40:
`runs/kv-base/step_00489`, the 1M-token TinyStories run of fhe_cost.md's K / V test) decoded under CKKS with OpenFHE on
this repo's cloud container (4 x86 cores, 15 GB). The encrypted output matches the float reference to 5e-5 of
the block's update, in 19 minutes.

| part | file |
|---|---|
| the float block the circuit computes (raw or quantized K / V), checked against the integer forward | `fhe/ref.py` |
| the encrypted decode step, with per-stage decryption against the reference (`--trace`) | `fhe/ckks_block.py` |
| tests (the float block vs the integer one; the trace reference vs the block) | `tests/test_fhe_block.py` |

```sh
uv venv -p 3.10 VENV && VIRTUAL_ENV=VENV uv pip install openfhe numpy    # the openfhe wheel is built for 3.10 only
PYTHONPATH=. VENV/bin/python -m fhe.ref runs/kv-base/step_00489           # float vs integer
PYTHONPATH=. VENV/bin/python -m fhe.ckks_block runs/kv-base/step_00489 --trace           # N = 2^16, ~20 min, 12 GB
PYTHONPATH=. VENV/bin/python -m fhe.ckks_block runs/kv-base/step_00489 --trace --ring 8192   # debug size: insecure, ~2 min
```

Python, not tern: OpenFHE is a C++ library with Python bindings, and tern's FFI is C only.

## The step

The client holds the token's residual vector x (block 0's input: the embedding row) and the K / V cache of the 7 earlier
positions, as earlier encrypted steps would have left it (computed here in plaintext and encrypted). It encrypts them.
The server computes the block and returns x' (encrypted). Raw K / V, no quantization: fhe_cost.md's test showed the
trained model loses nothing without it, and it is the costliest part under encryption.

Folded into the plaintext matrices: the norm gains, RoPE (the position is public), 1 / sqrt(dh), sqrt(D0), and the
triadic FFN's pair expansion. p_x (x) p_y is the product of two 1600 x 192 matrices' outputs, so it costs one ciphertext
product. The MLP RMSNorm drops out, because the codes normalize each half.

Nonlinearities, as Chebyshev series (`EvalChebyshevFunction`, degree 59, 7 levels):
- 1 / sqrt(mean square) on [0.0004, 0.012].
- 1 / (|p_x| |p_y|) on [0.0005, 0.06].
- The softmax: exp(s / 8) on [-2, 2.5], normalized by 1 / x on [0.8, 120]. Then three rounds of p <- p^2 / sum p^2.
  Each sum lies in [1/8, 1], so its reciprocal has a narrow interval (1 / x on [0.07, 1.3]), and no max is needed. The
  first normalization's error is a per-head scale, which the rounds remove.

The intervals come from 48 validation windows, with margin. The sums are rotations over the cache layout.

Layout: 2048 slots, zero padded. A vector sits at slots 0..191, the cache at t·192 + c, the scores at t·192 + h·48.
Matrices are applied by their nonzero generalized diagonals, baby-step / giant-step (7367 diagonals in all). Rotations
are composed from 17 keys (±1..±32, 64..1024).

## Parameters

N = 2^16, 2048 slots (sparse packing), a uniform ternary secret, scaling primes of 50 bits (the first 59), FLEXIBLEAUTO,
dnum 3, depth 32. Bootstrapping uses level budget (4, 4) and two iterations (`EvalBootstrap(c, 2, 12)`: |error| ~6e-6,
against 0.025 for one). It leaves 10 levels; the circuit uses up to 7 (a degree-59 series) and keeps 2 in reserve, since
a bootstrap needs 2 left.

**Security: below 128 bits.** This modulus (log QP ≈ 2270) needs N = 2^17 for the HE standard's 128 bits (1772 bits at
2^16). At 2^16 it is roughly 100 bits by the usual linear rule, an estimate and not a lattice-estimator run.
- The 128-bit setups that fit at 2^16 either ran out of the container's 15 GB of RAM, or left too few levels after
  bootstrapping for a degree-59 series (3 levels at scale 59).
- N = 2^17 doubles key memory: it does not fit here. Its operations cost ~2.2× (N log N, the same towers).

## Results (position 7, 8 tokens of context, N = 2^16)

| | |
|---|---|
| time for the block | **1164 s** (keys: 42 s more) |
| bootstraps | 10, 525 s (53 s each, with the subring trace) |
| matrix-vector products | 573 s (7367 diagonals; the rotations inside them: 197 s, 1581 key switches) |
| polynomials | 34 s |
| peak memory | ~12 GB (bootstrapping keys 9.3 GB) |
| error vs the float block (raw K / V) | max 1.2e-4, **4.7e-5 of the block's update** (L2) |
| the float block vs the integer model | 0.0236 of the update (raw vs the model's two-trit K / V, plus int8 roundings) |
| the encrypted block vs the integer model | 0.0235 |

[fhe_cost.md](fhe_cost.md)'s model, given this block (`hd=192 hL=1 hH=4 F=40 prompt=8 lb=7`), predicts 10 bootstraps. It
counts the circuit right, at this size.

Per stage (`--trace`): every linear stage is exact to 1e-9 or better (mean square, 1/rms, q, K, scores). Error enters
at the bootstraps (6e-6 each; ~7e-5 for the reciprocals' outputs, whose values reach 8) and through the softmax
rounds: p 3e-5, attention output 2e-5, x' 1e-4.

## What it took (OpenFHE notes)

- **The sparse bootstrap leaves noise off the subring.** With S of the N/2 slots, the message repeats N/2S times. The
  bootstrap's output carries noise that breaks the repetition. Decryption doesn't see it, but a ciphertext product folds
  it into the slots: b·b had 4e-4 error while b decrypted to 6e-6, and b times a fresh ciphertext was fine. The fix
  averages the N/2S automorphic copies (X → X^(5^(S·2^i)), 4 key switches and one level) after every bootstrap. It
  doesn't show at N = 8192 (only 2 copies), so the debug ring hides it. Complex decoding shows nothing either (the
  imaginary parts are 5e-6).
- A bootstrap needs 2 levels left (1 fails in `DropLastElement`).
- `EvalChebyshevFunction` uses one level more than its documented table (degree 59: 7).
- One bootstrap iteration gives ~5 bits (0.025 absolute); two give 17.
- First mod − scale must not exceed the correction factor (9).

## What it says

- **It works.** An integer-hybrid block runs under CKKS with bootstrapping. Its output matches the plaintext float block
  to 5e-5, far inside the model's own quantization noise (0.024).
- **Slow on this hardware.** A token of the 4-layer d192 model would take ~78 min of 4 CPU cores for its blocks, plus
  the head, which is not built: norm, an 8192 × 192 product, and an argmax or the client decrypting the logits.
  Perseus's GPT-2 decode is 2.3 s per token for 12 d768 blocks on an RTX PRO 6000: ~0.2 s per block against our
  1164 s for a quarter-width block. The gap is the backend (OpenFHE on 4 CPU cores against a tuned CUDA runtime), not
  the model. The cost model's ratios are the comparison between models; this run checks its counts.
- Half the time is matrix products, as plaintext-diagonal products with key switches. Hoisted rotations (one key per
  baby step: memory we don't have here) and fewer, larger diagonals would cut it. The other half is bootstraps.

## Next

- A GPU backend: the only route to Perseus-like times. Metal has none. On NVIDIA: FIDESlib, or Perseus's runtime
  (non-commercial licence).
- 128-bit parameters at N = 2^17 on a machine with ≥ 32 GB.
- The head, and all 4 blocks chained (the output x' is already in the input layout: one block's output feeds the next).
