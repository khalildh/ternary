# Integer-only forward pass: number formats (stage 1 of float-free training)

This is the contract for the integer forward pass and for the backward pass and training loop
that come next. The executable spec is `tern/intref.py`; the interpreter (`tern/intops.py`, which
calls intref) and compiled code (`tern/rt_int.c`) reproduce it **bit for bit**, which
`phase0/check_forward_int.py` and `tests/test_int_forward.py` check.

No floating point is used at run time. Floats appear only offline, to build the integer model
from the trained float checkpoint (`intref.quantize_model`): quantizing the embedding, norm gains
and per-tensor weight scales, the RoPE cos/sin table, the SiLU table, and the exp polynomial
coefficients (pinned integers). `objdump` of `rt_int.o` shows no floating-point arithmetic
(only `fmov` register moves from integer auto-vectorization), and the program compiled from
`examples/forward_int.tern` contains none.

## Conventions

- `Qf` means value = integer / 2^f. Scales are powers of two, or an integer multiplier
  followed by a right shift (dyadic, as in I-BERT).
- `rshr(v, s) = (v + 2^(s-1)) >> s` for s > 0 (round half up, arithmetic shift), `v` for s = 0.
  It is the only rounding used.
- `sat_b(v)` clamps to the signed b-bit range.
- Integer division only ever divides non-negative numbers (so floor = truncation in C).
- Storage width is the width of the format below; in tern every value is an `ints` element
  (int64). Every intermediate product is shown below to stay under 2^63.

## Formats

| quantity | format | width | observed range (real) on the trained 91M model | headroom |
|---|---|---|---|---|
| residual stream `x`, norm inputs, `o` / `down` outputs, attention output | Q16 | int32 (saturating) | \|x\| ≤ 52.6 (grows ~4 per layer) | 32768 / 52.6 ≈ 620× |
| BitLinear input | int8 `q` ∈ [-127, 127] + unit `a` (Q24) per vector | int8 + int | a ≈ 0.036 | a < 128 |
| ternary weight | trits + per-tensor scale `W` (Q24) | trits + int | W = 0.0063 … 0.0178 | — |
| `q`, `k`, `v`, `gate`, `up` (BitLinear out) | Q11 | int16 (saturating) | ≤ 8.4 | 16 / 8.4 ≈ 1.9× (tightest) |
| RoPE cos / sin | Q14 | int16 | [-1, 1] | — |
| attention scores q·k/√hd | Q16 | int32 | ≤ 96 | bounded by construction |
| exp(r) | Q30 | int64 | (0, 1] | — |
| softmax probabilities | Q15 | int32 | [0, 1] | — |
| SiLU(gate) | Q11 | int16 (table) | ≤ 7.6 | — |
| silu(gate)·up | Q16 | int32 | ≤ 54.6 | 600× |
| norm gains | Q16 | int32 (\|g\| < 2^15) | 0.97 … 1.04 | — |
| embedding / tied head | int8 + per-row scale `e` (Q32) | int8 + int | row absmax 0.054 … 0.124 | — |
| logits | Q16 | int32 | ≤ 11.5 | 2800× |

Constants (`intref.FORMATS`): `F_X=16, F_A=24, F_W=24, F_H=11, F_G=16, F_ROPE=14, F_S=16,
F_EXP=30, F_P=15, F_E=32, F_L=16, F_ISQ=15, EPS2=42950 (= round(1e-5·2^32)), NORM_BITS=24,
RSQ_FRAC=7, LN2_S=45426 (= round(ln2·2^16)), MUL_SHIFT=6`.

## Operations

A decoder step (`examples/forward_int.tern`, `intref.Decoder.step`):

```
x  = iembed(M, token)                                        # int32 Q16
per layer:
  h  = inorm(x, attn_norm)                                   # {int8 q, unit a}
  k  = irope(bitlinear(k, h), pos); v = bitlinear(v, h)      # int16 Q11, cached
  a  = iattend(irope(bitlinear(q, h), pos), K, V)            # int32 Q16
  x  = iadd(x, bitlinear(o, inorm(a, attn_subln)))
  h  = inorm(x, mlp_norm)
  g  = imul(isilu(bitlinear(gate, h)), bitlinear(up, h), 6)  # Q11·Q11 → Q16
  x  = iadd(x, bitlinear(down, inorm(g, mlp_subln)))
logits = ihead(M, inorm(x, norm))                            # int32 Q16
```

### `iembed` — embedding lookup
`x_i = sat32(rshr(E8[t, i] · e_t, 32 − 16))`. E8 int8 (|E8| ≤ 127), `e_t` = round(rowmax/127 · 2^32)
< 2^26. Product < 2^33.

### `inorm(x, g)` — fused RMSNorm + absmax int8 quantization
Every BitLinear input and the head input is `quantize(rmsnorm(x) · g)`. Absmax quantization is
invariant to a positive per-vector factor, so the int8 values depend only on `v = x·g`, and
1/rms enters only the unit `a` (one integer division per vector):

1. `v_i = sat32(rshr(x_i · g_i, 16))` (Q16; |x·g| < 2^62), `m = max |v_i|`.
2. Sum of squares without overflow: `s = max(0, bitlen(max|x|) − 24)`, `z_i = rshr(x_i, s)`
   (|z| < 2^24), `ss = Σ z_i²` (< 2^48 · n < 2^62 for n < 2^14).
3. `ms = ss // n + (EPS2 >> 2s)` (mean square in Q32 units shifted by 2s; eps = 1e-5 as trained),
   `r = isqrt(ms << 14)` — exact floor square root (integer Newton) = rms · 2^7 in units 2^(s−16).
   ms < 2^48, so ms << 14 < 2^62. r ≥ isqrt(2 << 14) = 181 > 0 always.
4. `a = (m << 31) // ((127 · r) << s)` = (m / rms) / 127 in Q24, i.e. one int8 step in real units
   (m < 2^31, so m << 31 < 2^62).
5. `R = (127 << 32) // m` (127/m in Q32), `q_i = sign(v_i) · ((|v_i| · R + 2^31) >> 32)`;
   |v|·R ≤ 127·2^32, and q ∈ [−127, 127] (never −128). `m = 0` gives q = 0, a = 0.

Error vs float (`test_inorm_vs_float`): q differs from `round(127·h/max|h|)` by at most 1 (ties /
reciprocal rounding; in practice rarely); `a` is within 2e-4 relative, dominated by rounding
`x·g` to Q16 when the vector is tiny (embedding rows, rms ≈ 0.02 ⇒ ~1300 units); for typical
residuals it is ~1e-6.

### `bitlinear(L, h)` = `irescale(matvec(L.w, h.q), L.scale · h.a, L.shift, L.bits)`
- `acc = W_trits · q`: |acc| ≤ 127 · n < 2^19 for n < 4128 (int32 accumulator; the existing
  NEON table-lookup kernel).
- `c = W · a` (Q48, computed with an ordinary tern int multiply): required 0 ≤ c < 2^44 so that
  |acc · c| < 2^63; observed c ≈ 2^37 (128× headroom; c ≥ 2^44 would need w_scale·a ≥ 1/16).
- `out_i = sat_bits(rshr(acc_i · c, shift))` with `shift = 48 − F_out`: q/k/v/gate/up → Q11,
  saturate to int16 (shift 37); o/down → Q16, saturate to int32 (shift 32). Out-of-range c or acc
  is a run-time error, not a silent wrap.

### `irope(x, pos, n_heads, table)` — rotary embedding
Per head, rotate halves (MLX non-traditional RoPE): with `c, s` = table[pos, i] (Q14, built offline
for pos < 1024, layout `(pos·hd/2 + i)·2 + {0: cos, 1: sin}`),
`o_i = sat16(rshr(x1·c − x2·s, 14))`, `o_{i+hd/2} = sat16(rshr(x1·s + x2·c, 14))`. Products < 2^30.
Error ≤ ~1.5 LSB of Q11 (table rounding + output rounding); test bound 2.5 LSB.
Positions ≥ 1024 are an error (the training context was 512).

### `iattend(q, K, V, n_heads)` — attention, one query over the cache
Per head, for each cached position t:
1. `dot = Σ q·k` (Q22, |dot| < 2^30·hd ≤ 2^36, int64), `s_t = rshr(dot · isq, 22 + 15 − 16)` with
   `isq = isqrt(2^30 // hd)` = ⌊2^15/√hd⌋ (4096 for hd = 64: exactly 1/8). Scores Q16 int32.
2. Integer exp (I-BERT i-exp with a cubic): `d = s_t − max_t s ≤ 0`, `z = (−d) // LN2_S`,
   `r = d + z·LN2_S ∈ (−ln2, 0]` (Q16), `y = poly(r)` by Horner with
   `y ← rshr(y·r, 16) + c_k`, coefficients Q30 `[127494503, 515997870, 1070942615, 1073682383]`
   (least squares on Chebyshev nodes; |y·r| < 2^47), `e_t = rshr(y, z)` (0 when z > 40).
   Error: ≤ 1.03e-4 relative on (−ln2, 0], ≤ 5.6e-5 absolute overall (`test_iexp_error`).
3. `S = Σ e_t` (≥ 2^30 since the max contributes exp(0); < 2^30·T), `p_t = ((e_t << 15) + S/2) // S`
   (Q15, ≤ 2^15). Max |p − softmax| < 1e-4 in tests (`test_isoftmax_vs_float`).
4. `out = sat32(rshr(Σ_t p_t · v_t, 15 + 11 − 16))` → Q16. |Σ p·v| ≤ 2^15·(2^15 + T) < 2^31.

The sequence version (`intref.iattend_seq`, causal mask) computes exactly the same integers per row.

### `isilu(x, table)`, `imul`, `iadd`
- SiLU: `table[sat16(x) + 32768]`, a 65536-entry int16 table of round(silu(i/2^11)·2^11): exact to
  0.5 LSB of Q11 on the whole int16 range (inputs are already saturated to int16 by bitlinear).
- `imul(a, b, sh) = sat32(rshr(a·b, sh))`; silu·up uses sh = 6 (Q22 → Q16), product < 2^30.
- `iadd(a, b) = sat32(a + b)` (residual adds).

### `ihead(M, h)` — tied int8 head
`dot_r = E8_r · q` (int8 × int8, |dot| < 2^24; NEON `sdot`), `k_r = rshr(e_r · a, 24)` (Q32; e_r·a < 2^57),
`logit_r = sat32(rshr(dot_r · k_r, 32 − 16))` (Q16; dot·k < 2^24·2^33 = 2^57). `iargmax` picks
the first maximum.

## Quality vs the float model

Measured by `uv run python -m phase0.check_forward_int` (cross-entropy of the integer logits ÷ 2^16
evaluated in float, for measurement only), on the trained `ternary-bitnet` checkpoint
(1M training tokens):

| | float (f64, same math as MLX) | integer |
|---|---|---|
| validation loss, 8 × 512 tokens from the start of valid.bin | 4.5847 (ppl 97.97) | 4.5847 (ppl 97.97), gap < 1e-4 nats |
| top-1 agreement of next-token argmax with float | — | 99.4 % |
| greedy tokens (12-token prompt, 20 new) | reference | 20 / 20 identical |

A per-tensor embedding scale (`quantize_model(z, "tensor")`) gives the same loss on this model
(gap −0.0003 on 2 windows); the per-row scale is kept because embedding rows of a trained model
can differ a lot in norm.

Speed (Apple Silicon, one decode step = one token, 12-token prompt + 20 generated with a KV
cache): compiled ≈ 590 tokens/s, interpreter ≈ 7.5 tokens/s, intref (numpy) ≈ 18 tokens/s.

## Notes for the backward pass and training

- The only per-vector dynamic scale is the BitLinear input unit `a` (what BitNet trains with:
  per-token absmax). Everything else is a static format, so gradients can use the same Q formats
  with explicit shifts. The KV cache is plain int16 Q11.
- The tightest format is Q11/int16 for q, k, v, gate, up (≈1.9× headroom on this checkpoint).
  Training that grows these activations will saturate them first; options are F_H = 10 (then the
  RoPE, SiLU and attention shifts move with it) or int32 storage with the same Q11.
- The residual stream has ~600× headroom in int32 Q16; small values (embeddings ~0.02) have only
  ~1300 units of resolution, which costs ~1e-4 relative in `a` and was invisible in the loss.
- `inorm`'s backward can reuse `r` (rms·2^7) and `a`; its scale invariance means dq/dx does not
  depend on 1/rms, only the BitLinear output scale does.
- SiLU' can be a second 65536-entry table over the same Q11 index; exp's derivative is exp itself
  (the softmax backward is p·(g − Σ p·g) in Q15).
- Saturation is silent (as in hardware integer pipelines) except for the BitLinear multiplier and
  accumulator, which raise; a training run should count saturations per tensor.
