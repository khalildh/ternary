# Backward (integer-only): non-BitLinear ops and the BitLinear error quantizers

Stage 2 of float-free training. This is the "Backward" section of `docs/integer_training.md`,
kept in its own file until the two are merged. The executable spec is `tern/intref_bwd.py`;
the trainer's tensor ops (`examples/int_tensor.tern`: `head_bwd`, `norm_bwd`, `glu_bwd` / `mul_bwd` /
`silu_bwd`, `rope_bwd`, `attn_bwd`, `addc`, `qerr8`, `err_rescale`, `qerr8w`, `qerr3`; `scatter_add` for the
embedding) and their GPU entry points (`tgpu_*`, docs/gpu_training.md) reproduce it **bit for bit**, interpreted
and compiled (tests/test_tensor_narrow.py op by op against the spec, including the saturation counts;
tests/test_gpu_training.py on awkward shapes and edge values; tests/test_int_backward.py: the spec against float
autodiff and the quantizers' unbiasedness). The op names below are the spec's; they were first builtins of the
same names (`ice_bwd`, `ihead_bwd`, `inorm_bwd`, `iaddc`, `iqerr8`, ...; retired, tern/README.md "Retiring
builtins"). The BitLinear kernels themselves (dx = Wᵀe, dW = Σ e ⊗ x, the
fused trit update) are `tern/trainops.py` / `tern/rt_train.c` (`docs/integer_update.md`).

Forward values are in the formats of `docs/integer_spec.md`. Conventions are the same:
`rshr(v, s) = (v + 2^(s−1)) >> s` (round half up), integer division only of non-negative numbers,
every product bounded below 2^63. One extra rounding helper:
`rdivs(a, b) = sign(a)·((|a| + b/2) // b)` for b > 0 (round half away from zero).

## Formats

| quantity | format | width |
|---|---|---|
| gradient of any activation (`dlogits`, `dh`, `dx`, `dQ`, …) | **Q24** (`F_D = 24`) | int32, saturating symmetrically to ±(2³¹ − 1) (`sat32` below; never −2³¹, so every saturated value is a valid error-quantizer input), counted |
| embedding gradient `dE`, norm-gain gradients `dg` (summed over tokens) | Q24 | int64, not saturated |
| SiLU′ table | Q14 over the Q11 int16 index (65536 entries) | int16 |
| int8 errors for dx (`iqerr8`) | q ∈ [−127, 127] + per-token max `m` (Q24): value = q·m/127 | int8 + int |
| ternary errors for dW (`iqerr3`) | trits τ + per-token integer scale s ∈ [0, 258] + per-call `P` | trits + int |

**Loss scaling.** `ice_bwd(logits, targets, shift)` returns the gradient of Σ_t CE_t / 2^shift.
`shift = log2 N` gives the mean loss when N is a power of two, but it costs `shift` bits of
resolution at every per-token gradient (probabilities ~1/V would fall below 2^−24). The
recommended setting is `shift = 0`: per-token gradients are O(1) at the logits, and the 1/N is a
global factor that the trit update ignores (it normalizes each tensor's gradient by its RMS) and
that the optimizer of the non-ternary parameters folds in as a shift.

Why Q24 int32: per-token gradients (sum-loss) are |dlogit| ≤ 1, |dh| ≲ 0.3 after the head,
and grow by 1/rms through a norm. Q24 gives 2^−24 ≈ 6e−8 resolution and ±128 range. On the smoke
model at init (residual rms ≈ 0.05), the largest gradients are ~10 (12× headroom); on trained
residuals (rms 1–50) gradients are 10–1000× smaller, still 10^4–10^6 LSB.

Saturations of int32 results (activation gradients, residual adds `iaddc`) are counted in a
global counter (`intref_bwd.sat_count()`; in the trainer `int_tensor.sat_count()`, plus `isat_count()` for
queued GPU kernels).

## Operations

### `ice_bwd(logits, targets, shift)` — softmax cross-entropy
Logits (N, V) Q16, shift ∈ 0..16. `e = iexp(l − max l)` (the forward's integer exp, Q30, ≤ 2^30),
`S = Σ e << shift` (< 2^59), `dlogit = ((e << 24) + S/2) // S − [j = target]·2^(24 − shift)` (one
rounding; never saturates). **With shift = 0 this is bit for bit the `dlogits` of the training
tape** (`intref_train.loss`, docs/integer_training.md "Integer loss"), so the tape's field can be
fed to `ihead_bwd` directly and `ice_bwd` is only needed when the tape drops it (it is marked
"recompute") or for another shift. Error vs float: ≤ 1.2e−4 absolute (the integer exp's 1e−4
relative error), test `test_ice_bwd_vs_float` (which also checks the tape identity).

### `ihead_bwd(M, q, a, dlogits)` — tied int8 head; `iembed_bwd(dE, tokens, dx)`
Forward: logits = E h with h = q·a/2^24 (the final `inorm`), E = E8·e/2^32 (int8 rows, per-row
scale e, Q32). Multiplies are allowed here (int8 head, not ternary):

    u_tr = rshr(dlogit_tr · e_r, 16)          Q40,  |u| < 2^41 (e_r < 2^26)
    dh_t = sat32(rshr(Σ_r u_tr · E8_r, 16))   Q24;  |Σ| < 2^61 for V ≤ 2^13 and int32 dlogits
    w_tr = rshr(dlogit_tr · a_t, 16)          Q32;  requires 0 ≤ a < 2^24 (a is ≈ 0.04·2^24)
    dE_r = rshr(Σ_t w_tr · q_t, 8)            Q24 int64; |Σ| < T·2^46

`iembed_bwd` adds dx (Q24) into the rows of the looked-up tokens (int64, no saturation); the
tied embedding's gradient is `iembed_bwd(head dE, tokens, dx at the first layer)`. Error vs float
(of the dequantized model): 3e−6 (dh) and 5e−7 (dE) relative to the max.

### `inorm_bwd(x, g, dy)` — RMSNorm with gain
y = x/rms·g, rms = sqrt(mean x² + eps). The absmax int8 quantization after it is a
straight-through estimator, so dy is the gradient wrt y (= q·a, the BitLinear / head input).

    dx = (g·dy − x̂ · mean(x̂ · g·dy)) / rms,   x̂ = x / rms,   dg = Σ_t dy · x̂

1. `s, z = rshr(x, s), ms, r = isqrt(ms << 14)` exactly as `inorm` (r = rms·2^7 in units 2^(s−16)).
2. Reciprocal `R = 2^62 // r` (< 2^55, ≥ 31 significant bits). x̂ in Q16:
   `t = max(0, bitlen(R) − 39)`, `x̂ = rshr(z · (R >> t), 39 − t)` (|z| ≤ 2^24, so < 2^63; |x̂| ≤ √n·2^16).
3. `gd = rshr(g·dy, 16)` (Q24 int64). `k = max(0, bitlen(max|gd|) − 24)`,
   `c = Σ x̂ · rshr(gd, k)` (< 2^61 for n < 2^14).
4. `mu = rdivs(c, n << (16 − k))` (k ≤ 16) or `rdivs(c, n) << (k − 16)`: mean(x̂·g·dy) in Q24;
   |mu| ≤ max|gd| by Cauchy–Schwarz (mean x̂² ≤ 1).
5. `u = gd − rshr(x̂ · mu, 16)` (Q24). Divide by rms with the reciprocal:
   `t2 = max(0, bitlen(max|u|) + bitlen(R) − 62)`, `dx = sat32(rshr(u · (R >> t2), 39 + s − t2))`.
6. `dg = Σ_t rshr(dy · x̂, 16)` (Q24 int64).

Per-vector cost: one isqrt (as forward) and one division; no per-element division. Error vs
float (MLX f32 autodiff), residual scales 0.02 … 3000: dx ≤ 6e−6 relative to the max (2.5e−4 at
scale 3000, where dx itself is only ~2000 LSB of Q24), dg ≤ 4e−6. x = 0 gives dx = g·dy/√eps.

### `isilu_bwd(x, dy, dtable)`, `imul_bwd(a, b, dy, fa, fb)` — SwiGLU
`dtable[i] = round(silu′(i/2^11)·2^14)`, silu′(x) = σ(x)(1 + x(1 − σ(x))) ∈ [−0.1, 1.1], built
offline (`intref_bwd.dsilu_table()`), exact to 0.5 LSB. `dx = sat32(rshr(dtable[sat16(x)+32768]·dy, 14))`.
Product y = a·b with a in Q_fa, b in Q_fb (any output format): `da = sat32(rshr(dy·b, fb))`,
`db = sat32(rshr(dy·a, fa))`; SwiGLU uses fa = fb = 11. Error: ≤ 4e−5 relative (the forward
SiLU table's rounding dominates).

### `irope_bwd(dy, D, T, n_heads, table)` — RoPE
Rows of width D, row r at position r mod T (N = B·T rows, as `irope_seq`). Rotation by −θ with
the forward's Q14 table:
`dx1 = rshr(dy1·c + dy2·s, 14)`, `dx2 = rshr(dy2·c − dy1·s, 14)`, sat32. Error 3e−5 (table).

### `iattn_bwd(Q, K, V, dO, D, T, n_heads)` — causal attention
N = B·T rows of width D, causal within each sequence of T rows (as `iattend_seq`). Q, K after
RoPE and V (Q11), dO (Q24). P is **recomputed** exactly as the forward (`iscores` + `isoftmax`,
Q15) instead of being stored; it equals `iattn_probs` of the training tape. Per (sequence, head):

    dV  = sat32(rshr(Pᵀ dO, 15))                       Σ_t P·|dO| < T·2^46
    dP  = sat32(rshr(dO Vᵀ, 11))                       Q24, causal entries only (saturations counted)
    rd  = rshr(Σ_u P·dP, 15)                           Σ_u P ≈ 2^15, so < 2^47
    dS  = rshr(P·(dP − rd), 15)                        gradient wrt the scores (Q24)
    dS' = rshr(dS · isq, 15)                           wrt q·k (isq = ⌊2^15/√hd⌋, as forward)
    dQ  = sat32(rshr(dS' K, 11)),  dK = sat32(rshr(dS'ᵀ Q, 11))     (needs T < 2^14)

Masked entries have P = 0, so dS = 0 there. Error vs MLX autodiff: dV ≤ 4e−5, dQ, dK ≤ 1.6e−4
relative to the max (Q15 probabilities).

### `iaddc(a, b)` — residual adds
`sat32(a + b)`, counted. Used for the gradient of the residual stream (the skip and branch
gradients meet: dx = dx_skip + dx_branch) and for summing the gradients of BitLinears that share an
input (q, k, v; gate, up). It can replace `iadd` in a training forward to count saturations there.

## BitLinear error quantizers

For y = W h with W = trits·w (w per tensor, Q24) and h = q8·a (the `inorm` output), the
backward needs dh = Wᵀ dy (→ `matvec_t`, int8 errors) and dW = Σ_t dy_t ⊗ h_t (→ `outer_acc`,
ternary errors). Both quantizers are stochastic and unbiased, with the counter-based PRNG of
`docs/integer_update.md`:

    key = lowbias32(seed_lo ^ lowbias32(ctr_lo)) ^ seed_hi,     r(i) = lowbias32((i + key) mod 2^32)

Element (t, j) of a T × n error uses index i = t·n + j. **Every quantization call in a step
needs its own `ctr`** (e.g. `ctr = step·64 + site`, with distinct sites for the ternary and
int8 quantization of the same error), otherwise draws correlate.

### `iqerr8(e, T, seed, ctr)` → {a: q, b: m}
Per token `m = max|e_t|`; `v = 127|e|`, `q0 = v // m`, `rem = v − q0·m`;
`q = sign(e)·(q0 + [r·m < rem·2^32])` (r 32-bit: P(up) = rem/m to 2^−32). |q| ≤ 127 (=127 at the
max), all-zero rows give q = 0, m = 0. Then `acc = matvec_t(W, q)` and

### `ierr_rescale(acc, m, w)` → dh (Q24)
`c_t = (w·m_t + 127·128) // (127·256)` (= w·m/127 in Q40), `dh = sat32(rshr(acc·c_t, 16))`.
Requires 0 ≤ w < 2^24, 0 ≤ m < 2^31, |acc| < 2^22, so c < 2^40 and acc·c < 2^62. Error vs the
float product of the dequantized errors: < 1e−4.

### `iqerr3(e, a, seed, ctr)` → {e: trits (T × n), s: ints (T), scale: P}
- τ = sign(e)·[r·m < |e|·2^32] with m = max|e_t|: E[m·τ] = e (to 2^−32·m). The max element is
  always ±1, so every nonzero token keeps at least one trit.
- Per-token weight of the outer product: p_t = rshr(m_t·a_t, 16) (Q32 of m·a), P = max p_t,
  `s_t = floor(258·p_t/P) + [r16·P < rem·2^16]` with r16 = r(T·n + t) >> 16 (unbiased to 2^−16).
  258·127 ≤ 32767 is `outer_acc`'s int16 range for s·x.
- Then **dW_real ≈ outer_acc(τ, s, q8) · P / (258 · 2^32)**, unbiased (τ and s use independent
  draws). The trit update is scale-invariant per tensor, so the factor only matters for monitoring.

Tests: `test_iqerr8_unbiased`, `test_iqerr3_unbiased` (4000 draws, mean within 5 standard
errors of the exact value; the dW estimate within 5%).

## Consuming the training tape (docs/integer_training.md)

The training forward (`tern/intref_train.py`; in tern `int_tensor.body`) stores the tape below; every
backward op takes exactly those fields (N = B·T rows). Per layer, top down,
with `dx` the residual-stream gradient (Q24 int32) coming from the layer above (or from the final
norm):

| backward step | op | tape fields consumed |
|---|---|---|
| loss | (tape `dlogits`, or `ice_bwd(logits, targets, 0)`) | `dlogits` / `logits` |
| tied head | `ihead_bwd(M, h, a, dlogits)` | `h_head.q`, `h_head.a` |
| final norm | `inorm_bwd(x, norm, dh)` | final `x` |
| down BitLinear | errors from `dx` (see below) | `h_down.q`, `h_down.a` |
| mlp_subln | `inorm_bwd(g, mlp_subln, dh_down)` | `g` (recompute: `imul(isilu(gate), up, 6)`) |
| SwiGLU | `imul_bwd(isilu(gate), up, dg, 11, 11)`, `isilu_bwd(gate, dsg, dtable)` | `gate`, `up` |
| gate, up BitLinears | errors from `dgate`, `dup`; `iaddc` of their dh | `h_mlp.q`, `h_mlp.a` |
| mlp_norm | `inorm_bwd(x_mlp, mlp_norm, dh_mlp)`, then `dx = iaddc(dx, ·)` | `x_mlp` |
| o BitLinear | errors from `dx` | `h_o.q`, `h_o.a` |
| attn_subln | `inorm_bwd(att, attn_subln, dh_o)` | `att` |
| attention | `iattn_bwd(q, k, v, datt, D, T, H)` | `q`, `k` (after RoPE), `v` |
| RoPE | `irope_bwd(dq, D, T, H, rope)`, same for dk | — |
| q, k, v BitLinears | errors from dq, dk, dv; `iaddc` of the three dh | `h_attn.q`, `h_attn.a` |
| attn_norm | `inorm_bwd(x, attn_norm, dh_attn)`, then `dx = iaddc(dx, ·)` | `x` |
| embedding | `iembed_bwd(dE_head, tokens, dx)` | tokens |

Notes: `inorm_bwd` recomputes the RMS from its input x (exactly as `inorm`); it does not need the
tape's `*.rms` (= r << s of the same computation), which a leaner tape could drop. `iattn_bwd`
recomputes P from q, k (the same integers as `iattn_probs`, which uses the stored `att.mx` /
`att.sum`); it does not need those statistics. The `*.q` int8 fields are needed by the BitLinear
weight gradients (`outer_acc`), so a tape that drops them must recompute them (`inorm_seq`).
The minimal test tape below (`forward_tape`) holds the same values under other names.

## Error conversion for the BitLinear backward kernels

Every BitLinear y = W h (W = trits · w, w = `L.scale` Q24; h = q · a / 2^24 from `inorm`) receives
its output gradient dy as int32 Q24 (N × out): `dx` of the residual for o / down, `dq`, `dk`,
`dv`, `dgate`, `dup` from the ops above. The kernels of `tern/rt_train.c` take other forms;
this conversion is owned here:

    weight gradient (trit update):
      E = iqerr3(dy, a, seed, ctr)            {e: trits N × out, s: ints N in 0..258, scale: P}
      G = outer_acc(E.e, E.s, h.q)            int32 out × in  (or examples/trit_update.tern update_fused(W, st, E.e, E.s, h.q, eta, gamma))
      dW_real ≈ G · P / (258 · 2^32)          unbiased; the trit update needs only G (scale-invariant)
    input gradient:
      Q = iqerr8(dy, N, seed, ctr')           {a: int8 N × out, b: per-token max m (Q24)}
      acc = matvec_t(W, Q.a)                  int, N × in
      dh = ierr_rescale(acc, Q.b, L.scale)    Q24 int32 N × in, the input of the next inorm_bwd

- `a` is the BitLinear input's unit (`h_*.a` on the tape), `h.q` its int8 values: the token
  weight m_t · a_t enters the integer scale s_t, so `outer_acc` sees exactly Σ_t (m_t a_t) τ_t ⊗ q_t.
- `ctr`, `ctr'`: distinct per call within a step (e.g. `ctr = 64·step + 2·site`, `ctr' = ctr + 1`,
  with a site number per BitLinear per layer).
- **dlogits** need no conversion: the tied head is int8 (not ternary) and `ihead_bwd` consumes the
  int32 Q24 dlogits exactly. If the head backward is later made cheaper with int8 dlogits, the
  same `iqerr8` applies (per-token max of the Q24 row) and `ihead_bwd` would take (q, m) instead.
- Ranges: `iqerr*` require |dy| < 2^31 (any int32 Q24 gradient), `ierr_rescale` requires
  w < 2^24 and |acc| < 2^22 (|acc| ≤ 127 · out, so out < 33000).

## Whole model: minimal tape and agreement with float autodiff

`intref_bwd.forward_tape(M, tokens)` is `intref.forward_seq` keeping, per layer: the layer input
x0, `n1 = inorm(x0)`, Q and K after RoPE, V, the attention output, `n2`, x1 (after the attention
residual), `n3`, gate, up, silu(gate), silu·up, `n4`; and at the top the final residual and
`inorm(x, norm)`. Attention probabilities are not stored (recomputed), RoPE needs nothing. The
logits equal `forward_seq`'s bit for bit. (This is a minimal tape for testing; the training tape
is `tern/intref_train.py`'s.)

`intref_bwd.model_backward(M, tape, targets, quant, seed, shift)` assembles every op above with
the BitLinear backward (`bitlinear_bwd`: `iqerr3` → `outer_acc` and `iqerr8` → `matvec_t` →
`ierr_rescale` with `quant=True`; full int32 errors with `quant=False`, a diagnostic):

    dlogits = ice_bwd; dh, dE = ihead_bwd; dx = inorm_bwd(x, norm)
    per layer, top down:
      dgg = inorm_bwd(silu·up, mlp_subln, BitLinear_down⁻(dx))
      dsg, dup = imul_bwd; dgate = isilu_bwd
      dx += inorm_bwd(x1, mlp_norm, BitLinear_gate⁻(dgate) + BitLinear_up⁻(dup))
      datt = inorm_bwd(att, attn_subln, BitLinear_o⁻(dx))
      dQ, dK, dV = iattn_bwd; dQ, dK = irope_bwd
      dx += inorm_bwd(x0, attn_norm, BitLinear_q⁻(dQ) + BitLinear_k⁻(dK) + BitLinear_v⁻(dV))
    dE = iembed_bwd(dE, tokens, dx)

Compared with MLX float32 autodiff of phase0's `Transformer` ("smoke": dim 128, 2 layers, 4
heads, ffn 352, latent-free ternary, vocab 8192, T = 64), given exactly the integer model's
parameters (int8 embedding dequantized, Q16 gains, Q24 scales), mean CE. Cosine similarity per
parameter tensor (24 tensors), sign agreement on elements above 1% of the tensor's RMS:

| | embedding std 0.02 (init) | embedding std 0.1 |
|---|---|---|
| deterministic errors: all 24 tensors | cos ≥ 0.99928, sign ≥ 0.983, norm ratio 0.993–1.007 | cos ≥ 0.99956, sign ≥ 0.992 |
| quantized: embedding + 9 norm gains | cos ≥ 0.9993 | cos ≥ 0.9994 |
| quantized: 14 ternary dW, one draw | cos 0.50 – 0.92 (sign 0.65 – 0.85) | cos 0.51 – 0.87 |

One draw of a ternary-error dW over 64 tokens is noisy by design; averaging K independent draws
(vocab 512, T = 48) gives mean cos to the deterministic gradient 0.65 / 0.86 / 0.96 / 0.99 for
K = 1 / 4 / 16 / 64, i.e. unbiased noise falling as 1/√K. Real batches have far more tokens per
step (the noise of Σ_t over T tokens falls the same way), and the MLX simulation found this
error quantization trains as well as float. No saturations occurred in these runs.
Tests: `test_model_backward_vs_mlx_deterministic`, `test_model_backward_vs_mlx_quantized`.

## Speed (compiled, Apple Silicon, all cores)

T = 512, V = 8192, D = 768, 12 heads: `ice_bwd` 128 ms, `ihead_bwd` 1.5 s, `iattn_bwd` 0.38 s,
`inorm_bwd` (n = 2048) 6 ms, `iqerr8` 5 ms. The head backward does 2·T·V·D exact int64
multiply-adds (u up to 41 bits) and dominates; see open problems.

## Open problems / risks

- **Head backward speed.** Exact int64 products. Faster options: stochastic int8 dlogits per token
  (as for BitLinear dx) so both dh = Eᵀ dl and dE = dlᵀ h become int8 × int8 SDOT; or a split
  int32 accumulation. Either changes the spec, so it should be measured for training quality first.
- **Gradient range.** Q24 int32 has ±128 range. Gradients scale as 1/rms through every norm. A
  norm whose input is tiny (e.g. the subln of a near-zero attention output at init, or embeddings
  of rms 0.02) amplifies its gradient by ~50, and gains > 1 multiply it further. Saturations are
  counted (`isat_count`), not silent; if they appear, use a per-tensor dynamic exponent
  (block floating point) for activation gradients, or Q20.
- **Resolution of small gradients.** With `shift = 0`, probabilities below 2^−24 · |scale| flush to
  zero (as in the forward's exp, which is 0 for d < −27.7); dE rows of tokens with p < 6e−8 get
  exactly 0, where float gives ~1e−30. With a mean-loss shift of log2 N, this floor rises by N,
  which is why the shift is not recommended.
- **inorm_bwd** uses dynamic shifts (k, t, t2) to stay in int64: precision is relative to the
  vector's largest element (≥ 24 bits for the mean term, ≥ 26 bits for 1/rms). Gains are assumed
  |g| < 2^20 (16 in real units) for the |g·dy| < 2^35 bound.
- **Attention** needs T < 2^14 for the dK bound and recomputes P (T² iexp per head per step), and
  holds two T × T int64 buffers per head (4 MB at T = 512).
- **Tie / truncation biases**: `rshr` rounds half up (bias 2^−25 per rounding at Q24), `rdivs` rounds
  half away from zero, `c_t` in `ierr_rescale` and the Q40 / Q32 intermediates of the head are
  rounded once per token. The stochastic quantizers are unbiased to 2^−32 (elements) and 2^−16
  (token scales).
