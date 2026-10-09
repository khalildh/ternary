# Integer training: batched forward, activation tape, loss

Stage 1 of float-free training: a batched integer forward pass over whole sequences that
saves what the backward pass needs, plus the integer cross-entropy. Number formats and
every operation are those of the decode path (`docs/integer_spec.md`, `tern/intref.py`);
nothing about the forward math changes, so the logits of a batched forward equal the
token-by-token decode logits exactly.

| implementation | file |
|---|---|
| reference (the spec, numpy) | `tern/intref_train.py` (`forward`, `attend`, `attn_probs`, `loss`, `iln`, `recompute`) |
| interpreter builtins | `tern/intops_train.py` (call the reference) |
| compiled builtins | `tern/rt_int_train.c` (multi-core via GCD `dispatch_apply`, bit-exact) |
| demo | `examples/train_forward_int.tern` |
| check | `uv run python -m phase0.check_train_forward_int` (intref_train == interpreter == compiled on the 91M model, speed) |
| tests | `tests/test_int_train_forward.py` |

## Batch layout

A batch is B sequences of T tokens. In tern every sequence tensor is one flat `ints`, row-major
over N = B·T token rows (row `b·T + t` is token t of sequence b; position = t), each row a
vector of the per-token width (D, F, H or V). Attention and RoPE take the row width D and T to
recover positions and sequence boundaries (a flat length alone cannot tell B from D). The reference uses arrays shaped `(B, T, ...)` with the same memory
order, so `tape.flat()` is exactly what the tern demo saves.

## Forward tape

Per layer `i`, in this order (`intref_train.LAYER_TAPE`; names are stable, the backward pass
consumes them). N = B·T, D = 768, F = 2048, H = 12 (head dim 64), V = 8192 for the 91M model.
"store" = needed by the backward pass and not cheaply recomputable; "recompute" = an exact,
cheap function of stored fields (`intref_train.recompute`), so a memory-lean tape drops it.

| name | shape | width | format | | what |
|---|---|---|---|---|---|
| `x` | N, D | int32 | Q16 | store | residual stream entering the layer (input of `attn_norm`) |
| `h_attn.q` | N, D | int8 | int8 | recompute | `inorm(x, attn_norm)` values: BitLinear input of q, k, v |
| `h_attn.a` | N | int32 | Q24 | store | its per-token unit (value = q·a/2^24) |
| `h_attn.rms` | N | int64 | Q23 | store | its RMS of x (see below) |
| `q` | N, D | int16 | Q11 | store | query **after RoPE** |
| `k` | N, D | int16 | Q11 | store | key **after RoPE** |
| `v` | N, D | int16 | Q11 | store | value |
| `att.mx` | N, H | int32 | Q16 | store | per (token, head): max causal score of the row |
| `att.sum` | N, H | int64 | Q30 | store | per (token, head): S = Σ_{t'≤t} iexp(s − mx) |
| `att` | N, D | int32 | Q16 | store | attention output (input of `attn_subln`) |
| `h_o.q` | N, D | int8 | int8 | recompute | `inorm(att, attn_subln)`: input of o |
| `h_o.a` | N | int32 | Q24 | store | |
| `h_o.rms` | N | int64 | Q23 | store | |
| `x_mlp` | N, D | int32 | Q16 | store | residual after the attention block (input of `mlp_norm`) |
| `h_mlp.q` | N, D | int8 | int8 | recompute | `inorm(x_mlp, mlp_norm)`: input of gate, up |
| `h_mlp.a` | N | int32 | Q24 | store | |
| `h_mlp.rms` | N | int64 | Q23 | store | |
| `gate` | N, F | int16 | Q11 | store | gate BitLinear output = SiLU input (SiLU' by table on it) |
| `up` | N, F | int16 | Q11 | store | |
| `g` | N, F | int32 | Q16 | recompute | `imul(isilu(gate), up, 6)`: input of `mlp_subln` |
| `h_down.q` | N, F | int8 | int8 | recompute | `inorm(g, mlp_subln)`: input of down |
| `h_down.a` | N | int32 | Q24 | store | |
| `h_down.rms` | N | int64 | Q23 | store | |

After the last layer (`FINAL_TAPE`), then the loss (`LOSS_TAPE`, when targets are given):

| name | shape | width | format | | what |
|---|---|---|---|---|---|
| `x` | N, D | int32 | Q16 | store | final residual (input of the final norm) |
| `h_head.q` | N, D | int8 | int8 | store | `inorm(x, norm)`: head input (also the tied embedding's weight-gradient input) |
| `h_head.a` | N | int32 | Q24 | store | |
| `h_head.rms` | N | int64 | Q23 | store | |
| `logits` | N, V | int32 | Q16 | recompute | tied head output; consumed by the loss at once |
| `loss` | N | int32 | Q16 | store | per-token cross-entropy, nats |
| `lmx` | N | int32 | Q16 | store | row max of the logits |
| `lsum` | N | int64 | Q30 | store | Σ_j iexp(logit_j − lmx) |
| `dlogits` | N, V | int32 | Q24 | recompute | p − onehot(target): the backward pass's input |

Notes:

- **RMS (`*.rms`)**: `rms = r << s` with r, s of `inorm` (docs/integer_spec.md step 3), i.e. the
  RMS of the norm input (with ε) in Q23: real rms = rms / 2^23. Exact (no rounding beyond the
  floor square root of `inorm` itself); `a = (m << 31) // (127 · rms)` with m = max |x·g| (Q16)
  holds exactly. |rms| < 2^38.
- **Probabilities are not stored.** `p` (Q15) of every row is recomputed exactly from `q`, `k`
  and the row statistics: `p = ((iexp(s − mx) << 15) + S/2) // S` with `s = iscores(q, k)`
  (`intref_train.attn_probs`, builtin `iattn_probs`). Storing them dense would cost 2·H·T bytes
  per token per layer (12 KiB at T = 512, more than half the tape); the recompute is the score
  matmul again (a FlashAttention-style backward).
- `x` of layer i+1 is the output of layer i (not duplicated); the final `x` is the output of
  the last layer.
- What is *not* on the tape: q/k before RoPE (RoPE is a rotation; its backward is the inverse
  rotation and needs no input), the o / down BitLinear outputs (their gradient is the residual
  gradient), the embedding output (= layer 0's `x`). Saturations (`iadd`, `imul`, BitLinear
  int16/int32 outputs, attention output) are silent in the forward; a backward that wants
  to mask saturated elements can detect them from the stored values (= the saturation bound).

### Memory

Bytes per token, at the storage widths above (`intref_train.tape_bytes`), 91M model
(D = 768, F = 2048, H = 12, V = 8192):

| | per layer | 12 layers | final + loss |
|---|---|---|---|
| stored fields only | 22,208 B (21.7 KiB) | 260 KiB | 3,868 B |
| + recomputable fields | 34,752 B (33.9 KiB) | 407 KiB | 69,404 B (logits + dlogits: 64 KiB) |
| + dense attention probabilities, T = 512 | +12,288 B | +144 KiB | |

A batch of 4 × 512 tokens needs ≈ 540 MB for the stored tape at these widths. The biggest
stored items per layer are gate and up (8 KiB), the three Q16 residual / attention tensors
(9 KiB) and q, k, v (4.5 KiB). Further savings if needed: recompute `att` from q, k, v and the
statistics (one P·V product), and `x_mlp` (one o-BitLinear: matvec + rescale, with saturation
the add is not invertible, so it is recomputed forward from `x`, not backward from the next x).

In tern (the demo), every element is an int64 slot of `ints` (8 bytes), so the in-program tape
is larger (≈ 4× for the int8/int16 fields); the demo keeps the stored fields and saves them.

## Integer loss

Logits are Q16 int32, exactly the format of attention scores, so the loss reuses the
attention softmax's exponential (`intref.iexp`, Q30):

```
lmx   = max_j l_j                                  Q16
e_j   = iexp(l_j − lmx)                            Q30, (0, 2^30]
lsum  = Σ_j e_j                                    Q30, in [iexp(0), 2^30·V]  (< 2^43)
p_j   = ((e_j << 24) + lsum/2) // lsum             Q24 probabilities (Σ p ≈ 2^24)
dlogits_j = p_j − [j = target] · 2^24              Q24 int32, |·| ≤ 2^24
loss  = iln(lsum) − (l_target − lmx)               Q16 nats  (= −log p_target)
```

- `iln(S)` = ln(S / 2^30) in Q16 for 0 < S < 2^62: S = f·2^(k−30) with k = bitlen(S) − 1 and the
  mantissa f ∈ [2^30, 2^31) (`S >> (k − 30)`, floor, or `S << (30 − k)` when k < 30: the cubic's
  iexp(0) = 1073682383 is 59441 below 2^30, so a row dominated by one logit sums to just under 2^30
  and its loss can be −5.6e-5 nats instead of 0), ln = (k − 30)·LN2_30 + poly(u), u = f − 2^30
  (Q30), a degree-6 polynomial for ln(1 + u) on [0, 1) (least squares on Chebyshev nodes, Q30
  coefficients pinned in `LN_COEFFS` = `[-18698223, 88789040, -204391413, 339031100, -534050424,
  1073578290, 1581]`, Horner `y ← rshr(y·u, 30) + c`, |y·u| < 2^61), LN2_30 = 744261118, result
  `rshr(·, 14)`. Error ≤ 1.5e-6 nats from the polynomial, plus 2^−17 rounding.
- The log-softmax is `logp_j = (l_j − lmx) − iln(lsum)` (Q16) if needed.
- The batch loss for measurement is `loss_mean = (Σ loss) // N` (Q16); `phase0.check_train_forward_int`
  also evaluates float cross-entropy of `logits / 2^16` offline to cross-check.
- **Gradient scale.** `dlogits` is per token and *not* divided by N: the true gradient of the
  mean loss is dlogits / (N · 2^24). The 1/N (and any loss scale) is a power-of-two shift or
  an integer multiplier for the backward pass to apply where it is cheapest (the trit update
  normalizes the gradient by its RMS anyway, docs/integer_update.md, so a global scale only
  matters for the embedding / norm-gain updates).
- Probabilities below 2^−25 round to 0 in Q24; Σ_j p_j differs from 2^24 by at most V/2
  units (rounding), i.e. ≤ 2.4e-4 at V = 8192.

## Builtins

All sequence tensors are flat `ints` (N rows, see Batch layout); records are new compiler record
types (`RECORDS` in `tern/compiler.py`).

| builtin | result | |
|---|---|---|
| `iembed_seq(M, tokens)` | ints N·D (Q16) | `iembed` per token |
| `inorm_seq(x, g)` | `inseq {q: ints N·n, a: ints N, rms: ints N}` | `inorm` per row, plus rms |
| `ibitlinear_seq(L, h)` | ints N·out | `irescale(matvec(L.w, q_t), L.scale·a_t, L.shift, L.bits)` per row; multi-core |
| `irope_seq(x, D, T, n_heads, table)` | ints | `irope` of row r (width D) at position r mod T |
| `iattend_seq(Q, K, V, D, T, n_heads)` | `iattn {out: ints N·D, mx: ints N·H, sum: ints N·H}` | causal attention, per sequence; multi-core |
| `iattn_probs(Q, K, A, D, T, n_heads)` | ints B·H·T·T (Q15) | recomputed probabilities from the tape (A = the `iattn`), 0 above the diagonal; layout (b, h, t, t') |
| `ihead_seq(M, h)` | ints N·V (Q16) | tied head per row; multi-core |
| `iloss_seq(logits, targets)` | `iloss {loss: ints N, lmx: ints N, lsum: ints N, dlogits: ints N·V}` | integer cross-entropy |
| `ihead_loss(M, h, targets)` | `iloss` | `iloss_seq(ihead_seq(M, h), targets)` fused: on the GPU the logits never leave it (docs/gpu_training.md) |
| `save_ragged(path, list of ints)` | unit | 1-D int64 `.npy`: [n, len_0 … len_{n−1}, data…] (`intops_train.load_ragged`) |

`isilu`, `imul`, `iadd` of the decode path are elementwise and work on whole sequences as is.

`TERN_PROF_INT_TRAIN=1` prints the time spent in each of these builtins (compiled programs) at exit.

## Consistency and speed

`uv run python -m phase0.check_train_forward_int` (91M model, B = 2, T = 48 from valid.bin):

- intref_train == interpreter == compiled, bit for bit, on all 225 saved tape tensors (stored
  layer fields, final fields, logits, loss, dlogits);
- the batched logits of every position equal the token-by-token `intref.Decoder` logits (so the
  last position's do too); the recomputable tape fields equal `intref_train.recompute`;
- integer loss 4.68553 vs float cross-entropy of the same integer logits 4.68555 (−2e-5 nats),
  float model 4.68505.

Speed of the compiled batched forward (tape kept, loss excluded), M4 Pro, 10 P + 4 E cores.
**Measured on a heavily shared machine** (load average 25–70 from other agents' builds and tests
and an MLX training run), so wall-clock numbers varied up to 10× between runs; best observed:

| B × T | tokens/s (wall, best of 2) | forward |
|---|---|---|
| 1 × 128 | 1700 | 75 ms |
| 1 × 512 | 1560 | 328 ms |
| 2 × 256 | 1720 | 297 ms |
| 2 × 512 | 1320 | 777 ms |
| 4 × 256 | 1160 | 885 ms |
| 4 × 512 | 430 – 270 (memory-bound under load) | 4.8 s |

For scale, the single-core decode path (`forward_int.tern`) ran at 300–350 tokens/s at the same
time (590 on an idle machine). Profile at 4 × 512 (`TERN_PROF_INT_TRAIN=1`): BitLinear 1.7 s,
attention 1.0 s, head 0.4 s, norms 0.4 s, RoPE 0.2 s, elementwise iadd/imul/isilu
(single-threaded, rt_int.c) and GC ≈ 0.9 s; user 8.3 s + sys 2.4 s CPU, i.e. under 2 cores
were available on average. Every intermediate is an int64 `ints` (8 bytes per element), so
2048 tokens allocate ≈ 3 GB per forward; the system time is mostly first-touch page faults.

## Open problems

- **Error quantization for the BitLinear backward kernels.** `outer_acc` / `trit_update_fused` /
  `matvec_t` (tern/rt_train.c) take ternary or int8 errors with an integer scale per token;
  `dlogits` (int32 Q24) and the backpropagated errors need a per-token quantization step
  (absmax int8 or stochastic ternary + scale) that does not exist yet.
- **Speed.** The BitLinear runs the single-token table-lookup kernel per token on all cores; a
  multi-token kernel (reuse each weight byte for several tokens) or the Metal `matmul` (exact,
  same integers) would help at large B·T. iadd / imul / isilu are single-threaded.
- **Memory.** int64 storage of every tensor; a compact typed tape (int8 / int16 / int32 per the
  table above) would cut it ≈ 4×.

## Training loop

The full training step built on this forward pass (backward, error conversion, trit update,
non-ternary parameters, data, schedule, evaluation, checkpoint) is `examples/train_int.tern`,
specified by `tern/intref_trainstep.py`: see `docs/integer_trainer.md`.
