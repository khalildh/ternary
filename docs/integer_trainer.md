# Float-free training: the training loop

Stage 4 of float-free training: the whole training step of the ternary transformer with
integers only, written in tern. It assembles the batched forward + tape
(`docs/integer_training.md`), the integer backward ops and error quantizers
(`docs/integer_backward.md`), the BitLinear kernels and the integer trit update
(`docs/integer_update.md`).

| implementation | file |
|---|---|
| reference (the spec, numpy) | `tern/intref_trainstep.py` (`HP`, `Trainer.step`, `sched`, `lcg`) |
| initialization | `tern/intref_init.py` (`init_model`; CLI `uv run python -m tern.intref_init`) |
| non-ternary update | `tern/intref_params.py` (integer SR, docs/integer_params.md; default), `tern/intref_signsgd.py` (earlier sign-SGD placeholder, `params = 1`) |
| tern program | `examples/train_int.tern` (interpreted and compiled) |
| builtins | `tern/intops_step.py` (interpreter), `tern/rt_int_step.c` (compiled) |
| checks, runs, MLX comparison, generation | `phase2/check_train_int.py` |
| tests | `tests/test_train_int.py` |

## One step

```
t ← t + 1;  s = t − 1;  sc = sched(s)  (Q16);  gamma = sc·GAMMA >> 16, eta = sc·ETA >> 16 (floors)
batch      B starts from a Park–Miller LCG (state ← 48271·state mod 2^31−1, start = state mod (len − T − 1)),
           windows of T + 1 tokens read from the uint16 file (load_u16): tokens, targets (N = B·T rows)
forward    iembed_seq, per layer inorm_seq / ibitlinear_seq / irope_seq / iattend_seq / iadd / isilu / imul,
           final inorm_seq, ihead_seq, iloss_seq (per-token loss Q16, dlogits Q24 = p − onehot, shift 0)
backward   ihead_bwd → inorm_bwd(final norm) → per layer, top down:
             down BitLinear⁻ → inorm_bwd(mlp_subln) → imul_bwd, isilu_bwd → gate⁻ + up⁻ (iaddc)
             → inorm_bwd(mlp_norm), dx += · → o⁻ → inorm_bwd(attn_subln) → iattn_bwd → irope_bwd (q, k)
             → q⁻ + k⁻ + v⁻ → inorm_bwd(attn_norm), dx += ·
           → iembed_bwd(head dE, tokens, dx)
params     integer SR rule for embedding, gains, BitLinear scales (below)
```

Each BitLinear⁻ (output gradient dy, int32 Q24, N × out; input h = {q int8, a Q24} from the tape):

```
dx:  Q = iqerr8(dy, N, seed_err, ctr + 1);  dh = ierr_rescale(matvec_t(W, Q.a), Q.b, L.scale)
     (W before this step's update)
dW (default, err_dw = 0):  q = iqerr8w(dy, h.a, seed_err, ctr);  G = outer_acc8(q, h.q, out);
                           trit_update(W, S, G, eta, gamma)
dW (err_dw = 1):           E = iqerr3(dy, h.a, seed_err, ctr);  trit_update_fused(W, S, E.e, E.s, h.q, eta, gamma)
```

### Weight-gradient errors: int8 (default) or ternary

MLX simulation (91M model, 5M tokens; `phase2/fused.py --err-dw/--err-dx`): int8 stochastically
rounded errors for both dW and dx train as well as float (2.522 vs 2.551), while ternary dW errors
fall behind as training goes on (2.622, ~40% more noise-driven flips) although they looked
better at 1M tokens. So the trainer defaults to int8 errors for dW and keeps ternary ones as
`err_dw = 1`:

- **int8 (`iqerr8w` → `outer_acc8` → `trit_update`)**: dW = Σ_t (m_t a_t) e_t ⊗ q_t needs the
  per-token weight inside an int8 × int8 product, so `iqerr8w` folds it in first, u = e·a (exact,
  < 2^62), shifts u to 30 bits (k = max(0, bitlen(max|u|) − 30)) and stochastically rounds
  127·u/max|u| to int8 against **one scale per call**: E[q] = 127·u/max|u|, so
  dW_real ≈ outer_acc8(q, h.q)·max|u|·2^k / (127·2^48), unbiased. `outer_acc8` uses SDOT
  multiplies (int8 × int8) and materializes G (out × in int32), consumed by `trit_update`.
  Tokens with a small weight m_t·a_t get fewer int8 levels than with a per-token scale (still
  unbiased; MLX's int8 simulation quantizes per token).
- **ternary (`iqerr3` → `trit_update_fused`)**: trits per element plus an integer per-token scale
  s_t ∈ [0, 258]: multiplication-free (table lookups), fused with the update so G is never
  materialized; noisier.

### PRNG streams

Every random draw is `lowbias32((i + key) mod 2^32)` with `key = prng_key(seed, ctr)` (docs/integer_update.md):

| draw | seed | ctr / step | index i |
|---|---|---|---|
| dW errors (`iqerr8w` or `iqerr3`) of BitLinear j = 7·layer + site (q k v o gate up down = 0..6) | seed_err = run_seed + 2^32 | 256·t + 2j | t·n + j (iqerr3: T·n + t for token scales) |
| dx errors (`iqerr8`) | seed_err | 256·t + 2j + 1 | t·n + j |
| embedding update | seed_err | 256·t + 255 | flat element |
| trit update of BitLinear j | run_seed + (2 + j)·2^32 (`train_state`) | the state's own step | flat weight |

No two calls of a run share (seed, ctr); the domains differ in the seed's high word. The stride 256
allows 18 layers. The interpreter, compiled program and reference use the same draws, so they agree bit
for bit (the update's random number depends only on (seed, t, i), not on the visiting order).

### Schedule

`sched(s)` (Q16) has phase0.optim.cosine's shape: `(s + 1)·2^16 / warmup` (floor) for s < warmup, then
`6554 + 58982·c / 2^16` with c the cosine (1 + cos πf)/2 from a 65-entry Q16 table (built offline,
in the program as a literal) and linear interpolation, f = (s − warmup)/(total − warmup) in Q16.
Every multiplier (gamma, eta, embedding rate, gain and scale steps) is `floor(peak·sched/2^16)`.
Defaults (`HP`): gamma 197 (3e-3 in Q16), eta 7864 (γ·T/τ = 3e-3·2/0.05 = 0.12, trit2 rule),
as phase2's fused trainer.

## Non-ternary parameters

phase2 trains the embedding, norm gains and BitLinear scales with fp32 AdamW. The trainer uses the
integer rule of `docs/integer_params.md` by default (`params = 0`): stochastic-rounding normalized
SGD (`pstate` / `param_update`, `tern/intref_params.py`), on the int8 embedding (per-row normalizer,
rows renormalized by halving / doubling the Q32 row scale, decoupled weight decay lr/10), the Q16
gains and the Q24 BitLinear scales, with the step size `lr` (Q32, peak 1.5e-3·2^32 = 6442451) on the
trit rule's schedule. The swap point is the program's `update_params` (and `Trainer.update_params`).

Glue: the rule takes `ints` updated in place, so the program keeps the embedding as
`EMB = iembed_get(M)` ({a: int8 values, b: row scales}) and writes it back with `iembed_put` after
each update; each BitLinear scale is a 1-element vector mirrored into the record by `iset_scale`
(clamped to [1, 2^24 − 1], ierr_rescale's range); gains are the model's own vectors. Gradients are
handed over in a FIXED unit per tensor kind, `isat_shr(x, k)` = sat32(rshr(x, k)): dE >> 4
(max ≈ 3e9 on smoke at init), dg and dot unshifted: dE (head + scatter, Q24 int64), dg of `inorm_bwd`, and for
a scale dot = Σ_t ⟨dy_t, y_t⟩ = scale·∂L/∂scale (`idot`; y from the tape: q, k after RoPE (a rotation
keeps the dot), v, gate, up; o, down as the residual difference). The rule normalizes, so the unit
does not matter as long as it is fixed (the normalizer is a running mean over steps). The log's
"changed" column counts the rule's clipped values. PRNG: one `pstate` per tensor, seed
run_seed + (1000 + k)·2^32 (k = 0 embedding, 1 + 4·layer + g gains, 1 + 4·L final norm,
2 + 4·L + 7·layer + j scales), keyed on its own step counter.

### The earlier placeholder (`params = 1`)

Before the integer rule existed the trainer used this stand-in (`tern/intref_signsgd.py`, builtins
of the same names, the program's `update_params_signsgd`):

| parameter | format | gradient used | rule |
|---|---|---|---|
| embedding (tied head) | int8 rows + per-row Q32 scale | `dE` = head dE + iembed_bwd scatter (Q24 int64) | `iupd_embed`: E8 ← clip(E8 − sign(dE)·k, ±127), k = rate>>16 + [r16 < rate & 0xFFFF]: stochastic-rounded sign-SGD, rate in int8 steps per update (Q16); per-row scales frozen |
| norm gains | Q16 | `dg` of `inorm_bwd` | `iupd_gain`: g ← clip(g − sign(dg)·step, ±2^20) |
| BitLinear scale | Q24 | dot = Σ_t ⟨dy_t, y_t⟩ = scale·∂L/∂scale (`idot`; y from the tape: q, k after RoPE (a rotation keeps the dot), v, gate, up; o, down as the residual difference) | `iupd_scale`: scale ← clip(scale − sign(dot)·step, 1, 2^24 − 1) |

Sign updates ignore the gradient's scale (the 1/N of the mean loss, the Q formats). Weaknesses:
no momentum / second moment (Adam), no weight decay, a frozen per-row embedding scale (a row cannot
grow past 127 steps), sign noise on rare tokens' rows.

## Initialization

`tern/intref_init.py` draws phase0.model's init distribution with numpy (offline, like the tables):
embedding N(0, 0.02) → int8 + per-row scale (`intref.quantize_model`), BitLinear w ~ N(0, 0.02)
(o, down: 0.02/√(2·n_layers)) → latent-free trits clip(round(w/absmean)) + scale = absmean (Q24),
gains 1.0, RoPE and SiLU tables. It writes the `load_imodel` .npz. The draws are not MLX's (same
distribution, different values).

## Builtins

| builtin | result | |
|---|---|---|
| `load_u16(path, start, count)` | ints | `count` uint16 elements from element `start` of a raw file (token windows) |
| `u16_len(path)` | int | elements in the file |
| `idot(a, b, shift)` | int | Σ rshr(a_i·b_i, shift), exact, clamped to ±2^62 |
| `iqerr8w(e, a, seed, ctr)` | ints (int8) | int8 weight-gradient errors, one scale per call (above) |
| `iupd_embed(M, dE, rate, seed, ctr)` | int | placeholder embedding update in place; values changed |
| `iupd_gain(g, dg, step)` | int | placeholder gain update in place; gains changed |
| `iupd_scale(L, dot, step)` | int | placeholder scale update in place; the new scale |
| `save_imodel(path, M)` | int | the model as a `load_imodel` .npz (uncompressed zip, CRC-32); arrays written |

The interpreter's `trit_update*` now also drop the dense-weight cache of `ibitlinear_seq`
(tern/trainops.py `set_dense`), so a forward after an update sees the new trits.

## Checks

**Bit-exactness** (`uv run python -m phase2.check_train_int exact --steps 5 --batch 4 [--err-dw 1]
[--threads 1,2,4,10]`): a micro model (vocab 8192, dim 64, 2 layers, 4 heads, ffn 176), B × T =
4 × 32 windows of TinyStories, 5 steps + evaluation: the reference, the interpreter and the
compiled program print identical per-step lines (loss sum, flips, saturations, changed
parameters) and validation losses, save identical models (all 71 arrays: trits, embedding,
gains, scales, tables) and identical trit-update states (accumulators, t, flips, rms, K, S of all
14 BitLinears) — for int8 and for ternary weight-gradient errors, and for compiled runs at
`TERN_THREADS` = 1, 2, 4, 10 (multicore kernels). `tests/test_train_int.py` repeats this on a
synthetic stream (vocab 40) and checks that the loss falls over 30 steps.

**Learning** (smoke preset: vocab 8192, dim 128, 2 layers, 4 heads, ffn 352; TinyStories; B × T =
8 × 128, 600 steps = 0.6M tokens, warmup 60, cosine; validation = the first 32 windows of 128 tokens
of valid.bin; same batches for every run (the LCG starts)). Integer runs: compiled
`examples/train_int.tern`, int8 dW errors, `uv run python -m phase2.check_train_int train --steps 600
--batch 8 --seq 128 --warmup 60 --eval-every 50 --eval-windows 32 [--params 1] [--lr N]`. MLX: phase2's
fused latent-free trainer (trit2 accumulator, gamma 3e-3, tau 0.05, fp32 AdamW lr 1.5e-3 for the
float params, f32 compute), `... mlx` with the same arguments. Validation loss (nats/token):

| step | MLX fp32 AdamW | integer, sign-SGD placeholder (`params = 1`) | integer, integer SR (`params = 0`, lr/16) |
|---:|---:|---:|---:|
| 0 | 9.027 | 9.058 | 9.058 |
| 50 | 6.041 | 6.412 | 8.385 |
| 100 | 5.712 | 5.545 | 7.690 |
| 150 | 5.124 | 5.348 | 7.093 |
| 200 | 4.712 | 5.229 | 6.655 |
| 300 | 4.396 | 5.188 | 6.102 |
| 400 | 4.276 | 5.134 | 5.830 |
| 500 | 4.212 | 5.069 | 5.704 |
| 600 | 4.165 | 5.041 | 5.651 |

The integer trainer learns (9.06 → 5.07 / 5.65 in 0.6M tokens, no float anywhere at run time) but
trails the float trainer by ~0.9 nats (sign-SGD) / ~1.5 nats (SR at lr/16) at 500–600 steps. The
integer SR rule at its MLX-tuned lr (1.5e-3) diverged at step 39 and at lr/4 at step 119 (gradients
saturated int32, then `iqerr8` rejected the −2^31 value); lr/16 is stable but slow, so `HP.lr`
defaults to 1.5e-3/16. A smoke run with a per-call power-of-two gradient unit (instead of the fixed
`isat_shr` units) was unstable too (val 6.38 → 8.46 → 6.22, 21807 saturations). Likely contributors
(open): the scale and gain updates (a one-element tensor normalized by its own RMS moves by ≈ lr
every step, 10 % of a BitLinear scale per step at lr 1.5e-3), no global gradient clipping (MLX clips
the float grads to norm 1), the error quantization noise, and the iqerr8w per-call scale.

Two runs of the sign-SGD configuration (one killed at step 541, one complete) printed identical
lines: the run is deterministic. Greedy text from the sign-SGD checkpoint (`model_out.npz`) with
the unchanged `examples/forward_int.tern` (`uv run python -m phase2.check_train_int generate --name
<run>`), 20 tokens:

    "Once upon a time, there was a little" → " girl named Tim. He was a big, "I want to play with the park.\nOne"
    "Tom and Lily went to the"             → " park.\nOne day, "I can't want to the park.\n"I can help"

(the SR lr/16 checkpoint, val 5.65, still loops on ".\nThe.").

**Throughput** (compiled, M4 Pro shared with other agents' jobs at load average 40–97, so
wall-clock numbers are pessimistic and noisy): smoke, B × T = 8 × 128: 380–2170 tokens/s (2170 at the lowest load); 16 × 256:
1100 tokens/s. Profile at 16 × 256 (ternary dW then): head backward (exact int64 products,
2·N·V·D) ≈ 40 %, trit update ≈ 11 %, error quantizers (single-threaded) ≈ 7 %, matvec_t 4 %,
attention backward 3 %, forward ≈ 10 %. The 91M model (12 layers, D = 768) at 2 × 256 runs at
11–22 tokens/s: per step of 512 tokens forward + loss 4.1 s, error quantizers 3.0 s
(single-threaded), matvec_t 3.4 s, outer_acc8 3.4 s, trit_update 0.8 s, head backward 2.2 s,
attention backward 0.9 s, the rest (inorm_bwd, irope_bwd, idot, residual adds, GC) ≈ 5 s.
At ~20 tokens/s, phase2's 5M-token run would take ~3 days; the MLX trainer does it in hours.

## Open problems

- **Speed.** Multi-thread the error quantizers, `inorm_bwd`, `idot` and the elementwise ops;
  make the head backward int8 × int8 (stochastic int8 dlogits) or split-int32; a multi-token
  matvec_t / outer_acc8 that reads int8 instead of int64 `ints` (every tensor is int64 in tern,
  so conversions and memory traffic dominate the small kernels).
- **Non-ternary parameters**: the integer SR rule receives gradients in fixed units chosen from
  init magnitudes (`isat_shr`); a per-call power-of-two unit (as the MLX `--exact` simulation) was
  unstable here. Its hyper-parameters were tuned on the MLX simulation, not on this integer backward pass.
- **iqerr8w** uses one scale per call (needed for a plain int8 × int8 kernel); a kernel taking a
  per-token integer weight (as `outer_acc` does for ternary errors) would allow per-token int8.
- **Normalizer and P.** With ternary errors, `G` carries a per-call factor P (iqerr3) and with
  int8 errors max|u|·2^k; the trit update's EMA normalizer mixes steps with different factors.
  A per-step rescale of G (or folding the factor into eta) would make it exactly scale-free.
- **Checkpoint**: `save_imodel` writes the model only; the trit accumulators and normalizer state
  are saved separately (`state_out.npy`) but not reloadable yet, so training cannot resume.
- `bitlinear_backward_dp` (docs/data_parallel.md) uses the same ternary errors for dx and dW; this
  trainer's dx uses int8 errors, so it calls matvec_t and the update separately (both multicore
  via `TERN_THREADS`).
