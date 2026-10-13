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
| tern program | `examples/train_int_tensor.tern` (arguments; the trainer: `examples/int_tensor_trainer.tern` `train()`), interpreted and compiled |
| its ops | `examples/int_tensor.tern` (forward, loss, backward, error quantizers as tensor ops, with GPU entry points `tgpu_*`), `examples/trit_update.tern` (the trit update on ptrit weights), `examples/int_params.tern` (the integer SR rule) |
| builtins it uses | data, model I/O, the placeholder rule, `save_ragged`, `isat_count`: `tern/intops_step.py` (interpreter), `tern/rt_int_step.c` (compiled) |
| checks, runs, MLX comparison, generation | `phase2/check_train_int.py` |
| one-step gradient / update comparison with MLX | `phase2/grad_compare.py` |
| tests | `tests/test_train_int_tensor.py` (bit-exactness), `tests/test_train_int.py` (spec parts, learning) |

The trainer was first written with model builtins (examples/train_int.tern / int_trainer.tern: `iembed_seq`,
`inorm_seq`, `ibitlinear_seq`, `iqerr8`, ...); the tensor version replaced it and the builtins are retired
(tern/README.md "Retiring builtins"). The op names below are the specs' (tern/intref*.py), which the tensor ops
of examples/int_tensor.tern reproduce bit for bit.

## One step

```
t ← t + 1;  s = t − 1;  sc = sched(s)  (Q16);  gamma = sc·GAMMA >> 16, eta = sc·ETA >> 16 (floors)
batch      B starts from a Park–Miller LCG (state ← 48271·state mod 2^31−1, start = state mod (len − T − 1)),
           windows of T + 1 tokens read from the uint16 file (load_u16): tokens, targets (N = B·T rows)
forward    embed, per layer inorm / BitLinear / RoPE / attend / residual add / SiLU · up (SwiGLU),
           final inorm, head, loss (per-token loss Q16, dlogits Q24 = p − onehot, shift 0)
           (examples/int_tensor.tern body, head_loss; spec tern/intref_train.py)
backward   head_bwd → norm_bwd(final norm) → per layer, top down:
             down BitLinear⁻ → norm_bwd(mlp_subln) → glu_bwd (mul_bwd, silu_bwd) → gate⁻ + up⁻ (addc)
             → norm_bwd(mlp_norm), dx += · → o⁻ → norm_bwd(attn_subln) → attn_bwd → rope_bwd (q, k)
             → q⁻ + k⁻ + v⁻ → norm_bwd(attn_norm), dx += ·
           → scatter_add(head dE, tokens, dx)  (spec tern/intref_bwd.py)
params     integer SR rule for embedding, gains, BitLinear scales (below): normalizer without lag,
           one global integer gradient-norm clip factor, all BitLinear scales one tensor
```

Each BitLinear⁻ (output gradient dy, int32 Q24, N × out; input h = {q int8, a Q24} from the tape):

```
dx:  (q, m) = qerr8(dy, seed_err, ctr + 1);  dh = err_rescale(q W, m, L.scale)
     (W before this step's update)
dW (default, err_dw = 0):  q = qerr8w(dy, h.a, seed_err, ctr);  G = qᵀ h.q (int8 × int8);
                           U.update(W, S, G, eta, gamma)          (examples/trit_update.tern)
dW (err_dw = 1):           (τ, s, _) = qerr3(dy, h.a, seed_err, ctr);  U.update_fused(W, S, τ, s, h.q, eta, gamma)
(on the GPU: tgpu_bitlinear_bwd does dx and G in one command buffer; in a GPU batch the trit update is
queued too: U.queue / U.finish, docs/gpu_training.md)
```

### Weight-gradient errors: int8 (default) or ternary

MLX simulation (91M model, 5M tokens; `phase2/fused.py --err-dw/--err-dx`): int8 stochastically
rounded errors for both dW and dx train as well as float (2.522 vs 2.551), while ternary dW errors
fall behind as training goes on (2.622, ~40% more noise-driven flips) although they looked
better at 1M tokens. So the trainer defaults to int8 errors for dW and keeps ternary ones as
`err_dw = 1`:

- **int8 (`iqerr8w` → `outer_acc8` → the trit update)**: dW = Σ_t (m_t a_t) e_t ⊗ q_t needs the
  per-token weight inside an int8 × int8 product, so `iqerr8w` folds it in first, u = e·a (exact,
  < 2^62), shifts u to 30 bits (k = max(0, bitlen(max|u|) − 30)) and stochastically rounds
  127·u/max|u| to int8 against **one scale per call**: E[q] = 127·u/max|u|, so
  dW_real ≈ outer_acc8(q, h.q)·max|u|·2^k / (127·2^48), unbiased. `outer_acc8` uses SDOT
  multiplies (int8 × int8) and materializes G (out × in int32), consumed by the trit update
  (examples/trit_update.tern `update`).
  Tokens with a small weight m_t·a_t get fewer int8 levels than with a per-token scale (still
  unbiased; MLX's int8 simulation quantizes per token).
- **ternary (`iqerr3` → `update_fused`)**: trits per element plus an integer per-token scale
  s_t ∈ [0, 258]: multiplication-free (table lookups in the builtin kernels; the tensor trainer forms G with
  `@`, as `update_fused` does); noisier.

### PRNG streams

Every random draw is `lowbias32((i + key) mod 2^32)` with `key = prng_key(seed, ctr)` (docs/integer_update.md):

| draw | seed | ctr / step | index i |
|---|---|---|---|
| dW errors (`iqerr8w` or `iqerr3`) of BitLinear j = 7·layer + site (q k v o gate up down = 0..6) | seed_err = run_seed + 2^32 | 256·t + 2j | t·n + j (iqerr3: T·n + t for token scales) |
| dx errors (`iqerr8`) | seed_err | 256·t + 2j + 1 | t·n + j |
| embedding update | seed_err | 256·t + 255 | flat element |
| trit update of BitLinear j | run_seed + (2 + j)·2^32 (`U.state`) | the state's own step | flat weight |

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

phase2 trains the embedding, norm gains and BitLinear scales with fp32 AdamW (clip_grad_norm 1.0).
By default (`params = 0`) the trainer uses the integer rule of `docs/integer_params.md`, which is
stochastic-rounding normalized SGD (`pstate` / `param_update`, `tern/intref_params.py`). It applies
to the int8 embedding (per-row normalizer, rows renormalized by halving or doubling the Q32 row
scale, decoupled weight decay lr/10) and to the Q16 gains. The step size `lr` is Q32, with peak
1.5e-3·2^32 = 6442451 (phase2's AdamW peak) on the trit rule's schedule. The rule is swapped at
the program's `update_params` (and `Trainer.update_params`). Three trainer settings are HP fields,
all on by default; setting one to 0 restores the earlier behavior:

- **`nolag = 1`**: the rule's running mean square includes this step's gradient (`param_update`'s
  `hp[7]`), as in MLX's AdamW and the float simulation. With the trit rule's one-step lag, a
  gradient spike after quiet steps passed through unnormalized. At lr 1.5e-3 the one-element
  scales jumped 10–40 × lr per step and collapsed to 1 LSB within 40 steps. The backward pass then
  saturated and the run diverged (val 9.7 at step 50). This caused the SR rule to diverge at its
  tuned lr.
- **`clip = 1`**: global gradient-norm clipping. It is MLX's `clip_grad_norm(g, 1.0)` of the
  mean-loss float gradients, done in integers (`clip_gmul`):
  - All non-ternary gradients are put in one unit: sum loss, with respect to the real parameter,
    in Q8.
  - The squared norm is `S2 = idot(gE, gE, 24) + Σ_gains idot(g, g, 32) + idot(gs, gs, 16)`, where
    gE is the Q20 embedding gradient, the gains are Q24 and gs are the Q16 scale gradients. The
    sum saturates at 2^62.
  - The mean-loss norm is > 1 iff `S2 > (N·2^8)^2`. Then `gmul = floor(N·2^8·2^16 / isqrt(S2))`
    (Q16); otherwise gmul = 2^16.
  - Every `param_update` gets `gmul` (`hp[8]`: `G = rshr(G·gmul, 16)`).

  The computation is deterministic: exact integer sums, a Newton isqrt in the program and
  `math.isqrt` in the reference. The trit update is not clipped; MLX does not clip it either.
- **`scale_group = 1`**: the 7·L BitLinear scales form one Q24 tensor with one normalizer. They
  are updated with dL/dscale in Q16 (`scale_grad`: round(dot·2^(24 or 21) / scale)), where dot =
  scale·∂L/∂scale comes from `idot` (Q19 for q k v gate up, Q16 for o down). A scale whose gradient
  is small compared with the others' (v, up, whose outputs are renormalized) is therefore not
  normalized up to a full lr step every step. With `scale_group = 0`, each scale is its own
  one-element tensor with `dot` as the gradient.
- `scale_min` (default 1): a floor for the scales. A scale at the bottom switches its layer off for
  good: its integer output rounds to 0, so its gradient is exactly 0. This happens to layer 0's o
  projection on the smoke runs, and MLX's float scale goes to ~0 or negative there too. A floor of
  4096 (2.4e-4) trained worse (4.44 / 4.48 vs 4.04 / 4.10 for seeds 0 / 1), so the floor is off.

Glue between the rule and the program:

- **Embedding.** The rule takes `ints` updated in place, so the program keeps the embedding as
  `EMB = iembed_get(M)` ({a: int8 values, b: row scales}) and writes it back with `iembed_put`
  after each update.
- **Scales.** The BitLinear scales live in an `ints` vector (`SC_ALL`, or one 1-element vector per
  scale). `iset_scale` mirrors them into the records, clamped to [max(scale_min, 1), 2^24 − 1]
  (ierr_rescale's range).
- **Gains** are the model's own vectors.
- **Gradient units.** Gradients are handed over in a FIXED unit per tensor kind, with
  `isat_shr(x, k)` = sat32(rshr(x, k)):
  - dE >> 4: dE is the head + scatter gradient, Q24 int64;
  - dg unshifted: the gain gradient of `inorm_bwd`;
  - for a scale, the dot = Σ_t ⟨dy_t, y_t⟩ (`idot`). y comes from the tape: q and k after RoPE (a
    rotation keeps the dot), v, gate, up; for o and down, the residual difference.

  The rule normalizes, so the unit does not matter as long as it is fixed.
- **Log.** The "changed" column counts the rule's clipped values.
  - `scales_at_min=n/total` (eval lines): BitLinear scales at the floor (≤ scale_min), i.e. switched-off layers, out of 7·L.
  - `max_flips=f@t` (eval lines): the largest single-step trit flip count so far and its (first) step; a spike flags a gradient spike.
- **PRNG.** Each tensor has one `pstate`, seed run_seed + (1000 + k)·2^32, keyed on its own step
  counter: k = 0 for the embedding, 1 + 4·layer + g for the gains, 1 + 4·L for the final norm,
  2 + 4·L + 7·layer + j for per-tensor scales; the scale group uses k = 2 + 4·L.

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

The builtins the trainer uses (everything else is tensor code):

| builtin | result | |
|---|---|---|
| `load_u16(path, start, count)` | ints | `count` uint16 elements from element `start` of a raw file (token windows) |
| `u16_len(path)` | int | elements in the file |
| `iupd_embed(M, dE, rate, seed, ctr)` | int | placeholder embedding update in place; values changed |
| `iupd_gain(g, dg, step)` | int | placeholder gain update in place; gains changed |
| `iupd_scale(L, dot, step)` | int | placeholder scale update in place; the new scale |
| `iembed_get(M)`, `iembed_put(M, q, e)`, `iset_scale(L, v)` | | the builtin model (the master copy) and its embedding / scales |
| `save_imodel(path, M)` | int | the model as a `load_imodel` .npz (uncompressed zip, CRC-32); arrays written |
| `save_ragged(path, rows)` | | the trit-update states (a list of ints as one .npy) |
| `isat_count()` | int | saturations counted by queued GPU kernels since the last call |

`idot(a, b, shift)` (Σ rshr(a_i·b_i, shift), exact, clamped to ±2^62) stays a builtin for other programs; the
trainer's dots are tensor sums (`int_tensor.idot`, `dot_into`, on the GPU `tgpu_idot`).

## Checks

**Bit-exactness** (`uv run python -m phase2.check_train_int exact --steps 5 --batch 4 [--err-dw 1]
[--threads 1,2,4,10] [--devices cpu,gpu,auto]`): a micro model (vocab 8192, dim 64, 2 layers, 4 heads, ffn 176), B × T =
4 × 32 windows of TinyStories, 5 steps + evaluation: the reference, the interpreter and the
compiled program print identical per-step lines (loss sum, flips, saturations, changed
parameters) and validation losses, save identical models (all 71 arrays: trits, embedding,
gains, scales, tables) and identical trit-update states (accumulators, t, flips, rms, K, S of all
14 BitLinears) — for int8 and for ternary weight-gradient errors, and for compiled runs at
`TERN_THREADS` = 1, 2, 4, 10 (multicore kernels) and `TERN_DEVICE` = cpu, gpu, auto (docs/gpu_training.md).
`tests/test_train_int_tensor.py` repeats this on a synthetic stream (vocab 40); `tests/test_train_int.py` checks
that the loss falls over 30 steps.

**Learning** (smoke preset: vocab 8192, dim 128, 2 layers, 4 heads, ffn 352; TinyStories; B × T =
8 × 128, 600 steps = 0.6M tokens, warmup 60, cosine; validation = the first 32 windows of 128 tokens
of valid.bin; every run uses the same batches, from the LCG starts).

Integer runs use the compiled trainer with int8 dW errors (these results were measured with the builtin
trainer, examples/train_int.tern, which computed the same integers):

    uv run python -m phase2.check_train_int train --steps 600 --batch 8 --seq 128 --warmup 60 \
        --eval-every 50 --eval-windows 32 [--params 1] [--lr N] [--nolag 0] [--clip 0] \
        [--scale-group 0] [--scale-min N] [--seed S]

MLX runs use phase2's fused latent-free trainer: trit2 accumulator, gamma 3e-3, tau 0.05, fp32
AdamW lr 1.5e-3 + clip_grad_norm 1.0 for the float params, f32 compute. The command is `... mlx` with
the same arguments, plus:

- `--init int`: start from the integer trainer's init model, dequantized;
- `--err int8`: int8 stochastic dW / dx errors;
- `--fparams sr`: phase2/train_intparams.py's float simulation of the SR rule.

Validation loss at step 600 (nats/token), seed 0 unless noted:

| run | val @ 600 |
|---|---:|
| MLX AdamW, MLX's own init | 4.137 |
| MLX AdamW, integer init (seed 0 / seed 1) | 4.202 / 4.135 |
| MLX AdamW, integer init, int8 dW and dx errors | 4.128 |
| MLX SR simulation (float), integer init | 4.326 |
| MLX SR simulation, int8 errors, integer init | 4.233 |
| integer, sign-SGD placeholder (`params = 1`; before this work) | 5.041 |
| integer, SR lr/16, lagged normalizer (before) | 5.651 |
| integer, SR lr 1.5e-3, lagged (before) | crash (`iqerr8` rejected −2^31 at step 39) |
| + symmetric saturation at −(2^31 − 1) | no crash, diverges: val 9.73 @ 50, 7.88 @ 300 (stopped) |
| + clipping + scale group, still lagged | 5.082 (val 10.5 @ 50) |
| + no lag (`nolag = 1`), no clip, per-tensor scales | 4.079 (seed 1: 4.023) |
| + no lag + clip | 4.142 |
| **+ no lag + clip + scale group (default)** | **4.040** (seed 1: 4.098) |
| default + scale floor 4096 | 4.437 (seed 1: 4.480) |

The ~0.9-nat gap is gone. On the same init and batches the integer trainer now matches the float
one: 4.04 / 4.10 vs 4.20 / 4.14 for seeds 0 / 1. Run-to-run differences of ±0.1 are noise here, so
clipping and the scale group are neutral within that noise; the lag fix is what matters. These
runs ran at 1600–3500 tokens/s.

### Where the gap came from (phase2/grad_compare.py)

`uv run python -m phase2.grad_compare [--from runs/<run> --at 600] [--seeds 4]` runs ONE step from
the same model state in two ways:

- in MLX, in float32, with the integer model's values dequantized;
- in the reference, through its capture hook.

It then compares, per tensor, the gradients handed to the update rules: cosine, norm ratio, sign
agreement on the larger half, and zero fraction. The tensors are the embedding, all gains, every
scale, and every BitLinear's dW in four variants: the trainer's int8 G, the exact dW from the
integer dy, the integer backward with an unquantized dx path, and the mean over error seeds. It
also compares the trit flips of the integer step with the flips the float gradient would make from
the same accumulators. Findings:

- **Forward and backward are not the gap.**
  - Integer and MLX losses agree to 1e-4: 9.0537 vs 9.0537 at init, 3.8643 vs 3.8644 after 600
    steps.
  - At init every gradient has cosine ≥ 0.998 (weights, with int8 errors). The embedding has
    0.9999, the gains 0.9999–1.0, and norm ratios are 0.998–1.002.
  - After 600 steps, BitLinear dW cosine is 0.991–0.999 (mean 0.997). Averaged over 4 error seeds
    it is 0.996–1.000, so what is left is unbiased int8 error noise, not bias. The embedding has
    0.9998 and the gains ≥ 0.9997.
  - There are no flushes to zero and almost no saturation in the default runs (9–125 saturated
    values in 600 steps).
  - Error-quantization noise does not compound visibly through the 2 layers: the exact-dx variant
    differs from the trainer's by < 0.005 in cosine.
  - The coarser per-call iqerr8w scale is invisible at this batch size.
- **Trit updates agree.** From the same accumulators the integer step makes 332 flips and the float
  gradient 335, with 325 in common. The integer trit normalizer differs (pressure rms / eta is
  0.49–1.29 instead of 1, from the lag plus the per-call factor of G), with no visible effect.
- **Scale gradients** agree in sign and to 1–5 % in size, except near zero, where a BitLinear output
  rounds to 0.
- **The gap was the update rule of the non-ternary parameters.** The lagged normalizer let gradient
  spikes through, and the scales ran away (see above). The MLX SR simulation (float, no lag) trains
  like AdamW, and so does the integer rule without the lag. Every other candidate is within noise:
  - missing AdamW momentum / adaptivity, and the lr / schedule;
  - init: MLX init vs integer init gives 4.14 vs 4.20;
  - int8 errors: 4.13 vs 4.20 in MLX.

Two runs of the sign-SGD configuration (one killed at step 541, one complete) printed identical
lines: the run is deterministic. Greedy text from the sign-SGD checkpoint (`model_out.npz`) with
the unchanged `examples/forward_int.tern` (`uv run python -m phase2.check_train_int generate --name
<run>`), 20 tokens:

    "Once upon a time, there was a little" → " girl named Tim. He was a big, "I want to play with the park.\nOne"
    "Tom and Lily went to the"             → " park.\nOne day, "I can't want to the park.\n"I can help"

(the sign-SGD checkpoint; the earlier SR lr/16 checkpoint, val 5.65, looped on ".\nThe.").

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
- **Non-ternary parameters.** The gradient units are fixed per tensor kind (`isat_shr`, chosen from
  init magnitudes). A per-call power-of-two unit was unstable with the lagged normalizer and has
  not been retried without the lag. The smoke preset cannot rank clipping, scale grouping or
  floors (±0.1 nats between seeds); a larger run should.
- **Trit-rule normalizer.** It is lagged, and it is fed G with a per-call factor (next item). This
  is harmless on smoke: the flip sets match MLX's to 98 %. Making it lag-free needs two passes in
  the fused kernels.
- **iqerr8w** uses one scale per call (needed for a plain int8 × int8 kernel); a kernel taking a
  per-token integer weight (as `outer_acc` does for ternary errors) would allow per-token int8.
  A scale per **output channel** (a column of the errors = a row of G) also keeps the product a plain int8 × int8
  one (the scale factors out of G's row). The integer hybrid trainer (docs/integer_hybrid.md) found the per-call
  scale to be its main source of gradient noise: outputs with small gradients (q / k next to v in one stacked
  projection, rare-token rows of the tied embedding) got few or no int8 levels; per channel, every gradient's single
  draw was at cos ≥ 0.998 to its expectation and the 10M-token val loss went from 2.351 to 2.297. Not tried here.
- **Normalizer and P.** With ternary errors, `G` carries a per-call factor P (iqerr3) and with
  int8 errors max|u|·2^k; the trit update's EMA normalizer mixes steps with different factors.
  A per-step rescale of G (or folding the factor into eta) would make it exactly scale-free.
- **Checkpoint**: `save_imodel` writes the model only; the trit accumulators and normalizer state
  are saved separately (`state_out.npy`) but not reloadable yet, so training cannot resume.
- `bitlinear_grad_dp` (docs/data_parallel.md) uses the same ternary errors for dx and dW; this
  trainer's dx uses int8 errors, so it computes dx and G with its own ops (multicore via `TERN_THREADS`)
  and runs the same tern update.
