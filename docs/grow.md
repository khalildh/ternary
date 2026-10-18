# Growing a trained integer hybrid

`grow/` turns a checkpoint of the integer hybrid ([integer_hybrid.md](integer_hybrid.md); `RUN/step_NNNNN` of
`examples/hybrid_int_train.tern`) into a checkpoint of a bigger model that computes **the same function**: on every
input its logits are the source's, integer for integer. The bigger model then trains on with the integer trainer, and
its new parts get gradients from the first step. Two kinds of growth are exact without changing the model:

| growth | how it stays exact | bound |
|---|---|---|
| **depth**: new layers anywhere (interleaved, appended, prepended, an explicit plan) | the new layer's output projections W_o and C are zero, so x_m = x + 0 and x' = x_m + 0 | NL ≤ 31 |
| **FFN width**: F → F2 code units per half | the new rows of W_xy are zero, so the new codes are 0 and the old ones are unchanged | F2 ≤ 90 |

More attention heads and a wider residual stream (d_model) are not exact under the current definition; the reasons
and the model change that would make them exact are [below](#heads-and-d_model).

```sh
uv run python -m grow runs/mix-d768-l12-v3-decay15m/step_247804 runs/mix-d768-l24/step_247804 --layers 24 --check 3
uv run python -m grow SRC NEWRUN/step_NNNNN --layers 16 --where append --ffn 90 --init shuffle
uv run python -m grow SRC NEWRUN/step_NNNNN --plan 0,1,n,2,3,n,4,5,n            # explicit positions
```

Options: `--layers N` with `--where interleave` (the default: the new layers spread evenly, each right after the layer
it was copied from), `append` or `prepend`; or `--plan` (the source layers 0..NL−1 in order, each once, and `n` for a
new layer copied from the source layer before it, `nK` from source layer K). `--init copy` (default) or `shuffle` (each
row of the copied matrices permuted: the same row maxima, so the same row scales, without duplicating a neighbour).
`--ffn F2`. `--opt keep|reset` (the optimizer state, [below](#optimizer-state)). `--seed`. `--check K`: K random windows
of `--check-len` tokens through the reference forward of both checkpoints, compared bit for bit.

The output is a step dir inside a new run dir: `NEWRUN/cfg.npy` gets the grown shape (the chat, the decoders, `eval`
and the trainer read it there), `tokenizer.json` and `sched.npy` are copied from the source run, `state.npy` /
`recent*.npy` from a `resume_NNNNN` source. Every file has the trainer's `save_state` layout and dtypes. One layer is
in memory at a time.

## Depth

A new layer computes x_m = satc(x + lin(o8, W_o)) and x' = satc(x_m + cube(xy, C)). With the int16 masters of W_o and
C all zero, their int8 copies rshr(P, 8) are zero, the products are exactly 0, and x' = x. Nothing else of the layer
reaches the residual stream, so any values of its gains, W_qkv and W_xy keep the function; they are copied from a
neighbouring layer ("duplicate, then zero the outputs") so they are trained values in the right ranges.

Gradients: dW_o = dY a_o ⊗ o8 and dC = dY a_xy ⊗ xy16 are nonzero at the first step (the layer's input side is
nonzero, dY is the residual gradient). The input side gets its gradient through W_o and C (dO = dY W_o), i.e. from
the step at which their int8 copies move off zero: the standard zero-output growth (as zero-initialized LoRA B or
ReZero), not a dead branch. `tests/test_grow.py::test_new_parts_train`: at step 1 the new W_o and C have nonzero
gradients and moved masters; within a few steps their int8 copies are nonzero and the new W_qkv / W_xy get gradients.

Zero rows and the row scales: every zero row keeps a positive scale (the neighbour's e). The rule refuses e ≤ 0,
skips the row renormalization of an all-zero row (it needs max|P| > 0), and with a trained-size e the first step moves
the master by lr in real units (L = lr·2^24/e Q16 LSBs per normalized unit). The int8 copy is nonzero once |P| ≥ 128;
until then the renormalization doubles P and halves e every step while max|P| < 8129, so it takes a few steps (at the
d768 run's lr 2.5e-4 and a copied e, an estimated few LSBs at step 1, growing with the momentum and the doubling). A tiny e would be
worse: L saturates at 2^31 − 1 and e grows by one doubling per step.

The bound NL ≤ 31: the error quantizers' PRNG counters are 256 t + 2 j + w with j = 4 l + site (`intref_hybrid.Cfg`).
The rule's and the quantizers' PRNG streams are keyed by the layer index, so a source layer at a new index draws other
random numbers when training continues (the function is unaffected; the run is as reproducible as any other).

## FFN width

The triadic FFN projects h_m to p = (p_x, p_y), F values each; per half the codes are c8 = absmax(p) on −CQ..CQ with
the unit ac = max|p|·2^32 / (CQ·n), n = isqrt(Σ p² + ε); the pair code xy16 = c8x ⊗ c8y (F² values, index i·F + j)
feeds the cube C (D × F²). Widening to F2:

- W_xy (2F2 × D): the old rows at x 0..F−1 and y F2..F2+F−1, the new rows **zero** (scale: the median of their half's).
  Their p is exactly 0, so each half's max|p| and Σ p² are the same integers, the old codes and units are unchanged,
  the new codes are 0, and every pair that reads a new unit is 0.
- C (D × F2²): old column i·F + j at i·F2 + j; the new columns **nonzero** (each row's new entries sampled from the
  row's own, so the row's max and its scale e are unchanged). The cube's sum over F2² pairs adds only zero terms.
- Gradients: dXY = dY through C has nonzero new columns, the codes' backward gives dc_x,i = Σ_j dXY_ij c8y_j ≠ 0 for a
  new unit i and, with p_i = 0 (so x̂_i = 0), dp_i = dc_i·Rn: the zero W_xy rows get a gradient at the first step.

The other wiring (new W_xy rows nonzero, new C columns zero) is **not** exact: a nonzero new p changes its half's
absmax and l2 norm, so every old code (`test_the_check_has_teeth`). A new layer of a widened model gets W_xy rows
for its new units too (shuffled copies of random rows of the same half) since its C is zero anyway; with zero rows
and zero C its new units could never get a gradient.

F2 ≤ 90 is the model's bound (|acc| ≤ 127³ F² < 2^34; the GPU rule's rows of F² ≤ 8192; with codeq 45 the one-pass
pair code's int32 sums of F² ≤ 8100 terms). The d768 F80 model can grow to F 90 (C rows of 8100).

## Optimizer state

`--opt keep` (default): each source tensor keeps its momentum and rule state (r2, c, t) under its new name; the new
tensors (all six of a new layer) get a new run's state (momentum 0, r2 0, c 0, t 0). A widened W_xy's new rows get
momentum 0 and the mean r2 of their half's rows: with r2 = 0 next to a converged bias weight c ≈ 2^32 the first
normalized steps of those rows would be ~11× (2^3.5) the others'. A widened C keeps its rows' r2; the new entries
start with momentum 0. `--opt reset`: every tensor fresh. Kept states keep the source's step counts t, so in a grown
model the tensors' t differ (each tensor's rule is independent: t only keys its PRNG draws and c its bias correction).

## Continuing training

The trainer needs no change. Two ways (`tests/test_grow.py::test_compiled_trainer` runs both with the compiled trainer
on the CPU, after `eval` of the grown checkpoint printed the source's val loss):

```sh
B=./examples/hybrid_int_train
# a new run from the grown parameters: the source tensors' optimizer state (from_opt=1) or a fresh optimizer (without);
# the lr schedule restarts (warmup 10% of tokens=, or sched=wsd warmup_tokens=); give the source run's lr= (the default
# is 2e-3 192 / D: 5e-4 at d768, the mix runs used lr=1073742)
$B train runs/mix-d768-l24-ft from=runs/mix-d768-l24/step_247804 from_opt=1 data=data/mix tokens=50000000 \
    lr=1073742 sched=wsd warmup_tokens=2000000 decay=0.2
# a decay branch of a stable (wsd) run, grown: the source run's sched.npy (copied into the grown run dir), data order
# and step count continue from step NNNNN (the OUT dir's name), ending in a decay of decay_tokens
$B train runs/base-l24-d10m branch=runs/base-l24/step_48829 data=data/mix decay_tokens=10000000
```

`branch=` needs OUT named `step_NNNNN` with the source's step (the data PRNG is replayed to it) and a wsd source run.
`from=` takes `batch=` / `seq=` too. A grown d768 L24 model is 202,740,480 parameters (F 90: 234,443,520; the source
113,953,536); a step costs about twice the source's, its GPU memory (the per-layer attention probabilities, the
tapes) about twice.

## Real-model check

`runs/mix-d768-l12-v3-decay15m/step_247804` (d768, 12 layers, 8 heads, F 80, vocab 32768, KVQ 4, codeq 45) grown to 24
layers (interleaved, copy) and to 24 layers with F 90 (shuffle), CPU only, the lazy reference forward
(`grow.core.logits`: `tern/intref_hybrid.py` `Trainer.forward`, one tensor loaded from its file at a time):

| | written | size | check |
|---|---|---|---|
| L24 | 0.4 s | 779 MB (438 MB source) | 3 × 32 random tokens: 3,145,728 logits equal; 3 × 64 tokens of FineWeb-Edu valid: 6,291,456 equal (loss 4.53 nats at those short windows) |
| L24, F 90 | 0.9 s | 901 MB | 3 × 32 random tokens: 3,145,728 logits equal |

Each forward took under a second (source 0.4-0.5 s, grown 0.7-0.9 s), peak RSS 1.5 GB.

## Heads and d_model

**Heads at a fixed d_model**: D = H·DH (`Cfg`: DH = D / H; W_qkv is 3D × D, W_o D × D). More heads at the same D means
a smaller head size, which changes the scores' scale isq = isqrt(2^30 / DH), the RoPE frequencies 10000^(−2j/DH) and
the K / V quantization groups (one scale per head vector): not exact. More heads at a fixed DH are d_model growth
(below), or need a model change that decouples the attention width A = H·DH from D (W_qkv 3A × D, W_o D × A, a cfg
entry A): then new heads with zero W_v rows have v̂ = 0 (ternary and levels of an all-zero vector are 0), so O is 0 in
their columns, o8's absmax and unit are unchanged, and their W_o columns can be nonzero (dV̂ = pᵀ dO gives the zero
rows a gradient); W_q / W_k rows free.

**d_model D → D2** (DH fixed, H2 = D2 / DH; D2 ≤ 1024, so with DH 96 at most 960 = 10 heads): zero-pad the residual
stream. New columns of E zero (x0's new dims are 0; E's row maxima, so its scales, unchanged), every output row that
writes a new dim zero (W_o rows, C rows ≥ D), new heads as above (W_v rows zero), the new input columns of W_qkv, W_xy
any (they multiply zeros) with |P| at most the row's max. Then the new dims stay exactly 0 through every layer, and
every integer of the old dims is the same **except in two places that divide by D**:

1. RMSNorm (`intref_train.inorm`, `intref_bwd.inorm_bwd`): ms = Σ z² // n + ε with n the row length. The absmax q
   only reads x·g (zeros do not move it), but the unit a = (m << 31) / (127 rms) carries rms = √(Σx²/n + ε): zero-padding
   multiplies a by about √(D2/D), up to the integer roundings (Σ // n and isqrt), and no rescaling of the gains or the row
   scales reproduces those roundings, not even D2 = 4D.
2. The cube's √D (`sqd(D)`: a' = rshr(a_xy·SQD, 14), the dX row factor (m'·SQD + 4064) // 8128, dC's M'_r =
   rshr(M_r·SQD, 14)).

The change that makes it exact: a stored **base width** D0 (cfg.npy's 11th entry, absent = D; the 10th, DI, written
as 0 when needed) used as the norm's divisor and in SQD instead of D. ms = Σ z² // D0 is the same integer for the
zero-padded row, so is everything after it; the backward's mean (μ = Σ x̂ g dy / n) takes D0 too, which is the exact
derivative of the stored function y = g·x / √(Σx²/D0 + ε). The bounds hold (|x̂| ≤ √D0 ≤ √D2; the lin bound
a ≤ √D0·|g|·2^24/127; the cube's CQ condition with sqd(D0)). After growth the norm of a trained row is √(D2/D0)
times a true RMS, a constant the gains absorb. What it touches (every path must keep computing the same integers):

- the spec: `tern/intref_hybrid.py` (`Cfg`, `vec`, the norm calls, `sqd`), `tern/intref_train.inorm` and
  `tern/intref_bwd.inorm_bwd` (a divisor argument), `tern/intref_hybrid_decode.py`;
- tern: `examples/hybrid_int_model.tern` (`Cfg`, `cfg_of` / `cfg_vec`, `ctx`'s `sqd` — the one place the cube's √D is
  made — the tensor code's `inorm` / `norm_bwd`, the bound checks), the gpu kernels' norms (`examples/hybrid_int_kernels.tern`
  norm and `norm_bwd`, `tern/gpu/iops.tern`'s algorithm, the decoder's `dn_norm`), `examples/hybrid_int_decode.tern`;
- the float twins if they are to match (`examples/hybrid_model.tern`, the MLX models used by `triadic/hybrid_int_compare.py`);
- tests: reference == interpreter (tensor code, kernel simulation) == compiled CPU == GPU with D0 ≠ D, and D0 = D
  (every existing cfg) unchanged bit for bit; then `grow --dim D2` here.

Training speed and memory grow with D2 as for any wider model; the default lr (2e-3·192/D) would want D2's.

## Files

`grow/core.py` (the operations, the checkpoint files, `logits` and `StepModel`: the reference forward on a checkpoint
dir, `save_trainer` / `load_trainer`: the spec's `Trainer` to and from checkpoint files), `grow/__main__.py` (CLI),
`tests/test_grow.py` (`uv run pytest -q tests/test_grow.py -n 0`; 18 tests, ~5 s with the compiled trainer cached).
