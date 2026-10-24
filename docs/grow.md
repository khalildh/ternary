# Growing a trained integer hybrid

`grow/` turns a checkpoint of the integer hybrid ([integer_hybrid.md](integer_hybrid.md); `RUN/step_NNNNN` of
`examples/hybrid_int_train.tern`) into a checkpoint of a bigger model that computes **the same function**: on every
input its logits are the source's, integer for integer. The bigger model then trains on with the integer trainer, and
its new parts get gradients from the first step (or, for a few, once a zero neighbour has moved):

| growth | how it stays exact | bound |
|---|---|---|
| **depth**: new layers anywhere (interleaved, appended, prepended, an explicit plan) | the new layer's output projections W_o and C are zero, so x_m = x + 0 and x' = x_m + 0 | NL ≤ 31 |
| **FFN width**: F → F2 code units per half | the new rows of W_xy are zero, so the new codes are 0 and the old ones are unchanged | F2 ≤ 90 |
| **residual width with more heads**: D → D2, the head size kept (d768 / 8 heads → d960 / 10 heads) | the residual stream's new dims are zero and stay zero; the cfg's **base width D0** (the source's D) is the norms' divisor and the cube's √ | D2 ≤ 1024 |

More heads at a fixed D (a smaller head size) is not exact ([below](#more-heads-at-a-fixed-d_model)). The three
combine in one call (`--dmodel 960 --layers 24 --ffn 90`). A two-level head (cfg NG > 0, integer_hybrid.md "Two-level
head") grows too: its group scorer `grp` widens as E (new columns zero, reading the zero dims), the map `groups.npy`
is copied, and `--check` compares the group scores as well as the logits (`tests/test_grow.py` `test_two_level*`).

```sh
uv run python -m grow runs/mix-d768-l12-v3-decay15m/step_247804 runs/mix-d768-l24/step_247804 --layers 24 --check 3
uv run python -m grow SRC NEWRUN/step_NNNNN --layers 16 --where append --ffn 90 --init shuffle
uv run python -m grow SRC NEWRUN/step_NNNNN --plan 0,1,n,2,3,n,4,5,n            # explicit positions
uv run python -m grow SRC NEWRUN/step_NNNNN --dmodel 960 --heads 10              # d768 / 8 heads -> d960 / 10 heads
```

Options: `--layers N` with `--where interleave` (the default: the new layers spread evenly, each right after the layer
it was copied from), `append` or `prepend`; or `--plan` (the source layers 0..NL−1 in order, each once, and `n` for a
new layer copied from the source layer before it, `nK` from source layer K). `--init copy` (default) or `shuffle` (each
row of the copied matrices permuted: the same row maxima, so the same row scales, without duplicating a neighbour).
`--ffn F2`. `--dmodel D2` (`--heads H2`: optional, D2 / head size). `--opt keep|reset` (the optimizer state, [below](#optimizer-state)). `--seed`. `--check K`: K random windows
of `--check-len` tokens through the reference forward of both checkpoints, compared bit for bit.

Local / global attention (the source run's `window.npy`, [integer_hybrid.md](integer_hybrid.md) "Local / global
attention"): source layers keep their windows, a new layer copies its source layer's (`--new-window W`: W for every
head of the new layers, 0 global), and new heads at a larger `--dmodel` take their layer's largest window. The grown
layout is written to `NEWRUN/window.npy` and `--check` applies it. Every choice is exact, because the new parts'
outputs are zero.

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

A new layer of a widened model gets W_xy rows for its new units too (shuffled copies of random rows of the same half)
since its C is zero anyway; with zero rows and zero C its new units could never get a gradient.

### Why the new W_xy rows must be zero: the codes couple the units of a half

The other wiring (new W_xy rows nonzero, new C columns zero) is **not** exact. The projections p are per unit (each
is its own row of the GEMM), but the codes are computed per half over all F units at once
(`tern/intref_hybrid.py` `codes`, lines 456-461; `examples/hybrid_int_model.tern` `codes`, the `tmax` / `isqrt` of
lines 615-618; the `codes` gpu kernel in `examples/hybrid_int_kernels.tern`):

- the **l2 norm** n = isqrt(Σ_j p_j² + ε) of the half (the triadic FFN's codes are l2-normalized: code = p / ‖p‖),
  which enters every unit's code through the unit ac = max|p|·2^32 / (CQ·n) and then the pair unit a_xy = rshr(ac_x
  ac_y, 24) and the cube's row factor;
- the **shared absmax** max|p| of the half: the int8 (−CQ..CQ) quantization scale of every code in it, and ac.

Nothing else couples them: no 1/F or √F factor (the cube's √ is √D), the codeq levels only set the quantizer's range,
and the rule (per-row normalizers) is not in the forward. On the small test model (d32, F 6 → 8, layer 0's new rows
shuffled copies of old ones; 40 rows × 2 halves): the old units' p are equal; the absmax differs in 26 of 80 halves,
n in **80 of 80** (Σ p² only grows); the old c8 differ in 155 of 480 entries, ac in 80 of 80, a_xy in 40 of 40, so
every residual entry after layer 0 and every logit. On the 16 rows whose absmax did not move the old c8 are equal but
n and ac are not: the l2 norm is the coupling that cannot be avoided. With the rows zero, every one of those is equal.

Could nonzero new rows be exact? Only if their p were 0 on every input, i.e. rows orthogonal to every int8 norm output
h_m the model can produce. h_m spans all D dims in practice, so the only such rows read dims that are always 0: the
zero-padded dims of a d_model growth (below), which is the zero row again in effect. (A split of a unit into two
copies p/√2 keeps Σp² in reals, but not the integer roundings nor the absmax.) It does not matter: the zero rows get a
gradient at the first step (dp_i = dc_i·Rn, `test_new_parts_train`), the new C columns carry it.

### Where F ≤ 90 comes from

- the binding one, the GPU rule: `rule16` (`examples/hybrid_int_kernels.tern` line 1699) updates one row per
  threadgroup of 256 threads holding its values in a per-thread array `vl = local("int64", 32)` (line 1706): rows of at
  most 256 · 32 = 8192 values, and the cube's rows have F² values: F² ≤ 8192 → F ≤ 90
  (`examples/hybrid_int_model.tern` line 1312 panics past it);
- with codeq ≤ 45 the one-pass pair code: int32 sums of at most 8192 terms of |xy·C8| ≤ 2025·127 (< 2^31), F² ≤ 8192
  (`one_pass`, line 1054);
- the spec's proof (`Cfg`, `tern/intref_hybrid.py` line 209): |acc| ≤ 127³ F² < 2^34 so that acc·rshr(a'e, 34) < 2^63
  (that alone allows F ≤ 91).

Not the PRNG (counters index the flat element), not int16 / int32 formats of the parameters. Lifting it: `rule16`
with a larger per-thread array or two passes over the row (and the matching `rule32` / `rowsq` paths), a K split of the
one-pass cube GEMM at 8192 terms (as its dW already does), and re-proving the cube's product: acc < 2^35 at F 128 still
leaves acc·rshr(a'e, 34) < 2^61. The interpreter's simulation checks the kernels' exactness, so the tests would show it.

Whether any of this pays for itself is measured in [growth_experiments.md](growth_experiments.md):
depth growth beats continuing the smaller model at every rung tried, and reaches a given loss for about
about 2x less compute than training the final size from scratch -- but not for fewer tokens.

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
layers (interleaved, copy), to 24 layers with F 90 (shuffle), to d960 / 10 heads, and all three at once, CPU only, the lazy reference forward
(`grow.core.logits`: `tern/intref_hybrid.py` `Trainer.forward`, one tensor loaded from its file at a time):

| | written | size | check |
|---|---|---|---|
| L24 | 0.4 s | 779 MB (438 MB source) | 3 × 32 random tokens: 3,145,728 logits equal; 3 × 64 tokens of FineWeb-Edu valid: 6,291,456 equal (loss 4.53 nats at those short windows) |
| L24, F 90 | 0.9 s | 901 MB | 3 × 32 random tokens: 3,145,728 logits equal |

| d960 / 10 heads (D0 768) | 0.5 s | 581 MB | 3 × 32 random tokens: 3,145,728 equal; 3 × 64 FineWeb-Edu valid tokens: 6,291,456 equal |
| d960, L24, F 90 | 1.0 s | 1.2 GB | 3 × 32 random: 3,145,728 equal; 3 × 64 FineWeb-Edu: 6,291,456 equal |

Each forward took about a second or less (source 0.3-0.5 s, grown 0.4-1.0 s), peak RSS 1.5 GB.

## Residual width (d_model) with more heads

`--dmodel D2` widens the residual stream from D to D2 with the head size DH kept, so the model gets D2/DH − H new
heads (d768 / 8 heads of 96 → d960 / 10 heads). Zero-padding alone is not exact: two places divide by D. The model
has a **base width** D0 for them: cfg.npy's 11th entry (written only when D0 ≠ D, with the 10th, DI, as 0 if needed;
absent or 0 means D0 = D, so every existing checkpoint and run is unchanged bit for bit):

1. the RMSNorms: ms = Σ z² // D0 + ε (forward), and the backward's mean μ = Σ x̂ g dy / D0 — the exact derivative of
   y = g·x / √(Σx²/D0 + ε). Without D0 the unit a = (m << 31) / (127·rms) of every norm output changes (rms ∝
   √(Σx²/n)), not by a factor any gain or row scale can absorb (the integer roundings of Σ // n and isqrt);
2. the cube's √: SQD = isqrt(D0 << 28) (the forward's a' = rshr(a_xy·SQD, 14), the dX row factor, dC's M').

The grown tensors (`grow/core.py` `widen_d`): E's new columns zero (x0's new dims 0; the head reads hf's zeros there);
every row that writes a new residual dim zero (W_o's and C's new rows, the projector's); the new heads' W_v rows zero
(v̂ = 0, so their attention output is 0 and o8's absmax and unit are unchanged), their W_q / W_k rows shuffled copies
of random old rows of the same block; every old row's new columns (W_qkv and W_xy reading the zero dims, W_o reading
the new heads' zero output) entries sampled from the row (its max and scale unchanged); gains' new entries the mean.
Then the new dims are exactly 0 through every layer (`test_dmodel_needs_d0`) and every integer of the old dims is the
source's. The new rows keep positive scales (their block's median), momentum 0 and their block's mean r2.

Gradients (`test_dmodel_gradients`): at the first step E's new columns (the embedding scatter of dx, whose new dims are
nonzero because W_qkv / W_xy read them), the rows writing the new dims (W_o, C; the last source layer's C from the
second step, once the head reads the new dims) and the new heads' W_v rows (dV̂ = pᵀ dO through W_o's new columns);
W_o's columns of the new heads, the new heads' W_q / W_k and the final gain's new entries once v̂ has moved off 0.
The residual's new dims are nonzero after a few steps.

After growth the norm is √(Σx²/D0), i.e. √(D2/D0) times a true RMS once the new dims carry values: a constant the gains
absorb. D0 stays when a grown model is grown again. The bounds hold as for D2: |x̂| ≤ √D0, the lin bound
a ≤ √D0·|g|·2^24/127, the norm backward's terms as for a D2-wide row, the cube's CQ condition with sqd(D0) (`Cfg`
asserts 1 ≤ D0 ≤ D).

Implemented in every path that defines the model: the spec (`tern/intref_hybrid.py` `Cfg` / `vec`, the norm calls,
`sqd`; `tern/intref_train.inorm` and `tern/intref_bwd.inorm_bwd` take the divisor; `tern/intref_hybrid_decode.py`),
the tern model (`examples/hybrid_int_model.tern`: `Cfg` field `D0`, `cfg_of` / `cfg_vec`, the tensor code's `inorm` /
`norm_bwd`, `ctx`'s `sqd`, the bound check), the gpu kernels (`norm_fwd`, `norm_bwd`, `dn_norm` take a divisor `nd`
next to the row length `n`), the decoder (`examples/hybrid_int_decode.tern`), the trainer's cfg handling (`with_di`,
`sub_cfg` keep D0), and the numpy analysis tools that re-implement the forward (`chat/` dla, neuron_graph, neurons,
inspector, patching, attribution, dictionaries' forward, numerics, weak; `sae/acts.py`, `sae/transcoder.py`,
`edit/model.py`, `phase0/vlm_data.py`; `lens/dictionaries.py`'s transcoder binding reads D0 from the model it binds
to, `test_dmodel_transcoder_binding`).

**The d1024 cap**: the spec's proofs (`Cfg`: the lin bound acc·rshr(a e, 24) ≤ 2^55 at D 1024, the norms' sums
≤ D·2^40, dW's z ≤ 2^62 with sqd(D)) and, binding, the GPU: `norm_bwd` (`examples/hybrid_int_kernels.tern` line 1043)
runs one simdgroup of 32 lanes per row with per-lane arrays of 32 (line 1070: rows of at most 1024), and the decoder's
matrix-vector step is limited to D ≤ 1024 (`examples/hybrid_int_decode.tern` line 77). With DH 96 the widest growth of
the d768 model is d960 (10 heads). Lifting it: a threadgroup per row in `norm_bwd` (as `dn_norm` does), the
matrix-vector step's limits, and re-proving the lin bound (2^56.5 at D 2048, still < 2^63).

### More heads at a fixed d_model

D = H·DH (`Cfg`: DH = D / H; W_qkv is 3D × D, W_o D × D). More heads at the same D means a smaller head size, which
changes the scores' scale isq = isqrt(2^30 / DH), the RoPE frequencies 10000^(−2j/DH) and the K / V quantization groups
(one scale per head vector): not exact. More heads at a fixed DH are the d_model growth above, or would need a model
change that decouples the attention width A = H·DH from D (W_qkv 3A × D, W_o D × A): then new heads with zero W_v rows
would be exact by the same argument, without new residual dims.

## Training features

Every feature the next model trains with (docs/next_pretraining.md) is kept by growth; `tests/test_grow_features.py`
checks each one alone and all together: grown in depth + FFN width and in d_model + depth + FFN width, the logits are
the source's bit for bit (the reference forward reads the run's qlevels and RoPE), the files are carried, the spec's
trainer loads the grown checkpoint with the feature on and trains it; grown by nothing, two steps from the grown
checkpoint give every integer of the state (parameters, rule states, the trit update's) that two steps from the source
give. The compiled trainer (CPU) on a run with every feature at once: `eval` of the grown checkpoint prints the
source's val loss, `branch=` from a checkpoint grown by nothing writes the same files bit for bit as `branch=` from
the source, and `branch=` / `from= from_opt=1` from a grown (d48, 3 layers, F 7) one load its trit-update state and
train on.

| feature | what grow does | why it is exact / continues |
|---|---|---|
| **trit E** (`etrit=1`) | E's master t << 8 and row scales as any E (new columns zero: still ternary); the update's state `E.tacc` (V × D int8 accumulators) widened with **zero columns**, `E.tst` ([t flips rms K S c frac]) and `E.tr2hi/lo` (the running mean square r2) copied. `--opt reset` writes none (the trainer starts a fresh update) | E's rows are read as before (the zero columns meet x0's zero dims). The new columns start with empty accumulators; r2 is the EMA of Σ G² / (V·D), which they join from the next step; the update's PRNG indexes entries by row·cols + col, so its draws differ from the source's after a d_model growth (as a moved layer's rule PRNG; the function is unaffected) |
| **two-trit queries** (`qlevels=4`) | `qlevels.npy` copied into the new run dir | q is quantized per head vector; the old heads' q are the same integers, the new heads' outputs are 0 (their W_v rows are zero) whatever their q |
| **two-level head** (cfg NG) | `grp` widened as E, `groups.npy` copied (step and run dir) | above; the group scores are compared too |
| **YaRN** (`rope.npy` = [T0, L]) | copied into the new run dir | the tables depend on the head size, T0 and L only, all kept |
| **block diffusion** (`mixed=`) | nothing to grow: `mixed=` / `dlen=` / `dblock=` / `mask_id=` are command-line options, given again; a resume dir's diffusion loss sums `recent_d.npy` / `recent_dn.npy` are carried with `state.npy` / `recent*.npy` | the diffusion step is the same forward with another mask; `mask_id` < V (V is kept) |
| **3^11 tokens** (V = 177,147, two-level, uint32 token files) | nothing special: E and grp have V and NG rows, the data files are not touched | checked at V = 3^11 (243 groups of 729, d16 → d32), with ids past 65535 in the windows, and the compiled `eval` on a uint32 token file |

The run files (`tokenizer.json`, `sched.npy`, `qlevels.npy`, `rope.npy`) are looked up as the trainer's `run_file`
does: the checkpoint dir first, then its run dir (scripts/trit_e_ckpt.py links them into its OUT dir), and written into
the new run dir.

The trainer's `from=STEP from_opt=1` now also loads STEP's trit-update state (it is part of "its optimizer state";
before, only `branch=` and a resume did, and from_opt=1 restarted the accumulators). Plain `from=` still starts a fresh
update. `load_trainer` reads the features from the files (qlevels, rope, a trit E's state; with `opt=False` a fresh
update) and `save_trainer` writes them, as the trainer does.

### Hooks: input-side group rows

Attention windows are handled (window.npy, remapped through the layer plan: the local / global paragraph at the top).
One model change in progress is not handled yet; where it goes:

- **input-side group rows** (`gin=1`): a matrix read by token / group like E's rows and added to the residual grows as E
  and `grp` do (new columns zero: x0's new dims stay 0); add it next to `grp` in `grow()` and to `save_trainer` /
  `load_trainer` through `mat_names`.

## Files

`grow/core.py` (the operations, the checkpoint files, `logits` and `StepModel`: the reference forward on a checkpoint
dir, `save_trainer` / `load_trainer`: the spec's `Trainer` to and from checkpoint files), `grow/__main__.py` (CLI),
`tests/test_grow.py` (`uv run pytest -q tests/test_grow.py -n 2`; 40 tests, ~10 s with the compiled programs cached;
`-k "not metal"` leaves out the 4 that run the GPU), `tests/test_grow_features.py` (the training features: 22 tests,
~25 s).
