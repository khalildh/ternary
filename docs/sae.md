# Sparse autoencoders with ternary codes

**Status: provisional** — the only SAEs trained so far are smoke / short runs (0.2M-1M rows, 2-4M training tokens, one seed) on a checkpoint that was not decayed; the 50M-row run on a decayed checkpoint ("Tomorrow's run" below) has not been done. See [research_status.md](research_status.md).

Sparse autoencoders (SAEs) on the integer hybrid LM's activations (docs/integer_hybrid.md) that map an activation
to a sparse **ternary** code z ∈ {−1, 0, +1}^m with exactly k nonzeros (a learned sparse ternary hypervector / SDR),
compared with a standard non-negative TopK SAE at the same m and k. The codes can be fed to the triadic memory sims
(triadic/README.md sections 2, 42) to test whether learned codes generalize like the hand-built structured ones.

| part | file |
|---|---|
| activation dump (tern, GPU): `acts` | `examples/hybrid_int_train.tern` (`HM.run` in `examples/hybrid_int_model.tern`) |
| spliced LM loss in the integer model: `splice` | `examples/hybrid_int_train.tern`; driver `sae/splice.py` |
| dump reader and the dump's spec (`tern/intref_hybrid.py`'s forward) | `sae/acts.py` |
| SAEs (MLX): `topk`, `trit`, `trit2`, `binary` | `sae/model.py` |
| trainer CLI, metrics | `sae/train.py`, `sae/metrics.py` |
| feature report (top contexts per latent) | `sae/features.py` |
| interpretability: sign coherence, monosemanticity proxies, sparse probing, absorption (no LLM); autointerp (LLM) | `sae/interp.py`, `sae/autointerp.py`; docs/sae_interp.md |
| codes in the triadic sims' format, a memory demo | `sae/triadic.py` |
| tests | `tests/test_sae.py` |
| transcoders (an FFN's input → output; sparse triadic FFNs): `acts site=ffn_out`, `in=` | `sae/transcoder.py`; docs/transcoder.md |

## The activation dump

`hybrid_int_train acts STATE layer=L out=DIR tokens=N` runs windows of the model's T tokens (window w at token
`start` + w T of `bin=`, default `data=`'s train.bin) through layers 0..L of the checkpoint (the trainer's forward:
gpu kernels with `TERN_DEVICE=auto`/`gpu`, tensor code with `cpu`; no head) and keeps, per window, positions
`skip`..T−1 of a site:

| `site=` | what | stored as |
|---|---|---|
| `resid` (default) | the residual stream after block L (X[L+1]) | `fmt=i16s` (default): int16 + per-row shift, real = x · 2^(xs − 16) (the row's max keeps 15 bits: 2 bytes per value); `fmt=int32`: the Q16 integers, real = x / 2^16 (exact) |
| `mid` | after layer L's attention (XM[L], the triadic FFN's residual input) | same |
| `ffn_in` | the FFN's normed input (mlp_norm's int8 output) | int8 + per-row Q24 unit, real = x · xa / 2^24 (exact) |
| `ffn_out` | the FFN's contribution X[L+1] − XM[L], with its input rows (`in_` / `ina_`) and, fmt int32, XM[L] (`mid_`) | as resid; docs/transcoder.md |

Per shard of `shard_windows` windows (default 256 windows = 262144 rows at T 1024): `x_NNNNN.npy`, `xs_` / `xa_`
(units), `tok_` (int32 token ids), `off_` (int64 offsets in the bin: the context of any row can be read back),
plus `layout.npy` and `meta.json` (checkpoint, cfg, layer, site, units, windows, ...). `batch=` sets the windows per
GPU batch (default the cfg's). `sae/acts.py` `Dump` reads it (`real(i)`, `q16(i)`, `tok`, `off`, `pos`).

Exactness: `sae/acts.py reference` is the dump's spec (the integer forward of `tern/intref_hybrid.py` and the same
conversion); spec == interpreter (tensor code and the gpu kernels' simulation) == compiled CPU == GPU on a toy model
for every site and format (`tests/test_sae.py`).

Size and speed at d768: 50M rows = 77 GB as i16s (154 GB as int32). Measured on the M4 Pro with the d768 pretraining
run sharing the GPU: 14.5k rows/s at layer 6, batch 2 (50M rows ≈ 1 h).

## The SAEs

`sae/model.py` (MLX). Inputs are scaled to a unit mean squared value per dimension; the loss is the batch's FVU
(squared error over the data's variance).

- **`topk`** (Gao et al. 2024): pre = W_enc (x − b_dec) + b_enc, the k largest pre-activations kept (no ReLU before
  the selection) and clamped at 0; x̂ = W_decᵀ z + b_dec, unit-norm decoder rows (renormalized every step after
  removing each row's gradient component along it), W_enc = W_decᵀ and b_dec = the data mean at init; Adam
  (eps 6.25e-10), lr 2e-4 / √(m / 2^14) with a 1% warmup and a linear decay over the last 20%; AuxK (k_aux = d / 2,
  weight 1/32) on latents dead for `--dead-tokens` (default 10M).
- **`trit`**: the k largest **|pre|** kept as their signs (exactly k nonzeros), x̂ = s · W_decᵀ z + b_dec with a
  per-token scale s: `--scale ls` (default) the closed-form least-squares s = ⟨W_decᵀ z, x − b_dec⟩ / |W_decᵀ z|²
  (clamped at 0), or `--scale learned` s = softplus(w_s · (x − b_dec) + b_s). Straight-through backward: dz/dpre
  = 1/t on the selected entries, t = the row's mean selected |pre| (without the 1/t the encoder's scale drifts and
  training diverged after a few thousand steps on synthetic data). AuxK with the same sign codes.
- **`trit2`**: the same with two levels: |z| = 2 where |pre| > 1.5 × the row's mean selected |pre|.

Options (`sae/train.py`; defaults are the variants above; docs/sae_research.md has the survey behind them and the
measurements):

| option | what |
|---|---|
| `--select batch` | BatchTopK (Bussmann et al. 2024): training keeps the B·k largest scores of the batch (pre for topk, \|pre\| for trit), so the count per row varies around k; inference keeps the scores above `theta`, an EMA of the training batches' cut (codes are then not exactly k) |
| `--pre-norm` | trit: select on \|pre_i\| / rms_i, rms an EMA of each latent's RMS pre-activation. A ternary SAE's forward doesn't depend on a latent's encoder norm, so the norms drift apart and the small ones die; this removes that freedom (dead 29% -> 8% in the smoke run) |
| `--gain` | trit: a learned per-latent gain g in the decoder, x̂ = s D^T (g * z) + b_dec (g = exp(√d log_g)); the codes stay ternary |
| `--anneal F` | trit: the forward's codes are α·level + (1 − α)·\|pre\|/t on the selected entries, α 0 -> 1 over the first F of the steps (graded codes first, then the signs); the backward is unchanged |
| `--resample-every N` | re-initialize latents dead for `--dead-tokens` every N steps (to residuals of the batch, drawn ∝ squared error; Adam moments reset), not in the last 20% |
| `--matryoshka 1024,4096` | the loss averages the FVU of the codes' first 1024, 4096 and all m latents (Matryoshka SAEs) |
| `--b-dec median` | b_dec initialized to the sample's geometric median (Gao et al.) instead of its mean |
| `--kind binary` | the one-sided counterpart of trit: the k largest pre kept as 1 (codes in {0, 1}), the same scale / gain / pre-norm / annealing; with `--m 2m` as many one-sided features as trit's polarities |
| `--split-at 0.3,0.6 --split-r 0.8` | trit: at those fractions of training, latents whose + and − sides are unrelated features (sae/interp.py relatedness < split-r, label-free signals) become one-sided; the minor side moves to a dead / rarely used latent when there is one (docs/sae_interp.md) |
| `--pair-init` | topk / binary: latents m/2.. start as the negations of latents ..m/2 (an untied ternary code) |

Interpretability (docs/sae_interp.md): most two-sided trit latents pack two unrelated features into their signs; with
`--split-at 0.3,0.6` that drops from 16% to 3% of the latents at no FVU cost, so add it when the codes are to be read.

Recommended for the ternary SAEs: `--pre-norm --gain --anneal 0.5` (smoke run: trit FVU 0.115 -> 0.096 and dead
29% -> 2%, trit2 0.100 -> 0.089); for TopK: `--select batch` (same FVU, dead 4% -> 2%).

Metrics (`sae/metrics.py`, on held-out rows: `--eval-acts`, else the dump's last shard): FVU, mean cosine of x̂ to
x, L0, dead fraction (never active on the held-out rows; the trainer also logs the fraction dead over the last
`--dead-tokens`), latents active on > 10% / > 1% of rows, usage entropy, and **code overlaps**: the mean number of
shared active latents for random row pairs (a random code pair: k²/m), adjacent tokens, the same token id in two
contexts and different token ids, with the fraction of shared latents whose signs agree.

## Spliced loss

`sae/splice.py` writes the SAE's reconstruction of a dump's rows (and the rows' mean, for mean ablation) as int32
Q16 in the dump's layout, and the trainer's `splice` mode (`hybrid_int_train splice STATE in=DIR bin=FILE
windows=W [clean=1]`) runs layers L+1.. and the head of the **integer model itself** on those rows: an exact
injection, not a float approximation. An int32 dump injected unchanged gives the model's own loss bit for bit
(tested against the reference at layer 0 and the last layer, interpreter and compiled CPU / GPU). Reported: clean,
the dump's own rows (an i16s dump's rounding), the SAE's, mean ablation, and the fraction of loss recovered
(L_mean − L_sae) / (L_mean − L_clean). Rows at positions below the SAE's `--min-pos` keep their true values.
`splice` needs `site=resid`, `skip=0`, and the dump's token file as `bin=`.

## Features and the triadic hook

`sae/features.py`: for the most frequent and some random alive latents (or `--ids`), the top-scoring contexts
(topk: activation; trit: |pre|, per sign, as a ternary latent has two polarities) with the token in `[[ ]]`, and the
most common tokens; markdown + json.

`sae/triadic.py` exports codes as triadic/structured.py's `(sorted positions, int8 signs)` with n = m, p = k (or
`--p` of the largest |pre|): per occurrence of the most frequent tokens, and per token a consensus code (the p
latents of largest |sum of signs| over its occurrences). `load_codes` returns them as the sims' tuples. `--demo` writes
(token code, relation, random value code) facts into a sparse version of section 2's ternary counter cube and reads
them back with the token codes (exact recall) and with single occurrences' codes (contexts the memory never saw).

## Tomorrow's run (a decayed checkpoint)

```sh
# the trainer binary (not over the overnight run's examples/hybrid_int_train while it runs)
uv run python -m tern.compiler examples/hybrid_int_train.tern -o build/hybrid_int_train
B=./build/hybrid_int_train; CK=runs/RUN/step_NNNNN          # the decayed checkpoint
# ~50M training rows at layer 6 (77 GB i16s, ~1 h), and 256 valid windows exact for evaluation and splicing (0.8 GB)
$B acts $CK layer=6 data=data/mix tokens=50000000 batch=4 out=runs/acts/l6
$B acts $CK layer=6 bin=data/mix/valid.bin tokens=262144 batch=4 fmt=int32 out=runs/acts/l6-valid
# TopK vs ternary, m = 16384, k = 32 and 64 (one pass over the 50M rows each)
for k in 32 64; do
  uv run python -m sae.train --acts runs/acts/l6 --eval-acts runs/acts/l6-valid --kind topk --m 16384 --k $k \
      --select batch --tokens 50000000 --out runs/sae/l6-topk-k$k.npz
  uv run python -m sae.train --acts runs/acts/l6 --eval-acts runs/acts/l6-valid --kind trit --m 16384 --k $k \
      --pre-norm --gain --anneal 0.5 --tokens 50000000 --out runs/sae/l6-trit-k$k.npz
done
# per SAE: spliced loss (64 windows), feature report, triadic export + demo
S=runs/sae/l6-trit-k32.npz
uv run python -m sae.splice --sae $S --acts runs/acts/l6-valid --windows 64 --exe $B
uv run python -m sae.features --sae $S --acts runs/acts/l6-valid --rows 262144
uv run python -m sae.triadic --sae $S --acts runs/acts/l6-valid --rows 262144 --tokens 50
uv run python -m sae.triadic --demo $S.codes.npz
```

Outputs next to each SAE: `NAME.npz` (parameters + config), `.log.jsonl` (training curve), `.metrics.json`,
`.splice.json`, `.report.md` / `.report.md.json`, `.codes.npz`. Memory: the trainer holds a few B × m float32
tensors (256 MB each at 4096 × 16384) plus two shards (1.6 GB as float32); the dump's GPU context at batch 4 is a
few GB.

## Smoke run

`runs/mix-d768-l12/step_07324` (not decayed), layer 6, the pretraining run sharing the GPU: 204800 rows of
data/mix/train.bin (i16s, 14.5k rows/s at batch 2) and 32768 of valid.bin (int32, held out); m = 16384, k = 32,
500 steps × 4096 rows (10 passes over the 200k rows: far too few rows to compare the variants; this checks the
tools), 13k (topk) / 10k (trit) rows/s. Spliced loss over the first 16 windows of valid.bin (16384 tokens): clean
3.9334 (the int32 dump's own rows give exactly that), mean ablation 8.0810.

| SAE | FVU | cos | dead | shared latents: random / adjacent / same token / different token | spliced loss | recovered |
|---|---|---|---|---|---|---|
| topk | 0.070 | 0.964 | 0.04 | 1.01 / 2.28 / 23.2 / 0.88 | 3.9925 (+0.059) | 0.986 |
| trit | 0.115 | 0.941 | 0.29 | 0.42 / 0.87 / 26.7 / 0.23 | 4.0428 (+0.109) | 0.974 |
| trit2 | 0.100 | 0.949 | 0.26 | 0.49 / 1.02 / 26.6 / 0.30 | 4.0227 (+0.089) | 0.979 |

(A random pair of k = 32 codes in m = 16384 shares 0.06 latents.) The feature reports show readable latents (in the trit
SAE one fires + on commas in lists, another − on " the" after a verb). The triadic demo with 50 token facts is too easy
to say anything (exact recall 1.0 from the token codes and from single occurrences, whose codes share 80% of their
latents with the token's consensus code); the real test needs section 2's setup (many facts per relation).
