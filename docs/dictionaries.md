# Sparse dictionaries in the chat harness

`lens/dictionaries.py` connects sae/ (docs/sae.md: TopK, BatchTopK, Matryoshka and ternary-code SAEs, trained on
the hybrid trainer's activation dumps) to the models the chat inspector traces: the integer transformer
(`tern/intref.py`, an `.npz`) and the integer hybrid (`tern/intref_hybrid.py`, `RUN/step_NNNNN`). It adds:

- **sites** on the inspector's traces (`lens/inspector.py` `trace`: the integers the tern programs compute, as real
  values Q16 / 2^16);
- **TopK transcoders** of the FFNs (Dunefsky et al. 2024; Anthropic's circuit tracing, 2025): an FFN replaced by a
  sparse sum read from its input, so a feature's input side and output side are both residual-stream directions;
- **splicing** in the numpy references (`delta_nll`), for both models and every site;
- **dashboards** per feature for the inspector (agent-facing JSON);
- **numpy** encode / decode of every sae/ kind, and a numpy TopK trainer, where MLX is missing (Linux).

| site | what | sae/'s dump |
|---|---|---|
| `resid.L` | an SAE of the residual after layer L (`Trace.x[L + 1]`) | `site=resid layer=L` |
| `mid.L` | an SAE of the residual after layer L's attention (`Trace.mid[L]`) | `site=mid layer=L` |
| `ffn.L` | a transcoder: input `Trace.mid[L]`, target `Trace.x[L + 1] - Trace.mid[L]` (what the FFN adds) | (none) |

sae/'s `ffn_in` site (the FFN's normed int8 input) has no site of its own here: sae/transcoder.py's transcoders,
trained on it, reach it through their input transform (below).

```sh
uv run python -m lens.dictionaries train --model data/int_train/model.npz --corpus tinystories \
    --sites all --width 3072 --k 32 --windows 256 --len 128 --steps 4000
uv run python -m lens.dictionaries train --model runs/hyb/step_02000 --text story.txt --sites resid.6 \
    --code trit --pre-norm --gain --anneal 0.5                  # sae/train.py (MLX)
uv run python -m lens.dictionaries add --model runs/hyb/step_02000 --sae runs/sae/l6-trit-k32.npz --text story.txt
```

`train` collects the windows' activations, trains, evaluates on the held-out windows (an eighth, at least one),
builds the dashboards over all of them, and saves `<site>.npz` + `<site>.json`. Training goes to sae/train.py's
`train` (on the collected rows as `sae.train.Rows`) when MLX is installed (`--trainer auto`, the default, or `sae`):
any `--code` (topk, trit, trit2, binary) and its options (`--select batch`, `--gain`, `--pre-norm`, `--anneal`,
`--matryoshka`, `--dead-tokens`). Without MLX (or `--trainer numpy`) a numpy TopK trainer (sae/model.py's topk: Adam,
unit decoder rows with the radial gradient removed, W_enc = W_decᵀ, AuxK; no warmup, no BatchTopK; deterministic
per seed) trains topk SAEs only. Transcoders always train in numpy (sae/ has none).

`add` takes an sae/train.py output, links it (`--copy`: copies it) into the model's dictionaries as `<site>.npz`
(the site from its config's dump site and layer, or `--site`), and writes its metrics and dashboards.

| option | |
|---|---|
| `--model` | an integer model `.npz` or an integer hybrid checkpoint (`chat.engine.open_backend("ref", ...)`) |
| `--text FILE` / `--corpus NAME` | a file's tokens cut into windows (`--tokenizer`, default the run's, else `data/tokenizer.json`), or random windows of a prepared corpus' `valid.bin` (`data/`, `data/<name>/`; read directly: `phase0.data` imports MLX) |
| `--windows`, `--len` | windows collected (64) and their length (min(128, context)) |
| `--sites` | `resid.L`, `mid.L`, `ffn.L`, comma-separated, or `all` (resid and ffn of every layer) |
| `--kind` | `sae` / `transcoder` for every site (default: transcoder for ffn, else sae) |
| `--width`, `--k` | latents F (default 8 x the model's width), active latents per token (32) |
| `--steps`, `--lr`, `--batch`, `--seed` | 2000 steps; lr sae/'s 2e-4 / sqrt(F / 2^14), numpy 1e-3; 256 rows a step |
| `--out` | default `<model dir>/dictionaries` |

## Files

`<model dir>/dictionaries/` (model dir: the model's path if it is a directory, else its parent):

- `*.npz` in **sae/model.py's format**: the parameters in sae/'s normalized units (`W_enc (d, m)`, `b_enc`,
  `W_dec (m, d)`, `b_dec`, and per option `theta`, `rms`, `log_g`, `one_sided`, `w_s`, `b_s`) and `config` (json
  as uint8: sae.model.Config's fields, `norm` included, plus sae/'s `site` (dump site) and `layer`, and ours as
  `dict_site`). `sae.model.load` reads every SAE written here. A transcoder is the same container with kind
  `transcoder`, `d_out`, `norm_out` and a `pre_bias` array (sae/ cannot read it). The older layout of this module
  (arrays `W_enc b_enc W_dec b_dec pre_bias k kind site` in real units) still loads.
- `<stem>.json`: `site, kind (sae | transcoder), code (topk | trit | trit2 | binary), layer, d_in, d_out, F, k,
  tokens_trained, metrics {fvu, l0, dead_frac, delta_nll}, features`, per feature: `id, density` (share of tokens
  active), `mean_act`, `max_act` (of |act|), `top_logits` / `bottom_logits` (10 `[token id, value]`: the decoder row
  dotted with the real embedding rows, `unembed(backend)`: the direct effect on the logits before the final norm),
  `examples` (up to 8 top-activating contexts: `ids` (up to 24 tokens, ending 4 after the max), `acts`, `max_pos`),
  `top_tokens` (`[token id, count]` it is active on, as sae/features.py), and for a signed code (trit, trit2)
  `neg_density` / `neg_examples` (the − polarity, whose logit effects are the + side's negated).

`find(model_path)` maps sites to files: the file name if it is a site (`resid.3.npz`), else the config's (an sae/
output named `l6-trit-k32.npz` with dump site resid, layer 6 is `resid.6`); several for one site: the one named
after it, else the newest. An sae/ file without our `.json` gets its meta from its config and sae/train.py's
`.metrics.json` (`dead` -> `dead_frac`) and sae/splice.py's `.splice.json` (`delta` -> `delta_nll`).

## The dictionary in real units

sae/'s normalization (`norm`, a scalar on the inputs), the pre_norm RMS and the biases are folded, so for every code:

    pre(x)    = (x - pre_bias) W_enc + b_enc        (pre_bias = b_dec / norm for an SAE; W_enc = sae/'s W_enc / rms)
    acts      = encode(x) = gate * pre(x)          (gate(x) returns both)
    x_hat     = decode(acts) = acts W_dec + b_dec    (W_dec: sae/'s unit rows; b_dec = sae/'s b_dec / norm)

- `topk`: acts = the k largest of ReLU(pre) (sae/'s TopK: the k largest pre kept, clamped at 0); gate = the 0/1
  selection. BatchTopK at inference: pre > theta / norm.
- `trit` / `trit2` / `binary`: the selection is on |pre| (pre for binary; one-sided latents max(pre, 0)), the code
  z = ±1 / ±2 / 1 (`levels(x)`), and acts = s g z / norm with s the row's scale (least squares
  ⟨D^T g z, x_c⟩ / |D^T g z|², clamped at 0, or learned) and g the per-latent gain. The decode is linear and exact;
  the acts are signed and not ReLU(pre): W_enc / b_enc give the selection score; per token, gate = s g |z| /
  (norm |pre|) on the selected entries (a pure multiplicative gate: no offset is left outside pre).

For attribution (a replacement model): W_dec and b_dec are the exact frozen linear decoder for every code; the
encoder is exact as acts = gate · pre(x) with the gate frozen per token; its gradient through the selection and the
scale s (which depends on x) is not modelled (sae/ trains it straight-through).

encode / decode are sae/model.py's inference forward (`forward`, `train=False`) restated in numpy;
`tests/test_dictionaries.py` checks them against `sae.model` where MLX is installed (skipped on Linux).

## Transcoders of sae/transcoder.py

`sae/transcoder.py` (docs/transcoder.md, MLX) trains transcoders of the integer hybrid's FFN on its dumps: input the
FFN's input `h` (site `ffn_in`: mlp_norm's output), target `X[L+1] - XM[L]`. Its `.npz` files (the parameters and a
`config` json: `sae.transcoder.Config`'s fields, `norm_in` / `norm_out`, plus `layer`, `checkpoint`, ...) load here as
`TCDictionary` (a `Dictionary`), read with numpy; `write_transcoder` writes the same format without MLX (tests).
`find` places them at `ffn.{layer}`; `add --tc FILE` (alias of `--sae`; a hybrid `--model`) links one in, evaluates
it and writes its dashboards. `kind` is `transcoder`, `code` `tc-mlp` / `tc-sparse` / `tc-dense`, `arch` a label
(`tc-sparse binary k8 n64`, with `r`, `pairs`, `scale` when set; `tc-mlp k16 n512 skip`; `tc-dense n80`).

**The input transform.** The contract feeds an `ffn.L` dictionary `Trace.mid[L]`. Every `Dictionary` has
`in_gain` (a fixed per-dimension gain, (d,)) and `in_scale(x)` (per-row factors, (T,)): the encoder reads
`h = (x * in_gain) * in_scale(x)`; both are 1 for the SAEs and lens.dictionaries' own transcoders. For a TCDictionary,
bound to its hybrid (`Dictionary.load(path, model=CKPT or backend)`; default: the checkpoint whose `dictionaries/`
holds the file, else the config's `checkpoint`):

    ffn_input(x)  = q a / 2^24,  (q, a) = intref_train.inorm(rint(x 2^16), {L}.gm)     the model's FFN input
    in_gain       = {L}.gm / 2^16
    in_scale(x)_t = 127 a_t / (2^8 m_t),   m_t = max_i |rshr(x_t,i gm_i, 16)|            what inorm divides by

`ffn_input` is exact: bit for bit the float32 rows sae/acts.py dumps for `ffn_in` (and `in` / `ina` of `ffn_out`),
`acts.to_real(q, a, "int8")` (`tests/test_tc_inspector.py` against `sae.acts.reference`). The linear form
`(x * in_gain) * in_scale(x)` differs from it only by the int8 rounding: at most half a step, `a_t / 2^25` per element
(measured 0.497 step). The encoders use `ffn_input` (exact); attribution uses the linear form (below). Inputs are
taken in float64 (`collect` keeps `ffn.*` inputs float64; the server encodes the trace's float64 values) so the Q16
integers are recovered exactly.

| code | features (F) | activation | decode / logit effects |
|---|---|---|---|
| `tc-mlp` | the m latents | z = TopK(ReLU(pre)), pre = h W_enc + b_enc (norm_in folded into W_enc) | `acts W_dec + b_dec` (W_dec / norm_out); the skip term `h W_skip` is in `d(x)` (the reconstruction) and `skip_out(x)`, not in `decode`: in a graph it is in the error node |
| `tc-sparse` | 2n code units: ids 0..n-1 the x code (`x0`..), n..2n-1 the y code (`y0`..) | the gained code value g z (binary {0, 1}, trit {-1, 0, +1}: signed) | `decode(acts, x)` reads the cube at the active units (x needed with `scale` or `pairs`); a unit has no single direction: its logit effects are `unit_directions(X)`, per unit the mean over the rows it is active on of `s U^T sum_b vy_b C[a, b] / norm_out` (its output per unit of activation, the partner code held fixed) |
| `tc-dense` | none (F = 0) | — | splicing and evaluation only; dashboards empty, the UI says "no features (dense transcoder)" |

The forward is sae.transcoder.forward at inference in numpy (the selection by argpartition: ties may pick
differently); `tests/test_tc_inspector.py` checks it against a row-by-row restatement and, where MLX imports, against
`sae.transcoder.forward`. `d(x)` replaces the FFN output in `spliced_logits`, so `evaluate` gives `fvu` and
`delta_nll` (a transcoder exact on a window reproduces its clean logits bit for bit). tc-sparse dashboards also carry
`unit` (`x3` / `y5`) and, for every transcoder of this kind, `token_entropy` / `top_token_share` (sae.transcoder's
unit_peek, per our units: a trit unit's two signs are one unit here, two there).

## Metrics

| metric | |
|---|---|
| `fvu` | the fraction of the targets' variance the reconstruction leaves unexplained (held-out tokens) |
| `l0` | active latents per token |
| `dead_frac` | the share of latents never active on the held-out tokens |
| `delta_nll` | mean next-token NLL (nats) with the site's activation replaced by its reconstruction, minus the clean NLL |

`spliced_logits(backend, ids, site, fn)` reruns the reference forward (the integer transformer's `forward_seq`, the
hybrid's `Trainer.forward` on one window) with the activation replaced: `resid.L` / `mid.L` by fn(it), `ffn.L`'s
output by fn(the FFN's input) (`with_target=True`: fn(input, clean output)); in real units, rounded back to Q16 and
continued in integers. The identity gives the clean logits exactly. A dictionary is such an fn; so is an
intervention (`lambda x: d.decode(edit(d.encode(x)))`, plus the reconstruction error to change nothing else).
sae/splice.py measures the same on the tern trainer itself (resid dumps of the hybrid), over many more tokens.

## API

| | |
|---|---|
| `find(model_path)` | `{site: path}` |
| `Dictionary.load(path, site=None)`, `.save(path)`, `Dictionary.from_sae(p, cfg, site)` | attributes `site, kind, code, layer, k, F, d_in, d_out, W_enc, b_enc, W_dec, b_dec, pre_bias, meta, p, cfg` |
| `d.encode(x)`, `d.decode(acts)`, `d(x)`, `d.pre(x)`, `d.gate(x)`, `d.levels(x)` | above |
| `collect(backend, windows, sites)` | `{site: (inputs (N, d_in), targets (N, d_out))}` |
| `train(inputs, targets, kind, F, k, steps, lr, batch, seed, site=, code=, trainer=, **sae_opts)` | a `Dictionary` |
| `evaluate(backend, d, windows)`, `dashboards(backend, d, windows)` | metrics; `d.meta["features"]` |
| `spliced_logits`, `unembed`, `trace`, `logit_effects`, `mlx_available` | above |

## Limits

- Only models with a numpy reference (not `triadic/train_memory.py` attention runs, nor runs trained in tern).
- The numpy forward is slow for big models: one reference forward per window to collect, one more per held-out
  window and site for `delta_nll`. For tens of millions of rows use sae/'s GPU dumps and `sae.train`, then `add`.
- The numpy trainer has TopK only; trit / trit2 / binary, BatchTopK and Matryoshka need MLX (sae/train.py).
- Logit effects are direct (decoder row . embedding), ignoring the final norm and later layers.
- The features of a tiny test model mean nothing.
- sae/transcoder.py's transcoders need the integer hybrid (their input is its mlp_norm); unbound (no checkpoint found)
  they load but raise on use. Attribution graphs trace tc-mlp only.
