# Sparse dictionaries

`chat/dictionaries.py` learns sparse dictionaries of the integer models' activations: TopK sparse autoencoders
(SAEs, Gao et al. 2024) on the residual stream and TopK transcoders (Dunefsky et al. 2024; Anthropic's circuit tracing,
2025) of the FFNs. A model's units (the residual's dimensions, the MLP's hidden units, the hybrid's triadic codes) are
polysemantic: one unit takes part in many unrelated features. A dictionary rewrites an activation as a sparse sum of
many more directions (`F` latents, `k` active per token), which are much more often one thing each: a token, a
context, a prediction. A transcoder replaces an FFN by such a sum read from the FFN's input, so a feature's input
side (what makes it fire) and output side (what it writes) are both directions in the residual stream: the unit of
a circuit.

It works for the models that have a numpy reference: the integer transformer (`tern/intref.py`, an `.npz`) and the
integer hybrid (`tern/intref_hybrid.py`, `RUN/step_NNNNN`). Activations come from `chat/inspector.py`'s `trace`, the
same integers the tern programs compute, as real values (Q16 / 2^16). Numpy only: no MLX, no torch.

```sh
uv run python -m chat.dictionaries train --model data/int_train/model.npz --corpus tinystories \
    --sites all --width 3072 --k 32 --windows 256 --len 128 --steps 4000
uv run python -m chat.dictionaries train --model runs/hyb/step_02000 --text story.txt --sites resid.1,ffn.1
```

| option | |
|---|---|
| `--model` | an integer model `.npz` or an integer hybrid checkpoint (opened with `chat.engine.open_backend("ref", ...)`) |
| `--text FILE` / `--corpus NAME` | the activations' text: a file's tokens cut into windows (`--tokenizer`, default the run's, else `data/tokenizer.json`), or random windows of a prepared corpus' `valid.bin` (`data/`, `data/<name>/`: `phase0/data.py`'s layout, read directly since `phase0.data` imports MLX) |
| `--sites` | `resid.L` (an SAE of the residual after layer L), `ffn.L` (a transcoder of layer L's FFN), comma-separated, or `all` |
| `--kind` | `sae` / `transcoder` for every site (default: sae for resid, transcoder for ffn) |
| `--width`, `--k` | latents F (default 8 x the model's width) and active latents per token (32) |
| `--windows`, `--len` | windows collected (an eighth, at least one, held out for the metrics) and their length (min(128, context)) |
| `--steps`, `--lr`, `--batch`, `--seed` | Adam steps (2000), learning rate (1e-3, decayed linearly over the last fifth), tokens per step (256) |
| `--out` | default `<model dir>/dictionaries` |

The held-out windows give the metrics, all windows the dashboards.

## Model

    pre   = (x - pre_bias) W_enc + b_enc
    acts  = the k largest of ReLU(pre), the others 0
    recon = acts W_dec + b_dec

- SAE (`resid.L`): x = target = `Trace.x[L + 1]`; `pre_bias` is `b_dec` (tied).
- Transcoder (`ffn.L`): x = `Trace.mid[L]` (the residual after layer L's attention, the FFN's input before its norm),
  target = `Trace.x[L + 1] - Trace.mid[L]` (what the FFN adds); `pre_bias` is the inputs' mean (fixed).

Training: Adam on the batch's FVU (mean squared error over the targets' variance); `W_enc` starts as `W_dec^T`, `b_dec`
at the targets' mean; `W_dec`'s rows stay unit vectors (the gradient's radial part removed, then renormalized each
step); AuxK revives dead latents (not fired for 50 steps): their `aux_k` largest pre-activations are trained to
reconstruct the main error, weight 1/32. Inputs and targets are scaled to unit mean square while training and the
scales folded into the saved encoder and biases, so `acts` are in the target's real units along unit decoder rows.
Deterministic per seed.

## Metrics

| metric | |
|---|---|
| `fvu` | the fraction of the targets' variance the reconstruction leaves unexplained (held-out tokens) |
| `l0` | active latents per token (k, less only where fewer pre-activations are positive) |
| `dead_frac` | the share of latents never active on the held-out tokens |
| `delta_nll` | mean next-token NLL (nats) with the site's activation replaced by its reconstruction, minus the clean NLL |

`delta_nll` splices: `spliced_logits(backend, ids, site, fn)` reruns the reference forward (the integer transformer's
`forward_seq`, the hybrid's `Trainer.forward` on one window) with the residual after layer L (`resid.L`: fn(it)) or the
FFN's output (`ffn.L`: fn(the FFN's input); `with_target=True`: fn(input, clean output)) replaced, in real units,
rounded back to the residual's Q16 integers, and the rest of the forward integer as before. The identity reproduces
the clean logits exactly (`tests/test_dictionaries.py`). A dictionary is such an fn (`spliced_logits(b, ids, site, d)`),
and so is any intervention (zero a feature: `lambda x: d.decode(edit(d.encode(x)))`, plus the reconstruction error to
keep the rest unchanged).

## Files

`<model dir>/dictionaries/` (model dir: the model's path if it is a directory, else its parent), per site:

- `<site>.npz`: `W_enc (d_in, F)`, `b_enc (F,)`, `W_dec (F, d_out)`, `b_dec (d_out,)`, `pre_bias (d_in,)`, `k`, `kind`
  (`sae` | `transcoder`), `site`.
- `<site>.json`: `site, kind, layer, d_in, d_out, F, k, tokens_trained, metrics {fvu, l0, dead_frac, delta_nll}` and
  `features`, one per latent: `id, density` (share of tokens active), `mean_act` (when active), `max_act`,
  `top_logits` / `bottom_logits` (10 `[token id, value]`: the decoder row dotted with the real embedding rows,
  `unembed(backend)`: the direct effect on the logits, before the final norm), `examples` (up to 8 top-activating
  contexts: `ids` (up to 24 tokens, ending 4 after the max), `acts` (the latent's per token), `max_pos`).

## API

| | |
|---|---|
| `find(model_path)` | `{site: path}` of the saved `.npz` files (`{}` if none) |
| `Dictionary.load(path)`, `.save(path)` | attributes `site, kind, layer, k, F, d_in, d_out, W_enc, b_enc, W_dec, b_dec, pre_bias, meta` (the json, or `{}`) |
| `d.encode(x)`, `d.decode(acts)`, `d(x)` | (T, d_in) -> (T, F) -> (T, d_out) |
| `collect(backend, windows, sites)` | `{site: (inputs (N, d_in), targets (N, d_out))}` over the windows' tokens |
| `train(inputs, targets, kind, F, k, steps, lr, batch, seed, site=)` | a `Dictionary` |
| `evaluate(backend, d, windows)` | `{fvu, l0, dead_frac, delta_nll, nll, tokens}` |
| `dashboards(backend, d, windows)` | fills `d.meta["features"]` |
| `spliced_logits(backend, ids, site, fn)`, `unembed(backend)`, `trace(backend, ids)`, `logit_effects(backend, d)` | above |

## Limits

- Only models with a numpy reference (not `triadic/train_memory.py` attention runs, nor runs trained in tern).
- The numpy forward is slow for big models: collecting is one reference forward per window, and `delta_nll` one more
  per held-out window and site (a d384 model: seconds per window). Training holds the activations in memory
  (N x d floats per site) and computes the dense (batch, F) pre-activations.
- Logit effects are direct (decoder row . embedding), ignoring the final norm and later layers.
- The features of a tiny test model mean nothing; useful dictionaries need a trained model and millions of tokens
  (Gao et al.: k 32, F 16-32 x d).
