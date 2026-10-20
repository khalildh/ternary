# Tuned lens

The chat inspector's tuned lens (`lens/tuned_lens.py`), after Belrose et al. 2023, "Eliciting Latent Predictions
from Transformers with the Tuned Lens". It covers the integer transformer and the integer hybrid, which are the
models the inspector can trace.

## What it is

The logit lens reads layer l's residual `h` (the stream after the layer, `Trace.x[l + 1]`) with the model's final
RMSNorm and tied head. The tuned lens first applies a trained affine *translator*, then the same readout:

    h' = A_l h + b_l
    logits = W (g * h' / sqrt(mean(h'^2) + eps))

`g` is the final norm's gain and `W[v]` is embedding row v times its scale, both in real units (the integer model's
`norm / 2^16` and `embed.q * embed.scale / 2^32`, or the hybrid's `gf`, `E`, `E.e`). The readout runs in float64.
Apart from the int8 quantization of the normed state it equals the integer head, and `tests/test_tuned_lens.py`
checks that. With A = I and b = 0 the tuned lens is the logit lens.

## Training

The translators minimise the mean over positions of `KL(p_final || p_lens)`, where `p_final` is the model's own
distribution at that position. The data is the inspector's traces (`lens.inspector.trace`) of token windows. Each
layer has its own translator, all trained on the same minibatches of positions with Adam in numpy, a cosine decay to
lr / 10 and a fixed seed, so a run is deterministic. The gradient goes through the norm and the head analytically:

    dz  = (q - p) / N                       (z: the lens logits, q = softmax(z))
    du  = g * (dz W)                        (u = h' / r, r = sqrt(mean(h'^2) + eps))
    dh' = du / r - h' (du . h') / (D r^3)
    dA  = dh'^T h,   db = sum dh'

A finite-difference test checks this gradient. The bias is trained in units of the layer's residual RMS, so its
step size matches A's. There are three translator shapes: full (`A = I + M`), low-rank (`--rank R`, `A = I + U V^T`,
for a wide model) and diagonal (`--diag`). All three are stored as a dense A.

```sh
uv run python -m lens.tuned_lens train --model m.npz --text story.txt --windows 64 --len 128 --steps 300
uv run python -m lens.tuned_lens train --model RUN/step_01000 --corpus fineweb-edu --windows 256 --rank 64
uv run python -m lens.tuned_lens show --model m.npz
```

Where the windows come from:
- `--text`: training windows come from the first 80% of the file's tokens and held-out windows from the rest.
- `--corpus`: they come from `train.bin` and `valid.bin` of a prepared corpus (phase0/data.py's layout).

The tokenizer is `--tokenizer`, else the run's own, else `data/tokenizer.json`. The command prints the held-out KL
per layer of both lenses. The last layer's logit lens is the model itself (KL 0); there, the tuned lens stays within
the float readout's error.

Memory: the model's logits are kept for every traced position, in float32. That takes `windows x len x vocab x 4`
bytes; 64 x 128 positions with 8192 tokens is 270 MB.

## Storage and use

The lens is saved to `<model dir>/tuned_lens.npz`, where the model dir is the model path if that is a directory
(a hybrid checkpoint), else the file's parent. The file holds:
- `A (L, D, D)` and `b (L, D)` in float32;
- `meta`, a JSON string: the model's file name, a fingerprint of its head, the translator kind, the training tokens,
  the steps, and `kl_logit` / `kl_tuned` per layer on the held-out windows.

`load(model_path)` returns `None` in three cases: there is no file, the file was trained for another model (a
different name), or the model was retrained since (a different head). A directory therefore holds one lens.

The server (`chat/server.py`) calls `tuned_lens.annotate` after each `/api/inspect` trace and
`annotate_position` for `/api/inspect/pos`. When the traced model has a lens, the summary's layers gain `tuned_top`,
`tuned_p` and `tuned_next_p`, and the position gains `tuned`, the top 8 per layer. `GET /api/tuned?model=NAME`
returns the KL table. The inspector's Logit lens / Tuned lens switch and the Tuned lens card show them
([chat.md](chat.md#tuned-lens)).
