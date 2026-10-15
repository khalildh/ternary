# Attribution graphs

`chat/attribution.py` (numpy only) builds attribution graphs in the style of circuit tracing (Ameisen et al. 2025,
"Circuit Tracing: Revealing Computational Graphs in Language Models"; `safety-research/circuit-tracer`) for the
integer transformer (`tern/intref.py`) and the integer hybrid (`tern/intref_hybrid.py`), on the inspector's trace of a
context (`chat/inspector.py`, [chat.md](chat.md#inspector)): which embeddings, transcoder features and error terms
drive one logit, and through which features.

```python
from chat import attribution as A
tcs = A.load_transcoders("data/int_train/model.npz")      # {layer: transcoder of site "ffn.{layer}"}
g = A.graph(backend, ids, tcs, pos=-1, target=None, node_threshold=0.8, edge_threshold=0.98, max_nodes=200,
            pieces=tok_pieces)                             # a JSON-serializable dict
```

## The replacement model

Transcoders (`chat/dictionaries.py`) replace the FFNs: the transcoder of layer `l` reads `Trace.mid[l]` (the residual
stream after attention, before the FFN's norm) and writes `x[l+1] - mid[l]` (the FFN's whole output; for the hybrid
the triadic cube, so the cube's nonlinearity is inside the transcoder). Any object with `W_enc (D, F)`, `b_enc`,
`W_dec (F, D)`, `b_dec`, `pre_bias`, `k`, `encode(x)` and `decode(a) = a W_dec + b_dec` will do; optionally
`in_gain (D,)` and `in_scale(x) (T,)` (default 1), the input transform: the encoder reads
`h = (mid * in_gain) * in_scale(mid)`.

sae/transcoder.py's transcoders ([dictionaries.md](dictionaries.md#transcoders-of-saetranscoderpy)):

- **tc-mlp** is traced like the others. It reads the hybrid's FFN input (mlp_norm: RMSNorm with gain `{l}.gm`, then
  int8), whose linear form is `in_gain = gm / 2^16` and the per-row `in_scale` (what the integer norm divides by).
  Frozen per token like the gate: `in_scale`. A feature's linear pre-activation is
  `pre = s_t (mid_t . (in_gain * w_enc)) + b_enc` and its target direction `c s_t (in_gain * w_enc)`, with
  `c = activation / pre`: c is 1 up to the int8 rounding of `h` (the encoder itself reads the exact quantized `h`;
  `|c - 1|` is a few percent at most on the tests' random model). The totals stay exact. The skip term `h W_skip`,
  `b_dec` and the reconstruction error are in the error nodes (`err_ffn = output - acts W_dec`).
- **tc-sparse** and **tc-dense** are not traced. With its codes frozen (selection, signs, gains, the per-token
  scale) a sparse triadic transcoder's output is a constant of the prompt: there is no linear path from the residual
  stream to linearize (the cube is bilinear in two code families whose levels are discrete), and a dense one has no
  sparse features. `graph(..., on_unsupported="raise")` (the default) raises `Unsupported` (a `ValueError`) with
  that reason; `"error"` puts the layer's FFN in its error nodes, as without a transcoder, and lists it in the
  graph's `notes`. The server raises (400, shown in the graph panel) when no transcoder of the model can be traced,
  else uses `"error"`.

For one prompt the model is linearized around its trace (the local replacement model). Frozen:

| part | frozen as |
|---|---|
| attention patterns | `Trace.attn[l]` (the integer softmax's probabilities / 2^15) |
| every RMSNorm (attention input, `attn_subln`, final norm) | `gain / rms` of the actual input: a per-position diagonal |
| int8 quantization of BitLinear / head inputs, the hybrid's `quant(O)` | the identity in real units |
| BitLinear weights | `codes * scale` (int); `W8 * e / 2^32` (hybrid, per-row scales) |
| the hybrid's K / V quantization (ternary or levels) | V: a fixed per-position diagonal `v^ / v` from the actual values (exact at the trace; an approximation of the quantizer around it). K only enters the patterns |
| transcoder features | the active set (TopK selection, ReLU gating) and a gate `c = activation / pre-activation`: 1 for TopK-ReLU; for signed ternary codes `s z` (`sae/model.py`'s trit / trit2 kinds) the selection, signs / levels and the per-token scale `s` fixed, so a feature can be active with a negative activation |

Then attention is a linear map of its input (`out_t = Wo (s2_t O_t)`, `O_t = sum_j p_tj (mv_j (Wv (s1_j x_j)))` per
head: the OV path), every feature's activation is `c (w_enc . mid[l]_t + b_enc - pre_bias . w_enc)`, and the residual
stream is linear in the sources:

- **embedding** nodes, one per position (`x[0]`);
- **feature** nodes, one per active (layer, position, feature), writing `activation * W_dec[f]`;
- **error** nodes, one per (layer, position): the FFN output minus `acts W_dec` (the transcoder's error and its
  `b_dec`), plus the attention's gap: the true attention output of layer `l` minus the frozen linear map applied to the
  true `x[l]` (the quantizations' rounding). The gap enters at `mid[l]`, the FFN part at `x[l+1]`. With every source at
  its actual value the replacement reproduces the trace's residual stream exactly.

The target is the chosen token's logit minus the mean logit at the position (as the paper), read through the frozen
final norm and the tied embedding rows: `r . x[L]_pos`, `r = sf_pos * (E[target] - mean_v E[v])`.

Edges are direct effects: through the residual stream and frozen attention only, not through other features. They
are computed by propagating each target's direction backward through the frozen attention layers (vector-Jacobian
products, batched over targets), not by perturbation: an edge into a feature is the source's contribution to `c`
times its encoder pre-activation (its activation), into the logit its contribution to the target.

## Exact and approximate

Exact (float64 roundoff, `tests/test_attribution.py`): every target's direct contributions sum to its value (the logit
target's linear value; a feature's activation minus `c (b_enc - pre_bias . w_enc)`), with signed codes too; features
plus error nodes decompose each FFN output; the replacement with all sources at their actual values reproduces every
`x[l]` and `mid[l]` of the trace; the backward map is the forward's transpose.

Approximate (the int8 quantizations and roundings the linearization treats as the identity), measured on the tests'
random models (D 64 / 32, 2 layers, 12 tokens):

| | int | hybrid KVQ 1 / 4 |
|---|---|---|
| attention gap / attention output (norm), per layer | 0.6 - 1.0% | 0.7 - 0.9% |
| linear readout vs the model's logits (max abs, logits up to) | 0.09 (16) | 0.04 (8) |
| replacement score with a transcoder exact on the prompt | 0.995 | 0.999 |

The readout's gap is bounded (and tested) by the final norm's int8 quantization: half a unit `a` per element, so
`a / 2 ||E_v||_1` per logit, plus the head's rounding. The graph's target is the linear value (`stats.linear_value`;
`stats.true_value` the model's logit difference, `stats.head_gap` their difference). Without the attention gaps
(`Attribution(..., attn_res=False)`) the targets are the linearized model's own and an exact transcoder scores 1.

## Pruning and scores

As circuit-tracer: `A` the row-normalized |direct effects|, influence on the logit `w (A + A^2 + ...)` (= `(I - A)^-1`
restricted to the target). Nodes are kept up to a cumulative `node_threshold` of influence (embeddings and the logit
always), then at most `max_nodes` (by influence); edges of the pruned graph up to `edge_threshold` of the edge scores
(normalized edge times its target's influence); features without kept incoming or outgoing edges, and errors without
outgoing ones, are dropped until nothing changes. `replacement_score`: the embeddings' share of the influence of
embeddings and errors; `completeness`: the influence-weighted share of each node's normalized inputs that are not
errors. Both on the unpruned graph.

Feature rows (in-edges) are computed in batches in order of estimated influence (the logit's row first), up to
`max_feature_nodes` (default: all, within 2^24 entries of the adjacency); features without a row stay sources, so the
totals stay exact.

## Output

```
{"pos", "kind": "int" | "hybrid", "tokens": ids, "n_layers",
 "target": {"id", "logit", "prob", "value": logit - mean logit},
 "nodes": [{"id", "type": "embedding" | "feature" | "error" | "logit", "layer" (embedding -1, logit n_layers), "pos",
            "feature" (or null), "activation" (feature: signed; error: the norm of its vectors; logit: the linear
            target value; embedding: null), "pre" (feature: its pre-activation), "influence", "label"}],
 "edges": [{"source", "target", "weight"}]      (by |weight|, descending),
 "replacement_score", "completeness",
 "stats": {"features", "feature_rows", "linear_value", "true_value", "head_gap", "attn_gap": [per layer],
           "ffn_error": [per layer: |FFN error| / |FFN output|]},
 "notes": [untraceable transcoders whose FFN is in the error nodes]}
```

Node ids: `emb.{pos}`, `f.{layer}.{pos}.{feature}`, `err.{layer}.{pos}`, `logit.{pos}.{token}`. Labels: `tok 'piece'`
(with `pieces`, a callable from a list of ids to their strings), `L{layer}/{feature}`, `err L{layer}`,
`logit 'piece'`. A layer without a transcoder has its whole FFN output in its error nodes.

## Limits

- Only models with a numpy reference (the integer transformer, the integer hybrid); attention runs of
  `triadic/train_memory.py` raise `NotImplementedError`.
- One target logit per graph; attention patterns are frozen, so a graph says nothing about why a head attends where
  it does (QK attribution is not done).
- Cost: one batched backward pass per batch of feature targets through the layers below them; D 256, 4 layers, 64
  tokens, 8192 active features (1969 rows): about 8 s on one CPU.
