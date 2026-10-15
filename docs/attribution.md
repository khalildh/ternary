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

## Native-neuron graphs

`chat/neuron_graph.py` builds the same graphs over the model's own FFN units, with no dictionary, as Cammarata 2026
("Neural Networks Are Already Clean", https://already-clean.goodfire.com/) does for MLP neurons: no transcoder, so no
reconstruction loss and no FFN error nodes. It reuses this module's frozen linear model, influence and pruning.

```python
from chat import neuron_graph as NG
g = NG.neuron_graph(backend, ids, pos=-1, target=None, node_threshold=0.8, edge_threshold=0.98, max_nodes=200,
                    pieces=tok_pieces, group="none")    # or "unit"; the JSON above, with "neuron" nodes
```

**Integer transformer.** A node is a neuron (layer, position, unit) with `h = SiLU(gate) up != 0`. Frozen for the
prompt, besides the table above: the `mlp_norm` scale of the FFN input and the `mlp_subln` scale of the hidden vector
(per-position diagonals, `gain / rms`), the int8 quantizations (identity in real units), and each neuron's gate factor
`sigma = h / up_lin`, `up_lin = Wup (s2_t mid_t)` its linear pre-activation (`sigma` is `SiLU(gate)` up to the int8
rounding of the FFN input and the integer roundings: median relative difference 0.6%, 90th percentile 3-4% on the
tests' model). So `h = sigma up_lin` is linear in `mid[l]`, and writes `h s3_tu Wdown[:, u]` into `x[l+1]`. A neuron's
in-edges are contributions to its `up` (times `sigma`: they sum to `h`), its out-edges go through the frozen
`subln` and `down`. The error node of `(l, t)` holds only the quantization gaps: the attention's, as above, and the
FFN's (its true output minus the neurons' writes: the int8 roundings of `subln` / `down`). Both poles are nodes: a
neuron with `h < 0` (half of them under SiLU) is labelled `L{l}/n{u}−`, a positive one `L{l}/n{u}+`; node fields
`unit`, `pole` (`+` / `-`), `activation` (`h`), `gate` (the actual `SiLU(gate)`), `up` (the actual `up`), `pre`
(`up_lin`), `frozen_gate` (`sigma`), `has_inputs`.

**Hybrid.** The FFN is the triadic cube, bilinear in two families of quantized codes. With the codes frozen its output
is a constant of the prompt, and it decomposes exactly into the pairs `(i, j)` of active codes. A node is a code unit
(`x_i` or `y_j`, `unit` `i` or `F + j`, `half`) carrying half of each of its pairs (the symmetric split of a bilinear
term: the units' writes sum to the cube's output up to its final rounding, at most 2^-16 per element, in the error
node). Its activation is the real code `c8 ac / 2^32` (signed), its write and so its influence on the target exact. Its
in-edges are a straight-through proxy: a frozen gate `sigma = c / p_lin` (`p_lin` the code projection's linear
pre-activation through the frozen `mlp_norm`) makes the code linear in `mid[l]` at the trace, so the totals are exact,
but the quantizer and the code's l2 norm are not linear off the trace: those edges carry `"approx": true` and the
nodes `approx_inputs`. `neuron_graph(..., inputs=False)` gives the output-side attribution only (every unit a source:
which units drive the logit, exactly). Ablating a unit removes its whole pairs (both halves), so it moves the logit
by more than its node's share.

Exact (float64 roundoff, `tests/test_neuron_graph.py`): every target's direct contributions sum to its value (a
neuron's row to its activation, the logit's to its linear value); the nodes' activations are the trace's
(`Trace.ffn`; the hybrid's codes); the linear replacement (`replay`) with every source at its actual value reproduces
every `x[l]` and `mid[l]`, and without the gaps it is off by them (`stats.attn_gap`, `stats.ffn_gap`); the rows'
total effects (`total_effects`: direct and through the later neurons) are the replacement's response to removing a
node. Approximate, measured on the tests' random models (int D 64, 2 layers; hybrid D 32, F 6; 12 tokens):

| | int | hybrid KVQ 1 / 4 |
|---|---|---|
| attention gap, per layer | 0.7 - 1.0% | 0.7 - 0.9% |
| FFN quantization gap, per layer | 1.0 - 1.2% | 0.002% |
| replacement score / completeness | 0.995 / 0.998 | 0.999 / 0.9995 |
| ablation of the 30 top-influence nodes one at a time vs the graph's total effect: correlation (median true / predicted) | 0.92 (0.81) | 0.76 - 0.78 (1.0 - 1.2) |

The ablation zeroes `h` (the codes `c8`) in a mirror of the reference forward (`NG.ablate`) where every norm,
quantization and the attention patterns respond; the graph freezes them. `stats.negative_pole` sums the total
effects of the negative-activation nodes and of the positive ones.

Neuron counts are large (T x width per layer), so rows are computed in order of estimated influence (the logit's
first), in batches, until `max_rows` or the memory cap `max_entries` (default 2^25 adjacency entries: about 400 MB,
rows in float64 and their normalized magnitudes in float32); neurons without a row stay sources (the totals stay exact)
and are not pruned for lacking in-edges. The edges are scored on the kept nodes' columns only. Timing (this sandbox,
4 cores, shared): integer transformer D 256, 4 layers, FFN 1024, 64 tokens: 261,731 neurons, 127 rows under the
default cap, about 7.5 s (rows 6-7 s, mostly writing the 400 MB adjacency; pruning 0.1-0.2 s), peak RSS 0.6 GB;
output-side only 0.3 s. Hybrid D 256, F 64, 4 layers, 64 tokens: 32,520 code units, 1,020 rows, 8.5 s.

`group="unit"` merges the nodes of one (layer, unit) across positions into a supernode `n.{layer}.u{unit}`
(activations, influences and edge weights summed; `positions`). The JSON adds `source: "neurons"`, `group`,
`unit_kind` (`mlp` / `code`), `units` (per unit in the graph: `acts` at every position, the tokens its write promotes /
suppresses through the frozen final norm and head) and `stats.neurons`, `neuron_rows`, `ffn_gap`, `negative_pole`,
`seconds`. Node ids `n.{layer}.{pos}.{unit}`. The server's `POST /api/graph` takes `kind: "neurons" | "features"`
(default neurons when the model has no `ffn.*` transcoders) and `group`.

## Limits

- Only models with a numpy reference (the integer transformer, the integer hybrid); attention runs of
  `triadic/train_memory.py` raise `NotImplementedError`.
- One target logit per graph; attention patterns are frozen, so a graph says nothing about why a head attends where
  it does (QK attribution is not done).
- Cost: one batched backward pass per batch of feature targets through the layers below them; D 256, 4 layers, 64
  tokens, 8192 active features (1969 rows): about 8 s on one CPU.
