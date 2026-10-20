# Neuron poles and sign regimes

`lens/neurons.py` shows a model's own units in the chat inspector before any dictionary decomposes them. It follows
Cammarata 2026, "Neural Networks Are Already Clean" (Goodfire, https://already-clean.goodfire.com/):

- study the network's own neurons first;
- treat each neuron's positive and negative **poles** separately (the negative side is often a gate);
- in SwiGLU neurons (out = SiLU(gate) · up), the **double-negative** regime (gate < 0 and up < 0) gives positive
  outputs that look like the negative pole. It can fill a neuron's top-k list and should be shown on its own;
- look at the raw activation **shapes**, not only percentiles: some neurons are dials, others detectors.

No training is needed. Building the dashboards takes one pass over token windows. The live view needs no build.

## Sites

| site | units | activation |
|---|---|---|
| `mlp.L` | the integer transformer's MLP hidden units | h = SiLU(gate) · up = `Trace.ffn[L]` (Q16 / 2^16) |
| `codes.L` | the integer hybrid's 2F triadic code units x0.., y0.. | c8 · ac / 2^32: the code value the cube multiplies, signed, \|v\| ≤ 1 |

`mlp.L`: gate and up (the BitLinear outputs, int16 Q11) are recomputed from the residual after attention
(`Trace.mid[L]`) with `tern/intref.py`'s own integer ops. `inspector.py` is left unchanged, and imul(isilu(gate), up)
equals `Trace.ffn[L]` exactly (tested). `codes.L`: the codes are recomputed the same way from `tern/intref_hybrid.py`
(`codes()`), and the values equal the forward's own c8 and ac exactly (tested).

**The hybrid's activation differs from `Trace.ffn`.** The inspector's `Trace.ffn[L]` for the hybrid is c8 / CQ. Each
row of c8 is absmax-scaled, so on every token some unit sits at ±1, and every pole's max would be exactly 1. Max,
cliff, rate and `of_max` would then carry no information. `codes.L` therefore uses c8 · ac / 2^32, where
ac = max|p| · 2^32 / (CQ |p|). This is the l2-normalized code projection p / |p| after quantization. It keeps each
row's magnitude, and it is what the cube multiplies: the cube reads c8x_a c8y_b at the pair unit
axy = ac_x ac_y / 2^24, which is the product of these values up to that rounding. The other option, p / |p| before
quantization, differs only by the int8 rounding, so the quantized value was used: it is what the model computes with.
The cube directions are per unit of this value. Each code's values times its directions still add up to the FFN's
output (tested). The Activations tab's FFN heatmap and position vectors still show c8 / CQ.

## A pole's dashboard

Every unit u has a + pole (its largest positive activations) and a − pole (its most negative). Each pole shows:

- **shape**: the max (the pole's largest |activation|); a histogram of the pole's activations divided by the max (20
  bins); the share of all tokens above 50% / 10% / 1% of the max; a firing rate (tokens above 10% of the max per 1,000
  tokens); and the **cliff**. The cliff is where the sorted strength curve, sampled at log-spaced ranks, falls the
  most between neighbouring samples. The pole is a `detector` when that fall is at least 0.3 of the max and happens
  within the top 5% of tokens. Otherwise it is a `dial`.
- **logits** (direct path): for `mlp.L`, the down projection's column u (times mlp_subln's gain u and the weight
  scale), signed by the pole, through the final norm's gain and the tied head. For `codes.L`, what the unit writes
  through the cube per unit of activation, holding the other code fixed (x_a writes Σ_b c8y_b C[a, b] times the
  token's scale). This is averaged over the pole's tokens, weighted by |activation| (`TCDictionary.unit_directions`'
  recipe). Each code's units times these directions add up to the FFN's output (tested).
- **examples**: the top 8 contexts. Each has up to 48 tokens before the max and 4 after, with the unit's activation
  at every token. Examples are at least 8 tokens apart within a window, and no context is repeated.

## Sign regimes (SwiGLU)

Every activation of an `mlp.L` unit falls in one of four regimes, by the signs of gate and up:

| regime | gate | up | h |
|---|---|---|---|
| `++` | + | + | positive |
| `+-` | + | − | negative |
| `-+` | − | + | negative, small (SiLU's negative lobe) |
| `--` | − | − | positive, small: the **echo** |

Each pole reports its regimes' shares of its top-k list (k = 50 by default). A unit whose top + list is mostly `--`
(over half) is flagged as an **echo** neuron. For such a unit, the + pole is also given with the echo left out
(`examples_noecho`). The UI toggle "hide the gate− up− echo" shows those examples and leaves echo tokens unshaded.

## Build and files

```sh
uv run python -m lens.neurons build --model data/int_train/model.npz --text story.txt --windows 64 --len 128
uv run python -m lens.neurons build --model runs/hyb/step_02000 --corpus tinystories --windows 256 --layers 0,6
```

The build writes `<model dir>/neurons/<site>.json` (the site, its summary, and per unit both poles' shape, logits and
regimes) and `<site>.npz` (the examples as arrays of shape (units, 3 poles: pos, neg, pos_noecho, 8, 53)). The server
loads them lazily. Memory: one site's activations are tokens x units float32 (64 x 128 tokens x 3072 units ≈ 100 MB).

## API and MCP

- `GET /api/neurons?model=` lists the sites (`built`, tokens, summary: median rate, detector shares, echo neurons).
- `GET /api/neurons/units?model&site&offset&limit&sort=max|rate|echo|cliff|id` returns a page of unit summaries.
- `GET /api/neurons/unit?model&site&unit` (`12`, `#12`, `x3`, `y5`) returns both poles' dashboards.
- `GET /api/inspect/neurons?trace&site&pos[&unit][&top]` is live from a trace, with no build needed. It returns the
  strongest unit poles at the position (signed). For SwiGLU it also gives gate, up and the regime of each unit, and the
  regime shares over all units there. With `unit`, it gives that unit's activation (and regime) at every position.
  With a build, each unit also has `of_max` and `echo_neuron`.

The MCP tools `neurons`, `neuron_units`, `neuron` (examples as text, the max in ⟦..⟧) and `trace_neurons` wrap these
endpoints (`lens/mcp_server.py`).

## On the tiny random test models

On random models, a large share of SwiGLU units are echo neurons: 30–47% of the 96 units of a random d64 model,
against about 4% in the essay's trained models. In these units the gate is mostly negative: in the median echo unit it is
negative on 72–85% of tokens, against 23–30% for the other units (the residual stream of a random model has a strong
common direction). The + pole then comes mostly from the `--` regime, and the − pole from `-+` (SiLU's negative lobe). The essay's pattern, a gate that switches with the input, is what training
adds.

Hybrid code units, before and after the change above (detector shares of the + / − poles):

| model, data | c8 / CQ | c8 · ac / 2^32 |
|---|---|---|
| D32 F6, V300, 12 windows of repeated text, `codes.0` | 0% / 8% (every pole max 1.0) | 8% / 17% (+ maxima 0.61–0.98) |
| same, `codes.1` | – | 8% / 0% (+ maxima 0.50–0.96) |
| D32 F6, V70, 40 random windows of 64, both layers | 0% / 0% | 0% / 0% (+ maxima 0.70–0.98) |

The maxima now vary and the cliffs mean something. On random tiny hybrids, however, the dense 6 + 6 codes stay dials.
The few detectors on the repeated text come from contexts that repeat.
