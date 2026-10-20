# Explanations that can lose

`lens/explain.py` tests explanations of single units of this repo's models the way Cammarata 2026, "Neural Networks
Are Already Clean" (Goodfire, <https://already-clean.goodfire.com/>) does: an explanation of a neuron is worth
something only if it is specific enough to lose, so it is turned into predictions about new texts and the model is
asked. The tests are HTTP endpoints of the chat server, MCP tools for Claude Code (`lens/mcp_server.py`, with an
`audit_neuron` prompt), a button in the inspector, and a CLI that needs no LLM.

## The protocol

The essay's tests, all measured against the unit's **corpus maximum** (its largest activation over a reference
corpus), with "strong" meaning at least 30% of it:

| test | how | a good explanation | the essay |
|---|---|---|---|
| near misses | from the explanation alone, write 5 texts that should fire the unit and 5 near misses that share their words, topic or form but should not | positives strong, near misses not | 76% of positives strong, 11% of near misses |
| distant controls | texts about the most unrelated concept you can think of | none strong (else the unit packs unrelated things) | about 1% strong |
| blind maximum | a second agent sees only the explanation and writes one text meant to drive the unit as hard as possible | about the corpus max, or more | |
| bundles | cluster the attribution into the unit and run a blind maximum per bundle with the other bundles ablated | each bundle's text reaches a good share | |

The rules that keep it honest: write the positives, near misses and distant controls **before** scoring anything and
do not edit them after seeing scores; write the blind maximum from the explanation only (not from the corpus
contexts); check the **negative pole** too (an MLP unit's large negative values are often a different concept); and
mind SwiGLU **double-negative echoes**: an MLP unit's output is SiLU(gate) · up, and with gate < 0 and up < 0 it is
positive (SiLU of a negative number is small and negative), so a positive activation can come from what drives up's
negative direction: it belongs to the negative pole's explanation. Scores of an MLP unit report the regime at the max
(`gate- up- (double-negative echo)`).

**Verdict.** The positives must beat the near misses. With `separation` the share of (positive, near miss) pairs in
which the positive has the larger share (ties count half):

- **wins**: separation ≥ 0.8, at least 50% of the positives strong, and more positives strong than near misses;
- **loses**: separation ≤ 0.6, no more positives strong than near misses, or fewer than 25% of the positives
  strong;
- **ties**: in between; **untested** without positives or near misses.

The report also warns when distant controls fire strongly more than 10% of the time, when most near misses are strong
(too broad) and when most positives are not (wrong or too narrow). The thresholds are constants at the top of
`lens/explain.py`.

## Units

One string names any unit, with an optional pole suffix (`+` the default, `-`):

| spec | unit | activation |
|---|---|---|
| `mlp.L.U` | the integer transformer's MLP hidden unit U of layer L | SiLU(gate) · up before the sub-layer norm (real units, Q16 / 2^16) |
| `codes.L.xI`, `codes.L.yI` | the integer hybrid's FFN code unit I of layer L (the x or y family) | the code / CQ, in [-1, 1] |
| `dict:SITE:F` | feature F of the model's sparse dictionary SITE (`lens/dictionaries.py`, e.g. `dict:resid.0:12`) | the dictionary's encoding of the residual (resid.L) or the FFN input (ffn.L) |

Everything runs in the integer reference forward (`lens/patching.py`'s hookable copy of `tern/intref.py` and
`tern/intref_hybrid.py`, bit for bit the served model; tests/test_explain.py checks the scores against the
inspector's trace), batched over texts. A text gets BOS in front; position 0 (BOS) never counts. Its score on a pole
is its largest pole-signed activation (for `-`, every activation times −1), with the position and token; its share is
that over the reference max.

**The reference max** is the top of a corpus scan, from (in this order) a scan cached in the server process, the
model's scan file (`<model dir>/<model>.explain_scan.npz` for a `.npz`, `explain_scan.npz` in a checkpoint directory;
`python -m lens.explain scan` writes it: every FFN unit's top 32 windows per pole), or a quick scan of the windows of
the server's `--text FILE` / `--corpus NAME` (one pass recording every layer's hidden units; a dictionary feature is
scanned on its own). Every answer's `reference.source` says which, with the number of windows. Without any, scores
still come but shares, strong rates and verdicts are undefined (`null`). Shares are only comparable on the same
reference: a quick scan of a short text is a weak maximum.

**Ablation.** `ablate: [unit specs]` zeroes FFN units (MLP hidden units or codes) at every position through
`lens/patching.py`'s `L.hidden` hook, before the sub-layer norm / pair products, so the rest of the forward is the
integer model's own.

**Bundles.** At the unit's strongest corpus context (or a given text and position), the direct-effect edges from
every earlier layer's FFN units into the unit's pre-activation, in the frozen linear model of `lens/attribution.py`:
attention patterns and RMSNorm scales frozen, and the unit's gate frozen at its value (the activation is c · w·mid
with c = activation / pre-activation, w the up row of an MLP unit or the code row of a hybrid unit). An upstream MLP
unit's contribution is its share of the FFN output through the down projection (the sub-layer norm's scale per
position fitted to the trace's actual output); a hybrid code's is half of each of its pair products x_i y_j through
the cube (a pair split equally between its two codes). The top units (by |edge| summed over positions; default 16)
are clustered by which of them act together: average-linkage on the cosine of their |edge| profiles over the
positions of the top 6 corpus contexts, 2–4 clusters chosen by silhouette. Each bundle lists its units (edge, share,
the positions they act from) and `ablate`, the other bundles' units: score a blind maximum per bundle with it.

## HTTP API

All `POST` with a JSON body; `model` is optional (default the server's first); `pole` is `+` / `-` (or a suffix of
`unit`).

- `POST /api/explain/score {model, unit, pole, texts: [..], ablate?: [units]}` -> `{unit, pole, reference: {max,
  source, kind, windows, context: {window, pos}} (or {max: null, note}), ablate, results: [{text, max, raw, pos,
  token, share, strong, tokens: [[piece, raw activation]], gate, up, regime (MLP units)}]}`.
- `POST /api/explain/scan {model, unit, pole, k}` -> `{reference, contexts: [{rank, act, share, window, pos, token,
  text (up to the max token), after, tokens: [[piece, act]]}]}`, one context per window, at most 32.
- `POST /api/explain/test {model, unit, pole, explanation, positives, near_misses, distant, blind, ablate?}` ->
  `{strong_rate: {positives, near_misses, distant}, mean_share, separation, verdict, rule, warnings?, blind: {text,
  max, share, ratio_to_corpus_max, strong}, reference_max, reference, results: {positives: [...], near_misses,
  distant, blind}}`.
- `POST /api/explain/bundles {model, unit, pole, text?, pos?, top?, k?}` -> `{context: {source, pos, act, token,
  text}, contexts, top_units, coverage (share of all |edge| the top units carry), bundles: [{bundle, units: [{unit,
  edge, share, positions: [[pos, piece, edge]]}], edge, share, ablate}]}`.
- `POST /api/explain/notes {model, unit, pole, explanation, results, author?}` appends a record `{time, model, unit,
  pole, explanation, results}` to `<model dir>/explanations.jsonl`; without `explanation` it lists them, as `GET
  /api/explain/notes?model=&unit=&pole=&limit=` does (`{file, total, notes}`).

A bad unit, text or argument answers 400 with `error`; a dictionary feature of a model without dictionaries 404.

```sh
uv run python -m chat --model data/int_train/model.npz --text story.txt          # the quick scan's windows
curl -s localhost:8000/api/explain/scan -d '{"unit": "mlp.3.117", "pole": "+", "k": 8}'
curl -s localhost:8000/api/explain/test -d '{"unit": "mlp.3.117", "explanation": "...", "positives": [...],
     "near_misses": [...], "distant": [...], "blind": "..."}'
```

`--explain-windows` (128) and `--explain-len` (64 tokens, BOS included) size the quick scan.

## Claude Code

The MCP server (`lens/mcp_server.py`, docs/chat.md "Claude Code") has the tools `explain_scan`, `explain_score`,
`explain_test`, `explain_bundles` and `explain_notes`, whose descriptions teach the protocol (specific enough to lose,
texts written before scoring, the blind maximum from the explanation only, strong = 30%, the negative pole, SwiGLU
echoes). It also serves MCP prompts (`prompts/list`, `prompts/get`): `audit_neuron(unit, pole?, model?)` walks an
agent through the protocol: scan (both poles), one specific hypothesis, positives / near misses / distant controls /
blind maximum written first, `explain_test`, the echo check, revise with new texts (at most 3 rounds), bundles
optionally, store a note, answer briefly. In an interactive `claude` it is the slash command
`/mcp__ternary-inspector__audit_neuron`.

In the inspector, with `--claude`, the position card of the Activations tab has **Audit a unit**: the six strongest
FFN units of the selected layer at the selected position (pole by sign) as chips, a click on the FFN rows above
selects any unit, or type a spec; **Audit this unit** opens the Ask Claude panel with "Audit mlp.L.U+ using the
explanation protocol". The panel's system prompt has a short paragraph on the protocol.

## The CLI (no LLM)

```sh
uv run python -m lens.explain scan  --model m.npz --text story.txt --windows 256 --len 64    # the scan file
uv run python -m lens.explain audit --model m.npz --unit mlp.1.17 --pole + --text story.txt  # top contexts
uv run python -m lens.explain audit --model m.npz --unit mlp.1.17 --tests t.json [--note] [--json] [--ablate mlp.0.3]
```

`audit` prints the unit's top contexts (the max token in brackets) and, with `--tests`, reads `{explanation,
positives, near_misses, distant, blind}` from a JSON file (written before looking at scores, by you or anyone) and
prints the test report: each text's share (`*` strong), the strong rates, the blind maximum's ratio and the verdict.
`--note` stores it in the model's `explanations.jsonl`. Without `--text` / `--corpus` it uses the scan file.

## Limits

- Units are the FFN hidden units (and dictionary features); attention heads and residual directions are not units
  here. A dictionary feature cannot be ablated or bundled.
- The quick scan is only as good as its windows: shares against a short text's maximum overstate. Build a scan file
  from a few hundred corpus windows for real audits.
- Bundles use first-order direct effects only (no paths through later FFNs), with frozen attention and norms; a
  hybrid pair's effect is split half and half between its codes by convention.
- Echo detection is for MLP units; the hybrid's codes have no gate.
