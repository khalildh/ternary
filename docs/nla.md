# Natural language autoencoders (NLA-lite)

**Status: provisional** — every number below is from tiny random models; Claude's verbalizer was compared only against a template-trained AR on one. On a small *trained* model (d 64, 2 layers, 410k tokens, built for the audit) the template pipeline reaches held-out FVE 0.47 / 0.59 (every sample / best of 3) against ~0.05 / 0.11 for its random init, with the logit lens alone still ahead (0.66). No run on the repo's trained checkpoints or with Claude on a trained model exists. See [research_status.md](research_status.md).

`lens/nla.py` explains single residual-stream activations of this repo's integer models in words and measures how much
of the activation an explanation actually carries. It follows Anthropic's *Natural Language Autoencoders* (2026,
<https://transformer-circuits.pub/2026/nla/>) in a reduced form ("NLA-lite"), and uses the warning of *Train the Model,
Not the Reader* (arXiv 2607.20379) as a check.

## The method

An NLA has two halves:

- An **activation verbalizer** (AV) maps an activation `a` to a text explanation. It sees only the activation, never
  the context.
- An **activation reconstructor** (AR) maps the text back to an activation `â`.

The quality of an explanation is the **fraction of variance explained**:

    FVE = 1 − |a − â|² / |a − mean|²

For one explanation it is that ratio. Over a set of activations NLA-lite's tables average it per row (`fve`), while the trained NLAs (`lens/nla_train.py`, `examples/nla.tern`) pool it, Σ|a − â|² / Σ|a − mean|² (`fve_pooled`): less sensitive to rows near the mean, so their numbers are not directly comparable across tables. `mean` is the layer's mean activation over a corpus: predicting the mean
scores 0, the activation itself scores 1. In the paper both halves are trained jointly: the AV by GRPO on the
reconstruction reward, the AR by regression.

Our models are far too small to verbalize themselves, so:

| part | the paper | here |
|---|---|---|
| verbalizer | the model itself, trained by RL | a prompted capable LLM (Claude Code, `claude -p`, as `chat/claude.py` runs it), no training; offline a **template** that writes out the views (three styles: list, prose, terse, so the AR sees more than one form) |
| what the AV sees | the activation (injected) | **views** of the activation (below): JSON, no context text |
| reconstructor | the model, trained by regression | the *target model* reads the text: BOS + the explanation is traced, φ(text) = [mean over the text of the final residual, mean of the layer-L residual, both at the last position] (4·D features, standardized); then ridge regression in closed form (λ chosen on a validation split) or a 2-layer ReLU MLP (Adam) |
| optimizing the AV | GRPO | **best of n**: n samples, each scored by the fixed AR, the best kept |

The **target** is the residual stream after layer L (`Trace.x[L + 1]`) at position t of a context, in real units
(the integers over 2¹⁶), shape (D,).

### What the verbalizer sees, and what leaks

`views(backend, trace, layer, pos)` builds the JSON the verbalizer gets.

| field | content | a function of `a` alone? |
|---|---|---|
| `logit_lens` | the top 5 tokens of the final norm and head applied to `a`, and the entropy | yes |
| `tuned_lens` | the same through the layer's tuned-lens translator (when the model has one) | yes |
| `norm` | `a`'s RMS, its ratio to the layer's median RMS, its percentile, and \|a − mean\|² / var | yes |
| `features` | the top features of the model's `resid.L` dictionary (when it has one), with their top tokens and explanations | yes |
| `neurons` | the strongest FFN unit poles at this position at layers ≤ L (`mlp.L.U+` / `codes.L.x3-`): activation, share of the pole's max and the tokens the pole promotes (from built dashboards, else the MLP's direct path), the sign regime, any `lens.explain` note | **no**: the same position's earlier computation, which read the context |
| `attention` (`attention=True`) | per layer ≤ L and head, the two keys the position attends to most, as **relative offsets** (0 = itself, 1 = the previous token) and weights | **no**: where it reads, never what |

No token of the context appears in the views. This includes the token at t. No ids appear either. The only token
strings are the ones the lens, the dictionary features and the dashboards name themselves (the `top`, `note` and
`explanation` fields; `strip_tokens()` removes them).

These are legitimate. The lens and the features report what the activation predicts or encodes, so they can name
context tokens. In a damped or early layer the lens's top token is often the current token, which the activation
carries. The neurons and the attention offsets are a mild leak of a different kind: they come from the position's
computation, not from `a`, so they can describe more than `a` contains. Turn them off with `neurons=False` (and leave
`attention` off) for a strict AV.

`tests/test_nla.py` checks these properties:

- No context piece survives `strip_tokens(views)`, including in the prompt the fake `claude` received.
- The views are identical when the trace's ids are replaced. Views never read the ids.

## Best of n, and private codes

`verbalize(model, trace, layer, pos, n)` (and `NLA.explain`) works like this:

1. Draw n explanations: Claude, or offline, templates. The offline templates are the full template plus random subsets
   of its fields.
2. Score each by the AR's FVE.
3. Keep the best, and append all n to `explanations.jsonl` with their FVE. The kept one is marked `"best": true`.

The AR is **fixed** while the best is chosen, so the verbalizer cannot co-adapt with it within a draw. Selection only
picks among texts Claude would write anyway, and nothing is trained toward the AR. Co-adaptation can creep in through
`fit`, which refits the AR on every stored explanation, Claude's included. Repeated verbalize → fit rounds are a slow
version of the joint training the critique warns about: the AR can learn to decode quirks of Claude's phrasing (a
"private code") that are not true statements about the activation. Keep held-out targets out of every fit (the split is
by context; see below), and check claims with the grounding audit, not FVE alone.

## Grounding: the flip audit

High reconstruction can coexist with false specifics (arXiv 2607.20379). The cheap version of the paper's flip audit:

1. Split the explanation into atomic claims.
2. For each claim, write minimally edited variants of the whole explanation in which that one claim is false.
3. Measure the FVE drop: the explanation's FVE minus the mean of its variants'.

How the variants are made:

- **Offline (templates):** every template field is a claim (a lens token, a unit, a feature, the norm level, an
  attention offset). It is flipped by swapping in a random other token or unit, the opposite norm level or another
  offset. There are 3 variants per claim.
- **With Claude:** Claude is asked to list the claims and give one variant each, as JSON.

A claim is **grounded** when its drop is at least

    max(GROUND_MIN = 0.02,  GROUND_REL · |FVE| = 0.1 · |FVE|)

The **grounded fraction** is the share of grounded claims. A claim that can be flipped for free is one the
reconstruction does not depend on, which is the signature of "high FVE, false specifics".

**Noise floor (optional).** `ground(..., null_k=6)` adds a third bound, 2σ√(1 + 1/k). Here k is the number of
variants and σ is the standard deviation of the explanation's FVE over null edits: copies with a different filler word
in front ("(note) …", "(aside) …"). We tried it as the default and dropped it. On the bootstrapped AR (real2 below),
σ was 0.2–0.4: a filler word in front of a template is itself out of distribution, and the pooled AR reacts to it more
than to any single claim. With the null bound on, nothing was ever grounded. That is a finding about the AR's
fragility, not a calibration.

`tests/test_nla.py` checks the mechanism with a reconstructor that has a known answer: a reader of the lens claims
only. It plants "It is about purple elephants" in held-out explanations and flips it to green giraffes, red tigers and
blue whales. The test checks that the planted sentence's drop is 0 and it is flagged ungrounded, while the lens claims
are grounded.

The AR is a pooled reader. It responds to *which tokens a text mentions* more than to what the text says about them.
Two consequences:

- A negation that keeps the token ("does not predict ' the'") may not move it. The flips swap the specific instead.
- An "ungrounded" verdict means the AR does not use the claim. That is necessary for faithfulness, but not sufficient.

## The CONTRACT (shared with `lens/nla_train.py`)

- **Target:** `a = Trace.x[L + 1][t]`, real units, shape (D,).
- **Files:** a model's NLA files live in `<model dir>/nla/`. The model dir is the model path if it is a directory,
  else its parent.
- **`explanations.jsonl`:** one JSON object per line:

  ```json
  {"ids": [the context ids up to and including t], "pos": t, "layer": L, "explanation": "...",
   "fve": 0.12 or null, "source": "claude" | "template" | "nla_train" | "human" | ...,
   "views": {what the verbalizer saw, optional}, "time": 1760000000.0}
  ```

  The one extension is `"best": true|false` on best-of-n draws. The model is causal, so `trace(ids).x[L + 1][pos]` is
  the window's own activation, and every row is self-contained (`Targets`).
- **`stats.L{L}.npz`:** `mean` (D,), `var` (the scalar total variance, the mean of \|a − mean\|²), `n`, and `rms_q`
  (RMS percentiles 0, 5, …, 100, for the views), with a JSON `meta`.
- **`reconstructor.L{L}.npz`:** the AR of layer L, plus its JSON `meta` (kind, λ, n, validation FVE, the sources it
  was fit on, the model). `reconstructor.npz` is a copy of the latest fit (any layer; its meta names the layer).
- **`eval.L{L}.json`:** the last `eval`.
- **`targets.L{L}.npz`:** written by `collect`: `ids` (padded with −1), `pos`, `A`.
- **`lens/nla.py` functions:**
  - `fve(a_hat, a, mean)`: per row, averaged (`rows=True`: the per-row array; `fve_pooled` is the ratio of sums).
  - `load_stats(model_path, layer)` → `{"mean", "var", "n", ...}`.
  - `collect_targets(backend, windows, layer, positions="all" | "sample:k")` → `(ids_list, pos, A)`. Position 0 is
    left out when it is BOS: it is the same activation in every window.

**Held-out split.** A target is held out when the CRC32 of its context's first 4 ids is 0 mod 5. All positions of a
window go together. `fit` uses only the other targets (and validates λ on those with hash 1 mod 5). `eval` and
`verbalize` (by default) use only the held-out targets. Windows of one text can overlap, so held-out windows can share
text with training windows. Random-token windows, as in the tests, do not.

## CLI

All subcommands take `--model --layer (--text FILE | --corpus NAME) [--windows 64 --len 64 --tokenizer --seed
--kind ridge|mlp]`. The default layer is the last.

```sh
uv run python -m lens.nla stats     --model m.npz --layer 1 --text story.txt              # nla/stats.L1.npz
uv run python -m lens.nla collect   --model m.npz --layer 1 --text story.txt --positions sample:8
uv run python -m lens.nla bootstrap --model m.npz --layer 1 --text story.txt --positions sample:6 --variants 2
uv run python -m lens.nla verbalize --model m.npz --layer 1 --text story.txt --n 3 --count 8   # Claude; --offline
uv run python -m lens.nla fit       --model m.npz --layer 1                                   # refit on everything
uv run python -m lens.nla eval      --model m.npz --layer 1 [--ground 16] [--claude]          # + grounding by Claude
```

What each subcommand does:

- **`bootstrap`:** stats over every position, then template explanations of sampled positions (source `template`,
  deduplicated), then the AR fit, then `eval`.
- **`verbalize`:** explains `--count` held-out positions (`--split heldout|train|any`) and prints each sample's FVE
  and the best.
- **`eval`:** prints and saves held-out FVE for:
  - **mean** (0);
  - **logit lens only** (a text of the lens's top 5; its own AR);
  - **template** (its own AR);
  - **oracle: true context (cheating)** (φ of the context's own ids, whose last position at layer L *is* `a`: the leak
    upper bound, not a fair comparison);
  - the main AR on each stored source, every sample and best of n;
  - for non-template sources, the template and oracle **on the same targets**.

  `eval` also reports the grounded fraction of held-out template explanations (and of Claude's best, with `--claude`).

## Server, MCP, inspector

- **`POST /api/nla/explain {trace, pos, layer, n, offline?, attention?}`:** n explanations of the residual after
  `layer` at `pos` of an inspected trace. With `--claude` the verbalizer is Claude, else templates. The answer has
  `explanations` [{text, fve}], `best`, `views`, `grounding` ({fve, sigma, threshold, claims: [{claim, variants,
  fve_flipped, drop, threshold, grounded}], grounded_fraction}), `baselines` (the layer's last `eval`), and `hint`
  when there is no AR yet. Every sample is appended to `explanations.jsonl`. Only one Claude verbalization runs at a
  time.
- **`GET /api/nla?model=&layer=`:** per layer, whether the statistics exist, the AR's meta, the explanations stored
  by source, and the evaluation.
- **MCP tools:** `nla_explain` (as above, without the variants) and `nla_status`.
- **Inspector:** the Activations tab has an **Explain this activation (NLA)** card under the position card:
  - a layer picker and best of 1, 2, 4 or 8;
  - the best explanation;
  - an FVE bar with ticks for the baselines (the cheating oracle in red);
  - one chip per claim (solid: grounded, dashed: not) with the FVE change its flip causes;
  - all samples with their FVE.

## Results on a tiny random model

None of this repo's trained models is here. These numbers are from random integer transformers (d 64, 2 layers, 4
heads, layer 1), so they test the machinery, not interpretability. Before reading the table, note:

- The models' layers are damped (weight scales × 0.2), so the residual stays close to the token embedding and the
  lens means something. With undamped random layers (vocab 300, 170 training / 70 held-out targets), every method
  except the oracle scores about 0 (lens only −0.017, template −0.016, oracle 1.000): the views say nothing
  reconstructible there.
- Held-out FVE is per row, averaged.

**real2**: vocab 2000 (BPE on this repo's docs), windows of 32 tokens of docs/chat.md and docs/explanations.md, 160
windows, 6 positions each, 3 template explanations per position (2262 training explanations, 752 training / 205
held-out targets). Ridge AR, λ by validation (validation FVE 0.23). Claude: 8 held-out positions × n = 3 (`verbalize
--n 3 --count 8`, Claude Code's default model), grounded by Claude's own flips (`eval --claude`).

| method (held out) | FVE | pooled |
|---|---|---|
| mean | 0.000 | 0.000 |
| logit lens only (its own AR) | 0.543 | 0.549 |
| template (its own AR, list style) | 0.399 | 0.406 |
| main AR, template explanations (every sample / best of n, 205 targets) | 0.242 / 0.338 | |
| main AR, **Claude** (every sample / best of 3, 8 targets) | **−4.92 / −3.23** | |
| same 8 targets: template | 0.253 | |
| oracle: true context (cheating) | 1.000 | 1.000 |

| grounding | grounded fraction |
|---|---|
| template, 16 held-out explanations (offline flips, 3 per claim) | 0.48: lens claims 0.79, neuron claims 0.19, norm 0.44 |
| Claude's best of 3, 8 explanations (Claude's flips, 1 per claim) | 0.19 |

Claude does **not** beat the templates: its explanations score far *below the mean*. Reading them shows why. Claude
names the same top lens token the template does ("strongly predicts the next token "mar" (99.8%)"), but it writes
fluent prose around it. That prose is out of distribution for an AR bootstrapped on templates, and a linear map on
pooled residuals extrapolates wildly. The AR's sensitivity to text unlike its training is also why null-edit noise
floors failed (above).

Claude also adds context guesses the views cannot support ("likely completing 'requests', 'tests'", "the context is
programming"). These are exactly the ungrounded specifics of the critique. The flip audit marks most of them
ungrounded, but because Claude's FVE is so negative the relative threshold (0.1 · |FVE|) is large and it marks most
other claims ungrounded too. With a template-trained AR this comparison is uninformative about Claude. A fair one
needs an AR trained on verbalizer-style prose: refit on many Claude explanations (`fit`), mind the private-code risk,
or use a trained cross-model reader (`lens/nla_train.py`).

The neurons' low grounded rate fits what the views table says: the units at layers ≤ L are upstream computation, not
part of `a`, and the AR cannot use them. The lens beating the full template is a data effect. The template's extra
fields are noise to a 2k-sample ridge map, and the template catches up as data grows: on a 300-token model, template
FVE went from 0.04 with 132 training targets to 0.28 with 925.

## Caveats

- **Reconstruction is not faithfulness.** FVE says the text carries information the AR can decode, not that its
  claims are true. Use the grounding audit and the oracle bound, and compare against the lens-only baseline: an
  explanation that does no better than its own logit lens adds nothing measurable.
- **The AR is a bag-of-mentions reader.** It is linear, on mean-pooled residuals of the target model. It rewards naming
  the right tokens and is weak on structure, negation and numbers. A better AR (the MLP; more data; attention pooling)
  raises every number, Claude's included.
- **Distribution shift.** The AR is bootstrapped on templates, and Claude's prose is out of distribution for it. Refit
  on Claude's explanations (`fit`) when there are enough, and mind the private-code risk above.
- **Per-row FVE is harsh.** A row near the mean has a tiny denominator. `eval` also reports the pooled ratio.
- **Views can leak** (neurons, attention offsets; see the table above). The oracle shows how much an outright leak of
  the context would buy: everything.
- Best-of-n FVE is optimistically biased (the max of noisy scores). `eval` reports every sample's mean next to it.

## References

- Anthropic (2026), *Natural Language Autoencoders*: <https://transformer-circuits.pub/2026/nla/>
- *Train the Model, Not the Reader* (arXiv 2607.20379): co-adapted "private codes", high reconstruction with
  ungrounded claims, the flip audit.
- Open replications: <https://github.com/kitft/natural_language_autoencoders>,
  <https://github.com/kameshkanna/nla-train>.
- In this repo: [chat.md](chat.md) (the inspector, Ask Claude), [explanations.md](explanations.md) (unit
  explanations that can lose), [tuned_lens.md](tuned_lens.md), [neurons.md](neurons.md).
