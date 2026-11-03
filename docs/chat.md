# Chat harness

A browser chat client for the integer-only ternary transformer: the model the benchmark suite measures with
`examples/modelbench_int.tern` (any `load_imodel` .npz: a float-free trainer checkpoint, or a float model quantized
by `phase0.check_forward_int`), and for the attention models of `triadic/train_memory.py` (the transformer and the
hybrid with ternary keys and values and triadic FFNs: a run directory), which tern runs on the GPU.

```sh
uv run python -m chat --model data/int_train/model.npz        # then open http://127.0.0.1:8000
uv run python -m chat --model m.npz --backend ref --port 8001  # --tokenizer (default data/tokenizer.json), --host
uv run python -m chat --model runs/hybrid-d384-10m-chat-steps  # a train_memory.py run, in tern
uv run python -m chat --model runs/tern-web                     # a run trained in tern (examples/hybrid_train.tern)
```

The tokenizer defaults to the run's: a tern run's copy (`RUN/tokenizer.json`), a Python run's corpus (`args.json` /
`config.json` `"corpus"`, docs/web_data.md), else `data/tokenizer.json`
(with several `--model`s, the first one's: they share one tokenizer).

Give `--model` several times to serve several models: the client's dropdown chooses one (each is opened on first
use and kept; the conversation stays, so the same question can go to each model), and API requests can name one
(`"model"`). Its **Benchmarks** panel shows the chosen model's newest result of each evaluation: `phase0.stepwise eval`
and `phase0.babi eval` append theirs to the run's `evals.jsonl` (`chat/evals.py`), and modelbench lines in `--bench`
(default `runs/bench.jsonl`) count when their `--name` is the run's name.

```sh
uv run python -m chat --model runs/tern-grpo-babi --model runs/hybrid-d384-10m-babi-names --model runs/hybrid-d384-10m-chat-steps
```

**Chat** mode shows the conversation as a transcript (`User: ...` / `Assistant: ...`) and **Complete** mode continues
your text. A base model trained on TinyStories only continues the transcript as a story; to get answers, fine-tune it
on dialogue first ([below](#fine-tuning-for-chat)).

**Inspect** (the header's link, or **inspect** under a reply) opens the inspector, `/inspect`, in a new tab
([below](#inspector)): the model's architecture and weights, and its activations on a reply's conversation.
Claude Code can drive the models and the inspector through an MCP server, and answer questions in the inspector
([below](#claude-code)).

## Inspector

`/inspect` (`lens/static/inspect.html`, over `lens/inspector.py`) shows the model chosen in its dropdown:

- **Architecture**: the size (parameters, width, layers, heads, vocabulary, context), the parameters by part
  (embedding, attention, MLP / FFN, norms) and the forward pass top to bottom: the embedding, each layer's attention
  and FFN blocks with their tensors, the final norm and the (tied) head. Under each tensor its values: a ternary
  matrix's shares of -1 / 0 / +1, else a histogram (fixed-point gains and scales as their real values). Clicking a
  tensor shows its statistics and its weights as a heatmap (strided down to at most 256 x 256).
- **Activations**: choose a reply of the chat (or type text) and **Inspect**. The context is the reply's own tokens:
  the `done` event of `/api/generate` carries them (`context`), so the inspected ids are the ones the model saw and
  drew (a reply kept from before has none: its text is encoded again after the prompt). Shown:
  - the tokens, shaded by how unexpected each was to the model (-log p of the token given what came before);
  - a layers x positions heatmap of one measure: the residual stream's RMS, the RMS of what the attention and the FFN
    add to it, the share of active FFN units, and the *logit lens* (the final norm and head applied to the residual
    stream after each layer): its top token's probability, or the probability of the token that came next;
  - one layer's attention: every head's query x key probabilities, and what the selected position attends to (per
    head or their mean) over the text;
  - one position: the model's top predictions, the logit lens' top tokens after every layer, and the residual stream
    and the FFN's hidden units (the MLP's `SiLU(gate) * up`, the hybrid's triadic codes) as rows per layer;
  - **active features** at that position, for the dictionary chosen (below): the most active, each with its
    activation (as a share of its largest in training), its polarity when the dictionary's codes are signed, its top
    logit tokens and its explanation, and how many features are active at every position. Clicking one shades its
    activation over the tokens (blue +, red −) and opens its dashboard;
  - an **attribution graph** (**Trace this prediction**, for the top prediction or another of the top five): how the
    prediction flows from the token embeddings through the FFN transcoders' features (and their errors) to the logit,
    drawn with positions across and layers up; a node's size is its influence, an edge's width its attribution (blue
    excites, red inhibits); hovering shows a node's label and connections, clicking a feature opens its dashboard. Its
    replacement score (the influence through features rather than errors) and completeness are shown above it.
    Its source toggle picks **Neurons** (the default without transcoders: the model's own FFN neurons, no dictionary,
    green / pink by the sign of the activation, `by unit` merging a neuron's positions; `lens/neuron_graph.py`,
    [attribution.md](attribution.md#native-neuron-graphs)) or **Transcoder features**; clicking a neuron shows its
    activations over the prompt and the tokens its output promotes / suppresses.
- **Features**: the model's sparse dictionaries, one at a time: its metrics (FVU, L0, dead fraction, the loss
  increase with it spliced in, tokens trained), its features in pages (by id, density or largest activation; or open
  one by id), and a feature's dashboard (as SAEDashboard / Neuronpedia): density, largest and mean activation, the
  + / − split of a signed feature, its explanation (per polarity) and interpretability scores when the dictionary's
  metadata has them, the logits its output direction promotes and suppresses, and its top activating contexts with
  each token shaded by the activation.

Sparse dictionaries (`lens/dictionaries.py`) live in the model's directory under `dictionaries/`: `resid.L` an SAE on
the residual stream after layer L, `ffn.L` a transcoder of layer L's FFN (`<site>.npz` and its metadata `<site>.json`
with a dashboard per feature). Train them with `uv run python -m lens.dictionaries train ...`. The attribution graphs
(`lens/attribution.py`) need the `ffn.*` transcoders. Without dictionaries the inspector says how to train them and
works as before. A dictionary's activations on a trace are its encoder on the trace's own vectors: the residual stream
after layer L (`resid.L`) or the FFN's input, the residual stream after layer L's attention (`ffn.L`).
The transcoders of `sae/transcoder.py` (docs/transcoder.md) load too, on a hybrid: the site's label names their code
(`ffn.2 · transcoder (tc-sparse binary k8 n64)`); a tc-sparse transcoder's features are its x / y code units (`x3`,
`y5`; the search box takes those names), a tc-dense one has none (the panels say so), and the graph panel shows why
a tc-sparse / tc-dense transcoder cannot be traced (or, next to traceable ones, notes that its FFN is in the error
nodes). [dictionaries.md](dictionaries.md#transcoders-of-saetranscoderpy).

The activations come from the numpy reference of the model (`tern/intref.py` for the integer transformer,
`tern/intref_hybrid.py`'s training forward for the integer hybrid), which the tern programs match bit for bit, so
they are the served model's whatever the backend (`tests/test_chat.py`, `tests/test_hybrid_decode.py`: the traced
logits equal the decoders'). Attention runs of `triadic/train_memory.py` and runs trained in tern have no numpy
reference: the inspector shows their architecture and weights only. The server keeps the latest four traces; a
trace covers at most the model's context (the end of a longer one).

### Direct logit attribution

Under the position panel, **Direct logit attribution** (`lens/dla.py`) splits the selected position's logit of a
target token (a top prediction, by default the first, or the token that came next) into what each part of the model
wrote into the residual stream: the token embedding, each layer's attention (**▸** opens its heads) and each layer's
FFN, as diverging bars in layer order, with their sum and the actual logit; **logit − mean** splits the target's
logit minus the mean logit instead. The final residual stream is exactly the sum of those parts (integer adds; the
parts are the trace's differences). The head reads it through the final RMSNorm and an int8 quantization: with the
norm's per-position scale frozen at its actual value (1 / rms and the position's int8 unit) and the quantization
taken as identity in real units, the logit is linear in the residual stream, so each part gets the share
`E_target . (g * part) / rms`, and the shares add up to the linearized logit. The rest, actual − sum, is the
norm / quantization error, shown with its bound (each int8 entry is at most half a step off its linear value); on the
test models it is about 1% of the logits' spread (`tests/test_dla.py`).

Per head: the attention output of the H heads, side by side, goes through the sub-layer norm (the hybrid: none) and
an int8 quantization with one scale per position, then o_proj. With that scale frozen (the actual int8 values: their
rounding is per entry) o_proj's accumulator is a sum over the heads' column blocks, `sum_h W_o[:, h] q_h`, so each
head's share is exact up to o_proj's output rounding (half a Q16 step per entry, `heads_error`). Supported: the
integer transformer (attention per head, the MLP) and the integer hybrid (attention per head through its o
projection, the triadic FFN as one block).

A hybrid with a two-level head (`cfg.NG` groups, `tern/intref_head2.py`; e.g. 3^11 tokens in 243 groups) and
quantized queries (`qlevels.npy`) or YaRN tables (`rope.npy`): every lens tool runs `Trainer.forward`'s ops (q
quantized after RoPE with q's table), and what the lens reads as a token's logit is its exact two-level
log-probability log p(v) = log p(group) + log p(v | group) (`H2.logprobs`, the two-level loss's integers): the
predictions, the logit lens after every layer, interventions' log-probs and logit differences, the tuned lens'
readout. Direct logit attribution and the attribution graphs decompose the linear score s_v = gl_g(v) + l_v (the
group scorer's row plus E_v, both read from the final norm): log p(v) is s_v minus the two softmax normalizers, which
are not linear in the residual (the trace's `head` says which; `tests/test_lens_two_level.py`).
### Numerics

The **Numerics** card (Activations; `lens/numerics.py`) shows where the integer-only arithmetic loses information on
the inspected context. It re-runs the reference forward with every saturation and rounding instrumented (its logits
are the reference's bit for bit: `tests/test_numerics.py`) and draws a sites x positions heatmap of one measure:

- **saturation**, at every clip: the embedding, each norm's gain (int32), q / k / v / gate / up (int16 Q11; the
  hybrid's q / k / v and RoPE: +-(2^20 - 1), its code projections: +-(2^24 - 1)), RoPE, the attention output, o /
  down (int32), `SiLU(gate) * up`, the residual adds and the logits: the entries clipped, and the *headroom*
  log2(limit / max |value before the clip|) in bits (negative: clipped);
- **quantization**, at every absmax rounding (the int8 input of every linear and of the head, the hybrid's int8
  attention output and its codes on -CQ..CQ): the relative RMS error |v - q max / Q| / |v| of the rounded vector v
  (the gain-scaled norm input: the norm's 1/rms is one factor per vector), the crest factor max |v| / rms(v) (one
  huge entry leaves the rest few levels) and the share of nonzero entries that round to 0;
- **softmax underflow**: the share of the causal attention probabilities that are 0 in Q15 (keys not attended to at
  all), per layer and query;
- the hybrid's **K / V cache**: the relative error of the ternary (or level) keys and values against the projections
  and their share of zeros (the API also has the per-head scales and the levels' histogram).

The summary line names the clipped sites (in red), the least headroom, the worst quantization error and the softmax
underflow.
### Heads and outliers

The Activations tab's **Heads and outliers** card (`lens/sinks.py`, from the trace: no new forward) looks for two
things found in large models: *attention sinks* (Xiao et al. 2023, "Efficient Streaming Language Models with
Attention Sinks": heads that park their attention on the first token when they have nothing to read) and *massive
activations* (Sun et al. 2024, "Massive Activations in Large Language Models": a few residual dimensions, at a few
positions such as the first, far above the rest).

- A layers x heads grid, each cell shaded by the head's mean share of attention on position 0 over the query
  positions >= 1, with its shares on the previous token and on itself and its mean attention distance on hover. A head
  is a **sink** when its share on position 0 is above 0.5, else **previous-token** (marked `‹`) when its share on
  q - 1 is above 0.5, else **self** (`•`), else mixed (at q = 1 the previous token is position 0 and counts for both).
  Clicking a cell shows that layer and head in the attention view.
- Per layer, the residual stream after the layer: its top dimensions by largest |value| over the positions, as a
  multiple of the median |value| of the whole stream (log-scaled bars, >= 100x in the warm colour), with the
  positions that carry them (at least half the dimension's largest); and position 0's residual norm over the median
  of the others'. Clicking a dimension selects its layer and first position.
The same per-head statistics over a whole corpus sample, plus rule detectors (offset, same token, induction,
delimiter token sets), positional-vs-content fits and a classification of every head for decompilation, come from
the command-line [head survey](head_survey.md) (`uv run python -m lens.head_survey --model CKPT --data DIR`).
### Tuned lens

The logit lens reads an early layer through the final norm and head as if the remaining layers were not there, which
for early layers is often far from the model's own prediction. The *tuned lens* (`lens/tuned_lens.py`,
[tuned_lens.md](tuned_lens.md)) first maps the residual through a per-layer affine translator trained to make that
reading match the model's final distribution. Train one per model (it is saved next to it as `tuned_lens.npz`):

```sh
uv run python -m lens.tuned_lens train --model m.npz --text story.txt --windows 64 --len 128 --steps 300
```

When the inspected model has one, the heatmap card's **Logit lens / Tuned lens** switch chooses which lens the lens
measures (confidence, the actual next token) and the position's lens table read, and the **Tuned lens** card shows the
held-out KL per layer of both lenses. Without one, the switch is disabled and the card shows the command.

<!-- nlatrain -->
### Trained natural language autoencoders

`lens/nla_train.py` ([nla_train.md](nla_train.md)) trains a cross-model NLA for one layer of the model: a reader LLM
(Qwen2.5-0.5B-Instruct by default, with mlx-lm) that verbalizes the residual after the layer through a learned
soft-token adapter (the AV), and the same reader reading the text back to the activation (the AR). It is warm-started
on NLA-lite's explanations, then GRPO on the AV with the AR's FVE as the reward. When the model has trained weights
(`<model dir>/nla/trained/`), `POST /api/nla/trained_explain {"trace", "pos", "layer", "n"}` returns
`{"explanations": [{"text", "fve"}]}` for a traced position.
<!-- nlatrain end -->

<!-- neurons -->
### Neurons

The **Neurons** tab and the Activations tab's **Active neurons** card (`lens/neurons.py`, [neurons.md](neurons.md))
show the model's own units before any dictionary decomposes them: `mlp.L`, the integer transformer's SwiGLU hidden
units h = SiLU(gate) · up, and `codes.L`, the hybrid's signed triadic code units x0.., y0... Each unit has a + pole and
a − pole (Cammarata 2026, "Neural Networks Are Already Clean", Goodfire). Each pole shows its top contexts (diverging
shading, up to 48 tokens before the max), its logit effects on the direct path, a raw-shape histogram with the cliff
marked (detector or dial), and its firing rate. A SwiGLU unit also has a sign-regime bar (gate+/− × up+/−) and a toggle
that hides the gate− up− double-negative **echo**. Units whose top + list is mostly echo are flagged and can be sorted
first. Active neurons lists the strongest unit poles at the selected position, live from the trace (no build), with the
regime of each. Clicking one shades its activation over the text and opens its page. Build the dashboards with:

```sh
uv run python -m lens.neurons build --model m.npz --text story.txt --windows 64 --len 128
```

Endpoints: `GET /api/neurons?model=`, `/api/neurons/units?model&site&offset&limit&sort=max|rate|echo|cliff|id`,
`/api/neurons/unit?model&site&unit`, `/api/inspect/neurons?trace&site&pos[&unit]`. MCP tools: `neurons`,
`neuron_units`, `neuron`, `trace_neurons`.
<!-- /neurons -->
<!-- nla -->
### Explain this activation (NLA)

The Activations tab's **Explain this activation (NLA)** card (`lens/nla.py`, [nla.md](nla.md)) is NLA-lite, after
Anthropic's Natural Language Autoencoders (2026). A verbalizer writes n explanations of the residual stream after a
layer at the selected position. With `--claude` the verbalizer is Claude, else a template. It sees only views of the
vector, never the context text: the lens, neuron poles, dictionary features and the norm.

A reconstructor trained on the model's own reading of explanations rebuilds the vector from each text. The card shows:

- the best explanation;
- its FVE (the fraction of variance explained) against the baselines: mean, logit lens only, template, and the true
  context, which is cheating;
- a flip audit of its claims: a claim whose minimal flip does not lower the FVE is ungrounded.

Set it up per model and layer:

```sh
uv run python -m lens.nla bootstrap --model m.npz --layer 1 --text story.txt   # stats, templates, the AR, eval
uv run python -m lens.nla verbalize --model m.npz --layer 1 --text story.txt --n 3 --count 8   # with Claude
```

Endpoints: `POST /api/nla/explain {trace, pos, layer, n}` and `GET /api/nla?model&layer`. MCP tools: `nla_explain`
and `nla_status`. Files: `<model dir>/nla/` (`explanations.jsonl` and the rest of the CONTRACT in nla.md).
<!-- nla end -->
## Claude Code

Claude Code can use the chat server's models and inspector, and the inspector can ask Claude Code.

**MCP server.** `lens/mcp_server.py` is an MCP server (stdio, JSON-RPC 2.0, no `mcp` package) over the chat server's
HTTP API, so it shares the server's open models and cached traces with the browser: a trace id from the inspector
works in Claude, and the other way round. Its port to tern, `lens/tern/mcp_server.tern` (on `read_line` and
`tern/std/http.tern`), answers every request as it does (`tests/test_mcp_tern.py`: the same JSON-RPC sequence to both,
interpreted and compiled). The repo's `.mcp.json` registers the tern server as `ternary-inspector` through
`scripts/mcp_tern.sh`, which rebuilds `build/mcp_server` when its sources change (~5 s) and runs it (it starts in
~10 ms, the Python server in ~250 ms), so `claude` started in this repo has its tools while a chat server runs (on
port 8000; else `--url` / `$TERNCHAT_URL`):

```sh
uv run python -m chat --model data/int_train/model.npz &        # the chat server
claude                                                         # /mcp lists ternary-inspector
bash scripts/mcp_tern.sh --url http://127.0.0.1:8001           # by hand, for another client (the tern server)
uv run python -m lens.mcp_server --url http://127.0.0.1:8001   # the Python server: the same tools and answers
```

| tool | endpoint | returns |
|---|---|---|
| `list_models` | `GET /api/info` | the models and the default |
| `model_info(model)` | `GET /api/info?model=` | size, backend, tokenizer, defaults, evaluations |
| `generate(model, messages \| prompt, mode, system, params)` | `POST /api/generate` (SSE) | the text, stop reason, token counts, seed, `context` ids |
| `tokenize(text)` | `POST /api/tokenize` | ids and pieces |
| `architecture(model)` | `GET /api/arch` | blocks and tensors with their statistics (no histograms) |
| `tensor_weights(model, name, size)` | `GET /api/weights` | shape, statistics, a block-mean matrix of at most size x size (nested lists) |
| `inspect(model, text \| ids \| messages)` | `POST /api/inspect` | the trace id; per position the token, surprisal, top-3 next tokens; per layer the metrics' means; the logit lens' top token per layer at the last position |
| `attention(trace, layer, query_pos, top_k)` | `GET /api/inspect/attn` | per head the top-k attended positions (tokens, weights) and entropy |
| `position(trace, pos)` | `GET /api/inspect/pos` | the logit lens' top 5 per layer, residual and FFN norms per layer |

The tools are one table (`TOOLS` in `lens/mcp_server.py`: name, description, input schema, HTTP method and path, how
the arguments map, the formatter); a new endpoint is one row. Rows marked `requires` (direct logit attribution,
numerics, sinks, patching, tuned lens, dictionaries, attribution graphs) are listed only when the server has their
endpoint: `tools/list` probes each once and hides it when the server answers 404. Results are compact JSON (no
base64 arrays); one larger than 24k characters is trimmed (lists cut) with a `_note`.

<!-- explain -->
**Explanation tests.** The tools `explain_scan`, `explain_score`, `explain_test`, `explain_bundles` and
`explain_notes` (`lens/explain.py`, [explanations.md](explanations.md)) test an explanation of one unit (`mlp.L.U`,
`codes.L.xI`, `dict:SITE:F`, pole `+` / `-`) by the protocol of Cammarata 2026, "Neural Networks Are Already Clean":
positives, near misses and distant controls written before scoring, a blind maximum written from the explanation
alone, each scored as a share of the unit's corpus maximum ("strong": at least 30%), a verdict (the positives must beat
the near misses), bundles of upstream units to ablate, and notes stored in `<model dir>/explanations.jsonl`. The MCP
server also has a prompt, `audit_neuron` (`prompts/list`, `prompts/get`; in `claude`:
`/mcp__ternary-inspector__audit_neuron`), that walks an agent through it. The reference corpus is the model's scan file
or the server's `--text FILE` / `--corpus NAME` windows. With `--claude` the inspector's position card has **Audit
this unit**, which opens Ask Claude with "Audit mlp.L.U+ using the explanation protocol".
<!-- explain end -->

**Ask Claude.** With `--claude` the inspector's header has **Ask Claude** (and the chat's header **Claude**, which
opens the inspector on the latest reply): a panel where you ask about what you are looking at ("why does layer 1
predict ' the' here?"). The selection (model, trace, layer, position and its token, head, tensor) goes with each
question; the answer streams in with its tool calls (click one to see its arguments and result); later questions
continue the conversation (**New** starts another), and **Stop** ends a run. "layer L, position P" in an answer is a
link that selects that cell.

```sh
uv run python -m chat --model data/int_train/model.npz --claude   # --claude-timeout 300, --claude-model sonnet
```

The server runs Claude Code headless (`chat/claude.py`; the `claude` CLI must be installed and logged in):

```sh
claude -p "<the selection and the question>" --output-format stream-json --verbose --include-partial-messages \
  --mcp-config <a generated config: python -m lens.mcp_server --url <this server>> --strict-mcp-config \
  --tools "" --allowedTools "mcp__ternary-inspector__*" \
  --disallowedTools Bash,Edit,Write,NotebookEdit,WebFetch,WebSearch --permission-mode dontAsk \
  --append-system-prompt "<what the inspector is>" [--resume <session id>]
```

It is off by default because it spends your Claude usage and runs a process on your machine for whoever can reach
the server, which has no authentication: the server listens on 127.0.0.1 only (keep it so with `--claude`), and
Claude gets nothing but the inspector's read-only tools: no built-in tools (`--tools ""`, and the shell, file and web
tools denied by name too), only the generated MCP config (`--strict-mcp-config`), and anything not allowed is refused
rather than asked (`dontAsk`). The browser's text is one argv element (no shell); a session id to resume must be a
UUID. One run at a time (another gets 409), a timeout, and a client that disconnects (or **Stop**) kills the run's
process group. Runs work in a temporary directory, which `--resume` needs to find the session.
### Interventions

The **Interventions** tab (`lens/patching.py`) asks causal questions of the integer model, on a hookable copy of the
same numpy reference (`tests/test_patching.py`: with no edit its logits are the reference's bit for bit, the
transformer's and the hybrid's). Its sites, per layer: the attention output per head (the transformer's before its
sub-layer norm and `o_proj`, the hybrid's before its int8 quantization and `o`), what the attention adds to the
residual, the residual after that add, what the FFN adds, the residual after the layer; and the embedding. Every
intervention stays in the integers: a site's values are Q16 integers, zero is 0, a patch copies the other run's
integers, a mean over positions is rounded back to Q16 (half up); everything downstream is the reference's integer
arithmetic.

- **Ablation**: zero (or replace by its mean over the context's positions) one head, the attention block or the FFN
  block of a layer, at every position or at the selected one, in the Activations tab's context (its selected layer,
  head and position are the defaults). Shown: the target token's log-probability at the selected position before and
  after (the target: the token that came next, or the model's top-1 at the last position), its rank, the KL
  divergence, the top-5 before and after, and the change in log p of every token of the context. Each head square on
  the Activations tab has an **ablate** button for the same at a glance.
- **Activation patching** (Meng et al. 2022; Heimersheim & Nanda 2024): a clean and a corrupted text of the same
  number of tokens (counted live). The clean run's activation at one site and one position is written into the
  corrupted run; the metric is the normalized logit difference at the last position, (LD patched - LD corrupted) /
  (LD clean - LD corrupted) with LD = logit(answer) - logit(wrong): 1 restores the clean answer, 0 does nothing.
  Answer and wrong default to the clean run's top-1 and the corrupted run's top-1 (its best other token if they
  agree); type a token or `#id`, or click one of the runs' top tokens. Heatmaps (blue +1, red -1): the residual
  stream (the embedding, then after each layer) x position, the attention's and the FFN's outputs x position, and
  layer x head (one head's output patched at every position). Patching the residual after the last layer at the last
  position gives 1 exactly, at earlier positions 0. A sweep runs each patched forward from the patched layer (the
  corrupted run's residual before it is reused) with the positions of a layer batched; it takes at most 64 tokens.
- **Patchscope** (a Patchscopes-lite, Ghandeharioun et al. 2024): the residual after a layer (or the embedding) at
  the selected position is written into a target prompt at its placeholder `{x}` (default the identity prompt
  `cat -> cat; 1135 -> 1135; hello -> hello; {x} ->`), after a chosen layer (default the same), and the model decodes
  a few tokens greedily with the injected residual in place; the same prompt's continuation without it is shown too.
<!-- weak -->
- **Weak activations** (`lens/weak.py`, docs/neuron_development.md; Cammarata 2026): zero the weakest p% of the FFN's
  hidden units' activations (of each layer's |activations|, or below p% of each unit's max over the context) at one
  layer or all at once, against the control of removing the strongest activations of the same mass. A chart of the
  context's next-token loss (or accuracy, or KL from the unablated model) against p for both, and at one p the
  flips: the positions whose top-1 changes, old and new token, the base top-2 margin and a near-tie mark (below
  1 nat by default). The text box takes its own text; empty, the Activations tab's context.
<!-- /weak -->
<!-- develop -->

### Steering

The client's Settings has a **Steering** panel. It adds Modulo-style steering vectors (directions of the residual
stream, strength as a % of its norm, decaying each reply) to the model's activations while it generates. The model
can also steer itself through tool calls. `docs/steering.md` has the vectors, the controller and the API
(`/api/steer`, `/api/generate`'s `steer`).

### Over training

The **Over training** card of the Activations tab (`lens/develop.py`, docs/neuron_development.md) follows one FFN unit
(the selected layer's strongest at the selected position, or any: an index, or `x3` / `y5` for the hybrid's code
units) across the checkpoints of the model's run: an integer hybrid checkpoint's sibling `RUN/step_NNNNN`
directories, or the `.npz` files of the same shape next to an integer model. It shows the facets of the unit's top
contexts as bands per step (their share of the top-k), the activation range, the firing rate and the drift from the
step before (top-k overlap, correlation) as lines, and each step's top contexts; a + / − pole switch; **Find
broadening** ranks the layer's units by the growth of their facet-share entropy from the first checkpoint to the last.
It uses the window set last built with `uv run python -m lens.develop build --run RUN --text FILE` (cached in
`RUN/develop/`), else the inspected context as one window. A model with one checkpoint gets a hint on how to serve
one of a run.
<!-- /develop -->

## Pieces

| file | role |
|---|---|
| `examples/chat_int.tern` | generation in tern with the integer model: reads prompt token ids, samples, prints a line per token |
| `examples/chat_attn.tern` | the same for a `train_memory.py` attention run (its export) or a run trained in tern, on the GPU; `--text` for a text prompt from the command line |
| `examples/chat_gen.tern` | the two programs' options, sampler and generation loop (the protocol in its header) |
| `examples/int_decode.tern` | the decoder with a KV cache as a module (`D.new`, `D.step`, `D.reset`); `modelbench_int.tern` uses it too |
| `examples/attn_model.tern` | the attention models' GPU forward with a KV cache (`A.load`, `A.forward`, `A.step`) |
| `chat/engine.py` | backends (below) and `TextStream`: token ids to text deltas, holding back split UTF-8 characters and stop strings |
| `chat/sampling.py` | the tern sampler in Python, for the reference backend |
| `ternary/tokens.py` | the tokenizer, chat / complete prompts, dropping the oldest turns to fit the context |
| `chat/server.py` | HTTP server: the client, `/api/*`, a minimal OpenAI-style `/v1/chat/completions` |
| `chat/static/index.html` | the client: one file, no dependencies; settings and the conversation are kept in the browser |
| `lens/inspector.py` | architecture, weights and activation traces of a backend's model (from the numpy references) |
| `lens/numerics.py` | the inspector's integer numerics: saturation headroom, quantization loss, softmax underflow, K / V quantization |
| `lens/static/inspect.html` | the inspector (`/inspect`): one file, no dependencies |

Backends (`--backend`):

- `compiled`: `examples/chat_int.tern` built into `build/chat_int` (rebuilt when its sources change; ARM64 macOS).
  One process per reply. Its stdout is a pseudo-terminal, so tokens arrive as they are printed. For a run directory
  (`--model runs/hybrid-d384-10m`: a `triadic/train_memory.py` attention run, its `args.json` and
  `model.safetensors`): `examples/chat_attn.tern` built into `build/chat_attn`, on the run exported once into
  `build/chat_attn_models/` (`triadic/export_attn.py`; a new export when the weights file changes). The prompt goes
  through `examples/attn_model.tern`'s GPU kernels at once, then one token at a time against the KV cache
  (`TERN_DEVICE=auto`: each forward pass's launches share command buffers). The context is the run's `seq_len`.
  A run of `examples/hybrid_train.tern` (`cfg.npy` and the flat parameters, no `args.json`) needs no export:
  `attn_model.tern`'s `load_run` reads `RUN/params.npy` (or the latest checkpoint, `RUN/resume/params.npy`) as
  views of the flat tensor; the context is the training window `T`. Its logits give the trainer's loss to float32
  rounding (`tests/test_tern_train.py`; on a FineWeb-Edu run, 6.217409048 vs 6.217409153 on a 256-token window).
- `interp`: the same program in the interpreter. Slow on a real vocabulary (it loops over 8192 logits per token, and
  for a run directory simulates the GPU kernels), but it runs anywhere.
- `ref`: the integer reference in numpy (`tern/intref.py` `Decoder`) with `chat/sampling.py`. It needs no compiler.
- `mlx`: a run directory in MLX, the reference for `chat_attn.tern`, with the same sampler. No KV cache: each token
  re-runs the context (at most the run's `seq_len`).
- `auto` (default): `compiled` on ARM64 macOS, else `ref` (`mlx` for a directory; a tern run has no MLX model).

For a run, `chat_attn.tern` and `mlx` both round the float32 logits to 1/65536 for the sampler; their logits agree to
1e-4 (`tests/test_attn_model.py`), so they draw the same tokens for the same seed unless a draw lands within that of
a boundary. `tests/test_chat.py` checks every sampler setting on a small random hybrid; on
`runs/hybrid-d384-10m-chat-steps`, 3 prompts x (greedy, temp 0.8 / top-k 40 / top-p 0.95 / penalty 0.3) x 120 tokens
were the same 720 tokens. Decoding speed there (200 tokens, a shared machine, so noisy): tern about 150 tokens/s
(6 ms per token, the GPU forward: greedy is no faster), MLX re-running the context 300-360 tokens/s. One token at a
time leaves most of the GPU idle in `attn_model.tern`'s kernels (tiles of 32 rows for one row; the triadic FFN's
3136-long sums in one pass over 6 threadgroups); that is where tern's decoding would get faster.

**The integer hybrid**: `--model RUN/step_NNNNN` (a checkpoint directory of `examples/hybrid_int_train.tern`, with
`RUN/cfg.npy`) opens the hybrid instead: `compiled` / `interp` run `examples/hybrid_int_gen.tern` (built into
`build/hybrid_int_gen`), `ref` its spec `tern/intref_hybrid_decode.py`. Its sampler is integer (temperature in Q16,
top-k; top-p and the penalty are not used) and draws from the trainer's counter-based PRNG, so the backends give the
same reply for a seed (docs/integer_hybrid.md "Decoding").

The hybrid's `compiled` / `interp` backends keep one decoder per model running between replies, with the
conversation's K / V cache ([below](#long-conversations)). The other backends start a fresh process (`compiled`,
`interp`) or decoder (`ref`) per reply and feed the whole prompt again. One reply is generated at a time.

### Long conversations

The integer hybrid's decoder is persistent: `chat/engine.py` `HybridServer` runs `hybrid_int_gen serve=1` once per
model. The model and its K / V cache stay in memory (on the GPU by default), and a turn costs only its new tokens.

- **Per turn:** the engine keeps a copy of the ids the cache holds. It sends the tokens after the longest common
  prefix of those ids and the new prompt (`gen keep=K ids=...`, the protocol in `examples/hybrid_int_gen.tern`
  "serve=1"). The decoder truncates its cache to K positions. The cache is append-only, so truncating only sets the
  position. It then feeds the new tokens and streams the reply, which joins the cache. So the next turn feeds
  little more than the user's message. The rendered reply is the generated text re-tokenized, which can differ
  from the generated ids, so the next turn feeds from the first token that differs.
- **Edit and regenerate:** a regenerated reply feeds only the prompt's last token again. An edited earlier turn rolls
  the cache back to where the edit starts.
- **Stopping:** a reply that a stop string ends early (the server closes the generator) is cancelled through a file
  the decoder checks before each token. The engine reads the reply to its end, so the cache and its copy stay in
  step.
- **Same tokens:** every turn gives the tokens one run on its whole prompt gives, greedy and sampled with the same
  seed, on CPU and GPU, after a rollback, a cancel or a reload from disk. The sampler's counter is the position.
  Tested in `tests/test_hybrid_decode.py`: `test_chat_kv_server`, `test_chat_kv_server_disk`,
  `test_chat_kv_server_steer`.
- **Steering** shares the cache. A steered turn (`lens/steer.py`, from the prompt's last token) reuses the cache up
  to the steering's start, and so does an unsteered turn after it.
- `TERN_HYBRID_SERVE=0` restores one process per reply. The block decoders (`diffusion=1`, `spec=1`, `remask=` in
  `TERN_HYBRID_ARGS`) always run that way.

**Disk** (`TERN_HYBRID_KVCACHE=DIR`): saved caches are for a restarted server and for switching between
conversations, not for every turn.

- **When it saves:** before a turn that would discard at least `TERN_HYBRID_KVCACHE_MIN` cached positions (default
  4096), that is, another conversation or an early edit, and when the backend closes (at the chat server's exit).
  The decoder runs in its own session, so a Ctrl-C reaches the server, which saves first. `TERN_HYBRID_KVCACHE_SAVE=reply`
  also saves after every reply.
- **What it saves:** the cache after the reply. A save replaces the saves whose ids it extends, so a conversation
  keeps one file. Past `TERN_HYBRID_KVCACHE_MAX_GB` (default 16), the least recently used saves are deleted.
- **When it loads:** when a save covers at least `TERN_HYBRID_KVCACHE_MIN` more of the prompt than memory does.

**Context overflow:** a conversation longer than the context is cut in blocks. `chat/server.py` passes
`build_prompt(..., block=max_len // 4)` for this backend. The cut points are the first user turn after every ≥ block
tokens, and they depend only on the turns before them. The system text and the turns from the first cut point that
fits are kept. The prompt's start then stays the same for about a quarter of the context's worth of new turns; the
other backends drop one turn at a time. With RoPE, a cut changes the position of every kept token, so each cut
prefills the whole kept prompt once. Blocks make that rare: at 256K, about once per 64K tokens of conversation.

Measured (`scripts/research/chat_kv_server_bench.py`; runs/next6-l8 step_03973, GPU, `pbits=auto`, a book excerpt
then short questions, 64-token replies, M4 Pro):

| context | turn | one process per turn | persistent decoder |
|---|---|---|---|
| 32K (29K-token prompt) | first | 9.4 s | 9.4 s |
| 32K | each later turn | 9.4–9.9 s (load 1.3 s, prefill 7.7 s); with `TERN_HYBRID_KVCACHE`: 2.5 s and a new 290 MB file per turn | 0.45 s (9–61 tokens fed, first token after 0.05 s) |
| 128K (128K-token prompt) | first | | 128 s (prefill 125 s) |
| 128K | each later turn | ~128 s (not run: the first turn's prefill again) | 1.2 s (first token after 0.17 s, then ~16 ms per token) |

The decoder is one process with one cache, so a server keeps one conversation in memory at a time. Switching
conversations costs a save and, without a disk cache, a full prefill.

## Fine-tuning for chat

`phase0/finetune_chat.py` fine-tunes a `phase0.train` run (BitNet or latent-free; the run's own optimizer, cosine
schedule, lr / 3 by default) on conversations, and writes a new run with `model_int.npz` for the harness:

```sh
uv run --with pyarrow python -m phase0.chat_data everyday smoltalk --max 50000   # -> data/chat/*.jsonl
uv run python -m phase0.finetune_chat --checkpoint runs/ternary-bitnet \
    --data data/chat/everyday.train_sft.jsonl data/chat/smoltalk.train.jsonl --steps 3000
uv run python -m chat --model runs/ternary-bitnet-chat/model_int.npz
```

- **Format**: `ternary/tokens.py` `render` builds both the training rows and the harness's prompts, segment by segment, so
  the two are the same tokens. The loss covers each assistant reply and what ends it: the `User:` that hands the turn
  back (the harness stops there) or `<|endoftext|>` after the last reply. The prompt, system text and user turns get no
  loss.
- **Mix**: the dialogue files; story requests made from `data/train.bin` (`--story-requests 0.2`: "Tell me a story
  about Lily." → a training story); plain story windows with the loss on every token (`--replay 0.1` of the rows) so
  the model keeps its stories.
- **Data**: `phase0/chat_data.py` turns any Hub dataset with a `messages` (role / content) or `conversations`
  (ShareGPT) column into JSONL. Presets: `everyday` (HuggingFaceTB/everyday-conversations-llama3.1-2k, 2.2k short
  chats) and `smoltalk` (HuggingFaceTB/smol-smoltalk, about 460k chats, used for SmolLM2-360M). Conversations longer
  than `--seq-len` are cut. A row is dropped when no reply token fits.
- **Weights**: `--data a.jsonl:0.6 b.jsonl:0.4` draws the conversations of each file in that proportion (default 1
  each); each file gives up to `--val` held-out conversations.
- Progress prints the masked validation loss and greedy replies to a few fixed questions every `--eval-every` steps.
- **train_memory.py runs**: `--checkpoint runs/hybrid-d384-10m` (a directory with `args.json`) fine-tunes the MLX
  model with its AdamW (lr / 3, `--seq-len` at most the run's) and writes `runs/<run>-chat/` (`model.safetensors`,
  `args.json`), which the harness serves (in tern, or with `--backend mlx`).

### Fine-tuning in tern

The hybrid of a train_memory.py run (attention with ternary K / V + triadic FFNs) fine-tunes in tern with the same
loss, optimizer and schedule (`examples/hybrid_train.tern sft`; triadic/README.md section 52). `finetune_chat.py
--dump-batches DIR` writes the start (`cfg.npy`, `params.npy`: the run's weights in tern's flat layout, `hp.npy`: lr,
warmup, steps) and every step's batch (`batches/{x,y,w}_NNNNN.npy`: tokens, targets, loss weights of the padded rows),
so both trainers see the same data; `--dump-only` writes them without training in MLX (the rows depend only on
`--seed`):

```sh
uv run python -m phase0.finetune_chat --checkpoint runs/hybrid-d384-10m \
    --data data/chat/stepwise.jsonl:0.6 data/chat/everyday.train_sft.jsonl:0.4 --steps 3000 \
    --dump-batches runs/tern-sft-d384 --dump-only                   # ~80 kB per step at 16 x 256
uv run python -m tern.compiler examples/hybrid_train.tern
./examples/hybrid_train sft runs/tern-sft-d384 runs/tern-sft-d384/tern every=500   # OUT/params.npy, losses.npy
uv run python -m triadic.hybrid_ref export runs/tern-sft-d384/tern/params.npy runs/tern-sft-d384 \
    runs/hybrid-d384-10m runs/tern-sft-d384-chat                                       # model.safetensors, args.json
uv run python -m chat --model runs/tern-sft-d384-chat
```

Without `--dump-only` MLX trains too and also writes its per-step losses (`DIR/mlx_losses.npy`) and step times
(`mlx_ns.npy`). Over 40 steps of the mix above tern's losses follow MLX's within MLX's own compiled-vs-uncompiled
noise (at most 7.5e-3, step 1 to 5e-8); tern runs at about half MLX's speed (19k vs 39k tokens/s at d384). The
weights are general (`forward_w`: any real per-token weights, the normalizer given by the caller), so the same
trainer can take advantages for policy-gradient fine-tuning. Not in tern yet: the validation loss and sample replies
(evaluate the exported run with the MLX tools).

### Step-by-step answers

`phase0/stepwise.py` generates small word problems in TinyStories words whose replies show their work and end with
"So <answer>": addition, subtraction, two steps, multiplication, two-hop facts among distractors (the bridge written
first, as `triadic/reason.py --cot`), comparisons, time. `--direct` writes the same problems with the answer alone,
the ablation. `eval` gives the greedy final-answer accuracy per family on fresh problems:

```sh
uv run python -m phase0.stepwise gen --n 30000 --out data/chat/stepwise.jsonl
uv run python -m phase0.finetune_chat --checkpoint runs/hybrid-d384-10m \
    --data data/chat/stepwise.jsonl:0.6 data/chat/everyday.train_sft.jsonl:0.4 --steps 3000 --name hybrid-d384-10m-chat-steps
uv run python -m phase0.stepwise eval runs/hybrid-d384-10m-chat-steps --n 40
```

`hybrid-d384-10m` (attention + triadic FFNs, 10.5M params, 10M TinyStories tokens), 3000 steps of 16 x 256 tokens
(about 4 minutes), stepwise 0.6 / everyday 0.4 / story requests 0.2 / replay 0.1; greedy accuracy on 40 fresh problems
per family:

| family | base | direct answers | step by step |
|---|---:|---:|---:|
| add | 0 | 0.25 | 0.65 |
| sub | 0 | 0.05 | 0.475 |
| two_step | 0 | 0.15 | 0.40 |
| times | 0 | 0.85 | 1.00 |
| hop | 0 | 0.55 | 0.60 |
| compare | 0.10 | 0.475 | 0.70 |
| time | 0 | 0.725 | 1.00 |
| mean | 0.014 | 0.436 | 0.689 |

Writing the steps helps most where there is something to compute (arithmetic). Two-hop questions stay near chance
(0.5: the distractor chain's answer) either way; the step-by-step model writes a bridge, often the wrong one. Small
talk got worse: at this size the dialogue share doesn't teach turn-taking in 3000 steps.

### bAbI with new names

`phase0/babi.py` turns bAbI's 20 tasks (the original release with supporting facts:
`s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz` into `data/babi/`) into the same step-by-step format
(its supporting facts, then "So the answer is X."), with each story's names replaced from a pool of ~360 names and
made-up ones; ~15% of the names (Brandon among them) are held out of training. bAbI itself has 24 names, so a model
tuned on them writes those names instead of copying the question's.

`hybrid-d384-10m`, 6000 steps (babi 0.6 / everyday 0.4), greedy accuracy on 50 test questions per task (1000 per
cell; standard error of a mean about 0.016):

| fine-tuned on | test with bAbI's names | test with held-out names |
|---|---:|---:|
| bAbI's names | 0.541 | 0.412 |
| new names | 0.502 | 0.483 |

With bAbI's names the model loses 13 points on new names and writes "Sandra" where the story says "Enzo"; with the
pool it loses 2. (Both rows were trained and scored with the task-5 bug below, fixed since: "RL on bAbI". With the fix,
`hybrid-d384-10m-babi-names-v2` scores 0.477 / 0.512 here, strict 0.472 / 0.507.) Accuracy is low overall at this size and training (the run sees under a third of the data once).

What to expect: the model learns to take turns, answer briefly and stop. Its knowledge is what pretraining taught it:
from TinyStories, a children's vocabulary and no world facts, so general questions get simple, often wrong answers.
Facts need a model pretrained on broader text: `phase0.train --corpus fineweb-edu` (docs/web_data.md). A run on
another corpus fine-tunes with that corpus's tokenizer and replay text, and without story requests. The integer trainer's checkpoints (`examples/train_int_tensor.tern`) can't be fine-tuned
this way yet. That needs a loss mask in the integer trainer (the float hybrid trainer has one: "Fine-tuning in tern").

### RL on bAbI (GRPO-style, in tern)

`examples/grpo.tern` trains the hybrid with verifiable rewards in **one tern process**: it samples replies with the
parameters it updates, scores them, and takes the policy-gradient step on the GPU. Python (`phase0/babi_rl.py`) only
prepares the input: the run's weights in the trainer's flat layout, bAbI *train* questions renamed with the training
name pool (tasks drawn uniformly), each question's target bytes and each token's bytes.

```sh
uv run python -m phase0.babi_rl prep runs/tern-grpo-prep --run runs/hybrid-d384-10m-babi-names --questions 40000
uv run python -m tern.compiler examples/grpo.tern -o build/grpo
perl -e 'alarm 2700; exec @ARGV' build/grpo grpo runs/tern-grpo-prep runs/tern-grpo-babi minutes=42 lr=0.00002 every=200
uv run python -m phase0.babi_rl export runs/tern-grpo-babi/params.npy runs/tern-grpo-prep runs/tern-grpo-babi
uv run python -m phase0.babi eval runs/tern-grpo-babi --n 50 --names heldout     # and --names orig
uv run python -m phase0.babi_rl samples runs/tern-grpo-prep runs/tern-grpo-babi  # replies as text
```

- **Iteration**: 16 questions × 8 replies, sampled at temperature 1 over the whole vocabulary (max 80 tokens,
  ending at `<|endoftext|>`). **Reward** 1 iff the reply ends with exactly "So the answer is <answer>." (case and
  whitespace normalized; `phase0.babi.check_strict`, computed in tern on the reply's bytes). The older `check`
  only asks for the answer's words in the last sentence, which listing every room would pass. **Advantage** =
  reward − the group's mean, *not* divided by the group's std; groups with equal rewards are skipped.
- **Step**: plain REINFORCE with the group baseline, on-policy (one gradient step per sampled batch, no ratio,
  clipping or KL term): the gradient of (1 / R) Σ_replies A Σ_{reply tokens} −log p, with R the reply tokens
  (`<|endoftext|>` included) of all non-degenerate groups of the iteration (a token-level mean, not GRPO's per-sequence
  mean). This is `hybrid_model.tern`'s weighted loss with weight A on reply tokens and 0 on the prompt, accumulated
  over chunks of 16 rows. Then finetune_chat's AdamW (0.9 / 0.95, bias correction, weight decay 0, clip 1.0),
  lr 2e-5 after 5 warm-up iterations.
- **Sampling with the trained weights**: `attn_model.tern` runs on *views* of the trainer's flat parameter vector, so
  there is no copy between update and sampling. Each prompt is prefilled once and forked into 8 KV-cache slots, and
  all 128 replies decode together, one forward pass per token step (`attn_model step_slots`). Reply j draws from its
  own seed, so it is the reply chat_attn.tern or the MLX backend gives with `--seed` j (tests/test_grpo.py).
  An iteration takes ~1.4 s sampling + ~0.55 s training (d384); decoding the replies one at a time took 22 s.

Run `runs/tern-grpo-babi` from `hybrid-d384-10m-babi-names` (lr 2e-5; a 6-minute run at lr 1e-5 and one at 3e-5
gave similar training rewards). It ran 912 iterations (~14,600 questions, 117k replies) in 30 minutes, then the
harness's background-task limit killed it. The evaluated parameters are the iteration-800 save. Training reward
over windows of 100 iterations:

| iterations | 0-99 | 200-299 | 400-499 | 600-699 | 800-899 |
|---|---:|---:|---:|---:|---:|
| mean reward (temperature 1) | 0.444 | 0.453 | 0.491 | 0.503 | 0.522 |
| groups with signal | 0.76 | 0.64 | 0.59 | 0.56 | 0.48 |
| reply tokens | 22.1 | 24.6 | 21.9 | 21.9 | 21.7 |
| −log p per reply token | 0.52 | 0.57 | 0.58 | 0.66 | 0.62 |

Greedy test accuracy, 50 questions per task (`babi eval`; standard error of a mean about 0.016), strict checker:

| model | bAbI's names | held-out names |
|---|---:|---:|
| SFT (`hybrid-d384-10m-babi-names`) | 0.496 | 0.480 |
| + GRPO, 800 iterations | **0.535** | **0.526** |

On held-out names the biggest gains are qa4 (two-arg relations) 0.48 → 0.68, qa12 (conjunction) 0.56 → 0.70,
qa5 (three-arg relations) 0.54 → 0.66 and qa14 (time) 0.12 → 0.24. qa10 (indefinite knowledge) drops
0.56 → 0.44, and qa19 (path finding) stays near 0 (0.04 → 0.02). The gain on held-out names (+0.046) is as large
as on the names the reward never used, so RL on training questions transfers to unseen names. The loose and strict
accuracies are equal after RL, since the strict reward removes the extra words some SFT replies had (qa19: loose
0.10, strict 0.04).

**Reward hacking and faithfulness.** On the reward itself there is no hacking: over all 117k training replies tern's
reward equals `check_strict` on the decoded text. Comparing the first 100 iterations with iterations 800+, replies
with more than one "the answer is" went 0.3% → 0.9%, length stayed at ~80 characters and every reply ended with
`<|endoftext|>`. The steps are a different matter, because the reward only checks the final answer. In the greedy
eval transcripts (`babi eval --dump`, then `babi faith`) the supporting-fact sentences drift:

| greedy test replies (1000 each) | SFT, bAbI's names | SFT, held-out | GRPO, bAbI's names | GRPO, held-out |
|---|---:|---:|---:|---:|
| steps name someone not in the story | 0.324 | 0.367 | 0.350 | 0.448 |
| steps are all story sentences, word for word | 0.273 | 0.258 | 0.191 | 0.203 |

Already after SFT the steps are often unfaithful. RL makes them worse: verbatim steps drop by 6-8 points and invented
names on held-out stories rise by 8. Names in the steps get garbled ("Juliusususus", "Mrian", "Danielo"), and the
answer stays right because the model reads it off the story. A reward for faithful steps does keep them honest
(v2 below).

**The task-5 bug (fixed).** `example` renamed the story but not the answer, so task 5's "Who gave ...?" / "Who
received ...?" answers stayed bAbI's original names: in `data/chat/babi.jsonl`, 6642 of 10,000 task-5 replies ended
with "So the answer is Jeff." after "Tiritu gave the football to Dedar.". No other task has a name as its answer. The
SFT model learned that mapping, the eval scored it as correct, and the RL reward reinforced it (1343 of the 40,000 RL
questions). **The v1 numbers above, qa5 in particular (0.54 → 0.66), measure that mapping, not reading.** The fix
renames the answer with the story's mapping (`tests/test_babi.py`: every answer word that is a name occurs in the renamed
story); eval and `babi_rl prep` use the same `example`. `data/chat/babi.jsonl` was regenerated with the same command
(`uv run python -m phase0.babi gen --out data/chat/babi.jsonl`, which reproduces the old file byte for byte before the
fix); only the 6642 task-5 rows changed. The old file is `data/chat/babi_v1.jsonl`.

### RL on bAbI, v2: dynamic sampling and a step reward

Two options of `examples/grpo.tern` (both off by default; the defaults reproduce the v1 loop bit for bit):

- **Dynamic sampling** (`dynamic=K rounds=N`, DAPO): sample K questions (G replies each), and train on the first B
  (`questions=16`) whose groups have unequal rewards; while fewer are kept, sample K more, at most N rounds. Questions are
  taken in order, each once, so the prompts it took are logged (`kept`, `prompts`). With `step=0` "unequal" means
  mixed right / wrong; with the step reward a group that is all right but differs in its steps counts too (it carries
  a step signal).
- **Step reward** (`step=λ`): reward = correct + λ · (the share of the reply's step sentences that are, word for word,
  supporting facts of the question), the second term only when the answer is correct. The steps are the reply's text
  before the first "So the answer is", trimmed and split after `.` `!` `?` followed by whitespace; the supporting facts
  are bAbI's, renamed (`babi_rl prep` writes them: `q_facts`). This is the exact supporting-fact match, not the
  story-sentence fallback. tern computes it on the reply's bytes; `phase0.babi.step_score` is the Python reference
  (`tests/test_grpo.py`: equal on hand-written and random replies; `babi_rl samples` over every training reply of run A
  below: 0 differences in 322,560, and tern's answer reward equals `check_strict` on all replies of both runs).
- Unchanged: advantage = reward − the group's mean (no std), token-level normalization, lr 2e-5, AdamW.

```sh
uv run python -m phase0.finetune_chat --checkpoint runs/hybrid-d384-10m \
    --data data/chat/babi.jsonl:0.6 data/chat/everyday.train_sft.jsonl:0.4 --steps 6000 --name hybrid-d384-10m-babi-names-v2
uv run python -m phase0.babi_rl prep runs/tern-grpo-v2-prep --run runs/hybrid-d384-10m-babi-names-v2 --questions 80000
perl -e 'alarm 4000; exec @ARGV' build/grpo grpo runs/tern-grpo-v2-prep runs/tern-grpo-v2-A minutes=58 every=200 \
    dynamic=24 rounds=4 step=0.5                                                    # B: without step=0.5
uv run python -m phase0.babi_rl export runs/tern-grpo-v2-A/params.npy runs/tern-grpo-v2-prep runs/tern-grpo-v2-A
uv run python -m phase0.babi eval runs/tern-grpo-v2-A --n 50 --names heldout --dump A-heldout.jsonl   # and orig
uv run python -m phase0.babi faith A-heldout.jsonl
```

Each run 58 minutes from the v2 SFT model, one after the other: (A) dynamic sampling + step reward λ = 0.5, 1230
iterations; (B) dynamic sampling only, 833 iterations (it needs more prompts per kept group, and other jobs loaded the
machine more during B). For the ablation at equal updates, A was rerun to iteration 833 (`iters=833`: the same binary,
seed and questions; its log and samples are identical to A's first 833 iterations, bit for bit). Greedy test replies, 50
per task (1000 per cell; standard error about 0.016 for accuracy, 0.013-0.015 for the rates):

| model | strict acc. bAbI's names | strict acc. held-out | invented name (orig / held-out) | all steps story sentences (orig / held-out) | steps that are supporting facts (orig / held-out) |
|---|---:|---:|---:|---:|---:|
| SFT v2 (`hybrid-d384-10m-babi-names-v2`) | 0.472 | 0.507 | 0.471 / 0.372 | 0.214 / 0.278 | 0.251 / 0.315 |
| (A) dynamic + step reward, 1230 iterations | **0.532** | **0.545** | 0.457 / 0.390 | **0.236 / 0.265** | 0.267 / 0.298 |
| (A) dynamic + step reward, 833 iterations | 0.517 | 0.538 | **0.440** / 0.390 | 0.230 / 0.257 | **0.282 / 0.308** |
| (B) dynamic only, 833 iterations | 0.519 | 0.534 | 0.511 / 0.431 | 0.144 / 0.179 | 0.184 / 0.221 |

("invented name": the steps name someone not in the story; "all steps story sentences": `faith`'s exact_steps; the
last column is `faith`'s fact_share, the mean share of a reply's steps that are supporting facts, what λ rewards.)

- **The step reward keeps the steps faithful without costing accuracy.** Without it (B) the steps drift as in v1:
  verbatim steps drop 7-10 points and invented names rise 4-6. With it (A) all faithfulness rates stay within about
  ±2 points of the SFT model. At equal updates (833) accuracy is the same as B's (−0.002 / +0.004); A's 1230 iterations
  add 1-1.5 points more, within noise. Both are 3-5 points above SFT.
- **Dynamic sampling: no measured benefit here.** B's gain over its SFT model (+0.047 orig, +0.027 held-out in 833
  updates) is about v1's (+0.039 / +0.046 in 800 updates, from the buggy SFT model), and there is no v2 run without
  it, so this is not a controlled comparison. Its cost is clear: the share of sampled groups with mixed answers falls
  from 0.77 to 0.45 over B, so later iterations need two rounds (48 prompts) for 16 groups and sampling takes 3.2 s per
  iteration instead of v1's 1.4. Every update has a full batch of 16 informative groups (never fewer: the cap was not hit).
- **−log p per reply token** rose in B as in v1 (0.50 → 0.64-0.68: the policy sharpens on answers and drifts on the
  steps), but fell in A (0.48 → 0.39): the step reward pulls the steps back toward the story's sentences, which the
  model predicts with high probability.
- qa5, now real (copying a name), does not improve with RL: SFT 0.46 held-out / 0.32 orig, A 0.42 / 0.34, B 0.40 /
  0.36. The model garbles names it has to copy ("Rahul gave the milk to Jayul", "So the answer is Aira").
  Gains are largest on qa18 (size reasoning, 0.46 → 0.72 A / 0.86 B), qa13, qa6 and qa3; qa10 drops (0.56 → 0.44) in
  both runs, as in v1, and qa15 drops (0.60 → 0.50).

Training curves, windows of 100 iterations (temperature 1; "mixed" is the share of sampled groups with right and wrong
answers, "kept" the share of sampled questions trained on, 16 / prompts; "facts" the share of steps that are supporting
facts in correct replies):

| iterations | 0-99 | 200-299 | 400-499 | 600-699 | 700-799 | 800-899 | 1000-1099 | 1100-1199 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A: accuracy | 0.445 | 0.493 | 0.510 | 0.524 | 0.529 | 0.517 | 0.557 | 0.545 |
| A: mixed groups | 0.73 | 0.63 | 0.55 | 0.51 | 0.47 | 0.45 | 0.43 | 0.39 |
| A: kept / prompts | 0.64 | 0.58 | 0.50 | 0.48 | 0.46 | 0.44 | 0.44 | 0.40 |
| A: facts | 0.33 | 0.35 | 0.34 | 0.35 | 0.37 | 0.37 | 0.38 | 0.38 |
| A: −log p per reply token | 0.48 | 0.45 | 0.45 | 0.46 | 0.42 | 0.42 | 0.39 | 0.39 |
| B: accuracy | 0.436 | 0.479 | 0.512 | 0.515 | 0.518 | | | |
| B: mixed groups | 0.77 | 0.66 | 0.57 | 0.47 | 0.45 | | | |
| B: kept / prompts | 0.63 | 0.44 | 0.38 | 0.34 | 0.34 | | | |
| B: −log p per reply token | 0.50 | 0.54 | 0.59 | 0.68 | 0.64 | | | |

Reply length stays at 21-22 tokens in both runs, and nearly every reply ends with `<|endoftext|>`. Per iteration A
samples in 2.1 s and trains in 0.75 s, B in 3.2 s and 1.0 s (v1: 1.4 s and 0.55 s; the machine was shared).

Greedy held-out replies, the same questions (SFT v2 / A):

```
Q: ... Latil went back to the bathroom. Afterwards he moved to the office. Where is Latil?   (facts: both sentences)
  SFT: Latil went back to the bathroom. Afterwards he moved to the office. So the answer is office.
  A:   Latil went back to the office. Afterwards he moved to the office. So the answer is office.
Q: ... Rahul gave the milk to Thomas. Milan grabbed the football there. What did Rahul give to Thomas?
  SFT: Rahul gave the milk to Jayul. So the answer is milk.
  A:   Rahul gave the milk to Alah. So the answer is milk.
Q: Nolan gave the football to Miriam. Who received the football?
  SFT: Noliam gave the football to Miriam. So the answer is Miriam.
  A:   Nolan gave the football to Miriam. So the answer is Aid.
```

and training replies of B's last iteration (temperature 1; [reward]):

```
answer 'Ruroth':  [0] Ludaseis passed the apple to Ruroth. So the answer is Ludoth.
answer 'nothing': [1] Dalia grabbed the football there. Dalia left the football. So the answer is nothing.
                  [0] Dalia got the football there. So the answer is football.
```

The step reward does not make a reply's steps cause its answer (the third example: a faithful step, a wrong name), and
at λ = 0.5 it is a third of the answer's weight at most, so faithful steps with a wrong answer still earn 0.

## Sampling

Defaults: temperature 0.8, top-k 40, top-p 0.95, penalty 0.3 over 64 tokens, 128 new tokens. A model's run directory
can set its own in `chat_defaults.json` (any of those keys; the client shows them, marks settings that differ, and
**Reset to defaults** goes back). The task-tuned runs use greedy decoding with the penalty: a sweep of 8 settings
(fresh questions; each sampled reply its own seed) found temperature only hurts their accuracy:

| setting | `chat-steps`, stepwise (140) | `tern-grpo-babi`, bAbI held-out strict (300) |
|---|---:|---:|
| greedy | 0.671 | 0.550 |
| greedy, penalty 0.3 | **0.679** | 0.553 |
| temp 0.3 | 0.621 | 0.543 |
| temp 0.5 | 0.614 | 0.557 |
| temp 0.5, penalty 0.3 | 0.607 | 0.560 |
| temp 0.8 | 0.529 | 0.530 |
| temp 0.8, penalty 0.3 (the general default) | 0.529 | 0.553 |
| temp 1.0, no top-k / top-p | 0.414 | 0.537 |

(top-k 40 / top-p 0.95 unless noted; standard errors ~0.04 and ~0.029.) Arithmetic falls steadily with temperature;
bAbI is flat within noise, and the penalty cuts replies that repeat a sentence (greedy 15% → 13%). The base and story
models keep the general default, since greedy decoding loops on open-ended text.

**Calculator** (`"calc": true`, the client's Calculator box; on by default for `chat-steps`): when a reply's text
ends with an equation of whole numbers, `a op b =` (+, -, x, ×, *, and / when exact), the server stops the
generation, writes the result (a `tool` event `{"name": "calc", "result", "text"}`, then the text as deltas) and
generates on from the longer context, a new prefill and seed + 1 for each restart. The step-by-step model sets
problems up right almost always but knows few sums by heart (it writes "3 + 4 = 9"); with the calculator, greedy,
20 fresh problems per family:

| | add | sub | two-step | times | hop | compare | time | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| model's own sums | 0.45 | 0.30 | 0.15 | 1.0 | 0.45 | 0.65 | 1.0 | 0.571 |
| calculator | 1.0 | 1.0 | 0.90 | 1.0 | 0.45 | 0.65 | 1.0 | 0.857 |

The client shows a reply that ends "So ..." as its working (grey) and its answer (bold), calculator results
highlighted.

All of it runs on the Q16 integer logits:

1. **penalty**: subtract `round(penalty * 65536)` once from every token among the last `penalty_window` tokens of the
   context (prompt included). This is a presence penalty, in nats.
2. **temp** 0: argmax (the first maximum). Otherwise:
3. **top_k** > 0: keep the logits ≥ the k-th largest (ties are kept).
4. weights `exp((l - max) / (65536 * temp))`; **top_p** < 1: keep the largest weights until their sum reaches
   `top_p` of the total, and drop every weight below the last one kept.
5. draw `r = rand_float() * total` with tern's generator (xoshiro256**, `--seed` → `rand_seed`), and walk the vocabulary
   in order to the first cumulative weight above `r`.

`chat/sampling.py` does the same float operations in the same order with tern's generator (`tern/stdlib.py`), so the
integer model's three backends give the same reply for the same seed and settings. `tests/test_chat.py` checks this for the
interpreter against `ref`, and on ARM64 macOS for the compiled program against the interpreter. The compiled program's
`exp` is the C library's, so a different libm could change a draw in a last-bit tie. Every reply reports its seed (a
random one when none is set), and the client's Seed field repeats it.

Stops: token 0 (`<|endoftext|>`); in chat mode also the text `\nUser:` or `\nAssistant:` (the model starting the
next turn). The stop text is not shown.

## API

```sh
curl -N localhost:8000/api/generate -d '{"mode": "chat", "system": "",
     "messages": [{"role": "user", "content": "Tell me a story about a cat."}],
     "params": {"max_new": 128, "temp": 0.8, "top_k": 40, "top_p": 0.95, "penalty": 0.3, "seed": 7}}'
```

It returns server-sent events, each a JSON object: `start` (`prompt_tokens`, `seed`), `prefill` (`tokens`, `ms`),
`delta` (`text`), `done` (`reason`: `stop` / `max` / `length`, `tokens`, `ms`, `tok_s`, `context`: the token ids
of the prompt and the reply) or `error`. `GET /api/info[?model=NAME]`:
the model, its size and context, the backend and default settings, the models to choose from and the model's
evaluations. `/api/generate` takes `"model": NAME` (default: the first `--model`). `POST /api/tokenize {"text"}`: ids and pieces.

The inspector's: `GET /api/arch[?model=NAME]` (blocks and tensors with their statistics), `GET
/api/weights?model=NAME&name=TENSOR` (int8-scaled, base64), `POST /api/inspect {"model", "ids"}` (or `"text"`, or a
conversation: `"messages"`, `"mode"`, `"system"` and the `"reply"` after them) -> the trace's summary and its `trace`
id, then `GET /api/inspect/attn?trace=ID&layer=L` (the layer's probabilities, uint8 p * 255, base64) and
`GET /api/inspect/pos?trace=ID&pos=P` (the position's vectors and logit lens).
`GET /api/inspect/dla?trace=ID&pos=P[&target=TOKEN]`: the direct logit attribution of TOKEN's logit at P (default
the top prediction): `{pos, target, next, top: [{id, piece, logit, p, rank}], parts: [{name, layer, kind: embed |
attn | head | ffn, head, value, diff}], total, actual, error, bound, diff: {total, actual, error}}` (`diff`: the
target's logit minus the mean logit; `error` = actual − total, a number, not a failure).

Features and graphs (each dictionary answer carries `site`, `kind` (`sae` / `transcoder`), `arch` (the SAE's kind
when its metadata names one: `topk`, `batchtopk`, `matryoshka`, `binary`, `trit`, ...), `signed`, `layer`, `F`; a
feature summary is `id`, `density`, `mean_act`, `max_act`, five `top_logits` / `bottom_logits` `[token, value]` and,
when the metadata has them, `explanation` (a string, or `{"+": .., "-": ..}`), `scores`, `pos` / `neg` counts;
every answer that mentions tokens has their `pieces`):

- `GET /api/dicts?model=NAME` -> `{"sites": [{site, kind, arch, signed, layer, F, k, d_in, d_out, tokens_trained,
  metrics: {fvu, l0, dead_frac, delta_nll}}]}` (an sae/transcoder.py transcoder also `code`: tc-mlp / tc-sparse /
  tc-dense, `units` (tc-sparse: n; ids below n are x units), `graphable`, `features_note`; `F` 0 for tc-dense);
- `GET /api/dict/features?model=NAME&site=S&offset=0&limit=50&sort=id|density|max_act` -> a page of summaries
  (`features`, `total`);
- `GET /api/dict/feature?model=NAME&site=S&id=F` -> the feature's whole metadata (with `examples`: `ids`, `acts`,
  `max_pos`);
- `GET /api/inspect/features?trace=ID&site=S&pos=P[&feature=F]` -> the (up to 20) features of largest |activation|
  at the position (summaries with `act`), `active` (the number of nonzero features per position) and, with
  `feature`, `feature: {id, acts (per position), max_act}`;
- `POST /api/graph {"trace", "pos", "target"?}` (and optionally `node_threshold`, `edge_threshold`, `max_nodes`) ->
  `lens/attribution.py`'s graph: `pos`, `target {id, logit, prob}`, `tokens`, `n_layers`, `nodes` (`id`, `type`:
  embedding / feature / error / logit, `layer`, `pos`, `feature`, `activation`, `influence`, `label`), `edges`
  (`source`, `target`, `weight`), `replacement_score`, `completeness`, `notes` (the untraceable transcoders whose
  FFN went to the error nodes; when none can be traced: 400 with the reason). With `"kind": "neurons"` (the default
  when the model has no `ffn.*` transcoders; `"features"` forces the transcoders) it is `lens/neuron_graph.py`'s
  native-neuron graph instead (`source: "neurons"`, `neuron` nodes, `units`; `"group": "unit"` for supernodes).

A model without dictionaries gets 404 `{"error": "no dictionaries for this model", "hint": ...}`, a server without
`lens/dictionaries.py` / `lens/attribution.py` 501, a graph of kind `features` without `ffn.*` transcoders 400.
`GET /api/inspect/numerics?trace=ID` (computed once per trace): `{T, kind, sites: [{name, layer, kind, limit_bits,
size, clipped: [T], headroom_bits: [T]}], quant: [{name, layer, kind, levels, rel_err: [T], crest: [T],
zero_frac: [T]}], softmax: [{layer, zero: [T], zero_frac: [T]}], kv: null | {kind, levels, layers: [{layer, k, v:
{rel_err: [T], zero_frac: [T], scale: [T][H], hist}}]}, summary: {total_clipped, clipped_sites,
worst_headroom_bits, worst_headroom_site, worst_quant_site, softmax_zero_frac}}` (`layer` null: the embedding, the
final norm, the head).

`GET /api/inspect/sinks?trace=ID[&top=K]` (heads and outliers, `lens/sinks.py`): `{heads: [{layer, head, sink, prev,
self, dist, kind: "sink" | "previous-token" | "self" | "mixed"}], massive: [{layer, median_abs, dims: [{dim,
max_abs, ratio, positions}]}], pos0_norm_ratio: [per layer], thresholds, T, n_layers, heads_per_layer}`.
`GET /api/inspect/pos?trace=ID&pos=P` (the position's vectors and logit lens). `GET /api/tuned?model=NAME`: the model's tuned lens
(`available`, and per layer `logit_kl` / `tuned_kl`); when it has one, the summary's layers also carry `tuned_top`,
`tuned_p`, `tuned_next_p` and the position `tuned` (the top 8 per layer).
`GET /api/inspect/pos?trace=ID&pos=P` (the position's vectors and logit lens), `GET /api/inspect/tokens?trace=ID`
(the trace's ids and pieces).

`POST /api/claude {"question", "context": {model, trace, layer, pos, head, tab, token, tensor}, "session"}` (only with
`--claude`, else 403; 409 while another run is going) returns server-sent events: `session` (`session_id`, `model`,
`mcp`: the MCP server's status, `tools`), `delta` (`text`), `tool` (`id`, `name`, `args`), `tool_result` (`id`,
`text`, `error`), `result` (`session_id`, `total_cost_usd`, `duration_ms`, `num_turns`, `error`), `error`
(`message`), `end` (`code`). `/api/info` says whether it is on (`claude`).
Interventions (`lens/patching.py`; a context is `"ids"` or text, tokenized after BOS; a token is an id, text that is
one token, or `"#id"`): `POST /api/patch/ablate {"model", "ids" | "text", "site": "L.head.H" | "L.attn" | "L.ffn" |
"L.mid" | "L.resid" | "embed", "positions" (default all), "mode": "zero" | "mean", "pos" (default -1), "target"}`,
`POST /api/patch/sweep {"model", "clean", "corrupt", "answer", "wrong", "kinds": ["resid", "attn", "ffn", "head"]}`
(400 when the two contexts' token counts differ) and `POST /api/patch/scope {"model", "src", "layer" (-1: the
embedding), "pos", "target": "... {x} ..." (or "target_ids" and "target_pos"), "target_layer", "n"}`.
<!-- weak -->
`POST /api/patch/weak {"model", "ids" | "text", "p" (default 75), "mode": "layer" | "unit", "layers": "all" | [L, ...],
"ps" (default [25, 50, 75, 90, 95, 99]), "tie" (nats, default 1)}` -> `{mode, layers, ps, base, weak: [..], strong:
[..]}` (each `{loss, acc, kl, zeroed, mass}`), `flips: [{pos, token, next, old, new, old_logp, new_logp, margin,
near_tie, old_correct, new_correct}]`, `n_flips`, `n_near_tie`, `base_near_tie`, `ids`, `kind`, `units`, `pieces`.
<!-- /weak -->
<!-- develop -->
`GET /api/develop?model=NAME` -> the run: `{available, kind, checkpoints: [{name, step}], n_layers, units, F, root,
unit_kind}` and, when there are several, `windows`, `tokens`, `window_key` (or `need_windows` and a `hint`), else a
`hint`; with `&layer=L&unit=U[&every=K&k=20&examples=5&ids=1,2,3]` -> also `steps: [{name, step, index}]`, `max`, `min`,
`mean`, `rate`, `rate_pos`, `rate_neg`, `drift: [null | {overlap_pos, overlap_neg, corr}]`, `top: {pos, neg}` (per
step the examples `{w, p, ids, acts, act, max_pos, facet}`), `facets: {pos, neg}` (`facets: [{id, size, first,
tokens, prev}]`, `shares` per step, `entropy` per step), `pieces`. `GET /api/develop/find?model=NAME&layer=L[&top=20]`
-> `units: [{unit, unit_name, pole, score, entropy_first, entropy_last, facets_first, facets_last, max_first, max_last,
corr}]`, `first`, `last`.
<!-- /develop -->

<!-- explain -->
Explanation tests (`lens/explain.py`; [explanations.md](explanations.md) has the fields): `POST /api/explain/score
{"model", "unit", "pole", "texts", "ablate"}`, `POST /api/explain/scan {"unit", "pole", "k"}` (the corpus top-k: the
reference max), `POST /api/explain/test {"unit", "pole", "explanation", "positives", "near_misses", "distant",
"blind"}` (strong rates, separation, the blind maximum's ratio, the verdict), `POST /api/explain/bundles {"unit",
"pole", "text", "pos"}` and `POST /api/explain/notes {"unit", "pole", "explanation", "results"}` / `GET
/api/explain/notes?unit=` (`<model dir>/explanations.jsonl`). The server's `--text FILE` / `--corpus NAME`
(`--explain-windows`, `--explain-len`) give the quick scan's windows when the model has no scan file.
<!-- explain end -->

`POST /v1/chat/completions` takes the OpenAI fields `messages` (system messages become the system text), `max_tokens`,
`temperature`, `top_p`, `seed`, `stream`, `presence_penalty` and `top_k`. It is there so other tools can talk to the
model. The server listens on 127.0.0.1 and has no authentication. Don't expose it with `--host 0.0.0.0` on a shared
network.
