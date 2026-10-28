# Activation steering

Steering vectors for the integer models, after [Modulo](https://github.com/EigenformAI/modulo) ("a library for
letting local language models steer their own activations"). A steering vector is a direction in the residual stream
after one layer. It is added at every position from the prompt's last one on, so every generated token is steered.
A controller with Modulo's rails decides which vectors are on. The user (the chat client), an agent (the MCP server)
or the model itself (tool calls in its reply) can turn vectors on and off.

Code: `lens/steer.py` (vectors, extraction, the controller, the server's API), the reference decoders' `steer`
(`tern/intref.py` and `tern/intref_hybrid_decode.py` `Decoder.steer`), the hybrid's tern decoder
(`examples/hybrid_int_decode.tern` `set_steer`, `examples/hybrid_int_gen.tern` `steer=` / `start=`), `chat/engine.py` (`generate(..., steer=)`,
`steering_backend`), `chat/server.py` (`/api/steer`, `/api/generate`'s `steer`), `lens/mcp_server.py` (the tools
`steering`, `steer` and `steer_extract`), the client's Steering panel. Tests: `tests/test_steer.py`.

## How it adds a vector, in integers

Strength uses Modulo's unit: a percentage of the residual stream's typical norm at the vector's layer. The same
number then means the same size of push for every vector, whatever its source. A vector is stored as a unit direction
(float64) plus that norm. At strength s the decoder adds `round(s / 100 * norm * unit)`, an int64 vector in the
residual's own integer format, after the layer's FFN: a saturating add (`iadd`) in the integer transformer, a clamp to
int32 in the hybrid. Everything downstream is the reference's integer arithmetic. `tests/test_steer.py` checks that
the steered decoder's logits equal, bit for bit, the hookable forward of `lens/patching.py` with the residual after
that layer replaced by clean + vector at the steered positions. This holds for both model kinds and three hybrid
configurations.

The norm is the mean L2 norm of the residual after the layer, over the extraction texts' positions ≥ 1. Position 0
(BOS) is the attention sink and its norm is an outlier, so Modulo skips it too. A dictionary feature's norm comes
from a fixed calibration text (`CALIBRATION`).

The integer hybrid's tern decoder steers itself, so a steered turn on a `HybridBackend` stays compiled.
`examples/hybrid_int_gen.tern` takes `steer=FILE.npy start=K`. FILE is an int64 array of shape (NL, D): row l is the
vector added after layer l, and a row of zeros leaves that layer alone. K is the first prompt index steered. The
vector is added at the prompt's positions ≥ K and at every generated token (`examples/hybrid_int_decode.tern`
`set_steer`). `HybridBackend.generate(steer=)` writes the turn's summed vectors to a temporary file of that form and
passes them on. Every step path of the decoder adds the vector:

- **CPU** (`cpu_step`): a tensor add on the layer's output, with the same clamp as the reference.
- **GPU**: the matrix-vector step (`mv_step`), the GEMM step from 33 rows (`gpu_step`) and the batched prefill
  (`pf_rows`, which adds only to the chunk's rows at positions ≥ K). Here a small gpu kernel, `steer_add`, does the
  same clamped add on the layer's output buffer, queued in the step's GPU batch. The batching and the GPU sampler's
  chunks of steps are unchanged.

`tests/test_steer.py` checks the decoder against `HybridRefBackend`, the oracle, token for token. It covers greedy and
sampled decoding, one or two layers, starts before, inside and at the end of a 6-token prompt, positive and negative
strengths, and flat and two-level heads. The decoder runs compiled on the CPU, and in the interpreter both on the
CPU's tensor code and on the simulated gpu kernels (the matrix-vector step after the batched prefill, and the GEMM
step at 33 rows). The interpreter's simulation is the reference semantics of gpu kernels, and the compiled Metal
kernels are specified to give the same bits. The same test also runs the compiled GPU paths when Metal is present.
As of this change that has not been run on a Mac.

The integer transformer's compiled decoder (`TernBackend`, `examples/chat_int.tern`) doesn't steer. Its steered
turns go to the numpy reference (`RefBackend`, through `steering_backend`, opened once), which gives the same tokens
as the compiled decoder when nothing is steered (`tests/test_chat.py`). The same goes for a `HybridBackend` that runs
a block decoder (`diffusion=1`, `spec=1` or `remask=` in `TERN_HYBRID_ARGS`). Unsteered turns stay on the compiled
backend. The attention runs (`AttnBackend`, MLX) have no reference here and can't be steered.

## Vectors

They live in `<model dir>/steering/<name>.npz` (`unit`, and `meta`: layer, norm, description, sign_convention,
min, max, source), with `reports.jsonl` beside them. `<model dir>` is the checkpoint directory of a hybrid, the
parent of an `.npz` transformer.

- **Contrastive texts** (`extract`; ActAdd / CAA on text sets): mean(residual over A's texts) − mean(over B's), each
  text's residual averaged over its positions ≥ 1.
- **Contrastive system prompts** (`extract_last`; Modulo's method): the same questions asked in chat form under
  system text A and under B. The residual is read at the last prompt position, where the reply starts.
- **Dictionary features**: the concept `dict:resid.L:F` is feature F's decoder direction in the residual SAE of
  layer L (`lens/dictionaries.py`), resolved on first use.
- **The starter set** (`STARTERS`): `joy` (happy vs sad), `formal` (formal vs casual register) and `story`
  (narrative vs expository). It is extracted (at the default layer, two thirds of the way up) the first time a model
  with no vectors is steered: about a minute a vector for the 114M hybrid on the numpy reference. These replace Modulo's starters (sycophancy, refusal, creativity), which need an
  instruction-following model.

```sh
uv run python -m lens.steer list --model runs/hyb/step_N            # the vectors (extracting the starters if none)
uv run python -m lens.steer extract --model runs/hyb/step_N --name sea \
    --a "the waves crashed on the beach | the ship sailed across the ocean" \
    --b "the train crossed the desert | the hikers climbed the mountain" --layer 6
uv run python -m lens.steer extract --model M --name brief --system \
    --a "Answer in as few words as possible." --b "Answer at length, with detail." --questions questions.txt
uv run python -m lens.steer try --model runs/hyb/step_N --vector sea --strength 8 --text "One day"   # -8, 0, +8
```

`--a`, `--b` and `--questions` take a file of lines, or texts separated by ` | `.

## The controller

`Steering` is Modulo's `SteeringAgent` state with the same rules, one instance per conversation (a session):

| rule | value |
|------|-------|
| decay | ×0.85 a turn, after a vector's first steered turn |
| expiry | below 0.1 (no cooldown) |
| active vectors | at most 4 (refreshing an active one is allowed) |
| strength | clamped to ±15 and to the vector's own range (default ±10) |
| cooldown | a dropped vector can't be re-applied for the next 2 turns |
| timing | applied between turns (user, agent): steers the coming turn; applied by the model in a reply: from its next turn |

The **degeneration detector** is Modulo's: a word 6+ times in a row, a character 16+ times, a 6-word phrase 4+
times, a looping tail, very low vocabulary diversity. One rule is added for byte-level BPE models: a 2–12 character
piece repeated 8+ times in a row ("waswaswas…"). Modulo's rules miss this case because there are no spaces. When a
steered reply degenerates, every vector is dropped (and goes on cooldown), the stream sends `reset`, and the turn is
regenerated without steering.

**Self-steering.** With `"self": true`, the system text tells the model about the tools. Its reply's
`{"name": "steer" | "drop" | "report", "arguments": {...}}` objects are then found with a JSON decoder and run.
`report` appends a line to `steering/reports.jsonl` with Modulo's fields: vector, layer, the file's sha256, worked,
notes (at most 2000 characters), the strength the vector last steered at, the turns since then, the session and the
turn. The small models trained here don't write such calls unprompted. Self-steering is the experiment for a model
that does, e.g. one fine-tuned on tool use. Steering by the user and by an agent works with any model.

## API

```sh
curl localhost:8000/api/steer -d '{"session": "s1", "op": "apply", "concept": "joy", "strength": 8}'
curl -N localhost:8000/api/generate -d '{"messages": [{"role": "user", "content": "Tell me a story."}],
     "steer": {"session": "s1"}, "params": {"seed": 7}}'
```

- `GET /api/steer?model=&session=`, or `POST /api/steer {model, session, op?, concept, strength, worked, notes}`
  with `op` one of `apply`, `drop`, `reset` or `report`, returns `{ok, message, session, turn, active: [{name,
  strength, base, turns, layer}], cooldown: [{name, turns_left}], vectors: [...], limits}`. A new or omitted session
  id creates a session; the server keeps the 64 most recently used.
- `POST /api/steer/extract {model, name, a, b, layer?, system?, questions?, description, sign_convention, min, max}`
  returns `{vector}`.
- `/api/generate` with `"steer": {"session", "self"?}` adds `steer_session` to `start` and sends a `steering` event
  before `done`: `{before, after, results, degenerate, turn, active, cooldown}`. After a degenerate reply it also
  sends `reset`: clear the text received so far.

MCP (`lens/mcp_server.py`): `steering` (the vectors and a session's state), `steer` (op apply / drop / reset /
report), `steer_extract`, and `generate`'s `steer_session` / `self_steer`. An agent can turn a vector on, generate
with the same seed with and without it, and report.

In the browser, the Steering panel is in Settings. **Steer activations** turns it on for the conversation (a
session per model, renewed by Clear conversation). Pick a vector and a strength and click Apply. Active vectors
show as bars, which decay after each reply and have a Drop button. A steered reply's meta line names the strengths it
used.

## Measured

These runs use `tern-int-hybrid-114m-mix` (d768, 12 layers, Hugging Face `loveofdoing/tern-int-hybrid-114m-mix`):
`base-v3/step_268556` and `chat-v3/step_19532`, on the numpy reference.

The joy vector was extracted from the starter texts at each layer. For six neutral prompts ("After the game, the boy
was", ...), the table gives the next-token log-odds of eight happy words over eight sad words, with steering at the
last position (base-v3):

| layer | −15 | −8 | −4 | 0 | +4 | +8 | +15 |
|------:|----:|---:|---:|--:|---:|---:|----:|
| 2 | 0.30 | 0.34 | 0.35 | 0.37 | 0.41 | 0.42 | 0.48 |
| 4 | 0.21 | 0.30 | 0.33 | 0.37 | 0.45 | 0.49 | 0.59 |
| 6 | −0.43 | −0.07 | 0.15 | 0.37 | 0.61 | 0.83 | 1.22 |
| 8 | −0.80 | −0.26 | 0.06 | 0.37 | 0.72 | 1.06 | 1.67 |
| 10 | −0.85 | −0.31 | 0.03 | 0.37 | 0.74 | 1.09 | 1.71 |

The effect rises monotonically with strength from layer 6 up. At layers 8 and 10 it is 1.5× the middle layer's
effect, so the default layer is two thirds of the way up. Below layer 6 there is almost no effect.

Sampled text (layer 8, temperature 0.8, top-k 40, 3 seeds, 48 tokens), prompt "The old man looked at the sea and felt":

- −15: "a sudden sense of panic…", "…he was afraid". Happy / sad words: 0 / 3.
- 0: "a surge of pride…", "the wind rush in". 0 / 0.
- +15: "a spark of joy… he smiled. He was so happy…". 6 / 0.

None of the nine samples was degenerate, so the starters' range is ±15. Strength 8 shifts the first token by about
half a nat, which is often too little to change a sampled story.

End to end through the chat server's path (`Chat.events` with `steer`), chat-v3 was asked "How was your day at the
beach?", seed 5, joy at ±10. The decay ran 10 → 8.5 → 7.225 over two turns. At −10 the reply turned wistful ("I
couldn't shake the feeling that I was leaving behind. The sun was setting"). At +10 it turned warm ("a warm and
welcoming place for our kids… a beautiful beach"). The unsteered reply was "always filled with fun and relaxing
activities". The model does not write steering tool calls by itself.

**next6-l8** is the same repository's `next6-l8-final-slim` (step 3973). It is an 8k-context model with a 3^11
vocabulary, a two-level head (243 groups), trit queries, local heads and YaRN tables, unpacked with
`scripts/slim_ckpt.py`. On it the reference chat backend draws the same tokens as the compiled CPU decoder (seed 11,
temperature 0.8). That needed the backend to sample the two-level head (group, then token); it had been drawing
from the flat logits. The same joy sweep:

| layer | −15 | −8 | −4 | 0 | +4 | +8 | +15 |
|------:|----:|---:|---:|--:|---:|---:|----:|
| 6 | −1.11 | −0.69 | −0.45 | −0.22 | 0.06 | 0.29 | 0.69 |
| 8 | −1.51 | −0.92 | −0.57 | −0.22 | 0.18 | 0.54 | 1.17 |
| 10 | −1.46 | −0.90 | −0.56 | −0.22 | 0.18 | 0.55 | 1.21 |

The effect again peaks at layers 8–10, with a range of 2.7 nats against base-v3's 2.5. Sampled text at layer 8
(2 seeds, 32 tokens):

- −15: "felt the strain of tears. His head was shrouded in sadness… He was scared", "a sense of great woe… his
  lonely face… frightened, angry". Happy / sad words: 1 / 5.
- 0: "a strong sense of comfort… he was afraid of being caught in the water". 1 / 1.
- +15: "a sense of connection… the beautiful music of the fish", "the water shining brightly green". 2 / 0.

Speed: the numpy reference decodes the 114M hybrid at a few seconds per token on a cloud CPU. Extracting one
vector from 16 texts takes about a minute. On next6-l8 (`next6-l8-final-full/step_03973`) the compiled tern decoder
was compared with the reference on a 4-core x86-64 cloud container (`TERN_DEVICE=cpu`). The prompt was "The old man
looked at the sea and felt" (10 tokens), with joy at layer 8, strength +10, from the prompt's last position on, and
16 tokens sampled with seed 11, temperature 0.8 and top-k 40. Both drew the same 16 tokens ("a deep breath as he
watched the sea grow higher and higher."), where the unsteered decoder wrote "a great deal of calm…". The tern
decoder took 0.145 s/token steered and 0.114 s/token unsteered. The reference took 2.9 s/token, about 20 times
slower (its prefill took 27 s against the tern decoder's 2.9 s).

## Limits

- The hybrid's tern decoder steers only step by step. Block diffusion, speculative decoding and remasking
  (`diffusion=1`, `spec=1`, `remask=`) refuse `steer=`, and so does `check=`.
- The hybrid decoder's GPU paths (the `steer_add` kernel) are checked only in the interpreter's simulation of the
  kernels. The compiled Metal run is in `tests/test_steer.py` but hasn't run yet: until it passes on a Mac, use
  `TERN_DEVICE=cpu` for steered turns where exactness matters.
- The integer transformer's tern decoder (`examples/chat_int.tern`) doesn't take a vector yet. Its steered turns run
  on the numpy reference.
- The starter vectors are small, hand-written contrast sets, and only joy has been measured (above). Check the others
  with `try` (or the same seed with and without it) before trusting their labels. Modulo's advice holds: stronger is
  not better.
- Modulo's per-vector safe ranges came from strength sweeps on Qwen2.5-7B. Here the starters get ±15 and other
  vectors ±10, unless they are extracted with `--min` / `--max`.
