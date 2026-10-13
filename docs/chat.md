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
`config.json` `"corpus"`, docs/web_data.md), else `data/tokenizer.json`.

**Chat** mode shows the conversation as a transcript (`User: ...` / `Assistant: ...`) and **Complete** mode continues
your text. A base model trained on TinyStories only continues the transcript as a story; to get answers, fine-tune it
on dialogue first ([below](#fine-tuning-for-chat)).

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
| `chat/prompts.py` | the tokenizer, chat / complete prompts, dropping the oldest turns to fit the context |
| `chat/server.py` | HTTP server: the client, `/api/*`, a minimal OpenAI-style `/v1/chat/completions` |
| `chat/static/index.html` | the client: one file, no dependencies; settings and the conversation are kept in the browser |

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

Each reply starts a fresh process (`compiled`, `interp`) or decoder (`ref`) and feeds the whole prompt again. One reply
is generated at a time.

## Fine-tuning for chat

`phase0/finetune_chat.py` fine-tunes a `phase0.train` run (BitNet or latent-free; the run's own optimizer, cosine
schedule, lr / 3 by default) on conversations, and writes a new run with `model_int.npz` for the harness:

```sh
uv run --with pyarrow python -m phase0.chat_data everyday smoltalk --max 50000   # -> data/chat/*.jsonl
uv run python -m phase0.finetune_chat --checkpoint runs/ternary-bitnet \
    --data data/chat/everyday.train_sft.jsonl data/chat/smoltalk.train.jsonl --steps 3000
uv run python -m chat --model runs/ternary-bitnet-chat/model_int.npz
```

- **Format**: `chat/prompts.py` `render` builds both the training rows and the harness's prompts, segment by segment, so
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
pool it loses 2. Accuracy is low overall at this size and training (the run sees under a third of the data once).

What to expect: the model learns to take turns, answer briefly and stop. Its knowledge is what pretraining taught it:
from TinyStories, a children's vocabulary and no world facts, so general questions get simple, often wrong answers.
Facts need a model pretrained on broader text: `phase0.train --corpus fineweb-edu` (docs/web_data.md). A run on
another corpus fine-tunes with that corpus's tokenizer and replay text, and without story requests. The integer trainer's checkpoints (`examples/train_int_tensor.tern`) can't be fine-tuned
this way yet. That needs a loss mask in the integer trainer (the float hybrid trainer has one: "Fine-tuning in tern").

## Sampling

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
`delta` (`text`), `done` (`reason`: `stop` / `max` / `length`, `tokens`, `ms`, `tok_s`) or `error`. `GET /api/info`:
the model, its size and context, the backend and default settings. `POST /api/tokenize {"text"}`: ids and pieces.

`POST /v1/chat/completions` takes the OpenAI fields `messages` (system messages become the system text), `max_tokens`,
`temperature`, `top_p`, `seed`, `stream`, `presence_penalty` and `top_k`. It is there so other tools can talk to the
model. The server listens on 127.0.0.1 and has no authentication. Don't expose it with `--host 0.0.0.0` on a shared
network.
