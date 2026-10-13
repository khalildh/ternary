# Chat harness

A browser chat client for the integer-only ternary transformer: the model the benchmark suite measures with
`examples/modelbench_int.tern` (any `load_imodel` .npz: a float-free trainer checkpoint, or a float model quantized
by `phase0.check_forward_int`).

```sh
uv run python -m chat --model data/int_train/model.npz        # then open http://127.0.0.1:8000
uv run python -m chat --model m.npz --backend ref --port 8001  # --tokenizer (default data/tokenizer.json), --host
```

**Chat** mode shows the conversation as a transcript (`User: ...` / `Assistant: ...`) and **Complete** mode continues
your text. A base model trained on TinyStories only continues the transcript as a story; to get answers, fine-tune it
on dialogue first ([below](#fine-tuning-for-chat)).

## Pieces

| file | role |
|---|---|
| `examples/chat_int.tern` | generation in tern: reads prompt token ids, samples, prints a line per token (protocol in its header) |
| `examples/int_decode.tern` | the decoder with a KV cache as a module (`D.new`, `D.step`, `D.reset`); `modelbench_int.tern` uses it too |
| `chat/engine.py` | backends (below) and `TextStream`: token ids to text deltas, holding back split UTF-8 characters and stop strings |
| `chat/sampling.py` | the tern sampler in Python, for the reference backend |
| `chat/prompts.py` | the tokenizer, chat / complete prompts, dropping the oldest turns to fit the context |
| `chat/server.py` | HTTP server: the client, `/api/*`, a minimal OpenAI-style `/v1/chat/completions` |
| `chat/static/index.html` | the client: one file, no dependencies; settings and the conversation are kept in the browser |

Backends (`--backend`):

- `compiled`: `examples/chat_int.tern` built into `build/chat_int` (rebuilt when its sources change; ARM64 macOS).
  One process per reply. Its stdout is a pseudo-terminal, so tokens arrive as they are printed.
- `interp`: the same program in the interpreter. Slow on a real vocabulary (it loops over 8192 logits per token), but
  it runs anywhere.
- `ref`: the integer reference in numpy (`tern/intref.py` `Decoder`) with `chat/sampling.py`. It needs no compiler.
- `auto` (default): `compiled` on ARM64 macOS, else `ref`.

**The integer hybrid**: `--model RUN/step_NNNNN` (a checkpoint directory of `examples/hybrid_int_train.tern`, with
`RUN/cfg.npy`) opens the hybrid instead: `compiled` / `interp` run `examples/hybrid_int_gen.tern` (built into
`build/hybrid_int_gen`), `ref` its spec `tern/intref_hybrid_decode.py`. Its sampler is integer (temperature in Q16,
top-k; top-p and the penalty are not used) and draws from the trainer's counter-based PRNG, so the backends give the
same reply for a seed (docs/integer_hybrid.md "Decoding").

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
- Progress prints the masked validation loss and greedy replies to a few fixed questions every `--eval-every` steps.

What to expect: the model learns to take turns, answer briefly and stop. Its knowledge is what pretraining taught it:
from TinyStories, a children's vocabulary and no world facts, so general questions get simple, often wrong answers.
Facts need a model pretrained on broader text: `phase0.train --corpus fineweb-edu` (docs/web_data.md). A run on
another corpus fine-tunes with that corpus's tokenizer and replay text, and without story requests. The integer trainer's checkpoints (`examples/train_int_tensor.tern`) can't be fine-tuned
this way yet. That needs a loss mask in the tern trainer.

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

`chat/sampling.py` does the same float operations in the same order with tern's generator (`tern/stdlib.py`), so all
three backends give the same reply for the same seed and settings. `tests/test_chat.py` checks this for the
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
