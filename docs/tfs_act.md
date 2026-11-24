# Actions: one host protocol for tools, delegation and messages

This page describes the legacy v1 host JSON protocol. The separate
[native actor v2 architecture](actor_control.md) compiles actor control and frame
materialization into trit weights and has run with the full next6 model on Metal.
Its existing TFS skill token protocols replace the v1 JSON registry explicitly;
the v1 GPU status below does not describe that native execution path.

**Status: a runtime foundation, not a trained combined model.** The protocol, the host runtime, the compiled tool
nets behind one call interface, closed-loop SFT traces, randomized tool-definition episodes with a held-out-family
split, and checkpoint preparation exist and are tested. No checkpoint has been trained on any of it, so nothing here
shows a model using the protocol or generalizing to unseen tools. The compiled decoder's CPU build matches the
reference through `serve=1` (tested on x86-64); the GPU has not been run: see
[What ran, what did not](#what-ran-what-did-not).

| part | file |
|---|---|
| the token block, parser, codecs, `prepare` (vocab growth), SFT documents and data dirs | `tfs/act.py` |
| the tool registry (listing, one call interface, allowlist), tool adapters, actors, the scheduler, decoder adapters | `tfs/act_rt.py` |
| closed-loop traces from an expert script: direct and delegated solutions, varied receive timing | `tfs/act_sft.py` |
| tools from descriptions: randomized definitions per episode, a split holding out whole families | `tfs/act_tooldesc.py` |
| tests; a serve-protocol stand-in on the reference decoder | `tests/test_tfs_act.py`, `tests/act_fake_serve.py` |

## The protocol

The block has S = 16 tokens at ids v0 .. v0 + 15, where v0 is the checkpoint's vocabulary size. All of them start
with `<|act_`, so none collides with another tool block or with the echo's `<|result|>`.

| written by the model (SFT mask 1) | written by the runtime (mask 0) |
|---|---|
| `<\|act_tools\|>` | `<\|act_ret\|>` TEXT `<\|act_end\|>` |
| `<\|act_call\|>` `{"tool": ID or NAME, "arguments": {...}}` `<\|act_end\|>` (also NAME `<\|act_args\|>` JSON) | `<\|act_err\|>` CODE `<\|act_end\|>` |
| `<\|act_spawn\|>` TASK `<\|act_end\|>` | `<\|act_child\|>` ID `<\|act_end\|>` |
| `<\|act_recv\|>` (never blocks), `<\|act_wait\|>` (blocks while a child runs) | `<\|act_msg\|>` FROM `<\|act_sep\|>` TEXT `<\|act_end\|>` |
| `<\|act_answer\|>` TEXT `<\|act_end\|>` (ends the actor; a child's answer goes to its parent's inbox) | `<\|act_status\|>` `running=R done=D failed=F inbox=N` `<\|act_end\|>` |
| `<\|act_cancel\|>` ID `<\|act_end\|>`, `<\|act_think\|>` | |

- **One choice:** the action is the model's next-token distribution, either an opener or any base token (direct
  text). There is no halt head; `<|act_answer|>` ends an actor. Delegation is never required, and half of the
  generated traces solve the task with no spawn.
- **Observable state:** `recv` with an empty inbox answers with the children's status. `wait` suspends the actor
  (no tokens, no work) until a message arrives or every child has ended, then delivers the message or the status. A
  model doesn't need to copy a fixed waiting pattern: what it sees says whether the child is done.
- **Actors:** every actor uses the same policy, so the same weights. Each actor has its own context, decoder cache,
  FIFO inbox, parser and children. A child gets only its task text, and its answer is the one value its parent
  receives. A parent's answer cancels its running children, recursively.
- **Limits** (`act_rt.Limits`), shared across the run:
  - actors and depth;
  - model tokens (work);
  - tool calls;
  - inbox size;
  - field length;
  - reply length;
  - context per actor;
  - turns.
- **Errors:** a malformed action (a runtime token written by the model, a nested opener, a field that is too long,
  a call without arguments) is answered with `<|act_err|>` and recorded in the trace.

## Tools: one listing, one call interface, named in the trace

`Registry(tools, allow=, order=)` lists and calls only the tools the caller allows. It has no per-task routing:
dispatch looks up the tool by name or id and checks the JSON arguments against its schema (required keys, no extra
keys, integer / string / enum types).

**The listing.** `<|act_tools|>` is answered with JSON. Each tool has:
- `id`: a stable id, the first 12 hex of SHA-256 over the canonical JSON definition;
- `name` and `description`;
- `input_schema`, a JSON Schema;
- `returns`.

**The trace.** A call's entry records the tool's name, id, definition (description, schema, returns, and `where`:
host or compiled-net), the parsed arguments, and the result or the error. Older traces logged a slot index only.

| tool | runs | what |
|---|---|---|
| `calc_net_tool(dir)` | **compiled net, numpy** | `examples/wire/calc_net.tern` exported once by the interpreter, run by `tfs/circuit.py`'s incremental decoder on the call in the calculator's own token space; the answer is the net's forced tokens |
| `sort_net_tool(dir)` | **compiled net, numpy** | `examples/wire/sort_net.tern` the same way: sort, desc, uniq, rev, min, max, kth, count |
| `calc_tool()` | host | the calculator spec's operators (`tfs/calc.py` `OPS`, `ND`) |
| `browse_tool(transport, allow_origins)` | host | read-only GET within allowlisted origins (redirects too); text and numbered links by `html.parser`. Tests: `fetch3_sft.Site`, an offline toy site: no sockets |

**Boundary:** the compiled nets run in numpy on the host, in a sandbox token stream (BOS, the call, the forced
answer). They run beside the model, not inside its forward, and not on the GPU. A merged checkpoint's in-weights tools
(`tfs/model.py`, where the nets' readout is summed into the logits) are a separate path. Of the compiled tools, only
calc and sort have adapters here. fs, fetch3, dns, ask and msg would need adapters for their own runtimes (pager,
allowlist, transport).

## reason_more (`<|act_think|>`)

A latent update of the actor's hidden state with the same weights and no external tokens: the recurrence of
docs/latent_reason.md (z += lin(inorm(h)); the last committed slot re-encoded with z added to the residual after
layer L; no position, no cache slot, no context token). Its parameters are an opt-in `STEP/latent/` directory; they
are NEW and UNTRAINED (random or zero), so nothing here shows a model benefits from thinking.

- **Interception.** The scheduler catches a chosen `<|act_think|>` (outside an action) BEFORE it is committed: no
  context entry, nothing fed, the parser untouched. It calls `policy.latent_step(state)`; the actor's next choice
  comes from the step's logits, the same action head (V = the full vocabulary; no separate halt gate): think again,
  call, spawn, recv, answer or text. A real committed token calls `policy.commit(state)` (k = 0; z persists and
  steers the following positions).
- **Budgets.** kmax steps between commits (latent.json), total_max per actor (`latent_total`, default 256) and
  `Limits.max_latent_steps` over the run (default 256). Past any of them the think IS committed and answered
  `<|act_err|> latent_budget`. Each step is one unit of `max_model_tokens` (it is one forward pass, counted as the
  choice that asked for it); the trace logs every step (`think`, latent, k, total) and the run's `latent_steps`.
- **RefPolicy:** `tern/intref_latent.py` (`load`, `new_state` per actor, `apply` before each feed, `reason_step`,
  `commit`). `latent = True` only when the checkpoint has `STEP/latent/`; otherwise think is masked (mask=True).
- **ServePolicy:** at start it sends `latent`. `latent 1 ...` (the binary's own parameters loaded) enables steps:
  `reason temp=0` runs in the serve process (its own update and re-encoding; no z from Python), its `t ID` is the
  next choice. `PRE_latent.npy` goes with each actor's `save` / `load`, so z, k, total and h switch with the cache.
  `latent 0 ...` (old checkpoint) or `error unknown request` (an older binary, tests/act_fake_serve.py) mean
  `latent = False`: a chosen think is committed and answered `<|act_err|> unsupported_latent`.
- **Old checkpoints:** unchanged decoding; think unsupported, never a thought token.
- **Where it runs:** the CPU only, here. In the compiled decoder the z update (one row's inorm + lin of h) is host
  tensor code; the re-encoding is the decoder's own step (CPU; on the GPU route the existing steer_add kernel).
  The GPU route is written by the latent work and NOT run (no GPU); NG > 0 (grouped heads) refuses latent there.
- **Not in SFT documents:** latent steps leave no token, so `A.documents` cannot hold them; training the recurrence
  (BPTT through re-encoded positions) does not exist.

## Decoders

- **`RefPolicy(step)`:** `tern/intref_hybrid_decode.py` as the model. One parameter load. Each actor is a shallow
  copy of a template decoder that shares its weight arrays (`W8`, `e`, gains; the test checks they are the same
  objects) with fresh K/V caches.
- **`ServePolicy(cmd)`:** one `hybrid_int_gen CKPT serve=1` process, so one copy of the weights on the device that
  `TERN_DEVICE` picks. Each actor's cache is a file switched in with `save`/`load`. It is greedy only, one token
  per request, and slow (a cache save and load per actor switch) but uses the existing interface unchanged.
  - **Checked on the compiled CPU binary** (`test_serve_semantics_compiled_raw`): `stop=-1` never stops; `n=1`
    prints one token and leaves it out of the cache (`cached = keep + len(ids)`), so it is fed with the next
    request; `save`/`reset`/`load` restore the positions.
  - Every request passes `keep` = the tokens that actor fed, so anything a device's cache holds past them is
    truncated.
- **Masking.** serve has no per-step mask, so `ServePolicy.masks = False`, and `RefPolicy(mask=False)` is the
  reference with that same behaviour (the parity tests use it). Without a mask, a disallowed choice (a runtime
  token, an opener inside an action, think without latent parameters) goes to the parser and guards and is answered with `<|act_err|>`.
  `RefPolicy(mask=True)` masks those tokens. The run's last trace entry records `masks`. Making serve mask would need
  a `mask=` option in `hybrid_int_gen` (the logits biased before sampling), which is not done.
- A multi-context decoder (rows at different positions) would remove the switching.

## Training data

```sh
uv run python -m tfs.act_sft OUT --v0 V0 --n 400          # byte codec at offset 1 (toy checkpoints, V0 >= 257)
uv run python -m tfs.act_sft OUT --step RUN-act/step_N    # the prepared step's tokenizer.json (act.codec_for)
uv run python -c "from tfs import act; act.prepare('RUN/step_N', 'RUN-act/step_N')"   # E grows by 16 untrained rows
./examples/hybrid_int_train train RUN-act from=RUN-act/step_N data=OUT ...          # not run
```

A real tokenizer works as the codec (`TokenizerCodec`, `codec_for(step)`). Field text never becomes a special
token: `<|` is escaped before encoding, and ids at or past v0 are refused.

`prepare` keeps the old tokens' logits bit for bit (tested). It refuses two-level heads and E in trits. Each
actor's context becomes one document. A trace comes from the real scheduler driving an expert script, so the
runtime's replies and the arrival times are real. The quantum (1–11 tokens per turn) and the receive style (`wait`,
`recv` then `wait`, `recv` polling) vary between traces.

## Robustness

- **serve reads:** every read from the serve process has a deadline (`timeout`). Its stderr goes to a file, so a
  noisy process can't block on a full pipe. A crash, a hang or an early exit raises `ServeError` with the last 2000
  characters of stderr.
- **Tool failures:** a tool's own exception is contained as `tool_failed`, with the exception type only, and the
  call still counts against the budget.
- **Length limits:** a result past its tool's `max_result`, and a reply or listing past `max_reply`, are answered
  with an error (`result_too_long`, `ret_too_long`, ...), never a silent cut.
- **Untrusted text:** field text that would encode to an added or special token is answered `unencodable`.
- **Cleanup:** every terminal path (answer, cancel, context full, budget, run end) releases an actor's decoder
  state exactly once. serve deletes that actor's cache files.
- **Data:** held-out tool-description episodes are written eval-only (`eval.bin`, never `train.bin`). Train and
  valid are split by whole runs, so a parent and its children land on the same side. `act_sft --split` refuses a
  split that holds out add, sub or mul (these traces use them).
- **`prepare`:** validates its paths before copying anything.

## Tools from descriptions

`tfs/act_tooldesc.py` makes episodes whose tools are defined in the context, not in the weights. Each episode has a
target and 1–3 distractors from eight families: add, sub, mul (the calc backend); sort, max, reverse (the sort
backend); upper, length (host). Each tool gets:
- a random name;
- a paraphrased description;
- random argument names, so a fresh schema and id;
- a shuffled listing order.

The expert lists the tools, calls the target in the common form (by id or by name, at random) and answers with the
result.

`make_split(seed, heldout_groups, heldout_families)` holds out whole families or groups. A held-out family is never
a target or a distractor in a train episode (tested). `--which heldout` builds the test episodes.

```sh
uv run python -m tfs.act_tooldesc split SPLIT.json --heldout-groups text
uv run python -m tfs.act_tooldesc data OUT --split SPLIT.json --which train --n 2000 (--v0 V0 | --step STEP) [--nets DIR]
```

**Not done:** training on these episodes and measuring held-out-family accuracy. Natural-language task text has
little variety; there are only eight families, and their executions are fixed functions (new behaviour still needs a
compiled net, a general interpreter such as `tfs/vm.py`, or a host tool).

## What ran, what did not

- **Ran here** (Linux x86-64 box, CPU, no GPU, no torch): `pytest tests/test_tfs_act.py`: 37 passed, 6 opt-in
  skipped. With `TERN_ACT_SERVE_BIN=TERN_ACT_LATENT_BIN=<compiled hybrid_int_gen with the latent requests>`
  (`TERN_DEVICE=cpu`): **43 passed**; together with tests/test_hybrid_latent.py and tests/test_steer.py (the latent
  work's opt-in binaries set): 92 passed, 11 skipped (test_steer's compiled / other-checkpoint cases). The tests cover:
  - the parser;
  - the registry: schema, ids, allowlist, the common form;
  - the compiled calc and sort nets against their specs;
  - browse on the offline site;
  - the scheduler with traces, limits, cancellation and malformed actions;
  - `prepare` and the old-logit check;
  - the BPE tokenizer codec;
  - reference actors with shared weights and isolated caches;
  - tool-description episodes and the split;
  - serve parity against the reference (fake serve, and the compiled CPU decoder), one and two actors;
  - reason_more: capability (old checkpoint, latent/ checkpoint, fake serve / older binary), interception before
    commit, kmax / total / run budgets, accounting, a hand replay with tern/intref_latent.py, and the compiled
    decoder's own `reason` against the reference with repeated steps, a kmax refusal and two actors switched.
- **The box build:** `clang` came from the `ziglang` wheel (`python -m ziglang cc`, with `-march=native`) and SIMDe
  0.7.6 headers, in a wrapper passed as `TERN_CC`. Without `-march=native`, SIMDe's native aliases collide with
  `immintrin.h`.
- **Not run:**
  - the GPU (no GPU here): run the `compiled` cases on the Mac with `TERN_DEVICE=gpu`;
  - training of any kind (the latent parameters are untrained);
  - check.py.
- **GPU arithmetic:** the existing contract of [integer_hybrid.md](integer_hybrid.md) and
  [gpu_training.md](gpu_training.md) applies: integer results, bit-identical to the CPU, with documented bounded
  float-assisted operations (matrix units, estimates corrected exactly, `gpu_fail` on a broken bound).
