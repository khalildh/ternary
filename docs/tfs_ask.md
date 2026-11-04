# The ask tool: the model calls itself

The integer model gets a **self-call** tool on the pattern of [tfs_tools.md](tfs_tools.md) and the runtime of
[tfs_fetch.md](tfs_fetch.md): the model writes a question, a runtime starts a fresh conversation holding only that
question, runs the same merged model on it, and pages the reply back; a compiled net forces an exact copy of it into
the caller's context, then a done token, and the caller goes on. Calls nest: a reply may ask its own questions. The
depth limit is **in the weights** (every call token carries its depth, and the net answers a call beyond the limit with
an error token whatever the model or the runtime does); a per-conversation **budget** of calls and generated tokens is
in the runtime (a flag sets it, nothing in the context can raise it).

| part | file |
|---|---|
| the net, three parts on one token block: call, copy, mask; silence theorems | `examples/wire/ask_net.tern` |
| the spec, token layout, the net's embedding, the net with one answer at a time, the tools' entries | `tfs/ask.py` |
| the runtime: fresh conversations, the budget, the depth again, prompt and answer checks, the pager, the prefill | `tfs/ask_rt.py` |
| the toy run's SFT data, the evaluation through the runtime, the depth / budget demonstration | `tfs/ask_sft.py` |
| the hook in the merged decoder, companions in the toolset, the merge flag, the chat flags | `tfs/model.py`, `tfs/tools.py`, `tfs/merge.py`, `tfs/chat.py`, `chat/__main__.py` |
| tests (net vs spec, the mask, paging, the merged model with the runtime, the chat backend) | `tests/test_tfs_ask.py` |

```sh
uv run python -m tern examples/wire/ask_net.tern LO V D PART OUT     # PART: call | copy | mask; theorems, export
uv run pytest -q tests/test_tfs_ask.py
uv run python -m tfs.merge RUN/step_N RUN-a/step_N --tools ask [--ask-depth 2] --check 3
uv run python -m chat --model RUN-a/step_N --backend ref --ask [--ask-calls 8 --ask-tokens 512 --ask-max-answer 128] \
    [--ask-log asks.jsonl]                       # off without --ask: every call answered <|ask_fail|>, nothing run
```

## The protocol

The block is S = 4D + 7 tokens (D the depth limit, 2 by default: 15 tokens):

| tokens | who writes them |
|---|---|
| `<\|ask1\|>` .. `<\|ask{D+1}\|>`, `<\|ask_end\|>` | the model |
| `<\|ask_ans1\|>` .. `<\|ask_ans{D}\|>`, `<\|ask_done1\|>` .. `<\|ask_done{D}\|>`, `<\|ask_err\|>`, `<\|ask_deep\|>` | the net (reserved: only forced) |
| `<\|ask_fail\|>`, `<\|ask_cut\|>` | the runtime, in an answer (reserved; the net copies them) |
| `<\|ask_ctx1\|>` .. `<\|ask_ctx{D}\|>` | the runtime: the first token after BOS of a depth-k conversation |
| `<\|ask_eot\|>` | the end of a paged answer in the copy head (never in a context) |

```text
in a conversation of depth k (the tag of its <|ask_ctx{k}|>; 0 without one, the user's conversation):
<|ask{t}|> PROMPT <|ask_end|>  ->  <|ask_ans{t}|> ANSWER <|ask_done{t}|>    t = k + 1 <= D: ANSWER copied exactly
                               ->  <|ask_deep|>                              t = k + 1 = D + 1: beyond the limit
                               ->  <|ask_err|>                               a wrong tag, PROMPT not 1..128 tokens,
                                                                             no open call
```

The fresh conversation the runtime starts for a call to depth t is

```text
BOS <|ask_ctx{t}|> <|user|> PROMPT <|end|> <|assistant|>   ...the reply, up to <|end|>
```

and ANSWER is that reply (without `<|end|>`), as the runtime pages it in: `[<|ask_fail|>]` if the runtime refused the
call (the budget, a prompt with the chat template's tokens in it), with `<|ask_cut|>` last if the reply ran out of
tokens. A reply's own calls stay in it, with their answers: their tokens are tagged one level deeper.

The spec (`tfs/ask.py` `Spec`) is positional, as the fetch tool's: at `<|ask_end|>` the response's first token; while
the latest `<|ask_ans{k+1}|>` / `<|ask_done{k+1}|>` is the ans, at d, position p is forced to answer[p − d] and
`<|ask_done{k+1}|>` at p − d = len(answer). The answer comes from a callback (the runtime's), asked when
`<|ask_ans{t}|>` follows a valid call.

Why the tags. A conversation has to tell its own answers from the ones copied inside them, and a call it writes from a
call quoted in a copy. Hard attention can't count brackets (docs/tfs_json.md "Why the state is in the tokens"), so the
depth goes into the token identity, as the JSON mask's brackets carry theirs: a depth-k conversation's calls are
`<|ask{k+1}|>`, its answers `<|ask_ans{k+1}|>` .. `<|ask_done{k+1}|>`; everything a copied answer holds is tagged
k + 2 or deeper (or is a call at level k + 1 that the sub-conversation got `<|ask_err|>` for, which the copy quotes).
One index head finds the latest ans / done of the conversation's own tag, so copy mode is exact however deeply the
copied answers nest.

## The net

`examples/wire/ask_net.tern`, on `toolnet.tern`, in three parts that the arbiter ranks differently (tfs/tools.py lists
`ask` with its `companions`, `ask_copy` and `ask_mask`, which have no tokens of their own; `Toolset.plan` adds them
with it). For the toy layout (V = 410, D = 2):

| part | priority | what it does | size |
|---|---|---|---|
| `ask_copy` | first (−1, before the filesystem) | inside the conversation's own answer: the copy, then `<\|ask_done{k+1}\|>` | 489 wires, 301 ReGLUs, 4 heads, 15 levels |
| `ask` | last (7) | at `<\|ask_end\|>`: ans / deep / err | 108 wires, 52 ReGLUs, 4 heads, 10 levels |
| `ask_mask` | (a mask: off wherever a tool forces) | denies every opener but `<\|ask{k+1}\|>` | 89 wires, 38 ReGLUs, 3 heads, 5 levels |

1. `ctx`: the latest `<|ask_ctx|>` (its tag k, 0 at BOS); `last_mark`: the latest ask marker (an opener? its tag, its
   position);
2. `prev_mark` (an abs head on pos − 1): the call is open, its tag t, its position c; `ans_done`, an index head on the
   one-hot of k + 1 over the ans / done tokens' tags: copy mode (the latest of its tag is an ans) and its position a;
3. call: L = pos − c − 1, `valid` = end ∧ open ∧ [t = k + 1] ∧ 1 ≤ L ≤ 128 ∧ ¬copy; `c_err` = end ∧ ¬valid ∧ ¬copy,
   `c_deep` = valid ∧ [k + 1 = D + 1], `c_ans_t` = valid ∧ [k + 1 = t]; copy: an abs head on VB + (pos − a) (VB = 16384:
   the paged answer's virtual positions) reads the token's code and whether it is `<|ask_eot|>`; `c_copy` = copy ∧
   ¬eot, `c_done_t` = copy ∧ eot ∧ [k + 1 = t];
4. the output code is Σ case · code(token) (the copied code bits gated by `c_copy`).

**The depth limit is in the weights.** A depth-D conversation's call is `<|ask{D+1}|>`, and the call part answers it
with `<|ask_deep|>`: no ans, so the runtime is never asked (the pager only acts on a forced ans that survived the
arbiter). No conversation deeper than D can start, because only an ans starts one. A call with another tag is
`<|ask_err|>`, and the mask makes the model write only the right tag (below), so a model cannot skip a level either.

**Silence.** The file proves `and_off`, `eq_bit`, `gated`, `not_fired` and `one_case` when it loads: every call case is
an AND with the token's `<|ask_end|>` flag among its inputs, every copy case an AND with copy mode, so at every other
position the code and fire are exactly 0 and the readout leaves the base logits alone (reserved tokens B · nb lower),
and at most one case is 1. **Quoting.** Inside a copy the call part is silent (¬copy in every call case): an answer
holding `<|ask1|> ... <|ask_end|>` (a call the sub-conversation had answered `<|ask_err|>`, which is a valid call at the
caller's level) is copied, not run. And the copy part outranks every tool, so no other tool runs on a copied answer
either (a copied `<|fs_end|>` or `<|calc_eq|>` is a copied token, not a call the caller's tools answer): the copy is
exact whatever the caller's state. The call part is last, so a call that the filesystem quotes (a file read back
whose text holds a call) is not run (`test_quoted_by_the_filesystem`), as for the calculator and fetch.

**The mask.** `ask_mask` is a masking part (tfs/tools.py's mode, docs/tfs_json.md): active everywhere, its classes
are every token but the openers (never denied) and each opener `<|ask{t}|>`, denied unless t = k + 1. So at depth k the
model can write only `<|ask{k+1}|>`: at the top `<|ask1|>`, at depth D only `<|ask{D+1}|>`, which is answered
`<|ask_deep|>`. Where any tool forces the mask is off, as every mask is. Without the mask the toy model sometimes wrote
a depth-1 opener at the top (it has to tell from a token after BOS which depth it is at): 2 of 6 held-out 2-hop
questions went to `<|ask_err|>` on the first fine-tune. With it that error is impossible.

### Checked against the spec

- Edge cases (`test_examples`, `test_answer_with_calls_is_quoted`): a call at each depth (ans or deep), a wrong tag
  (every other one), an empty prompt, 129 tokens (128 is fine), a stray end, a marker inside the prompt; an answer
  holding a call at the caller's level, an err'd call and a deeper call with its answer: copied, then the same call
  written by the model runs.
- Random sessions at depths 0, 1, 2 (`test_sessions`; 12 sessions, 6 calls each, a quarter malformed, answers with
  calls inside them, failed and cut ones): at every position each part forces the spec's token or is exactly silent,
  and every read the output depends on is exact (the marker heads everywhere, the copy at every copied position).
  In the run written for this page: 72 forced call tokens, 246 copied ones, and every depth-2 call deep.
- The mask against `MaskSpec` at every position of 9 sessions (672 positions; `test_mask`).
- The incremental decoders, the copy part paged at each answered call, equal the forward (`test_decoder_paging`).

## The runtime

`tfs/ask_rt.py`. `Asker.ask(prompt, depth)` → (answer ids, record); the `Pager` sits on a merged decoder (`dec.ask`):
after a step at which the call part's ans survived the arbiter, it reads the prompt from the context, asks, and pages
the answer into the copy part's head. Each fresh conversation gets its own decoder with its own Pager one level deeper
(and the caller's fetch runtime, if any), so calls nest by recursion, all on one budget.

1. **The depth again**: the runtime refuses a depth outside 1..D and a tag that is not its own depth + 1 (both
   unreachable through the net; defense in depth).
2. **The budget** (`Budget(calls, tokens)`): a call takes one call; a token the fresh conversation samples takes one
   token (a token the copy part forced, a nested answer being copied, was paid for where it was generated). A call
   with no calls left is answered `[<|ask_fail|>]` and nothing runs; a reply that runs out of tokens stops there and is
   cut (`<|ask_cut|>`). One budget covers the whole tree under a conversation. In the chat, a conversation's context
   already holds the calls and answers of its earlier turns, and `usage(context)` charges them again at every turn
   (every `<|ask_ans|>` in it, and the tokens of its outermost answers: an upper bound), so the budget is per
   conversation, not per reply. The model cannot raise it: it is not in the context.
3. **One answer**: at most `max_answer` tokens (128), cut there.
4. **The prompt**: 1..128 tokens, none of them the chat template's (BOS, `<|user|>`, `<|assistant|>`, `<|end|>`,
   `<|system|>`) or the tool's block, else `<|ask_fail|>`. So a prompt cannot open a second turn in the fresh
   conversation or claim a depth.
5. **The answer**: the reply up to `<|end|>` (or any other chat-template token), without the tool's tokens a reply at
   that depth cannot hold (a ctx token, `<|ask_eot|>`, ans / done of the caller's tag or lower).
6. **Sampling**: greedy, or the caller's sampler: the chat passes its own (temperature, top-k, seed; each fresh
   conversation its own row of the PRNG).
7. **Prefill**: the chat feeds the whole conversation again at every turn. `Pager.known` is the context being fed: at
   a call whose answer is already in it, the answer is taken from there (exactly what was copied before), nothing runs,
   and nothing more is charged (`test_prefill_from_context`).

Every call is recorded (`dec.asked`, the chat's state panel, `--ask-log`): depth, prompt, answer, tokens generated,
nested calls, cut, error, SHA-256 of the answer's ids.

**Off by default**: the chat backend of a model with the tool makes its runtime with a budget of 0 calls unless `--ask`
is given, so every call is answered `<|ask_fail|>` and the model sees that it failed. (A Pager is always attached: the
copy part needs a paged answer to copy.)

## A toy run: questions split into sub-questions

`tfs/ask_sft.py` teaches the toy filesystem model (build/tfs_toy3: d128 L4, the 256-token word-level tokenizer, the
139-token filesystem) to answer multi-hop questions over a fixed world of facts (5 people, each with a friend and a
pet; each pet with a color and a food: 20 facts) by asking itself:

```text
<|user|> what is the color of the pet of sam ? <|end|>
<|assistant|> <|ask1|> what is the pet of sam ? <|ask_end|> [<|ask_ans1|> max . <|ask_done1|>]
              <|ask1|> what is the color of max ? <|ask_end|> [<|ask_ans1|> black . <|ask_done1|>] black . <|end|>
```

The rule: a question of n > 1 hops asks its inner (n − 1)-hop question, then the last hop on that answer; one hop is
the fact. So a 3-hop question nests to depth 2, the depth-1 conversation asking its own two questions, and its answer,
copied back, holds them (quoted):

```text
<|ask1|> what is the friend of the friend of kim ? <|ask_end|>
  [<|ask_ans1|> <|ask2|> what is the friend of kim ? <|ask_end|> <|ask_ans2|> alex . <|ask_done2|>
                <|ask2|> what is the friend of alex ? <|ask_end|> <|ask_ans2|> dad . <|ask_done2|> dad . <|ask_done1|>]
<|ask1|> what is the pet of dad ? <|ask_end|> [<|ask_ans1|> bella . <|ask_done1|>] bella . <|end|>
```

A 4-hop question would need depth 3: the depth-2 conversation's call is answered `<|ask_deep|>` by the net, it says
"i can not tell .", and that goes back up. A failed call (`<|ask_fail|>`) is answered the same way. Every
sub-question is a training conversation of its own at its depth (`<|ask_ctx{d}|>` after BOS). The multi-hop
(chain, person) pairs are split 70 / 30; the 30% are never asked at the top level in training.

```sh
uv run python -m tfs.merge build/tfs_toy3/tuned/step_01465 build/tfs_ask/merged3/step_01465 --tools ask --check 2
uv run python -m tfs.ask_sft tokenizer --src build/tfs_ask/merged3/tokenizer.json --out build/tfs_ask/tokenizer.json
uv run python -m tfs.ask_sft data --tokenizer build/tfs_ask/tokenizer.json --out build/tfs_ask/sft_data --sessions 6000
TERN_THREADS=2 TERN_DEVICE=cpu nice -n 10 taskset -c 2,3 build/bin/hybrid_int_train train build/tfs_ask/tuned \
    eval_tokens=8192 sources=build/tfs_ask/sft_data:0.75,build/tfs_ask/fs_data:0.25 data=build/tfs_ask/sft_data \
    from=build/tfs_ask/merged/step_01465 tokens=650000          # then from=tuned/step_00159 into tuned2, 650k more
# fs_data: build/tfs_toy2/sft_data with this tokenizer; copy tools.json, tfs/, ask*/ into the tuned step (copy_tools)
uv run python -m tfs.ask_sft score build/tfs_ask/tuned2/step_00159 [--no-tools] [--which train] [--temp 1.0]
uv run python -m tfs.ask_sft demo build/tfs_ask/tuned2/step_00159
```

The data: 6,000 top-level sessions (1-2 turns: 25% one-hop, 60% multi-hop, 15% small talk) and the 13,986
sub-conversations under them, 734k tokens (250k trained). The fine-tune: 75% this data, 25% the filesystem's own SFT
data, 2 × 650k tokens (159 + 159 steps, 5.3 min each on 2 cores at ~2,050 tok/s), masked val loss 0.029, then 0.022.

RESULTS

## Limits and next steps

- **Copied answers can still feed state-keeping tools.** The copy part outranks every tool, so nothing *runs* on a
  copied answer; but a tool whose state is a function of the whole context (the filesystem) sees a copied
  `<|fs_write|> ... <|fs_end|> <|fs_new_k|>` as a write once it is in the context. A sub-conversation starts with no
  files and no mount, so a file it writes appears in the caller's filesystem after the copy. Whether that should be
  allowed (a sub-call as a helper that leaves notes) or stripped by the runtime is not decided; the toy run has no
  file writes in sub-calls.
- **Fresh conversations are fresh**: no mount, no files, no history. A question has to carry everything the
  sub-conversation needs (here the facts are in the weights, so the question alone is enough).
- The runtime runs calls one after the other, synchronously inside the decoder step; nothing is parallel, and a deep
  tree of long answers is slow on the reference decoder.
- The budget's token count of earlier turns is an upper bound (it charges an answer's whole length, nested copies
  included); a conversation that hit it in one turn cannot call again in the next.
- The toy world is tiny (6 held-out questions per hop count); the numbers say the mechanism works and the depth and
  budget hold, not how well a real model decomposes questions. With a real tokenizer the call is ordinary text between
  the block's tokens; that run has not been done (no trained checkpoint with a real tokenizer in this container).
- Like every tool here, the nets run in numpy beside the reference decoder, not in the compiled decoder.
