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
| `ask_copy` | first (−1, before the filesystem) | inside the conversation's own answer: the copy, then `<\|ask_done{k+1}\|>` | 490 wires, 301 ReGLUs, 4 heads, 15 levels (493, 303 with quoting) |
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
a depth-1 opener at the top (it has to tell from a token after BOS which depth it is at): 2 of the first 5 held-out
2-hop questions went to `<|ask_err|>` on the first fine-tune. With it that error is impossible.

### Checked against the spec

The tests (`tests/test_tfs_ask.py`) were written but not run in the container this was written in (testing is
left to the Mac's `scripts/check.py`); the same checks were run as scratch scripts while writing, with the counts
below.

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
<|assistant|> <|ask1|> what is the pet of sam ? <|ask_end|> [<|ask_ans1|> buddy . <|ask_done1|>]
              <|ask1|> what is the color of buddy ? <|ask_end|> [<|ask_ans1|> white . <|ask_done1|>] white . <|end|>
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
    from=build/tfs_ask/merged3/step_01465 tokens=650000         # then from=tuned/step_00159 into tuned2, 650k more
# fs_data: build/tfs_toy2/sft_data with this tokenizer; copy tools.json, tfs/, ask*/ into the tuned step (copy_tools)
# (The run trained from a merge made before the mask part existed, build/tfs_ask/merged: the same E, the same ids;
# merged3's nets, which depend only on LO, V and D, were copied in afterwards. The training data does not depend on
# the nets.)
uv run python -m tfs.ask_sft score build/tfs_ask/tuned2/step_00159 [--no-tools] [--which train] [--temp 1.0]
uv run python -m tfs.ask_sft demo build/tfs_ask/tuned2/step_00159
```

The data: 6,000 top-level sessions (1-2 turns: 25% one-hop, 60% multi-hop, 15% small talk) and the 13,986
sub-conversations under them, 734k tokens (250k trained). The fine-tune: 75% this data, 25% the filesystem's own SFT
data, 2 × 650k tokens (159 + 159 steps, 5.3 min each on 2 cores at ~2,050 tok/s), masked val loss 0.029, then 0.022.

Before the fine-tune the merged model answers a question with a filesystem call or words (its only tool): no call.
After it, every one-hop fact (20) and the multi-hop questions at the top level, through the runtime (each fresh
conversation a new decoder of the same model; a budget of 16 calls and 1,024 tokens per question). *answer* = the
reply's last words are the true value (for 4 hops: "i can not tell ."):

| questions | with the tool, greedy | the same model alone (`--no-tools`) | with the tool, T = 1 |
|---|---|---|---|
| 1 hop (20, all trained) | 100% (20 / 20) | 100% (20 / 20) | 100% |
| 2 hops, held out (6) | 83% (5 / 6) | 0% | 83% (5 / 6) |
| 3 hops, held out (6): nested to depth 2 | 83% (5 / 6) | 0% | 83% (5 / 6) |
| 4 hops, held out (6): needs depth 3 | 100% (6 / 6) say they can't tell | 0% | 100% |
| 2 / 3 / 4 hops, trained (14 each) | 100% / 100% / 100% | 0% / 0% / 0% | 93% / 93% / 93% |
| forced tokens = the composite spec's | 100% (468 held out; 1,092 trained) | n/a | 100% (484; 1,068) |
| positions where no tool fires, logits = the base's (reserved tokens and other depths' openers B · nb below) | 100% (944; 1,856) | n/a | 100% (938; 1,832) |
| calls run per question: 2 / 3 / 4 hops | 2 / 4 / 2 | 0 | 2 / 3.8 / 2 |
| deepest conversation run | 2 (never 3) | | 2 |
| calls answered `<\|ask_deep\|>` | 6 / 6 and 14 / 14 4-hop questions | | |

The two held-out misses are the model's restatement at the top: every sub-call was right and the last answer was
copied in exactly (`<|ask_ans1|> mom . <|ask_done1|>`), and the model then wrote "kim ." (`friend of the friend of
alex`, `friend of the friend of the friend of kim`). Alone, the model writes the same first call and then, with
nothing answering it, continues the call's text ("friend of dad .").

Before the mask existed (the first fine-tune, 159 steps, no mask): 2 of the first 5 held-out 2-hop questions opened a
call with the wrong tag (`<|ask2|>` at the top, `<|ask3|>`), which the call part answered `<|ask_err|>`; the same
checkpoint with the mask added (no retraining): 2-hop 5 / 6, 3-hop 3 / 6, 4-hop 6 / 6. The second fine-tune fixed the
3-hop sub-conversations that had answered a 2-hop question directly instead of splitting it.

### The depth limit and the budget, held

`tfs.ask_sft demo` (build/tfs_ask/tuned2/step_00159):

- **Depth.** "what is the color of the pet of the friend of the friend of mom ?" (4 hops):
  `<|ask1|> what is the pet of the friend of the friend of mom ? <|ask_end|> <|ask_ans1|> <|ask2|> what is the friend
  of the friend of mom ? <|ask_end|> <|ask_ans2|> <|ask3|> what is the friend of mom ? <|ask_end|> <|ask_deep|> i can
  not tell . <|ask_done2|> i can not tell . <|ask_done1|> i can not tell .` Conversations run: one at depth 1, one at
  depth 2; the depth-2 one's call got `<|ask_deep|>` from the net and nothing ran at depth 3.
- **Teacher-forced**, whatever the model would write: in a depth-2 conversation `<|ask3|> ... <|ask_end|>` →
  `<|ask_deep|>`; at depth 0 `<|ask2|>` or `<|ask3|>` → `<|ask_err|>`; at depth 1 `<|ask1|>` → `<|ask_err|>`. The
  runtime was asked 0 times in all four.
- **Calls.** "what is the color of the pet of the friend of kim ?" (3 hops, 4 calls) with a budget of 16 calls: 4 run,
  28 tokens generated, "white ." (right). With 2 calls: the third call (the depth-1 conversation's second) is answered
  `<|ask_fail|>`, 2 run, and "i can not tell ." goes up to the top. With 0 calls (the chat's default): the first call
  is `<|ask_fail|>`, nothing runs.
- **Tokens.** With 3 tokens: the first call's reply is cut after 3 tokens (`<|ask_ans1|> <|ask2|> what is <|ask_cut|>
  <|ask_done1|>`: the reply had begun its own call), the second call starts with none left and is cut empty; 3 tokens
  generated in all. The model has never seen a cut answer in training and guesses at the top ("blue .": wrong), but the
  budget held.
- **Quoting.** In the 3-hop context, 4 `<|ask_end|>` tokens: 2 written at the top (2 calls run from there) and 2 inside
  the copied depth-1 answer (the depth-1 conversation's own calls, already run there): 4 runs in the whole tree, none
  for the quoted ends.
- **The chat backend** (`TfsBackend`, two turns): without `--ask` every call is answered `<|ask_fail|>`; with
  `--ask` (8 calls, 512 tokens) the calls run, and in the second turn the first turn's two answers are taken from the
  context at the prefill (`from_context`), nothing re-run, and the budget charged for them.

## Quoting

The copy part outranks every tool, so nothing *runs* on a copied answer; but a tool whose state is a function of the
whole context (the filesystem) used to see a copied `<|fs_write|> ... <|fs_end|> <|fs_new_k|>` as a write once it was
in the context: a file a sub-conversation wrote appeared in the caller's filesystem after the copy. Since agent
messaging ([tfs_msg.md](tfs_msg.md)), everything inside a copy is quoted, writes included: the block gains
`<|ask_q|>` (after `<|ask_eot|>`, S = 4D + 8), and the copy part forces it in place of every token of another tool's
block (an id ≥ V0 outside the ask block; its `QUOTE` flag read through the copy head, one more case bit, `c_quote`).
The answer's own nested calls (deeper tags) are copied as they are, as before. The spec (`Spec`) and the runtime are
unchanged otherwise.

- **New merges quote** (`tfs.merge --tools ask`; `--ask-no-quote` for the old layout). A step merged before (tools.json
  without `"quote"`) keeps the old behaviour until it is merged again with `--tools ask`: its block, if it is the last
  one, grows by `<|ask_q|>` in place (the old ids and logits unchanged: E gets one row, `--check` passes), as the
  filesystem's block grew for delete.
- The toy run's checkpoint upgraded this way (build/tfs_ask/tuned2/step_00159 → build/tfs_msg/askq/step_00159, no
  retraining; the model never writes `<|ask_q|>`, it is only forced) scores exactly as before on the held-out
  questions (2 / 3 / 4 hops 5 / 6, 5 / 6, 6 / 6; forced 468 / 468 = the spec's, silent 944 / 944 = the base's).
- Teacher-forced, a sub-call's answer `<|fs_write|> color <|fs_text|> red <|fs_end|> <|fs_new_0|> white .`: before,
  copied as it is and the caller's filesystem holds `color = red`; after, copied as `<|ask_q|> color <|ask_q|> red
  <|ask_q|> <|ask_q|> white .` and the caller has no file.
- This is a change in behaviour: a sub-call can no longer leave notes in its caller's filesystem. If that is wanted
  for some use (a helper sub-call that writes), it would have to be an explicit, separate tool action, not a side
  effect of copied text.

## Limits and next steps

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
