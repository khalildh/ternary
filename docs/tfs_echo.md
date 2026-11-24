# The echo tool: the model never retypes a tool's result

Every [compiled tool](tfs_tools.md) is exact: the calculator's digits, the speller's letters, the list tool's lists,
the interpreter's result are the spec's at every position. But in every toy run the model then *restates* the result
in its own words, by retyping it, and that is where the answers went wrong: the calculator 80.1% (the call right
98.8%), the list tool's restatement 86.2% of what the tool forced, the speller's spelled and reversed words 32 / 46 and
59 / 75, messaging's lists 66.7%, and the interpreter on inputs past its training range 1.1%, although the net ran
every program exactly ([tfs_vm.md](tfs_vm.md): the model restated a different number).

The echo removes the retyping. The model writes one token, `<|result|>`, and a compiled net forces an exact copy of
the latest tool result's **answer span**, then `<|result_end|>`, and the model goes on:

```text
<|user|> what is sum 5 0 ? <|end|>
<|assistant|> <|run|> set b 5 dig b 0 add a b sub b 1 jnz b 2 <|go|> [0 =b @1 5 0 =b @2 ... <|vm_halt|> 1 2 7 5 <|vm_done|>]
              is <|result|> [1 2 7 5 <|result_end|>] . <|end|>                                    [..]: forced
```

| part | file |
|---|---|
| the net: hard-attention copy, silence theorems | `examples/wire/echo_net.tern` |
| the spec, the layout, the declarations gathered from a toolset, the net's embedding, the tool's entry, SFT helpers | `tfs/echo.py` |
| span declarations (`Span`, `SPANS`, `spans_of`), `KINDS["echo"]`, the toolset's `bind` | `tfs/tools.py` |
| the drivers restating through it | `tfs/calc_sft.py`, `tfs/sort_sft.py`, `tfs/spell_sft.py`, `tfs/vm_sft.py`, `tfs/bignum_sft.py`, `tfs/msg_sft.py` (+ `tfs/msg_eval.py`) |
| tests | `tests/test_tfs_echo.py` |

```sh
uv run python -m tern examples/wire/echo_net.tern LO V G QUOTES [OUT]      # theorems, stats, export
uv run python -m tfs.merge RUN/step_N RUN-e/step_N --tools echo --check 3  # add the echo to a merged (tuned) step
uv run pytest -q tests/test_tfs_echo.py
```

## The protocol

The block is three tokens, after every other block:

| token | who writes it |
|---|---|
| `<\|result\|>` | the model |
| `<\|result_end\|>`, `<\|result_none\|>` | the net (reserved: only forced) |

```text
<|result|>  ->  SPAN <|result_end|>     the latest tool result has a declared answer span, and no <|result|> inside it
            ->  <|result_none|>         anything else: no result yet, the latest result has no span (an error, an
                                        ack, a list of files, a tool that declares none), or its span holds a <|result|>
```

**The latest result** is the latest *result marker* before `<|result|>`: every forcing tool's reserved tokens except
the span opens, plus the span closes. If it is a declared close, the span is the tokens strictly between it and the
latest open of the same span group, unless one of that group's breaks came after the open. So `<|result|>` after a
calculator error, a filesystem write's ack or an interpreter error is `<|result_none|>`, never an older answer.

**The end marker.** The echo ends with a forced `<|result_end|>` rather than going straight back to free text. It
costs one token and buys three things: the echo is itself a span (group 0: `<|result|>` .. `<|result_end|>`), so the
latest result after an echo is the echo, and echoing it again gives the same text; it is a result marker, so nothing
older can be echoed past it; and it separates the copy from what the model writes next (a copied fragment of a call
cannot be continued into a live call by a token that happens to complete it: the calculator, the speller, the list
tool and the interpreter all reject a non-digit / non-word token inside a call).

## Answer spans, declared per tool

A tool declares its spans in `tfs/tools.py` (a method `echo_spans()` on the tool, or an entry in `SPANS`): a `Span`
is the opens, the closes, the breaks (tokens that, after the open, mean the close ends something else), the lead (a
first token skipped) and whether the span quotes text copied from elsewhere.

| tool | span | breaks | quotes |
|---|---|---|---|
| filesystem | between `<\|fs_data\|>` and `<\|fs_done\|>` (a read's text, as stored) | every other filesystem token (a list also ends with done) | yes |
| calculator | between `<\|calc_eq\|>` and `<\|calc_done\|>`: `[minus]` digits | its markers (err, call, operators) | no |
| bignum | between `<\|big_ans\|>` and `<\|big_done\|>`: the answer only, never the scratch rows | its markers, rows, carries | no |
| interpreter | between `<\|vm_halt\|>` and `<\|vm_done\|>`: the digits after halt | err, run, go, `@k`, `=r` | no |
| speller | between `<\|spell_eq\|>` and `<\|spell_done\|>`: the letters / the number | its markers | no |
| list tool | between `<\|sort_go\|>` and `<\|sort_done\|>`: the answer list | its markers, arg | no |
| messaging | between `<\|msg_ans\|>` and `<\|msg_done\|>`, `<\|msg_ack\|>` skipped: the page (quoted) | call, end, err, deny, deep | yes |
| self-call | between `<\|ask_ans{t}\|>` and `<\|ask_done{t}\|>`, one span per depth tag | none (tags) | yes |
| fetch (v1) | between `<\|fetch_data\|>` and `<\|fetch_done\|>`: the page text | call, end, err, deny | yes |
| fetch v2 / v3, dns, the JSON mask | not declared (fetch is not declared beside them: they extend its block) | | |

A tool without a declared span **can't be echoed**: its reserved tokens are result markers, so after its output
`<|result|>` forces `<|result_none|>`. The echo's net is built from the toolset's declarations at the merge
(`Toolset.export` exports every tool's net, so adding another tool to a step that has the echo rebuilds the echo with
the new tool's spans); `STEP/echo/echo.json` keeps them beside the net. A future tool gets the echo by declaring a
span; nothing else changes.

## Quoting and priority

**The copy never undoes quoting.** The echo copies the span's tokens as they are in the context: `<|ask_q|>` and
`<|msg_q|>` placeholders stay placeholders, a stored file's calls stay the filesystem's copy of them. The echo is
**first in priority** (−3: before messaging's copy, the self-call's copy and the filesystem), so where it copies, no
other tool's code reaches the logits: a copied `<|sort_go|>` or `<|calc_eq|>` inside an echoed file is a copied token,
not a call (`test_priority`: the list tool fires at the copied go, the echo wins).

**Silence on quoted `<|result|>`.** First in priority, the echo must not fire on a `<|result|>` that another tool is
copying (a file read back whose text holds one). A `<|result|>` is *live* only where no quoting span is open: for each
quoting group (filesystem read, messaging page, self-call answer, fetch page) the latest of its opens, closes and
breaks is not an open. A quoted `<|result|>` is not live, and the echo is silent on it and on the positions after it
(the echo in progress is the latest `<|result|>`'s). A span that holds a `<|result|>` is refused (`<|result_none|>`),
so an echo's own copy never holds one: the latest `<|result|>` during an echo is always the echo's own.

**The echo cannot produce anything that was not in the span.** Its output is the span's tokens at their offsets,
`<|result_end|>` or `<|result_none|>`: a call opener, an ack or another tool's reserved token appears in an echo only
if it was in the span already, in the same place (`test_no_new_tool_tokens`, `test_sessions`).

What it does not stop: after an echo, the model writes freely. If an echoed text ends with an incomplete call that a
tool accepts with `<|result_end|>` inside it (the filesystem takes any later block's token as a path token), the model
could complete it. The same holds after the self-call's and messaging's copies; the echo adds no new case.

## The net

`examples/wire/echo_net.tern`, on `toolnet.tern`. For G span groups: 3 G + 4 heads (the toy runs: G = 3, 13 heads,
782 wires, 591 ReGLU operations, 26 levels).

1. per group, the latest open, close and break (positions; BOS when none);
2. at every position: at a close of group g, o = g's latest open, ok = [o > g's latest break], clean = [the latest
   `<|result|>` <= o]; an abs head on o + 1 reads the lead flags, s = o + 1 + lead, L = pos − s; inside = OR over the
   quoting groups of [open after close and break]; live = [the token is `<|result|>`] AND NOT inside;
3. the latest result marker carries good = ok AND clean, s and L;
4. the latest `<|result|>` (at r) carries live, good, s, L and r; at p, i = p − r: copy (i < L), end (i = L), none
   (i = 0, not good), each an AND with live; the copy is an abs head on s + i reading the token's code bits, gated by
   the copy case.

**Silence**, proved when the file loads (`and_off`, `eq_bit`, `past_end`, `in_span`, `gated`, `not_fired`,
`one_case`): every case bit is an AND over 0/1 bits with live among them. Where the latest `<|result|>` is not live
(none yet, or quoted), every case is 0 and code and fire are exactly 0. Where it is live, past the echo (i > L when
good, i ≥ 1 otherwise) `[i − L <= −1]`, `[i − L == 0]` and `[i == 0]` are 0. At most one case is 1. So outside
`<|result|>` .. `<|result_end|>` the readout leaves the base logits alone (reserved tokens B · nb lower).

### Checked against the spec

The tests (`tests/test_tfs_echo.py`) were written but not run here (testing is deferred to the Mac's
`scripts/check.py`); the same checks were run as scratch scripts while writing:

- random sessions over the filesystem, the list tool and the echo (writes whose texts hold `<|result|>` and list
  calls, reads, lists, list calls, `<|result|>` anywhere), every forced token followed: 40 sessions, 5,700 positions,
  520 echo positions (327 copies, 122 none), every position the composite spec's token or exactly silent, every head
  the output reads exact;
- the merged toys (below): `tfs.merge --check 3`, the old tokens' logits bit for bit, every other tool's net
  byte-identical to the source's;
- the SFT data of every driver against the composite spec: every forced token the spec's, every forced token mask 0.

## Training: restating through the echo

Each driver restates through the echo when its tokenizer has `<|result|>` (`--no-echo`: retype as before):

| driver | restatement |
|---|---|
| `tfs/calc_sft.py` | `A op B is <\|result\|> [R <\|result_end\|>] .` |
| `tfs/sort_sft.py` | `the list is <\|result\|> [7 <\|sort_sep\|> 3 1 <\|result_end\|>] .` |
| `tfs/spell_sft.py` | `is <\|result\|> [r o s e <\|result_end\|>] .` |
| `tfs/vm_sft.py` | `is <\|result\|> [1 2 7 5 <\|result_end\|>] .` |
| `tfs/bignum_sft.py` | after `<\|big_done\|>`: `is <\|result\|> [answer <\|result_end\|>] .` (before: no restatement) |
| `tfs/msg_sft.py` | lists and looked-up values: `kim has <\|result\|> [pet <\|msg_sep\|> city <\|result_end\|>] .`; `tfs/msg_eval.py` reads an echoed `<\|msg_sep\|>` as a comma |

The scorers add `echo_errors`: every wrong answer classified (`tfs/echo.py` `classify`): `no_result` (no
`<|result|>`: the model said something else), `none` (it wrote `<|result|>` where no span was), `wrong_span` (the echo
copied another span than the tool's latest answer: a misplaced `<|result|>`), `tool_input` (the model's call or
program was not the question's, so the tool answered another question; whatever the restatement did), `ok`. A wrong
digit or letter inside an echo cannot happen (every forced token is checked against the spec).

## The toy runs: before and after

Each toy checkpoint got the echo merged (`tfs.merge STEP OUT --tools echo --check 3`: V + 3, the old tokens' logits
bit for bit on 3 windows, every other tool's net byte-identical) and a short fine-tune from there on its driver's data
regenerated with the echo (the sizes of the tool's own run, the filesystem's SFT data mixed in as before; 2 threads,
`nice -n 10`, about 1,600 tokens/s: 500k tokens in 5 minutes, 1.0M in 11), then the tool's own scorer with the same
seed. "Before" is the tool's documented score. A fine-tune also sharpens the calls, so two controls were trained the
same way from the same echo-merged step on retyping data (`--no-echo`, same budget): the calculator and the
interpreter. (There was no calculator toy on the current filesystem layout, so the calculator's run starts from
`build/tfs_toy3/tuned/step_01465` merged with `--tools calc,echo`, 1.0M tokens; its "before" is the control.)

| tool (scorer) | before | after (echo) | errors after |
|---|---|---|---|
| calculator (`calc_sft score --n 200`, 342 questions) | 80.1% (old run); control (retyping, same step and budget): **77.8%** (266), calls right 95.0% | **97.4%** (333) = the calls right | 9 wrong calls |
| list tool (`sort_sft score --n 200`, 264 questions) | 75.0%; restatement = what the tool forced 86.2% (219 / 254) | **91.3%** (241); restatement = forced **100%** (257 / 257) | 23 wrong calls |
| speller (`spell_sft score --n 200`, 340 questions) | 90.6%; spell 32 / 46, reverse 59 / 75 | **99.7%** (339); spell **46 / 46**, reverse **74 / 75** | 1 wrong call |
| interpreter, in range (`vm_sft score --n 200`, 263) | 99.2% (261) | 99.2% (261); template programs 251 -> 260 | 2 wrong programs (gcd operands) |
| **interpreter, unseen inputs** (`vm_sft score --unseen`, 88) | **1.1%** (1); control: **0%** (0) with 72 / 88 template programs | **79.5%** (70), every one of the 70 template programs | 18 wrong programs (9 never halt or err) |
| bignum (`bignum_sft score --n 80 --digits 16 --mul-digits 3`) | no restatement (the answer was read from the forced part) | restated **88.8%** (71 / 80) = every right call | 9 wrong calls |
| bignum, the call given, 60-digit operands | (no restatement) | add / sub / cmp **12 / 12**, 60 x 20 mul **3 / 3**, echoed exactly (3,320 and 7,867 forced tokens) | none |
| messaging (`msg_eval score --worlds 20`, 120 questions) | lists 66.7% (14 / 21), all 92.5% | lists **95.2%** (20 / 21), get 14 / 14, all **96.7%** | the list: copied exactly, but the page held a file an earlier put had stored, which the scorer's expectation omits |

In every scorer every forced token was the spec's (calculator 2,845, list tool 3,969, speller 3,360, interpreter
15,224 and 24,734 unseen, bignum 3,628, messaging 2,314) and every position where no tool fired had the base logits
(reserved tokens B · nb lower). So **no answer was wrong by a digit or a letter**, and none was a missing or misplaced
`<|result|>`: every remaining error is a call or program the model wrote wrong (the tool answered another question, and
the echo copied that answer exactly). In messaging only lists and looked-up values are echoed; the 1-hop and 3-hop
answers (one word, or "i do not know ...") are still retyped, and their misses (1-hop 8 / 9, 3-hop 13 / 15, before 8 / 9
and 14 / 15) are the toy's sentences about the wrong agent, as before.

**The interpreter's unseen inputs**, the key case. Before, the toy restated a number of its own after the right
program's run (39 template programs, 1 right answer). The retyping control, trained further on the same data without
the echo, writes more template programs (72 / 88) and restates **none** of their results right: it learned the
in-range answers, not to copy. With the echo, every one of its 70 template programs ends in the right result (sum
13..60, fib 11..25, up to 75,025): the restatement is a copy by construction. The other 18 are programs with a
miscopied two-digit input, which the interpreter runs exactly.

The controls show the gains are not the extra fine-tune: the same budget without the echo leaves the calculator at
77.8% (59 right calls restated wrong) and the interpreter's unseen inputs at 0%.

```sh
uv run python -m tfs.merge build/sort/tuned2/step_00147 build/tfs_echo/sort/merged/step_00147 --tools echo --check 3
uv run python -m tfs.sort_sft data --tokenizer build/tfs_echo/sort/merged/tokenizer.json \
    --out build/tfs_echo/sort/sft_data --sessions 12000 --valid 300      # and fs_data with this tokenizer.json
TERN_THREADS=2 TERN_DEVICE=cpu nice -n 10 build/bin/hybrid_int_train train build/tfs_echo/sort/tuned eval_tokens=8192 \
    sources=build/tfs_echo/sort/sft_data:0.75,build/tfs_echo/sort/fs_data:0.25 data=build/tfs_echo/sort/sft_data \
    from=build/tfs_echo/sort/merged/step_00147 tokens=500000
# copy the nets (tfs.tools.copy_tools) and the tokenizer into the run
uv run python -m tfs.sort_sft score build/tfs_echo/sort/tuned/step_00123 --n 200
# the same for spell (from build/tfs_spell/tuned2/step_00220, 500k), vm (build/tfs_vm/tuned/step_00196, 500k; score
# --unseen --tokenizer the data's), bignum (build/bignum/tuned2/step_00147, 600k; data --digits 16 --mul-digits 3
# --mask-forced), msg (build/tfs_msg2/tuned2/step_00147, 600k; tfs.msg_eval score --worlds 20); the controls: data
# --no-echo, score --no-echo
```

## A second mode: formatting under a mask (not built)

The echo copies the span token for token, so the restatement has the tool's tokens: `<|sort_sep|>` between items,
`<|msg_sep|>` between file names, the speller's letters as one token each. Prose often wants another form ("r, o, s,
e", "7, 31 and 31"). Two designs on the existing machinery:

- `<|result_fmt|>` as a **mask** (tfs/tools.py's masking mode): after it the model writes freely, but every token
  inconsistent with the span is denied: at each position the allowed tokens are the span's next token, a configured
  set of separators (spaces, commas, "and") and the end. The net needs the span cursor (how many span tokens were
  written since `<|result_fmt|>`), which hard attention can't count; it can be carried in the tokens, as the list
  tool does (each written span token looks back at the latest written span token and its cursor, RASP-style), or the
  separators can be restricted to a fixed pattern (exactly one separator between span tokens), so the cursor is a
  function of the offset.
- a **forced rewrite**: the echo with a per-token table (span token -> one or two output tokens: `<|sort_sep|>` -> ",",
  a letter token -> the letter's base token), a lookup over the span vocabulary in the copy's output code. Exact and
  silent like the echo; the model chooses only between `<|result|>` and `<|result_fmt|>`.

## Limits and next steps

- The echo copies the **latest** result. A reply that needs an older one (two calls, then both restated) gets only
  the second; the model must restate after each call. A `<|result|>` written inside a call (as an operand) copies the
  latest result into it, which the call then reads: that works for the calculator when the span is digits only.
- A span holding a `<|result|>` (a stored file that holds an echo, a self-call answer whose sub-conversation used the
  echo) is refused: the price of keeping the echo's state in one head. A sub-conversation's reply that echoes, copied
  back by the self-call tool, is still copied exactly; only echoing that copy again is refused. For messaging's replies
  this is solved in port mode ([ttl_port.md](ttl_port.md)): the reply is held at the echo's port, and a completed
  `<|result|> X <|result_end|>` in it (a peer that stated another peer's reply, a relay) is held as X, so relays echo
  replies that echoed.
- A quoting group left open (a stored text holding an unmatched `<|fs_data|>`-like open of another quoting tool) makes
  every later `<|result|>` not live, so the echo stays silent and the model's `<|result|>` stands alone. It cannot make
  the echo copy something wrong; it can make it do nothing.
- fetch v2 / v3 results are not declared (their blocks extend fetch's, and their responses are being changed by other
  work); their outputs end in result markers, so the echo answers `<|result_none|>` after them.
- The mask / rewrite mode above is not built.
