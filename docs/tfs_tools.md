# Compiled tools: several programs in the weights beside the integer model

[tfs](tfs.md) puts a filesystem into exact ternary-weight layers beside the integer hybrid. This page generalises that
into a pattern for **compiled tools**, composes several of them in one merged model, and adds a second tool: an
in-weights **calculator** that does the job of the chat server's text calculator (`chat/server.py` `calculate`), with
no code outside the weights.

SHA-256 as a tool, round-serial through the context (`--tools sha`, the digest echoed by `<|result|>`, a guard so a
quoted call does not run): [wire_sha256.md "Calling it from a model"](wire_sha256.md#calling-it-from-a-model).

More tools on this pattern: [tfs_sort.md](tfs_sort.md) (exact list operations: sort, distinct, reverse, min / max,
k-th largest, count; each next item one hard-attention lookup).

A compiled tool has four parts:

| part | what it is | filesystem | calculator |
|---|---|---|---|
| a spec | the tool's meaning as a function of the token stream: the forced token after each position, or none | `tfs/ref.py` | `tfs/calc.py` |
| a circuit | wire ReGLUs (every weight a trit) and hard attention heads through the model's integer softmax; it outputs the forced token's code and a fire bit | `examples/wire/fs_net.tern` | `examples/wire/calc_net.tern` |
| a silence proof | theorems, proved when the file loads, that code and fire are exactly 0 outside the tool's answers | in the file | in the file |
| a readout | B · (codes and masks) summed into the logits | `tfs/tools.py` | `tfs/tools.py` |

| file | what |
|---|---|
| `examples/wire/toolnet.tern` | the shared module: a graph (token features, position table), the head kinds (latest, abs, index), circuit helpers, the export |
| `examples/wire/calc_net.tern` | the calculator's circuit, its theorems |
| `tfs/calc.py` | the calculator's spec, token layout, the net's token embedding, random sessions |
| `tfs/circuit.py` | a toolnet.tern export run on token streams (tfs/net.py's runner, generic) |
| `tfs/tools.py` | tools side by side: token blocks, the arbiter, the composed readout and masks, tools.json |
| `tfs/merge.py --tools`, `tfs/model.py` | the merge and the merged decoder, for N tools |
| `tfs/calc_sft.py` | SFT data and the evaluation for calculator calls |
| `tests/test_tfs_tools.py` | the tests |

Tools can also **mask** instead of forcing: [tfs_json.md](tfs_json.md) adds a masking output mode to `tfs/tools.py`
(a net's deny bits per token class, B · nb on every denied token, allowed tokens untouched, off wherever a forcing tool
fires) and a JSON grammar mask built on it (`examples/wire/json_net.tern`, `tfs/jsonmask.py`).

Other tools on this pattern: the speller (letter counting, spelling, reversal and indexing over the model's own
tokens, its letter table built from the tokenizer: [tfs_spell.md](tfs_spell.md), `--tools spell`).

```sh
uv run python -m tern examples/wire/calc_net.tern 70 89 own own build/calc   # theorems, stats, export (LO V DIGITS MINUS DIR)
uv run pytest -q tests/test_tfs_tools.py                                      # the net vs the spec, N tools merged exactly
uv run python -m tfs.merge RUN/step_N RUN-t/step_N --tools calc,fs --check 3   # both tools at once
uv run python -m tfs.merge RUN-fs/step_N RUN-fsc/step_N --tools calc          # add the calculator to a merged (tuned) step
uv run python -m tfs.calc_sft data --tokenizer RUN-fsc/tokenizer.json --out data/sft-calc --sessions 12000
uv run python -m tfs.calc_sft score RUN-fsc-sft/step_M --n 200 [--no-tools]
```

## The calculator

```text
<|calc|> A OP B <|calc_eq|>   ->   [<|calc_minus|>] digits of (A OP B) <|calc_done|>
                              ->   <|calc_err|>      malformed, or a division that is not exact (or by 0)
```

A and B are 1..8 decimal digits, OP is `<|calc_add|>`, `<|calc_sub|>`, `<|calc_mul|>` or `<|calc_div|>`. The block is
19 tokens: the call, the four operators, `<|calc_eq|>` and the digits `<|calc_0|>` .. `<|calc_9|>` are written by the
model; `<|calc_done|>`, `<|calc_err|>` and `<|calc_minus|>` are reserved (only forced). The digits and the minus sign
can instead be base-vocabulary tokens (a tokenizer's "0" .. "9" and "-": `tfs.merge --calc-digits ID,... --calc-minus
ID`); operands then take either set and the answer is written in the base tokens, so it reads as text.

The spec is positional, a function of the stream with no queue: at position p, if the latest calculator marker (call,
operator, eq, done, err) is `<|calc_eq|>` at e, the tool forces resp(e)[p − e] while p − e < len(resp(e)). A transcript
that follows the forced tokens gets the whole answer. This matters when two tools would answer at the same position
(below).

### The circuit

2,030 wires, 1,481 ReGLU operations, 5,075 nonzero trits and 22 attention heads (V = 381). All 22 heads are hard reads
of the kinds in docs/tfs.md (the score of the winner at least 2^21 above every other key's, so `iexp` gives the others
exactly 0):

1. the latest marker (is it `<|calc_eq|>`: answer mode), the latest operator (kind, position, and the position table of
   its 8 left neighbours), the latest `<|calc|>`, the latest done / err / eq; B's 8 digit slots, abs heads on the
   positions just before this one (slot i is the digit of place value 10^i, so no shifting is needed);
2. the latest done / err / eq before this position (none may sit between the call and its eq); A's 8 digit slots, abs
   heads on the positions before the operator, whose digits the operator head carried;
3. A = Σ 10^i · digit_i, masked past the operand's length, and B; validity (both lengths 1..8, every slot in range a
   digit, nothing closed the call); A + B, A − B, A · B (`w_mul`), and A / B by long division: 8 quotient digits top
   down, each the count of 9 comparisons rem ≥ t · 10^k · B, with rem ← rem − 10^k · B · digit; the result selected by
   the operator's bit;
4. the sign, the 16 decimal digits of |R| top down (each digit the sum of 9 threshold bits of the remainder, the
   remainder lowered by 10^k per bit), and the length L;
5. the latest `<|calc_eq|>` carries valid, sign, L and the 16 digits to the answer positions. Values through a head
   must stay below 2^26 (the head output is 32 × the value in int32), so R itself (up to 10^16) is never read through
   attention: only its digits are;
6. four case bits, `c_err`, `c_minus`, `c_dig`, `c_done`, each an AND over 0/1 bits that includes answer mode; at offset
   o the digit is d[L − 1 − (o − neg)], picked by a one-hot; the output code is Σ case · code(token).

Large constants (10^k, t · 10^k) sit on constant cells, so no coefficient needs a balanced-ternary ladder. The net is 87
levels deep, against the filesystem's 22, because the long division and the decimal digits are sequential (2-4 levels
per digit). That is depth in the side net only: the hybrid's own layers are unchanged.

**Silence.** `calc_net.tern` proves `and_off` (an AND with one input 0 and any number of negated inputs is 0),
`eq_bit` and `and_eq_off`. Every case bit has answer mode among its inputs, and the digit outputs are
relu(c_dig + [dsel = v] − 1). So at every position whose latest calculator marker is not `<|calc_eq|>`, every case bit
is 0, and the output code and the fire bit are exactly 0. That covers everything outside a call's answer. Positions
after an answer (the latest marker still `<|calc_eq|>`, but past the end because the transcript went elsewhere) are
silent by the offsets, checked by the tests rather than proved.

### Checked against the spec

- 16 random sessions (`test_sessions`) with 118 calls, a fifth of them malformed (operands too long or empty, stray
  markers, letters in operands, inexact and by-zero divisions): 2,312 positions, every one of them forced to the
  spec's token or exactly silent, and every head read exact.
- Edge cases (`test_spec_examples`): 99999999 + 99999999, 99999999 · 99999999 = 9999999800000001, 12345678 ·
  87654321, 5 − 17 = −12, 0 / 5, 100 / 7 and 100 / 0 (err), and 13 malformed calls (`test_malformed`).
- Every operator at every operand length (`test_fuzz_arithmetic`), and the base-digits variant (`test_base_digits`).
- A larger fuzz run (not in the tests: 22 minutes): 10,000 random calls with 1..8-digit operands, 2,529 add, 2,458 sub,
  2,434 mul, 1,828 exact div and 751 errors; 67,144 forced and 126,367 silent positions, all the spec's.
- The compiled program (ternc on x86-64) exports files byte-identical to the interpreter's.
- The incremental decoder (KV caches) equals the teacher-forced forward.

## Several tools in one model

`tfs/tools.py` composes the tools. The merged vocabulary is V0 base tokens, then each tool's block. Every tool's code
has the same width nb = bitlen(V − 1), so one readout matrix Rc (V × nb, every token's code) serves all of them, and
one mask M (−1 on every tool's reserved tokens):

    fire'_i = fire_i · relu(1 − Σ_{j before i} fire_j)            the arbiter, tools in priority order
    code'_i = code_i · relu(1 − Σ_{j before i} fire_j)            (one ReGLU per code bit, trit weights)
    logits  = sat(base + B · (Rc @ Σ_i code'_i + nb · M · (1 − Σ_i fire'_i)), 32)        B = 2^24

- Where every tool is silent, every base token and every token a model writes keeps the base logit bit for bit, and
  the reserved tokens of every tool are B · nb lower.
- Where a tool fires, the masks are off for all tools (so a forced token that is another tool's reserved token, a
  quoted `<|calc_done|>` in a file, still wins), and the forced token leads every other token by at least 2B minus
  the base logits' range.
- With one tool (the filesystem alone) this is exactly docs/tfs.md's readout, so the old tests and checkpoints are
  unchanged.

**The arbiter.** Two tools can fire at one position: a file whose text holds a calculator call, read back, is copied
by the filesystem, and the calculator also fires at the copied `<|calc_eq|>`. The filesystem has priority (a stored
text is quoted, not run), so the calculator's code is gated off there. Since the calculator's spec is positional, the
composite spec is simply the first tool's forced token in priority order. `test_quoted_call` mounts a file holding
`<|calc|> 1 + 2 <|calc_eq|> 7`, reads it, and checks that both nets fire at the copied eq and that the copy (with its
`7`) wins.

**Token blocks.** `tfs.merge --tools calc,fs` lays the blocks out in the given order. A tool can also be added to a
step that is already merged and tuned (`--tools calc` on a filesystem step): the old blocks keep their ids, the new one
comes after, E gets rows only for it, and the tokenizer gets only its tokens. The filesystem's net takes its code width
from its own layout (`fs_net.tern` V0 + 139), so its block may be anywhere as long as that width is the merged
vocabulary's (the merge refuses otherwise: put its block last). Tokens after its block are ordinary tokens to the
filesystem (`tools.FsLayout`; the net gets embedding rows for them). `STEP/tools.json` lists the tools in priority order
with their ids and options; the nets are in `STEP/tfs/`, `STEP/calc/`. A step with only `tfs/` (merged before this)
loads as the filesystem alone.

**Exactness.** `test_merged_silent_and_forced` (both layouts: one merge with both tools, and the calculator added to a
filesystem step) runs a mixed session (calculator calls, file writes whose text holds calls, reads, lists) through the
merged decoder and checks, position by position, that where no tool fires the logits are the base's on every
non-reserved token and B · nb lower on the reserved ones, and that elsewhere the composite spec's token is the argmax
by more than B. `test_merge_exact` checks the old tokens' logits through the training forward, bit for bit.

## A toy run: teaching the model to call it

The tool answers calls; the model has to learn to make them. `tfs/calc_sft.py` writes SFT data like tfs/sft.py's:
sessions of 1..4 turns, 80% of them `what is A op B ?` with 1..4-digit operands (20% of the divisions inexact) and the
rest small talk. The reply is the call, the forced answer (mask 0), then a restatement that copies the answer out of
the context:

```text
<|user|> what is 5 1 <|calc_add|> 3 3 ? <|end|>
<|assistant|> <|calc|> 5 1 <|calc_add|> 3 3 <|calc_eq|> [8 4 <|calc_done|>] 5 1 <|calc_add|> 3 3 is 8 4 . <|end|>
```

(the digits are `<|calc_d|>` tokens: the toy word-level tokenizer has no digits or operators.) The run starts from the
toy filesystem model (`build/tfs_toy2/tuned`, docs/tfs.md "A toy run", d128 L4), adds the calculator to it
(`tfs.merge --tools calc`: V 362 -> 381, the filesystem's ids unchanged, the old tokens' logits bit for bit on 4
windows) and fine-tunes with `sources=` 75% calculator data, 25% the filesystem's own SFT data (so it keeps its calls).
(This run was made before the filesystem gained delete, with its 106-token layout; with the current 139 tokens
the same commands apply, and `tfs.merge` grows a step whose filesystem block is the old one and the last block in
place, as docs/tfs.md describes. A step whose old filesystem block is followed by another tool's cannot be grown.)
On 2 contended CPU cores: 500k tokens (16 min, masked val loss 0.34), then 600k more from there (17 min, val 0.100).

Before the fine-tune the merged model answers `what is ...` with a filesystem read (its only tool): call 0% (4
sessions).

```sh
uv run python -m tfs.merge build/tfs_toy2/tuned/step_01465 build/tfs_calc_toy/merged/step_01465 --tools calc --check 4
uv run python -m tfs.calc_sft data --tokenizer build/tfs_calc_toy/merged/tokenizer.json --out build/tfs_calc_toy/sft_data \
    --sessions 12000 --valid 300
TERN_DEVICE=cpu build/bin/hybrid_int_train train build/tfs_calc_toy/tuned eval_tokens=8192 \
    sources=build/tfs_calc_toy/sft_data:0.75,build/tfs_calc_toy/fs_data:0.25 data=build/tfs_calc_toy/sft_data \
    from=build/tfs_calc_toy/merged/step_01465 tokens=500000       # then from=tuned/step_00123 tokens=600000
# fs_data: build/tfs_toy2/sft_data with the grown tokenizer.json; copy tools.json, tfs/, calc/ into the tuned step
uv run python -m tfs.calc_sft score build/tfs_calc_toy/tuned2/step_00147 --n 200 [--no-tools]
```
After it, on 200 held-out sessions (409 turns, 342 calculator questions):

| | with the nets | the same model alone (`--no-tools`) |
|---|---|---|
| call right (operands, operator) | 98.8% (338 / 342) | 98.2% |
| answer right (the restated result is the true one) | 80.1% (274 / 342) | 2.9% (10 / 342) |
| whole reply right | 81.7% | 16.4% (the small-talk turns) |
| forced tokens = the spec's | 100% (1,435) | n/a |
| positions where no tool fires, logits = the base's (masks B · nb below on reserved tokens) | 100% (12,133) | n/a |

The filesystem still works in the same model (`tfs.evaluate`, 60 held-out sessions, 216 turns): call 100%, reply
99.1%, recall 100% (97 / 97), forced 100% (672), state decoded from the net 60 / 60.

The calculator is never wrong (every forced token is the spec's). The answer errors are the model's: it makes the right
call and then miscopies the forced digits into its restatement (a short undertrained run: 1.1M tokens, against the
filesystem's 6M). Alone, the same model makes the same calls but has to guess the result, and almost never gets it.

## More tools

- [tfs_fetch.md](tfs_fetch.md): **fetch**, internet access. The net checks `<|fetch|> URL <|fetch_end|>` against an
  allowlist compiled into it and forces `<|fetch_err|>` / `<|fetch_deny|>` / `<|fetch_data|>`; a runtime fetches and
  pages the response into the net's copy head (as mounted files are paged in), and the net copies it exactly.
  [tfs_fetch2.md](tfs_fetch2.md): **fetch v2**, the protocol in the net: the same call, then the net forces the HTTP
  request bytes (built from the URL it checked), the runtime is a pipe (connect, send those bytes, page back the raw
  response), and the net parses the response as it copies it (status, Content-Length / chunked, redirects re-checked
  against the allowlist, the body's text with markup stripped and entities decoded, words as the model's tokens).
  [tfs_fetch3.md](tfs_fetch3.md): **fetch v3**, a text-mode browser: HTML parsed by a state machine whose state is
  the token each byte becomes, numbered links followed with `<|follow|> <|ln_k|>` (the net resolves and requests
  them), paging, and a navigation mask (calls only to start points, follows only to the page's links); its 81 tokens
  take the toy past 512 ids, so every tool's code widens to 10 bits (the filesystem's net gets an optional width).
  [tfs_fetch_compact.md](tfs_fetch_compact.md): **compaction**: after a page the net forces a compact block (URL, the
  links resolved, the text copied by rank), follows read it, and the raw region is evicted from every KV cache;
  browsing delegated to self-calls.
  [tfs_find.md](tfs_find.md): **find**: `<|find|> KEYWORD <|find_end|>` forces the latest compact page's matching
  links (number and label) and passages, so the model names a word instead of a link number; its mask narrows the
  follow to the found links.
  [tfs_dns.md](tfs_dns.md): **DNS in the net**: at an allowed call the `dns` tool's net builds the DNS query (byte
  tokens `<|x_00|>` .. `<|x_ff|>`), parses the answer (compression pointers, CNAMEs), chooses the address and checks
  that it is public in the weights; the runtime only exchanges UDP datagrams and connects to that address.
- [tfs_io_ops.md](tfs_io_ops.md): **in-forward I/O ops**, a second I/O option beside the token-level paging above: an
  abs head of a tool net is a memory-mapped port, and an address in its region is served by a capability (`DiskRead`
  over a disk image, fetch v2's pipe as `NetPipe`) in the same forward pass, with no virtual KV and no page-in. Every
  op is logged in a SHA-256 chain and replayable offline; a training guard keeps live I/O out of training; off by
  default (`decoder(io=)`). Recommended for local reads only.
- [tfs_ask.md](tfs_ask.md): **ask**, self-calls. The model writes `<|ask1|> PROMPT <|ask_end|>`; a runtime runs the
  same model on PROMPT in a fresh conversation and pages the reply in, and the net copies it exactly. Every call token
  carries its depth, so the depth limit is in the weights (`<|ask_deep|>` beyond it); the runtime holds a
  per-conversation budget of calls and tokens. The tool has three parts on one token block: the call (last in
  priority), the copy (first: nothing runs inside a copied answer) and a mask (only the depth's own call opener).
- [tfs_echo.md](tfs_echo.md): **echo**, so the model never retypes a tool's result: it writes `<|result|>` and the
  net forces an exact copy of the latest tool result's answer span (declared per tool in `tfs/tools.py`, `Span`), then
  `<|result_end|>`; first in priority, silent on a quoted `<|result|>`. The calculator's restatement errors above (and
  the speller's, the list tool's, the interpreter's) are the retyping it replaces.
- [tools_unified.md](tools_unified.md) "Operand binding": **bind**, so the model never retypes an argument: it
  writes the call with reference tokens (`<|arg_k|>` the k-th number of the question, `<|arg_last|>`, `<|arg_init|>`,
  `<|arg_rk|>` the k-th number of the latest result) after `<|bind|>`, and the net forces `<|bind_go|>` and the call
  with the exact digits in the destination tool's alphabet; silent on quoted skeletons, before every destination in
  priority (`tfs/bind.py`, `examples/wire/bind_net.tern`).
- [tfs_msg.md](tfs_msg.md): **msg**, agent messaging. Merged models (agents, each with its own files and runtime)
  message each other in a token-native wire format, `<|msg|> TO KIND BODY <|msg_end|>`; the peer allowlist and the
  depth limit are compiled into the net, the reply is copied fully quoted (no tool runs and nothing is written in the
  receiver), and a runtime delivers HMAC-signed envelopes over a spool directory, with budgets and a SHA-256 log.

## Limits and next steps

- The toy tokenizer has no digits or operators, so in the toy run the user's question is written in the tool's own
  digit and operator tokens. With a real tokenizer, `--calc-digits` maps the digits to its "0" .. "9", and the model
  would learn to spell numbers into digit tokens for the call (a BPE number token is several digits). That run has
  not been done: there is no trained checkpoint in the container this was written in.
- Operands are non-negative integers of at most 8 digits; one operator per call, no parentheses, no decimals.
  Numbers of any length: [tfs_bignum.md](tfs_bignum.md), a digit-serial tool (`--tools big`) that writes its carries
  and digits into the context and reads them back, so its depth does not grow with the operands.
  Chaining is the model's job (it can call again with a result).
- The chat server's text calculator is skipped for a backend whose model has the calculator in its weights
  (`TfsBackend.calc_in_weights`); the model still decides when to call.
- `fs_net.tern` keeps its own copy of the helpers that are now in `toolnet.tern` (it was left alone while other work on
  it was in flight); moving it onto the module is mechanical.
- More tools on the same pattern: an interpreter that runs a program written in the context step by step, its
  registers read back from the trace by latest-write heads: [tfs_vm.md](tfs_vm.md) (`examples/wire/vm_net.tern`,
  `tfs/vm.py`, `--tools vm`).
