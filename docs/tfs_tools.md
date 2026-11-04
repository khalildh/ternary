# Compiled tools: several programs in the weights beside the integer model

[tfs](tfs.md) puts a filesystem into exact ternary-weight layers beside the integer hybrid. This page generalises that
into a pattern for **compiled tools**, composes several of them in one merged model, and adds a second tool: an
in-weights **calculator** that does the job of the chat server's text calculator (`chat/server.py` `calculate`), with
no code outside the weights.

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
- A larger fuzz run, 10,000 random 1..8-digit calls (FUZZ_LINE).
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
from its own layout (`fs_net.tern` V0 + 106), so its block may be anywhere as long as that width is the merged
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

TOY_SECTION

## Limits and next steps

- The toy tokenizer has no digits or operators, so in the toy run the user's question is written in the tool's own
  digit and operator tokens. With a real tokenizer, `--calc-digits` maps the digits to its "0" .. "9", and the model
  would learn to spell numbers into digit tokens for the call (a BPE number token is several digits). That run has
  not been done: there is no trained checkpoint in the container this was written in.
- Operands are non-negative integers of at most 8 digits; one operator per call, no parentheses, no decimals.
  Chaining is the model's job (it can call again with a result).
- The chat server's text calculator is skipped for a backend whose model has the calculator in its weights
  (`TfsBackend.calc_in_weights`); the model still decides when to call.
- `fs_net.tern` keeps its own copy of the helpers that are now in `toolnet.tern` (it was left alone while other work on
  it was in flight); moving it onto the module is mechanical.
- More tools on the same pattern: a VM call (`examples/wire/vm*.tern` as the step net, its memory as attention over
  the history of writes) would make the model's tools general programs.
