# An interpreter inside the weights

A compiled tool ([tfs_tools.md](tfs_tools.md): spec, circuit, silence proof, readout) that **runs a program written in
the context, step by step**. The model writes `<|run|> PROGRAM <|go|>`; the net forces the trace, one record per
executed instruction, and then the result. Each record holds what the step wrote and the next pc, as tokens; the next
position reads them back exactly with hard attention. The context is the tape: every step is a fixed-depth function
of the context, and the number of steps is bounded only by the context (the net's position table: 16,384 positions).

| file | what |
|---|---|
| `examples/wire/vm_net.tern` | the circuit on `toolnet.tern`, its theorems |
| `tfs/vm.py` | the spec (the machine read from the tape), a reference interpreter of the instruction set, the assembler, library programs, the token layout and embedding, random sessions, `VmTool` (`tools.KINDS["vm"]`) |
| `tfs/vm_sft.py` | SFT data (the model writes the program for a question) and the evaluation |
| `tests/test_tfs_vm.py` | the tests |

```sh
uv run python -m tern examples/wire/vm_net.tern 70 122 build/vm      # theorems, stats, export (LO V DIR)
uv run pytest -q tests/test_tfs_vm.py                               # the net vs the spec, the spec vs execute, merged
uv run python -m tfs.merge RUN/step_N RUN-vm/step_N --tools vm --check 4      # add it to a (filesystem) step
uv run python -m tfs.vm_sft data --tokenizer RUN-vm/tokenizer.json --out DATA --sessions 6000
uv run python -m tfs.vm_sft score RUN-vm-sft/step_M --n 200 --tokenizer DATA/tokenizer.json [--no-tools]
```

## The machine

Four registers `a b c d` (0 at `<|go|>`), a program of at most 16 instructions of exactly three tokens `OP X Y`, where X
and Y are registers or digits 0..9 and val(Y) is the register's value or the digit:

| instruction | effect |
|---|---|
| `set r Y` | r = val(Y) |
| `dig r Y` | r = 10 r + val(Y) (a constant 37 is `set r 3` `dig r 7`) |
| `add r Y`, `sub r Y`, `mul r Y` | r = r + val(Y), r − val(Y), r · val(Y) |
| `div r Y`, `mod r Y` | floor quotient and remainder, for r ≥ 0 and val(Y) ≥ 1 |
| `jz X Y`, `jnz X Y`, `jgt X Y`, `jlt X Y` | pc = val(Y) if val(X) == 0, ≠ 0, > 0, < 0 |

The program halts when pc reaches n, the instruction count (it runs off the end, or jumps to n); the result is register
`a`. Values are integers with |v| ≤ 999,999. An error ends the run with `<|vm_err|>`: a result out of range, a division
by 0 or of a negative number, a jump target outside 0..n, an ill-formed instruction (when it is executed: a non-opcode
first token, a write to a digit, an operand that is not a register or a digit), a program that is not 3n tokens or has
n > 16, a `<|go|>` with no `<|run|>`. There is no step limit: a program that loops forever runs until the context ends,
or until the transcript writes a non-trace token.

The trace, all of it forced (`<|go|>` itself acts as the record end `@0`):

```text
write     [-] digits =r @pc'      =r: <|vm_wa|> .. <|vm_wd|>, @k: <|vm_at0|> .. <|vm_at16|>, digits <|vm_0|> .. <|vm_9|>
jump      @pc'
pc == n   <|vm_halt|> [-] digits of a <|vm_done|>
error     <|vm_err|>
```

The sum of 1..5 (`tfs.vm.PROGRAMS["sum"](5)`), as `Layout.show` renders it:

```text
run set b 0 dig b 5 add a b sub b 1 jnz b 2 go
  0 =b @1  5 =b @2  5 =a @3  4 =b @4  @2  9 =a @3  3 =b @4  @2  1 2 =a @3  2 =b @4  @2  1 4 =a @3  1 =b @4  @2
  1 5 =a @3  0 =b @4  @5  halt 1 5 done
```

The block is 52 tokens: `<|run|>`, `<|go|>`, the 11 opcodes, the 4 register operands and the 10 digits are written by
the model (27); the records' `=r`, `@k`, `<|vm_halt|>`, `<|vm_done|>`, `<|vm_err|>` and `<|vm_minus|>` are reserved
(25: only forced). The trace's digits are the operands' digit tokens.

### The spec: the machine read from the tape

`tfs/vm.py` `Spec` is a function of the token stream with no hidden state (no registers kept between positions):

- **trace mode** at p: the latest `<|go|>` is after the latest token that is not a trace token (trace tokens: `<|go|>`,
  `=r`, `@k`, halt, minus, the digits). Outside it the tool is silent. Any other token (the model's, another tool's)
  ends the run.
- in trace mode, the latest record end m (`<|go|>`, `@k`, `<|vm_halt|>`) has a record plan(m), computed from the tokens
  up to m; the tool forces plan(m)[p − m] while p − m < len(plan(m)).
- plan(m) at `<|go|>` (pc 0) or `@k` (pc k): the program is the tokens between the latest `<|run|>` and the latest
  `<|go|>`. Instruction pc's token k is the latest token at offset 1 + 3 pc + k from the latest `<|run|>` before it.
  Register r is the value its latest `=r` wrote (the record's digits and sign, since the record end before it), 0 if
  that write is before the latest `<|run|>`.
- plan(m) at `<|vm_halt|>`: the digits of register a, `<|vm_done|>`.

`execute` is a second, independent implementation: an interpreter of the instruction set with a register file. On every
followed run the two give the same trace (`test_reference`), so the tape semantics is the instruction set's.

### The circuit

1,821 wires, 1,434 ReGLU operations, 17 attention heads, 74 levels (V = 447). Every head is a
hard read through the model's integer softmax (the winner at least 2^21 above every other key):

1. `latest` heads: the latest `<|run|>`, `<|go|>`, non-trace token (its flag is 0 on BOS, the default), record end;
   seven abs heads on the 7 positions before this one (each token's digit value and minus flag).
2. At every position, the value a `=r` token there writes: the record's length from the latest record end, its sign
   (minus at the record's first slot), V = ± Σ 10^i · digit_i over the in-range slots. And rel = pos − the latest
   `<|run|>`, with the 48 one-hots [rel == 1 + 3 i + k].
3. At a record end with pc = PCV (a token feature of `@k`): three fetch heads, queries the one-hot of pc, keys those
   one-hots, recency breaking ties (an older run's program at the same offsets loses); two register heads (queries the
   operands' register one-hots, keys the `=r` tokens, values V and the write's position, so a write before this run's
   `<|run|>` reads as 0). At `<|vm_halt|>` the X query is register a.
4. The step: the eleven results (`mul` is `w_mul`, `div` / `mod` 6-digit long division as in the calculator), the jump
   condition and target, the checks (program length 3n, n ≤ 16, pc vs n, operand kinds, range, division), and five
   exclusive kind bits (write, out, jump, halt, error); the result's sign, 6 decimal digits and length.
5. The latest record end carries the record (kinds, sign, length, digits, register one-hot, next pc, its position) to
   the positions after it; at offset f, case bits pick minus (f = 0), digit d[L − 1 − (f − neg)], the end token at
   f = neg + L (`=r`, done, `@pc'`, halt, err) and `@pc'` after a write's `=r`.

Values through a head stay below 2^26: positions, digits, V and val(Y) (|v| ≤ 999,999); the products (up to 10^12)
never pass through attention. The 74 levels are the side net's only: the hybrid's own layers are unchanged.

**Silence.** `vm_net.tern` proves, when it loads, `and_off`, `eq_bit`, `and_eq_off` and `not_fired` (calc_net.tern's
lemmas). Every case bit is an AND with trace mode among its inputs, and the digit and `@k` outputs are
relu(case + [x == v] − 1), so outside trace mode the output code and the fire bit are exactly 0. Inside trace mode,
positions past a record's end are silent by the offsets (they do not occur on followed transcripts: the next record
starts), checked by the tests rather than proved.

## Checked against the spec

- `test_programs`: sum 1..n, n!, fib(n), gcd(x, y) by Euclid (`tfs.vm.PROGRAMS`) give Python's answers, the spec's trace
  is `execute`'s, and the net forces every token of the whole session.
- `test_long_run`: sum 1..60 = 1830: 182 steps, over 600 forced tokens in one run.
- `test_errors_and_negatives`: overflow, by-zero and negative division, a jump past n, negative results (−6, −38,
  −999,999), `jlt` / `jgt`, every register, the empty program (result 0), 3n + 1 / 3n + 2 tokens, 17 instructions, an
  operand that is an opcode, a write to a digit, a `<|go|>` with no `<|run|>`.
- `test_reference`: 300 random programs (all opcodes, random jumps; many loop forever, cut at 300 tokens): the spec's
  trace is `execute`'s.
- `test_soup`: streams that leave the trace (a random VM or base token instead of the forced one 10% of the time, stray
  `<|go|>` / `<|run|>`): the spec is a function of any stream, and the net matches it at every position.
- `test_sessions`, `test_decoder` (the incremental decoder equals the teacher-forced forward).
- Merged with the filesystem and the calculator in one model (`test_merge_exact`, `test_merged_silent_and_forced`): the
  old tokens' logits bit for bit; where no tool fires, the base's logits on every non-reserved token and B · nb lower
  on the reserved ones; elsewhere the composite spec's token is the argmax by more than B. The session writes programs
  into files (the program runs as it is written: the trace becomes part of the text) and reads them back: the
  filesystem's copy wins over the interpreter, which also fires on the copied trace, and the run ends with the
  filesystem's end token.
- A larger fuzz run (not in the tests, 4 minutes): 10,000 random programs, spec == `execute`; 500 soup streams
  (124,792 positions, 9,810 forced) and 500 random sessions (118,026 positions, 67,117 forced), every position the
  spec's and every head read exact.
- The compiled program (compiler.py on x86-64) exports files byte-identical to the interpreter's.

## A toy run: teaching the model to write programs

`tfs/vm_sft.py` writes sessions of 1-3 turns, 80% of them a question about one of four functions and the rest small
talk. The reply is the program for the question (a template per task with the question's digits copied into its
`set` / `dig` instructions: two per operand, a leading 0 for one digit), the forced run (mask 0), and the result
restated from the context:

```text
<|user|> what is sum 1 2 ? <|end|>
<|assistant|> <|run|> set b 1 dig b 2 add a b sub b 1 jnz b 2 <|go|> [0 =b @1 1 2 =b @2 ... halt 7 8 done] is 7 8 . <|end|>
```

| task | program | inputs in the data |
|---|---|---|
| `sum N` | `two(b, N)`, `add a b`, `sub b 1`, `jnz b 2` | N 1..12 |
| `factorial N` | `two(b, N)`, `set a 1`, `mul a b`, `sub b 1`, `jnz b 3` | N 1..11 (10! and 11! overflow: `<|vm_err|>`, "i do not know .") |
| `fib N` | `two(b, N)`, `set c 1`, `jz b 9`, then (a, c) = (c, a + c) N times | N 0..10 |
| `gcd X and Y` | `two(a, X)`, `two(b, Y)`, Euclid with `mod`, the result a + b | multiples of g 1..9, up to 99 |

(The toy word-level tokenizer has no digits and no task words: numbers are written in the tool's digit tokens, and
`sum`, `factorial`, `fib`, `gcd` are four unused base slots renamed, `vm_sft.name_words`.)

The run starts from the toy filesystem model `build/tfs_toy3/tuned/step_01465` (d128 L4, V 395), adds the interpreter
(`tfs.merge --tools vm`: V 395 -> 447, the filesystem's ids unchanged, the old tokens' logits bit for bit on 4 windows)
and fine-tunes 800k tokens (196 steps) with `sources=` 80% interpreter data, 20% the filesystem's own SFT data
(`tfs.sft`, regenerated for this tokenizer): 18 min on 2 contended CPU cores, masked val loss 0.040. The baseline is
the same model fine-tuned the same way (same step, 800k tokens, same mix, 24 min, val 0.106) on `--direct` data: the
same questions answered with the result only, no program.

```sh
uv run python -m tfs.merge build/tfs_toy3/tuned/step_01465 build/tfs_vm/merged/step_01465 --tools vm --check 4
uv run python -m tfs.vm_sft data --tokenizer build/tfs_vm/merged/tokenizer.json --out build/tfs_vm/sft_data --sessions 6000 --valid 200
uv run python -m tfs.vm_sft data ... --out build/tfs_vm/direct_data --direct
uv run python -m tfs.sft --tokenizer build/tfs_vm/merged/tokenizer.json --out build/tfs_vm/fs_data --sessions 4000 --valid 100
# copy sft_data/tokenizer.json (the task words named) over fs_data's and merged's
TERN_THREADS=2 TERN_DEVICE=cpu build/bin/hybrid_int_train train build/tfs_vm/tuned eval_tokens=8192 \
    sources=build/tfs_vm/sft_data:0.8,build/tfs_vm/fs_data:0.2 data=build/tfs_vm/sft_data \
    from=build/tfs_vm/merged/step_01465 tokens=800000          # the baseline: direct_data, build/tfs_vm/direct
# copy tools.json, tfs/, vm/ into the tuned step (tools.copy_tools)
uv run python -m tfs.vm_sft score build/tfs_vm/tuned/step_00196 --n 200 --tokenizer build/tfs_vm/sft_data/tokenizer.json [--no-tools] [--unseen]
uv run python -m tfs.vm_sft score build/tfs_vm/direct/step_00196 --direct --n 200 ... [--unseen]
```

On 200 held-out sessions (302 turns, 263 questions; inputs from the data's ranges):

| | with the net | the same model, net off (`--no-tools`) | direct baseline (no program) |
|---|---|---|---|
| answer right (the restated result is the true one) | **99.2%** (261 / 263) | 2.7% (7 / 263, all factorial) | 79.5% (209 / 263) |
| by task: sum, factorial, fib, gcd | 76/76, 53/53, 63/63, 69/71 | 0/76, 7/53, 0/63, 0/71 | 76/76, 53/53, 63/63, 17/71 |
| program = the template's tokens | 95.4% (251 / 263) | 95.4% | n/a |
| program, semantically (below) | 251 template, 0 same function, 8 right on this input only, 4 wrong | | |
| whole reply right | 96.0% | 12.9% | 82.1% |
| forced tokens = the spec's | 100% (14,578) | n/a | (none fire) |
| positions where no tool fires, logits = the base's (masks B · nb below on reserved tokens) | 100% (10,515) | n/a | 100% (4,267) |

On inputs past the training range (`--unseen`: sum N for N 13..60, fib N for N 11..25; 60 sessions, 88 questions)
the toy model does not generalize, with the net or without it:

| | with the net | direct baseline |
|---|---|---|
| answer right | 1.1% (1 / 88) | 0% |
| program = the template's tokens | 44% (39 / 88): every other one miscopies the two-digit input | n/a |
| forced tokens = the spec's | 100% (18,993) | n/a |

The interpreter ran every program exactly (18,993 forced tokens, all the spec's; up to fib 25 = 75,025), but the model
restates a wrong number even after a template program's run (`sum 50`: the run ends `halt 1 2 7 5 done`, the model
writes "3 2"). So the 99.2% in range is not evidence that the model learned to copy the result out of the context: with
34 possible results for sum / factorial / fib, it can have learned question -> answer, as the direct baseline did. What
it has learned is to write the template with the question's digits for inputs it saw (and gcd's operands, which it
copies at 95%). Making the restatement a copy needs data whose results it cannot memorize (wide input ranges, random
programs given by the user), and runs longer than the toy's 256-token training windows; not done here.
[tfs_echo.md](tfs_echo.md) makes it a copy by construction instead: the model writes `<|result|>` and a net forces
the digits after halt. On the same 88 unseen questions the echo-tuned toy answers 79.5% (every one of its 70 template
programs right; the other 18 programs miscopy the input), against 0% for the same fine-tune without the echo.

**The program score.** `judge` runs the model's program with `tfs.vm.execute` on the session's input and, with the
input's `set` / `dig` prefix replaced, on 7 other inputs, against the template's results: the same tokens, the same
function (no case here), the right result on this input only, or wrong. All 12 non-template programs are gcd
questions, and all are operand copy errors: for a one-digit operand the model writes the digit twice instead of the
leading 0 (`set a 9 dig a 9` for 9), or miscopies one digit (57 -> 77, 51 -> 52). The interpreter then runs the wrong
program exactly. 8 of them give the right gcd by coincidence (gcd(44, 48) = gcd(4, 48)); in 2 more (gcd(9, 99) run as
gcd(99, 99) = 99) the model restated 9, not its own run's 99: the restatement is not always a copy. So the 99.2% is
251 template programs, 8 lucky wrong programs and 2 restatements that ignored the run; on the in-range inputs the
interpreter itself never erred.

**The baseline.** Trained to answer directly, the same model learns sum, factorial and fib completely: with inputs
1..12 they are 34 answers, a table it memorizes. It cannot memorize gcd over the pairs up to 99: 24%. The net-off
column shows the trace is not learned either: the model, its program written, cannot produce the run itself.

The filesystem still works in the same model (`tfs.evaluate`, 60 held-out sessions, 216 turns): call 100%, reply
99.5%, recall 100% (97 / 97), forced 100% (672), state decoded from the net 60 / 60.

## Limits and next steps

- Four registers, values within ±999,999, 16 instructions, immediates one digit at a time (`dig`), jump targets a
  digit or a register (a target past 9 needs a register). No memory beyond the registers: an addressed memory would be
  one more index head over writes keyed by address, as the registers are (the filesystem's latest-write heads).
- A record is 1-9 tokens; a loop of three instructions costs about 8 trace tokens per iteration, so long runs are
  context-hungry. The forced tokens cost the model nothing to produce, but they occupy its context and the hybrid's
  attention.
- Lazy validation: an ill-formed instruction is an error only when executed.
- The model's job is to write the program and restate the result. In the toy run it fills four templates with the
  question's digits for the inputs it was trained on, and does not generalize past them (above); writing new programs
  from a description is not learned (nor tested).
- The toy tokenizer has no digits or task words: the questions use the tool's digit tokens, and the four task words
  are unused base slots renamed (`vm_sft.name_words`).
