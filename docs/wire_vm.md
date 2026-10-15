# wire VM: tern programs as steps of a ternary step machine

[wire](wire.md) compiles integer tern programs into exact nets of trit-weight ReGLU layers, but a loop is
unrolled: every iteration builds its own layers (gcd for 20 steps is 80 layers), a `while` needs a static
bound, and there is no memory of runtime length. The **wire VM** runs programs as steps instead: one
constant-size step net (trit weights, integer activations, exact) maps the machine state to the next state,
the state is fed back step after step, and memory is attention over the history of writes. It is the idea of
[Transformer VM](https://github.com/AbdelStark/llm-provable-computer) (after Percepta's "Can LLMs Be
Computers?"): one decoding step is one machine step, the feed-forward layers are the instruction, and a memory
read is an attention head whose argmax is the latest write.

Three front ends produce step nets:

- **tern source** (`vmc.tern`): a subset of real tern (functions, recursion, nested loops, lists) compiled
  into a register machine whose every instruction is a gate on the step net. Its output equals the tern
  interpreter's on the same file (differential tests).
- **loop bodies** written with wire's builders (`vm.tern`'s builder API): one loop iteration per step.
- **a small ISA** (`vm_isa.tern`): an accumulator machine with a one-hot program counter, from assembly text.

| part | file |
|---|---|
| the step machine: builder, sparse step net, attention memory and its exact index, runner, traps | `examples/wire/vm.tern` |
| tern source: lexer + parser (in tern) | `examples/wire/vmc_parse.tern` |
| tern source: type checking, lowering to the register machine, the gated step net, the runtime prelude | `examples/wire/vmc.tern` |
| tern source: command line (`prog.tern` → its output) | `examples/wire/vmc_main.tern` |
| differential test programs | `examples/wire/vm_src/*.tern` |
| loop bodies (gcd, Fibonacci, sum / max, bubble sort, histogram) and their plain tern references | `examples/wire/vm_progs.tern` |
| the ISA: assembler, step net, reference interpreter, programs | `examples/wire/vm_isa.tern` |
| demo (builder and ISA): sizes, verification on many inputs, long runs, unrolled vs step machine | `examples/wire/vm_demo.tern` |
| tests | `examples/wire/test_vm.tern`, `examples/wire/test_vmc.tern`, `tests/test_wire_vm.py` |

```sh
uv run python -m tern examples/wire/vmc_main.tern prog.tern            # prints what `python -m tern prog.tern` prints
uv run python -m tern examples/wire/vmc_main.tern prog.tern --stats --ir   # + the instructions, net size, steps
uv run python -m tern examples/wire/vmc_main.tern prog.tern --check    # every read via attention AND the index
uv run python -m tern examples/wire/vm_demo.tern quick                 # builder / ISA: sizes, checked runs
uv run python -m tern.test examples/wire/test_vm.tern                  # 12 tests (~30 s)
uv run python -m tern.test examples/wire/test_vmc.tern                 # 9 tests (~40 s)
uv run pytest -q -n 8 tests/test_wire_vm.py                            # + the differential suite (~3 min)
```

## The step machine (`vm.tern`)

### State and step net

The machine state is a few integer variables, the step counter `t` and an error register (`err`, `e1`,
`e2`). The **step net** is one wire circuit from the current state to the next: its inputs are the state
variables, its outputs the next state, the halt flag, and the keys and values of the step's memory writes. It
is built with wire's builders, so every layer is `v[idx] = (Wl @ v) * relu(Wg @ v)` with trit `Wl`, `Wg`, and
it is compiled once; its size does not depend on how many steps run. It is stored sparsely (per layer the
nonzero trits as (row, column, trit) lists, run with gathers and `scatter_add`): the compiled programs' nets
have thousands of wires, and dense trit matrices over all of them would be mostly zeros.

`vm_build(m, cond)` closes a body: the loop runs while `cond` is 1 and `err` is 0 (`run`); the next state is
the body's when the step runs and raises nothing, else the state stays (a halted machine is a fixed point);
write enables are multiplied by the same `commit = run · relu(1 − faults)`. The runner feeds the next state back
until the halt flag (or a step limit) and records the state of every step.

As a transformer, a step is one decoded token: the residual stream is the wire vector (as in
[wire_graft.md](wire_graft.md)), the wire layers are the FFN blocks, the attention reads sit between them, the
state is what the next token's embedding carries, `t` is its position, the write slots are the KV rows it
appends.

### Memory as attention, with no step cap

Every step appends one KV row per write slot (W per step, fixed by the program) to a cache that starts with a
**default row** and the initial memory (a prompt, key step −1). A write of value `x` to address `a` at step `t`
in slot `w` is

    key = (a, a, −a², −1),  key step ks = W·t + w,  value = x       (a = −1 for a disabled slot)

with `a²` computed by the step net (`w_mul`). A read of address `r` queries with `(r, r, 1, r²)` (`r²` again
from the net), so the first score is

    s1 = 2ra − a² − r² = −(r − a)²          (0 exactly for the rows of address r)

and the score is **lexicographic**: first `s1`, then `ks`. Both levels go through the integer softmax of
[integer_spec.md](integer_spec.md) (`iexp`, scores gap × 32 > 30.5, where `iexp` underflows to exactly 0): the
first selects exactly the rows with `s1 = 0`, the second the largest key step among them, so the read is the
**latest write to `r`**, bit for bit (one-hot asserted on every read). The default row has key `(0, 0, 0, 0)`
(s1 = 0 for every r), key step −2 and value 0: an address never written reads 0.

The first version used one score `ks − B(r − a)²`, which needed a constant `B` larger than every key step
(B = 2^24, so W · steps < 16.7M). The lexicographic score has no such constant: key steps only have to fit in
int64. Tested with key steps of 4.6 · 10^18 and runs whose step counter starts at 10^14 / 10^15 (`t0`), with every
read checked against the index.

**O(1) reads.** The runner reads through an exact index (a map: address → latest value) by default: with
lexicographic scores, the argmax for `r` *is* the last row appended with address `r`, so the index is the
attention's argmax maintained incrementally (Transformer VM uses a convex hull for its 2D keys; here a hash
map suffices). `READ_CHECK` computes both on every read and asserts they agree; `READ_ATTN` uses only the
attention (O(rows) per read, the reference).

**Reads see earlier writes of the same step.** A read's address is a wire computed at some layer; the read
happens right after it (attention sub-layers between the FFN layers; reads can depend on reads, `a[n + a[i]]`).
A `vm_read` after `vm_write` calls in the builder sees those writes: the net forwards them
(`w_select(en · [a_w == r], x_w, mem[r])` per earlier slot, the latest wins); otherwise reads see the memory as
of the start of the step, and the step's writes land at its end.

### Errors and overflow: stop, never a wrong value

- **Traps** (`vm_trap(m, flag, code, info1, info2)`): a 0/1 wire; when it fires while the loop runs, `err` is
  set, the step commits nothing else, and the machine halts. The builder adds one for every read and write
  outside `0..M−1` (`ERR_READ`, `ERR_WRITE`, at any step; in the halting step the loop condition is false, so a
  read of `a[n]` there is not an error, like the tern loop that never executes it). The source front end adds
  index, division-by-zero, stack and heap traps (below).
- **Integer overflow** (`ERR_OVERFLOW`): values are int64 in the net. The runner checks every layer exactly:
  with at most `rmax` trits per row and every wire within ±`wmax` (`rmax · wmax < 2^63`), the row sums cannot
  wrap, and the product `l · relu(g)` is checked against `wmax` (`|l| > floor(wmax / g)`, a cheap max-bound test
  first). A value that would leave ±`wmax` stops the run with an error instead of wrapping. `wmax` is about
  `2^63 / rmax` (sums are built as trees of fan-in 8, so `rmax` ≈ 8: `wmax` ≈ 1.15 · 10^18) and at most tern's
  `INT_MAX`. **This differs from tern on purpose:** tern ints wrap at 40 trits (±6.08 · 10^18); the VM never
  wraps. Programs whose values (and differences of compared values) stay below ~5 · 10^17 behave identically;
  beyond, the VM stops with `integer overflow` where tern prints a wrapped value (`vm_src/err_overflow.tern`:
  `fact(25)`).

## tern source (`vmc_parse.tern`, `vmc.tern`)

### The subset

| | supported |
|---|---|
| program | top-level `fn`s and top-level statements (the main program); `#` comments, `;`, line continuation after an operator, newlines inside `( )` / `[ ]` |
| types | `int`, `logic` (`true` / `false`), `list[int]`; annotations optional (`x: int`, `-> logic`, `list[int]`); unannotated parameter and return types are inferred (to a fixpoint over calls, then checked) |
| statements | `let`, assignment, `a[i] = v`, `if` / `else if` / `else`, `while`, `for i in lo..hi`, `for x in list`, `break`, `continue`, `return [e]`, expression statements |
| expressions | int literals, `true`, `false`, variables, `+ - * / %` (tern's: `/` rounds to nearest with ties toward zero, `%` = `a − b·(a / b)`), `== != < <= > >=`, logic `& \| -` (not short-circuit, as in tern), unary `-`, calls (any depth of recursion, mutual recursion), `[e, ...]`, `a[i]` |
| builtins | `print(...)` (ints, logic, lists; several arguments), `len`, `push`, `min`, `max`, `abs` |
| variables | locals (block scoped, shadowing), parameters, top-level variables (the ones functions use live in memory) |
| runtime errors | `index i out of range for length n`, `division by zero`, `f() reached the end of its body without \`return\`, but returns a value on other paths` (all at tern's line:col), `stack overflow (recursion too deep)` |

Everything else is a compile error with line:col and a message naming the construct ("strings are not in the
wire VM subset", "'match' is not in the wire VM subset", "a tuple ...", "a slice ...", "the type 'str' ...",
"'&' on int ...", "the function sqrt() ...", lists of lists, floats, `<=>`, closures / nested `fn`s, ...). The
lexer and the parser are written in tern (`vmc_parse.tern`, recursive descent into an AST arena), and so is
everything after them; nothing is delegated to the Python implementation.

### Lowering

The program becomes a small register machine, **one instruction per step**:

    mov d = e | br e ? L1 : L2 | jmp L | load d = l[i] | store l[i] = e | len d = len(l) | newlist d (n, cap)
    | ld d = mem[e] | st mem[e] = v | alloc d = n | call f(e, ...) | ret e | emit kind e | trapif e code | trap code | halt

where `e` is a *pure* expression over registers (`+ − *`, comparisons, logic, `min max abs`). Calls, list
reads, `/` and `%` inside an expression are hoisted into temporaries first, in tern's evaluation order (left to
right; `print(f(), g())` evaluates both before printing). For example `gcd` by subtraction:

```
fn gcd(a, b) {                       5: br (r0 != r1) ? 6 : 11
    while a != b {                   6: br (r0 > r1) ? 7 : 9
        if a > b { a = a - b }       7: mov r0 = (r0 - r1)
        else { b = b - a }           8: jmp 10
    }                                9: mov r1 = (r1 - r0)
    return a                        10: jmp 5
}                                   11: ret r0
```

- **Control flow** (nested loops, `break` / `continue`, `if` chains) is a program counter: no hand flattening.
- **Registers.** Every function's parameters, locals and temporaries are registers `r0..r(K−1)`, K the most
  any function needs (locals of closed blocks and statement temporaries are reused).
- **Calls and recursion: the call stack lives in the attention memory.** `call` writes the return address and
  all K registers to `mem[sp .. sp + K]` (K + 1 write slots in one step), moves the arguments into `r0..`,
  `sp += K + 1` and jumps; `ret e` reads them back (K + 1 read heads in one step), puts `e` in `rv` and
  jumps to the saved address; the caller's next instruction copies `rv`. A call past the stack's end traps
  (`stack overflow`).
- **Lists** live on a heap in the same memory: a header `(len, cap, data pointer)` and the data; `newlist`
  writes the header (3 slots), the elements are stored one per step, `l[i]` reads the header's length and data
  pointer (2 heads), checks the bounds in the net and reads the element (a head whose address depends on a
  read). Reference semantics (aliases see writes) follow. `push` doubles the capacity when full.
- **Read after write within a step** cannot happen: every instruction does at most one memory operation (the
  step is split). The builder's own forwarding (above) covers loop bodies.
- **The runtime prelude is written in the subset** (`vmc.PRELUDE`, with intrinsics `__ld __st __alloc __emit`):
  `__push`, `__print_list`, and division: `__udiv(a, b)` is recursive binary long division
  (`q = 2 · udiv(a, 2b) + [r ≥ b]`), `__div` applies tern's rounding (to nearest, ties toward zero) and signs,
  `__mod` is `a − b · div(a, b)`; the division-by-zero check is inline at the operator (`trapif`), so the error
  has the operator's position. Only the prelude functions a program uses are compiled.
- **Types** only matter for checking and printing (a logic value is 0 / 1, a list a pointer). Parameter and
  return types without annotations are inferred over the whole program (several passes until nothing changes,
  then a strict pass that reports any disagreement).

### The step net of a program (`gen`)

The integer `pc` is decoded into a one-hot gate `g_i` for every instruction (`R(i) − 2R(i+1) + R(i+2)`,
`R(m) = relu(pc − m + 1)`: 2 layers). Every instruction's register operands are **gated** by its `g_i`
(`r · relu(g_i)`), so inactive instructions compute on zeros (this also keeps their intermediate values from
overflowing), its pure expressions are built with wire's builders, and every next-state value is the sum of the
gated contributions `transition_i · relu(g_i)` plus a "keep" term `r · relu(1 − Σ writers' g)`: the
instruction is a gate on the FFN. `pc' = (pc + 1) · relu(Σ sequential g) + Σ jump targets` (a branch:
`(L2 + (L1 − L2) · cond) · relu(g)`). The read heads (K + 1, plus one element head) and write slots
(max(K + 1, 3)) are shared by all instructions through gated sums of their addresses, values and enables. The
traps are the bounds checks (`[0 ≤ i < len]` on the gated index, with the safe index `i · [ok]` used for the
element address), `[sp + K + 1 > stack end]`, `[hp + size > memory]`, `trapif`'s condition, and `trap`.

Errors are reported like the interpreter's: the faulting instruction's source position (a call's `(`, an
index's `[`, a division's operator), and `index 3 out of range for length 3` with the actual values (the trap's
info wires). A missing `return` is reported at the call (the return address on the stack gives it).

## Results

### tern source: differential tests

Every program in `examples/wire/vm_src` prints exactly what the tern interpreter prints, including the final
error line (message and line:col), checked by `tests/test_wire_vm.py` (and three random variants of a template
with gcd, division, a selection sort and an in- or out-of-range index):

| program | what | instructions | registers | layers | ops | trit weights | steps | equal |
|---|---|---|---|---|---|---|---|---|
| `arith` | `/` `%` and arithmetic on 21 sign / rounding cases | 132 | 6 | 27 | 1804 | 5738 | 1753 | yes |
| `arrays` | functions with lists: sum, max, reverse in place, aliasing, push, histogram, prefix sums | 174 | 10 | 30 | 2626 | 8476 | 1000 | yes |
| `control` | `break` / `continue`, nested loops, globals used by a function | 85 | 7 | 19 | 1262 | 4010 | 488 | yes |
| `err_div` | division by zero at step 116 (`12 / 0`) | 38 | 6 | 19 | 800 | 2463 | 116 | yes |
| `err_index` | `a[3]` on a 3-list inside a function | 19 | 3 | 26 | 447 | 1334 | 15 | yes |
| `err_stack` | unbounded recursion (default 65536-cell stack; the test uses `--stack 300`) | 9 | 2 | 19 | 279 | 800 | 21846 | yes |
| `err_store` | `a[-1] = 3` | 25 | 5 | 28 | 591 | 1746 | 31 | yes |
| `logic` | `& \| -`, comparisons, a logic-returning function | 72 | 9 | 19 | 1366 | 4328 | 243 | yes |
| `mutual` | mutual recursion (`is_even` / `is_odd`), Collatz with `/` `%` | 93 | 6 | 20 | 1554 | 5014 | 3270 | yes |
| `noret` | a missing `return` | 13 | 1 | 18 | 243 | 723 | 9 | yes |
| `rec` | recursive factorial, Fibonacci, gcd (with `%`), Ackermann(2, 2) | 133 | 11 | 27 | 2554 | 8375 | 1758 | yes |
| `sort` | nested-loop bubble sort and insertion sort (with `break`) of lists built with `push` | 143 | 12 | 30 | 2682 | 8609 | 1783 | yes |

`err_overflow.tern` is the deliberate difference: `fact(25)` wraps in tern and stops the VM
(`integer overflow`). `test_vmc.tern` adds small inline programs (arithmetic and rounding, logic, aliasing,
recursion, nested loops, errors), 13 out-of-subset programs with their exact messages and positions, a run with
every read checked against the attention and a step counter starting at 10^15, and that the net is the same
size after any number of steps.

Steps per source construct: a loop iteration of gcd is 4-5 steps (two branches, a move, jumps); a call is 2
steps plus the body (`call`, `ret`, and the copy of `rv`); `a / b` is a recursive prelude call (≈ 20 steps
plus ~8 per halving level). The step net of a program grows with its instructions (the gates) and registers
(the slots and heads); here 9-174 instructions, 18-30 layers, 243-2682 ops, 723-8609 trit weights.

### Builder and ISA

Sizes (constant whatever the number of steps; the error register and the bounds traps added a few layers
to the first version's nets):

| program | layers | ops | trit weights | reads (stages) | write slots |
|---|---|---|---|---|---|
| gcd by subtraction | 6 | 25 | 82 | 0 | 0 |
| Fibonacci | 5 | 17 | 53 | 0 | 0 |
| sum and max of an array | 9 | 45 | 128 | 1 (1) | 0 |
| bubble sort (two loops as one, by hand) | 14 | 114 | 328 | 2 (2) | 2 |
| counter histogram `a[n + a[i]] += 1` | 15 | 74 | 211 | 2 (2) | 1 |
| ISA gcd (12 instructions) / Fibonacci (15) / array sum (11) | 15 | 118 / 132 / 116 | 348 / 394 / 341 | 1 (1) | 1 |

`vm_demo.tern` compares every step's state (and with `snap` the whole memory) with plain tern loops / the ISA's
reference interpreter:

| check | runs | steps compared | equal |
|---|---|---|---|
| gcd, all pairs a, b in 1..24 | 576 | 3804 | yes |
| Fibonacci, n = 0..80 (F(100) stops with `integer overflow` at step 89: F(91) > wmax) | 81 | 3240 | yes |
| sum / max, random arrays of length 1..20, memory every step | 30 | 305 | yes |
| bubble sort, random arrays of length 2..10, memory every step | 30 | 871 | yes |
| histogram, random arrays of length 1..20, 5 counters, memory every step | 30 | 320 | yes |
| ISA: gcd on 144 pairs, Fibonacci n = 0..11, sum on 15 arrays, memory every step | 171 | 6743 | yes |
| gcd(1, 3000), gcd(9973, 3) | 2 | 2999, 3326 | yes |
| sum / max of 1000 values; histogram of 1000 values; bubble sort of 40 values | 3 | 1000, 1000, 819 | yes |
| ISA gcd(1, 500) | 1 | 3996 | yes |

`test_vm.tern` also checks the attention on a hand-made cache (latest write wins, unwritten addresses read 0,
disabled rows never win, both levels exactly one-hot), key steps near 2^62, a run with `t0` = 10^14 and every
read checked, forwarding of a write to a read in the same step, an out-of-range read at a non-halting step
(`ERR_READ`, the step commits nothing), the fixed point after halting, and the net sizes.

gcd unrolled vs step machine:

| | layers | ops | trit weights |
|---|---|---|---|
| unrolled, 1 step | 4 | 12 | 38 |
| unrolled, 100 steps | 400 | 1200 | 3800 |
| unrolled for all inputs in 1..3000 (gcd(1, 3000) needs 2999 steps) | 11996 | 35988 | 113962 |
| step machine (loop body), any inputs, any number of steps | 6 | 25 | 82 |
| step machine from tern source (`gcd` above with its call and print: 13 instructions) | 18 | 296 | 862 |

## Limits

- **Speed.** The interpreter runs about 100 steps / s on a source program's net (5-15 ms per step: 18-30 sparse
  layers, ~14 tensor ops each, plus the overflow check), 150-250 / s on small builder nets; compiling a program
  takes 2-9 s. The differential suite takes ~3 minutes on 8 workers. Not tried compiled (no ARM64 here).
- **One instruction per step.** A loop iteration takes several steps; packing a basic block per step would cut
  the steps but deepen the net (every step is as deep as the deepest instruction).
- **Value range.** ±`wmax` (about 1.15 · 10^18 for the source programs) instead of tern's 40-trit range, and
  the VM stops where tern would wrap (see above). Intermediate wires count too (a comparison computes a
  difference), so values beyond ~5 · 10^17 may stop the VM where tern computes a correct result.
- **Subset.** No strings, floats, tuples, records, sum types, `match`, maps, closures, nested functions, slices,
  lists of lists, `pop`, `<=>`, shifts, int `&` / `|`, `unknown`. A function must be defined somewhere in the
  file (tern needs it defined before the call runs; the VM does not check that order).
- **Resources.** Memory is 2^20 cells (globals, a 65536-cell stack, the heap); the heap is never freed, and the
  stack overflows at 65536 / (K + 1) nested calls (tern's interpreter allows tens of thousands; `--stack N`).
  `push` copies on growth.
- **Every call saves all K registers** (not only the live ones), and every instruction's read heads run every
  step (the index makes that cheap; attention mode pays O(rows) per head).
