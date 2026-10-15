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

- **tern source** (`vmc.tern`): most of tern's integer language (functions, closures, recursion, records,
  sum types, `match`, strings, lists, maps; ints that wrap at 40 trits exactly like tern's) compiled into a
  register machine whose instructions are gates on the step net. Its output equals the tern interpreter's on
  the same file, runtime errors included (differential tests).
- **loop bodies** written with wire's builders (`vm.tern`'s builder API): one loop iteration per step.
- **a small ISA** (`vm_isa.tern`): an accumulator machine with a one-hot program counter, from assembly text.

| part | file |
|---|---|
| the step machine: builder, static range proof, sparse step net, attention memory and its exact index, runner, traps | `examples/wire/vm.tern` |
| exact 40-trit int arithmetic as wire nets (add / sub with wrap, compare, select, multiply when it cannot wrap) | `examples/wire/xw.tern` |
| tern source: lexer + parser into an AST arena | `examples/wire/vmc_parse.tern` |
| tern source: Hindley-Milner type inference (let-polymorphism by call-graph components) | `examples/wire/vmc_types.tern` |
| tern source: the register-machine IR / monomorphizing lowering, register allocation | `examples/wire/vmc_ir.tern`, `examples/wire/vmc_lower.tern` |
| tern source: fused blocks (several instructions per step) | `examples/wire/vmc_fuse.tern` |
| tern source: the IR → one gated step net; running it, decoding the output | `examples/wire/vmc_gen.tern` |
| tern source: the runtime library in the subset (allocator + garbage collector, division, wide multiply, strings, maps, int `&` / `\|`) | `examples/wire/vmc_lib.tern` |
| tern source: the pipeline, command line | `examples/wire/vmc.tern`, `examples/wire/vmc_main.tern` |
| differential test programs | `examples/wire/vm_src/*.tern` |
| loop bodies (gcd, Fibonacci, sum / max, bubble sort, histogram) and their plain tern references | `examples/wire/vm_progs.tern` |
| the ISA: assembler, step net, reference interpreter, programs | `examples/wire/vm_isa.tern` |
| demo (builder and ISA): sizes, verification on many inputs, long runs, unrolled vs step machine | `examples/wire/vm_demo.tern` |
| tests | `examples/wire/test_vm.tern`, `test_xw.tern`, `test_vmc.tern`, `tests/test_wire_vm.py` |

```sh
uv run python -m tern examples/wire/vmc_main.tern prog.tern            # prints what `python -m tern prog.tern` prints
uv run python -m tern examples/wire/vmc_main.tern prog.tern --stats --ir   # + the instructions, net size, steps
uv run python -m tern examples/wire/vmc_main.tern prog.tern --check    # every read via attention AND the index
uv run python -m tern examples/wire/vmc_main.tern prog.tern --nofuse   # one instruction per step
uv run python -m tern examples/wire/vmc_main.tern prog.tern --budget 24 # deeper fused blocks (default 16)
uv run python -m tern examples/wire/vmc_main.tern prog.tern --stack N --heap N   # memory sizes (cells)
uv run python -m tern examples/wire/vm_demo.tern quick                 # builder / ISA: sizes, checked runs
uv run python -m tern.test examples/wire/test_vm.tern                  # builder, attention memory
uv run python -m tern.test examples/wire/test_xw.tern                  # exact 40-trit arithmetic vs tern ints
uv run python -m tern.test examples/wire/test_vmc.tern                 # source front end (~2 min)
uv run pytest -q -n 4 tests/test_wire_vm.py                            # + the differential suite (fast tier)
TERN_WIRE_VM_FULL=1 uv run pytest -q -n 4 tests/test_wire_vm.py        # every program (~30 min)
```

## The step machine (`vm.tern`)

### State and step net

The machine state is a few integer variables, the step counter `t` and an error register (`err`, `e1`,
`e2`). The **step net** is one wire circuit from the current state to the next: its inputs are the state
variables, its outputs the next state, the halt flag, and the keys and values of the step's memory writes. It
is built with wire's builders, so every layer is `v[idx] = (Wl @ v) * relu(Wg @ v)` with trit `Wl`, `Wg`, and
it is compiled once; its size does not depend on how many steps run. Large layers are stored sparsely (the
nonzero trits as (row, column, trit) lists, run with gathers and `scatter_add`); a layer whose two matrices
over the columns it reads have at most 65536 entries is stored dense over those columns (two matrix-vector
products instead of the scatter: fewer tensor calls per step).

`vm_build(m, cond)` closes a body: the loop runs while `cond` is 1 and `err` is 0 (`run`); the next state is
the body's when the step runs and raises nothing, else the state stays (a halted machine is a fixed point);
write enables are multiplied by the same `commit = run · relu(1 − faults)`. The runner feeds the next state back
until the halt flag (or a step limit).

As a transformer, a step is one decoded token: the residual stream is the wire vector (as in
[wire_graft.md](wire_graft.md)), the wire layers are the FFN blocks, the attention reads sit between them, the
state is what the next token's embedding carries, `t` is its position, the write slots are the KV rows it
appends.

### Memory as attention, with no step cap

Every step appends one KV row per write slot (W per step, fixed by the program) to a cache that starts with a
**default row** and the initial memory (a prompt, key step −1). A write of value `x` to address `a` at step `t`
in slot `w` is

    key = (a, a, −p, n, −1, 1),  p = a·relu(a), n = a·relu(−a)  (a² = p − n),  key step ks = W·t + w,  value = x

(`a = −1` for a disabled slot; `p` and `n` are one ReGLU layer each). A read of address `r` queries with
`(r, r, 1, 1, p_r, n_r)`, so the first score is

    s1 = 2ra − p + n − p_r + n_r = 2ra − a² − r² = −(r − a)²          (0 exactly for the rows of address r)

and the score is **lexicographic**: first `s1`, then `ks`. Both levels go through the integer softmax of
[integer_spec.md](integer_spec.md) (`iexp`, scores gap × 32 > 30.5, where `iexp` underflows to exactly 0): the
first selects exactly the rows with `s1 = 0`, the second the largest key step among them, so the read is the
**latest write to `r`**, bit for bit (one-hot asserted on every read). The default row has key 0 (s1 = 0 for
every r), key step −2 and value 0: an address never written reads 0. No constant has to exceed the number of
steps (the key step only has to fit in int64; the runner asserts `t < 2^56`). Tested with key steps of
4.6 · 10^18 and step counters starting at 10^15 (`t0`) with every read checked against the index.

**O(1) reads.** The runner reads through an exact index (a map: address → latest value) by default: with
lexicographic scores, the argmax for `r` *is* the last row appended with address `r`, so the index is the
attention's argmax maintained incrementally. `READ_CHECK` computes both on every read and asserts they agree;
`READ_ATTN` uses only the attention (O(rows) per read, the reference).

**Reads see earlier writes of the same step** in the builder API (forwarded in the net, the latest wins);
otherwise reads see the memory as of the start of the step, and the step's writes land at its end.

### Errors and overflow: never a wrong value

- **Traps** (`vm_trap(m, flag, code, info1, info2)`): a 0/1 wire; when it fires while the loop runs, `err` is
  set, the step commits nothing else, and the machine halts. The builder adds one for every read and write
  outside `0..M−1` (`ERR_READ`, `ERR_WRITE`). The source front end adds index, division-by-zero, stack, heap,
  `unknown`-condition, `panic` and missing-`return` traps (below).
- **The net's own int64 never overflows silently**, in one of two ways:
  - **static** (`vm_new_ranged`, used by the source front end): every state variable has a declared range,
    and `vm_build` runs an **interval analysis** over the whole circuit: every wire's interval follows from
    its row (sum of the terms' intervals, times relu of the gate's) unless its builder declared it
    (`vm_declare`: lemmas such as "a sum of terms of which at most one is nonzero", "a 40-trit sum after its
    wrap", "a clamp"). The build fails unless every row's true value fits int64, every next state lies in its
    declared range and every written value is a tern int. The runner then checks nothing at run time: no wire
    can overflow for any input in range. The declared lemmas are the trusted part (each is a property of the
    builder that declares it; `test_xw.tern` checks the arithmetic ones against tern ints on edge cases and
    random operands).
  - **checked** (`vm_new`, the loop-body builder): the runner checks every layer exactly (every wire within
    ±`wmax`, `rmax · wmax < 2^63`); a value outside stops the run with `integer overflow` (`ERR_OVERFLOW`).
    Loop bodies use plain wire arithmetic, so e.g. Fibonacci stops at F(91) there.

### Exact 40-trit ints (`xw.tern`)

tern ints are 40 balanced trits: `−INT_MAX..INT_MAX`, `INT_MAX = (3^40 − 1)/2 = 6078832729528464400`, and
`+ − *` wrap modulo 3^40 (`INT_MAX + 1 == −INT_MAX`). One such int fits an int64, but a sum or difference of
two does not, so the plain builders are not exact over the whole range. `xw.tern` splits an operand into its
positive and negative parts `ap = relu(a)`, `an = relu(−a)` (both in `0..INT_MAX`):

- `a + b` wraps up exactly when `ap + bp > INT_MAX` and down exactly when `an + bn > INT_MAX`; both tests fit
  int64, so the wrap bits come from two ReLU steps and `a + b − (2·INT_MAX + 1)(wp − wn)` lands in range: the
  sum **wrapped bit for bit like tern's** (4 layers). `−a` never wraps.
- `b − a = (bp − ap) + (an − bn)` where the two parts never have opposite signs, so `[a < b]` and `[a == b]`
  are exact for any two ints (3-4 layers); `<=>`, `min`, `max`, `abs` and selects follow (a select is
  `on · relu(c) + off · relu(1 − c)`, never `on − off`).
- `a * b`: in the net when the product cannot wrap (`|a|, |b|` below one of three rectangles, e.g. both
  `< 2^31`, or one operand a small constant), proven by a gated `w_mul` with clamped operands; otherwise the
  instruction falls through to `__mulw` in the library: both operands split at 3^20 (balanced: digits up to
  1.7 · 10^9), the partial products recombined with wrapping adds, so the result is the 40-trit wrap of the
  exact product.

## tern source (`vmc*.tern`)

### The subset

| | supported |
|---|---|
| program | top-level `fn`s, `type`s and statements (the main program); `#` comments, `;`, line continuation after an operator, newlines inside brackets; a function must be defined before top-level code calls it (`undefined name 'f'` at the call, as the interpreter) |
| types | `int` (40-trit wrap), `logic` (`true` / `false` / `unknown`, three-valued `& \| -`), `trit` (`'-' '0' '+'`), `str` (UTF-8 bytes), unit `()`, `list[T]` (any T, lists of lists), tuples, records `type P = { x: int, ... }` (generic too), sum types `type S = A(int) \| B` (generic, recursive), `Option` / `Result`, `fn(A) -> B` values, `map[K, V]`, `set[T]`; annotations optional (Hindley-Milner inference; top-level functions are polymorphic and compiled once per type instance) |
| statements | `let` (with tuple / record patterns), assignment (`x = `, `a[i] = `, `a[i][j] = `), `if` / `else if` / `else`, `while`, `for i in lo..hi`, `for x in list / str / map / set` (with patterns), `break`, `continue`, `return [e]`, nested `fn`s (closures), expression statements |
| expressions | literals, `+ − * / %` (tern's: `/` rounds to nearest with ties toward zero, `%` = `a − b·(a / b)`, all wrapping), `== != < <= > >= <=>` on ints, trits, logic, strings, lists, tuples, records, variants; int `&` / `\|` (tritwise min / max), unary `-`, calls (any depth of recursion), closures as values, `[e, ...]`, `a[i]`, `a[i..j]`, `s[i]`, tuples `(a, b)` and `t.0`, records `P { x: 1, ..r }` and `r.x`, constructors, `match` (int / logic / trit literal patterns, `_`, variables, tuples, records, constructors, guards; non-exhaustive matches stop with tern's error), `INT_MAX` |
| builtins | `print` (every type, tern's formatting: lists, records, variants, strings quoted inside containers), `str`, `format` (`{}`, `{{ }}`), `len`, `push`, `pop`, `min`, `max`, `abs`, `panic`, `unwrap`, `expect`, `map_*`, `set_*`, `map_of` / `set_of`; the prelude's functions (`sort`, `sorted`, `reversed`, `sum`, `has`, `index_of`, `map`, `filter`, `fold`, `concat`, `max_of`, ...) are compiled from `tern/std/prelude.tern` itself when a program uses them |
| runtime errors | tern's messages at tern's line:col: `index i out of range for length n`, `division by zero`, `pop from an empty list`, `f() reached the end of its body without \`return\`, ...`, `condition is unknown; use match to handle it`, `panic` / `unwrap` / `expect` messages, `no match arm matched`, `undefined name` (call before definition), `stack overflow (recursion too deep)`, and `out of memory` when the heap is full after a collection |

Outside the subset (a compile error with line:col naming the construct): floats, `import`, tasks /
channels, `parallel` / `gpu`, tensors and trit vectors, `<<` / `>>`, string patterns, nested `type`s, files,
time, random. **Floats are left out on purpose**: tern's floats are IEEE doubles printed with Python's
shortest round-trip `repr`; bit-exact `+ − * /` would be a soft-float library in the subset (feasible: 53-bit
mantissas in int64 cells, the wide-multiply trick above), but printing needs a shortest-digits algorithm
(Ryu / Grisu style, with big-integer arithmetic for exactness), and `sqrt`, `exp`, `log`, `sin` would each need
a correctly rounded implementation to match the interpreter digit for digit. That is a project of its own; a
wrong last digit would break the "same output" guarantee, so floats stop at compile time instead.

The lexer, parser, type inference, lowering and code generation are written in tern; nothing is delegated to
the Python implementation.

### Lowering

`vmc_lower.tern` turns the typed AST into a register machine (`vmc_ir.tern`):

    mov d = e | br e ? L1 : L2 | jmp L | ld d = mem[e] | st mem[e] = v | ldx d = x[i] | stx x[i] = v
    | mul d = a * b (falls through when it could wrap) | call f (args) | calli e (args) | ret e
    | emit kind e | trapif e code | trap code | halt | blk (a fused block, below)

where `e` is a *pure* expression over registers and constants (wrapping `+ −`, comparisons, logic, selects,
`min max abs <=>`), in one of two domains: tern ints (the exact `xw` builders) or small values (logic, trits,
pointers, bytes: plain wire arithmetic, which the range proof also covers). Calls, list reads, `/` and `%` are
hoisted into temporaries in tern's evaluation order.

- **Monomorphization.** Every function is lowered once per concrete instance of its type variables (a worklist
  from main); nested functions once per instance of their parent. A function's pending constraints (indexing
  a parameter whose type is still open, a field of an unknown record) move into its type scheme and are solved
  again at every use, so `sort` on a `list[str]` compares strings.
- **Values** are one cell: ints, logic / trits (−1 / 0 / 1), unit (0), and pointers. Heap objects: lists and
  strings `[len, cap, data]`, tuples and records `[fields]`, variants `[tag, fields]`, closures
  `[code, captured...]`, boxes for captured variables that are assigned, maps `[keys, values]` (linear, in
  insertion order, as tern prints them). String literals and nullary constructors are static data.
- **Calls and recursion: the call stack lives in the attention memory.** `call` writes the return address and
  **the registers live after the call** (register allocation below) to `mem[sp ..]`, moves the arguments
  into `r1..` (r0 is the closure), bumps `sp` and jumps; `ret e` reads the frame back. A call past the stack's
  end traps (`stack overflow`).
- **Register allocation.** Per function instance: liveness over the instruction graph, then greedy coloring
  of the interference graph (parameters precolored). K is the most registers any instance needs (5-12 on the
  test programs).
- **The heap is collected.** `vmc_lib.tern`'s allocator (in the subset) keeps 65 size-class free lists; when
  the heap is full it runs a conservative mark-and-sweep collector: roots are the globals and the whole stack
  (every live register of every frame was saved there by the calls), every cell that points to the start of
  an allocated object marks it; the sweep coalesces every run of unmarked objects into one free block (a run
  at the end goes back to the bump pointer), and an allocation with no block of its exact size splits a larger
  one. Only when the heap is still full after a collection does the program stop with `out of memory`.
  `vm_src/gc.tern` allocates ~2000 objects (~7000 cells) through a 3000-cell heap.
- **Runtime library in the subset** (chunks compiled only when used): `__div` / `__mod` (binary long division
  with tern's rounding), `__mulw`, `__tritwise` (int `&` / `\|`), strings (`__concat`, `__slice`,
  `__str_cmp`, `__str_int`), maps and sets, `unwrap`. Errors inside the library are reported at the user's
  call into it (the stack is walked back to the first non-library frame), as the interpreter reports errors
  inside its builtins.

### Fused blocks (`vmc_fuse.tern`)

One instruction per step makes a loop iteration cost 4-8 steps. The fusion pass turns runs of pure
instructions (`mov`, `br`, `jmp`) into one `blk`: a parallel assignment of registers from the values at the
block's entry (expressions composed by substitution) plus a next-pc expression. Blocks then grow while the
composed expressions stay within a depth budget (16 layers of composed expression by default, `--budget N`):

- **chain**: a pure block whose only predecessor jumps to it is merged in;
- **if-conversion**: `br c ? T : E` with pure `T` and `E` that rejoin becomes selects;
- **tail duplication**: a block jumping to a small pure block (a loop header) evaluates the header too, so a
  loop whose body is pure takes **one step per iteration**.

A fused branch on an `unknown` condition still traps (each block carries a "bad" flag under the conditions
that reach it). Fusion trades depth for steps: every step runs the whole net, so the deepest block sets the
depth of every step.

### The step net of a program (`vmc_gen.tern`)

The integer `pc` is decoded into a one-hot gate `g_i` per instruction (`R(i) − 2R(i+1) + R(i+2)`,
`R(m) = relu(pc − m + 1)`). Pure expressions are built once per distinct structure over **ungated**
registers (shared by every instruction that uses them), and only their results are gated by `g_i`; every
next-state value is the sum of the gated contributions plus a "keep" term `r · relu(1 − Σ writers' g)`. The
read heads (K + 1 frame heads, a list's length and data pointer, one element head) and the write slots are
shared through one-hot gated sums of addresses, values and enables. The traps are the bounds checks
(`[0 ≤ i < len]`, with the safe index `i · [ok]` for the element address), `[sp + frame > stack end]`, the
library's `__oom` / `__panic`, `trapif` / `trap`, and the unknown-condition flags. The whole net passes the
static range proof (every state register is declared `−INT_MAX..INT_MAX`, `pc`, `sp` and the heads their
exact ranges), so the runner never checks a value.

Errors are reported like the interpreter's: the faulting instruction's source position and tern's message with
the actual values (the trap's info wires).

## Results

### tern source: differential tests

Every program in `examples/wire/vm_src` prints exactly what the tern interpreter prints, including the final
error line (message and line:col), checked by `tests/test_wire_vm.py` (and three random variants of a template
with gcd, division, a selection sort and an in- or out-of-range index):

| program | what | instructions | registers | layers | ops | trit weights | steps | equal |
|---|---|---|---|---|---|---|---|---|
| `arith` | `/` `%` and arithmetic on sign / rounding cases | 351 | 7 | 32 | 6202 | 20931 | 1779 | yes |
| `arrays` | functions with lists: sum, max, reverse in place, aliasing, push, histogram, prefix sums | 370 | 8 | 32 | 6724 | 22635 | 993 | yes |
| `closures` | nested functions, captured and assigned variables, counters, functions as arguments and results, memoized recursion, map / filter / fold | 591 | 8 | 32 | 9132 | 31025 | 5511 | yes |
| `control` | `break` / `continue`, nested loops, globals used by a function | 71 | 4 | 27 | 1498 | 4888 | 423 | yes |
| `deep` | recursion 20000 deep | 12 | 2 | 20 | 299 | 919 | 80006 | yes |
| `defbefore` | a call before the `fn` statement has run: `undefined name` | 25 | 2 | 17 | 386 | 1198 | 15 | yes |
| `err_div` | division by zero | 33 | 5 | 27 | 1037 | 3325 | 113 | yes |
| `err_index` | `a[3]` on a 3-list inside a function | 186 | 7 | 32 | 3364 | 11339 | 44 | yes |
| `err_overflow` | `fact(25)`: wraps at 40 trits, as tern | 75 | 7 | 27 | 2012 | 6475 | 2767 | yes |
| `err_stack` | unbounded recursion (`--stack 600`) | 9 | 2 | 16 | 251 | 756 | 201 | yes |
| `err_store` | `a[-1] = 3` | 189 | 7 | 32 | 3470 | 11689 | 54 | yes |
| `gc` | allocates ~6000 cells through a 3000-cell heap (`--heap 3000`) | 354 | 8 | 32 | 6696 | 22692 | 123724 | yes |
| `lists2` | lists of lists, slices, `pop`, prelude list functions, `pop` of an empty list | 866 | 10 | 32 | 15487 | 52187 | 2761 | yes |
| `logic` | `& \| -`, comparisons, a logic-returning function | 61 | 6 | 27 | 1391 | 4535 | 230 | yes |
| `maps` | maps and sets of strings, ints, tuples; printing; `map_of` | 1040 | 8 | 32 | 15296 | 52026 | 3365 | yes |
| `match` | `match` on ints, logic, trits, tuples, guards, `_`; non-exhaustive | 326 | 8 | 32 | 5618 | 18882 | 578 | yes |
| `mutual` | mutual recursion, Collatz with `/` `%` | 128 | 7 | 28 | 2973 | 9728 | 3050 | yes |
| `noret` | a missing `return` | 13 | 2 | 19 | 276 | 820 | 9 | yes |
| `rec` | recursive factorial, Fibonacci, gcd, Ackermann(2, 2) | 332 | 9 | 32 | 6162 | 20740 | 2403 | yes |
| `records` | records, `..r` update, field access, destructuring `let`, tuples | 447 | 8 | 32 | 6968 | 23631 | 385 | yes |
| `sort` | bubble and insertion sort (with `break`) of lists built with `push` | 322 | 9 | 32 | 6432 | 21672 | 1561 | yes |
| `strings` | UTF-8 strings: `+`, `len`, `s[i]`, slices, comparisons, `str`, `format`, iteration | 702 | 10 | 32 | 12597 | 42682 | 4315 | yes |
| `sums` | sum types, Option / Result, recursive trees, constructors as values | 860 | 8 | 32 | 12199 | 41199 | 1887 | yes |
| `trits` | trits, `<=>`, three-valued logic with `unknown`, int `&` / `\|` | 329 | 11 | 32 | 6380 | 21705 | 12840 | yes |
| `wrap` | the 40-trit wrap: `INT_MAX + 1`, products, factorials to 40, hashes | 392 | 8 | 32 | 7640 | 25680 | 24250 | yes |

Each run above is the differential test's (compile, build, run: 5 s to 4 minutes in the interpreter, `gc` 18
minutes: its collections walk the heap a few steps per cell). The nets have 16-32 layers whatever the program
(the library's deepest fused block sets the depth once a program uses the allocator); instructions, ops and
weights grow with the code (the library included).

`test_vmc.tern` adds small inline programs (arithmetic and rounding, the 40-trit wrap across `INT_MAX`,
strings / tuples / `match`, runtime errors), out-of-subset programs with their exact messages and positions, a
run with every read checked against the attention and a step counter starting at 10^15, and that the net is
the same size after any number of steps.

### Steps per loop iteration and speed

Four loops of 400 iterations (`for i in 0..N { s = s + i }`; gcd(1, N) by subtraction; a call
`s = s + sq(i)` per iteration; a list scan with `if a[i] % 3 == 0`), through the previous version of this
compiler (commit `be5ac17`: one instruction per step, the previous runner), the current one without fusion
(`--nofuse`) and with fused blocks at the default depth budget (16) and at 24. Steps per iteration are exact
(the difference between N = 400 and N = 200); steps / s is the run alone (`--stats`, the interpreter, one
process on a shared 4-core machine: ±20 %):

| loop | version | steps / iteration | layers | ops | steps / s | iterations / s |
|---|---|---|---|---|---|---|
| `for` sum | be5ac17 | 5 | 14 | 168 | 322 | 64 |
| | no fusion | 5 | 14 | 168 | 431 | 86 |
| | fused (16) | **1** | 23 | 175 | 263 | **263** |
| gcd | be5ac17 | 4 | 18 | 340 | 224 | 56 |
| | no fusion | 4 | 18 | 340 | 339 | 85 |
| | fused (16) | 2 | 23 | 362 | 269 | 134 |
| | fused (24) | **1** | 36 | 386 | 167 | **167** |
| call per iteration | be5ac17 | 9 | 21 | 1939 | 169 | 19 |
| | no fusion | 9 | 22 | 1978 | 205 | 23 |
| | fused (16) | **5** | 27 | 1991 | 169 | **34** |
| list scan with `%` | be5ac17 | 124 | 29 | 3441 | 120 | 1.0 |
| | no fusion | 163 | 29 | 4268 | 135 | 0.8 |
| | fused (16) | 78 | 32 | 4324 | 123 | 1.6 |
| | fused (24) | **70** | 32 | 4362 | 127 | **1.8** |

- **Steps per iteration**: a loop whose body is pure takes one step per iteration (the `for` sum: 5 → 1; gcd
  at budget 24: 4 → 1). A call costs `call`, the callee's blocks, `ret` and the copy of the result (9 → 5). The
  list scan is dominated by `%` (a library call: the doubling table and the quotient loop, ~4 steps per
  quotient bit); the loop's own instructions (element reads, the branch, the call) are a handful of steps.
- **The trade-off**: fused blocks deepen the net (every step runs every instruction's gates, so the deepest
  block sets the depth: gcd 18 → 23 → 36 layers), and steps / s falls with depth; iterations / s still rise
  (gcd: 56 → 134 → 167). The default budget 16 keeps the net within a few layers of the unfused one on the
  test programs (16-32 layers); `--budget 24` fuses deeper loops.
- **The runner**: at the same net, steps / s rose about 1.3-1.5× (be5ac17 → no fusion on `for` and gcd): small
  layers run as two dense matrix-vector products over the columns they read instead of gather / scatter (6
  tensor calls instead of 9), and a net that passed the range proof runs without per-layer checks. On
  `deep.tern` with depth 2000 (20 layers, 8006 steps): 174 → 258 steps / s. The interpreter's per-call overhead
  (~40 µs per tensor call) is what remains; one step of a 30-layer net is ~200 tensor calls.

### Builder and ISA

Sizes (constant whatever the number of steps):

| program | layers | ops | trit weights | reads (stages) | write slots |
|---|---|---|---|---|---|
| gcd by subtraction | 6 | 27 | 86 | 0 | 0 |
| Fibonacci | 5 | 20 | 59 | 0 | 0 |
| sum and max of an array | 9 | 50 | 137 | 1 (1) | 0 |
| bubble sort (two loops as one, by hand) | 13 | 117 | 330 | 2 (2) | 2 |
| counter histogram `a[n + a[i]] += 1` | 13 | 76 | 212 | 2 (2) | 1 |
| ISA gcd (12 instructions) / Fibonacci (15) / array sum (11) | 14 | 134 / 151 / 131 | 378 / 430 / 369 | 1 (1) | 1 |

`vm_demo.tern` compares every step's state (and with `snap` the whole memory) with plain tern loops / the ISA's
reference interpreter (gcd on all pairs in 1..24, Fibonacci n = 0..80, random arrays for sum / max, bubble
sort and the histogram, the ISA programs, long runs such as gcd(1, 3000)): all equal. `test_vm.tern` also
checks the attention on a hand-made cache (latest write wins, unwritten addresses read 0, disabled rows never
win, both levels exactly one-hot), key steps near 2^62, `t0` = 10^14 with every read checked, forwarding of a
write to a read in the same step, an out-of-range read at a non-halting step, the fixed point after halting,
and the net sizes.

gcd unrolled vs step machine:

| | layers | ops | trit weights |
|---|---|---|---|
| unrolled, 1 step | 4 | 12 | 38 |
| unrolled, 100 steps | 400 | 1200 | 3800 |
| unrolled for all inputs in 1..3000 (gcd(1, 3000) needs 2999 steps) | 11996 | 35988 | 113962 |
| step machine (loop body), any inputs, any number of steps | 6 | 27 | 86 |

## Limits

- **Speed.** The tern interpreter runs a source program's net at roughly 150-400 steps / s (16-32 sparse or
  dense layers, ~6-9 tensor calls each; the interpreter's per-call overhead dominates), and compiling a program
  takes 5-30 s (the type inference, lowering and code generation are tern code run by the interpreter). The
  fast tier of the differential suite takes a few minutes on 4 workers, the full one (`TERN_WIRE_VM_FULL=1`)
  about half an hour. Not tried compiled (no ARM64 here).
- **Division and wrapping multiplication are library calls.** `a / b`, `a % b` (a doubling table, ~4 steps per
  quotient bit) and a product that may wrap (`__mulw`: three divisions by 3^20) cost tens to hundreds of steps;
  the loop that sums the multiples of 3 below 400 spends most of its 60+ steps per iteration in `%`.
- **Fusion stops at memory.** A fused block holds only pure instructions; loads, stores, calls and output each
  take their own step, and a loop with a list read and a store takes several steps per iteration.
- **Floats** (above), string patterns in `match`, `<<` / `>>`, tasks, `parallel` / `gpu`, tensors, trit
  vectors, modules (`import`), files, time and random are outside the subset.
- **Memory.** Stack and heap sizes are free parameters (`--stack`, `--heap`; defaults 4M and 1M cells), but the
  attention key uses `a²`, so the whole memory (globals, stack, heap, the heap's flag and mark-stack areas: about
  stack + 3 · heap cells) must stay below ~3 · 10^9 cells; `--stack 10^8 --heap 10^8` works with every read
  checked against the attention. The collector is conservative (an int that equals an object's address keeps
  it alive) and stops the world (a collection costs a few steps per heap cell); maps are association lists
  (O(n) lookups).
- **The range proof trusts its lemmas.** The interval analysis is exact over the circuit, but the declared
  ranges (`vm_declare`) are claims of the builders that make them (tested, not machine-checked).
