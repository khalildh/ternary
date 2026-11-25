# From tern programs to ReGLU gates

Status: **phase 1: assessment, plan and a small end-to-end proof.** Branch `tern-to-reglu`, which contains
`looped-wire` (lower.tern) and `reglu-tern-builder` (tfs/tbuild, with `reglu-incircuit-learn`'s executor).

The goal is to make tern the single source of truth for the ReGLU gates:

    tern program  ->  a lowering in tern  ->  ReGLU gates v = (sum +-v) relu(sum +-v)  ->  the C executor

With that pipeline, the neural model and its trainer are ordinary tern programs. The interpreter runs them as the
specification, and the gates are compiled from the same file. The bar for the compiled program is the one the
in-circuit work uses now: **equal values at every tick** against the reference, here the tern interpreter's run of
the same source. A second bar is size: **within about 20–30% of the hand-built gate count**. Once both hold, the
hand-written builder (`tfs/tbuild/tick.tern`, `parts.tern`) can be retired.

## Summary

| | result | how known |
|---|---|---|
| what lower.tern emits | wire's `Circuit`: every operation is already a ReGLU unit `(sum +-1 w) relu(sum +-1 w)` with constant cells, the gate form of `tfs/reglu_mem.c`. The gaps are elsewhere: no intervals, no int64 discipline, coefficients written for a layered target, scalar ints and lists only, no division, bits, memory or `while` | read |
| the recommended path | **(b), a tern-program compiler whose backend is tbuild** (builder.tern + lo.tern), with lower.tern's front-end design. Built here as `tfs/tbuild/tlower.tern`. Later, factor out the front end it shares with lower.tern | below |
| the proof | a plain-tern program, the trainer's PRNG (lowbias32, prng_key) inside a `while` of data-dependent length, a constant-bound `for`, a memory read port, `invariant` domains and a `decreases` budget, compiled to **one tick of 4,345 gates** | measured |
| lockstep | **every tick equal** to the interpreter's run of the same file: state, go / done, result, dom = 0, no executor fault. 14 cases of the PRNG walk (0–40 passes) and 12 of a second program. One flipped edge sign is caught | `tests/test_tlower.py` |
| size | the plain-tern PRNG compiles to **0.98–1.02×** ops.tern's hand-built gates: lowbias32 665 vs 650, prng_key 1,141 vs 1,160, a draw 671 vs 656, mulmod 405 vs 406 | `tfs/tbuild/tlower_cmp.tern` |
| the build | the same program arrays from the interpreter (25 s) and from ternc (0.02 s for the tick) | test (digest equal) |
| the loop's own cost | a counting loop's tick is 11 gates: pc, the condition, go / done, the state's selects and its clip into the domain | measured |
| not done | tensors (the trainer's ops on arrays), memory writes, data-dependent addresses, division in the source, path-sensitive intervals, and builds at 8 M gates | phases 2–5 |

## 1. What exists

### lower.tern (branch `looped-wire`)

`examples/wire/lower.tern` compiles integer tern functions, parsed by tparse, into wire circuits. The looped
transformer block (`looped.tern`) runs those circuits as its FFN.

- **Supported:**
  - ints, with logic as 0 / 1;
  - `let`, assignment, `if` / `else if` / `else`, `return`, and calls of the file's functions (inlined);
  - `+ - *`, unary `-`, comparisons, `&& || & |`;
  - `for` with constant bounds, unrolled;
  - list literals read by a constant index, `len`, and `xs[i] = v`;
  - `assert` / `invariant`, dropped unless they fold;
  - `reglu(l, g)` and `relu(x)` as one unit each.
- **Refused:** `while` (in the looped block, data-dependent length is the block's passes; the block halts itself
  through a mean head), records, recursion, division and the bit builtins.
- **Values** are linear forms `sum c_i w_i + k`: `+`, `-` and constant multiples are free. Returns combine one-hot
  in one layer. Independent work shares layers, constants fold, and identical units are computed once
  (hash-consing, opt-in).

**The gate form.** A wire operation is `(sum of +-1 left wires) * relu(sum of +-1 gate wires)` with constant cells,
which is exactly the gate of `tfs/flat_reglu.Builder`, builder.tern and `tfs/reglu_mem.c`. Translating a `Circuit`
into the executor's arrays is mechanical, one gate per operation. The gaps are about everything around the gate:

| | lower.tern / wire | what the ReGLU tick needs |
|---|---|---|
| target | layers (`w_compile`: `out = (Wl v) relu(Wg v)` per layer), so depth matters: coefficients > 1 become copies in the same layer, or a 3^k ladder | a DAG evaluated in program order: depth only shapes the threaded executor's levels. A coefficient c is one gate x·relu(c) (shared), or a repeated edge |
| values | tern ints (40 trits), no intervals: a comparison needs no range | int64 cells, checked per gate at run time (`reglu_mem.c` stops on overflow). The build must prove every interval within 3·2^61, or refuse |
| assumptions | asserts dropped | `assume` = clip plus a violation bit counted into `dom` |
| data | scalars and lists of ints | tensors (the trainer is array code), addressed memory |
| control | constant loops only | `while` across ticks, with done and a budget |
| ops | `+ - *`, comparisons, logic | rounded shifts, division, `iexp`, `isqrt`, bit length, tables, lowbias32 |

### tfs/tbuild (branch `reglu-tern-builder`)

tbuild is a **library that builds gates, not a compiler**. Its parts:

- `builder.tern`: the gate store, constant cells and folding, DCE, and the program arrays;
- `nd.tern`: numpy-shaped wire arrays;
- `ops.tern`: gate forms such as ubits, restoring division, lowbias32 and mulmod;
- `lo.tern`: the interval-tracked ops. Every value is an `IV`, a wire array with one rational interval. It refuses
  past 3·2^61, has `fact` and `assume` → `dom`, and provides `udiv_c`, `fdiv_c`, `rshr_c` / `rshr_v`, `shr_v`,
  `udiv`, `isqrt`, `bitlen`, `iexp_neg`, `table`, onehot / pick, `matmul`, `sumax` / `maxax`, `key` / `hash`;
- `parts.tern` and `tick.tern`: the trainer's parts and the whole tick, hand-written against lo.tern.

It builds the unified 7,992,703-gate program hash-identical to the Python lowering, in 2.0 s and 1.65 GB, at
about 210 B per gate.

### The executor (branch `reglu-incircuit-learn`)

`tfs/reglu_mem.c` runs one program per tick over a register file and a flat int64 memory of regions. It handles:

- read ports whose address is a register the previous tick computed;
- write ports with an enable bit, and the zero page;
- benign values for disabled units;
- faults counted into `dom`: out-of-bounds, range, overlap and domain. Overflow, a register outside its domain or a
  non-bit enable is an error that stops the tick.

Lockstep tests compare every write and every next register at every tick.

## 2. The gap analysis

Each needed feature: whether it exists, the design, its cost, and its overlap with tbuild.

### Tensor ops, attention, the trainer's arithmetic (~8 M gates per tick)

- **Exists.** In lo.tern, as array ops: every arithmetic op the tick uses is there and hash-checked against the
  Python lowering. In a compiler, none: lower.tern and tlower are scalar.
- **Design.** A tensor value in the compiler is a wire array with an interval: lo.tern's `IV`, or a form over
  `IV`s. tern's tensor builtins map to lo.tern ops one for one. Each mapping is an **intrinsic**: the builtin's
  meaning is the interpreter's, and its gates are lo.tern's. Every mapping is checked by a lockstep case on random
  inputs at its bounds.

  | tern tensor builtin | lo.tern op |
  |---|---|
  | `floordiv` by a constant / by a tensor | `fdiv_c` / `udiv` |
  | `rshr` by a constant / by a tensor | `rshr_c` / `rshr_v` |
  | `shl` | `mulc` / `shl_v` |
  | `bitlen`, `isqrt`, `iexp` | `bitlen`, `isqrt`, `iexp_neg` |
  | `take` of a constant table | `table`, or `onehot` + `pick` |
  | `tsum`, `tmax` | `sumax`, `maxax` |
  | `@` | `matmul` |
  | `where`, `clamp` | `select`, `clip` |
  | `lt le gt ge eq ne` | `ge_terms` |
  | `rand32` | `key` / `hash` |
  | narrow dtypes (int8–int32 saturate at every op) | `sat`, or nothing when the interval already fits |

  Narrow dtypes show the discipline paying off: tern saturates int8..int32 at every op, and the compiler emits the
  clip only where the proved interval doesn't fit.
- **Overlap.** Total: the backend is lo.tern. The compiler adds the mapping, the forms (free `+ -`, which lo.tern
  pays a gate for), CSE, and control flow.
- **Cost.** About 1–1.5 k lines of tern for the tensor values and the intrinsics. The forms must stay arrays: one
  `IV` per tensor, not one per element. Per-element scalars would cost far more than tbuild's 210 B per gate.

### Constant-bound `for`

- **Exists** in lower.tern and tlower: unrolled, the body compiled once per iteration.
- **Design.** In the DAG executor, unrolled independent iterations already run "sideways": they land on the same
  dependency levels and cost nothing extra. A dependent chain adds levels, which matter only to the threaded
  executor.
- **What remains.** Tensor loops: a `for` over an axis whose body is elementwise should lower to one vectorized op,
  not n scalar copies, for build time and memory. The tick's source can usually be written with tensor ops directly
  (as `examples/int_tensor.tern` is). A vectorizing `for` is optional.

### `while` across passes

- **Exists:** in tlower (this branch).
- **Design.** The entry function is `prologue; while COND { body }; epilogue`. The registers are pc (0 on the first
  tick), dom, the parameters, the state, and the read ports' addresses. The state is the prologue's variables that
  the body assigns. Every tick computes:

  ```
  cur  = pc ? state : prologue(params)
  go   = pc & COND(cur)
  done = pc & !COND(cur)
  next = assume(go ? body(cur) : cur, domains)
  result = epilogue(cur)
  addr'  = index(next)
  ```

- **Domains and budget.** The state's domains are the loop's own `invariant lo <= v & v <= hi` lines. The interpreter
  checks them, the prover can prove them, and the executor checks them on registers. The pass budget is the bound of
  `decreases m` at entry, + 1. Past the budget the executor stops with an error ("pass budget exhausted"), never a
  truncated result.
- **Checks.** Each check counts into dom under the enable of its code: the prologue's under the first tick, the
  body's under `go`, the epilogue's under `done`. This covers asserts, invariants that aren't domains, and `decreases`
  m ≥ 0.
- **Cost.** 11 gates for a counting loop. Each state variable costs its two selects plus a clip, only where its next
  interval passes the domain.

### Addressed memory as a primitive

- **Exists in the executor** (read and write ports, zero page, enables, faults). **In tlower: reads only.**
- **Reads.** A list parameter is a region, with its size and range given on the command line. `tbl[e]` in the loop
  body is a read port: one cell, whose address register the previous tick computed as e on the next state.
  - The compiler checks that e uses only the pass's starting values: e is lowered again on the starting environment,
    and the two forms must be equal. Otherwise it refuses: "the address uses a value computed in this pass".
  - The address's interval must lie inside the region; that is proved, not checked at run time.
  - Reads of the same region at the same address share a port.
- **Still to build:**
  - **Writes.** `tbl[e] = v` becomes a write port. The address is an output; the enable is the path condition
    and-ed with `go`. The interpreter semantics to match: reads see the memory as it was at the start of the
    pass, and a later read of a cell written in the same pass must refuse (or read from the wire).
  - **Block reads.** A row of a matrix (`W[r]`) is one port of `len` cells.
  - **The zero page.** A read whose address register selects zeros (a reset by address).
  - **Data-dependent addresses.** An address computed in this pass needs the two-tick pipeline the in-circuit doc
    describes: the compiler would split the pass. Phase 4 at the earliest.
  - **Speculative reads.** Every tick reads every port, so a read the interpreter wouldn't make (on the done tick,
    or under a false branch) must still be in range. tlower requires that by proof. A clamp plus a fault gated by the
    enable would relax it.

Multiplexers over tables are never built: the address cone is registers.

### The bound discipline

- **Exists** in lo.tern for arrays, and in tlower for every value:
  - each form carries a rational interval;
  - gates check their left sum, gate sum and product, and lo.tern's `iv` refuses past 3·2^61;
  - facts narrow without gates (a comparison's bit is [0, 1], and the fact narrows a lone wire's interval too);
  - `assume` clips and counts into dom;
  - registers carry domains that the executor checks.
- **Missing: path-sensitive intervals.** The body is computed on every tick, so inside `if i < n` a value derived from
  i can't use i < n unless it is clipped there. Clipping costs 2–3 gates, with the violation gated by the path. The
  design rule is that narrowing under a condition is an `assume` gated by the path; facts stay
  construction-only.
- **Missing: an interval-only dry run** (as `size_tick.py --dry` does). It would find every refusal of a d128 build in
  one pass.

### Overlap with tbuild, and the two paths

**(a) Extend lower.tern to emit ReGLU gates through tbuild.** lower.tern's forms over wire's `Circuit` would get
intervals, and its backend would become builder.tern. Against it:

- **The cost models differ.** lower.tern serves the looped transformer block, a layered target where depth is the
  cost: copies and 3^k ladders keep trit weights inside one layer, and its active work is shallow-circuit
  optimization. The ReGLU tick is a DAG with int64 cells, where gates, edges and intervals are the cost. One file
  serving both would carry two strategies everywhere.
- **The values differ.** lower.tern's values are scalars with no intervals. Retrofitting intervals into every
  operation of a file another session is actively changing would conflict.

**(b) Make tbuild the backend of a tern-program compiler.** The front end follows lower.tern's design: a tparse AST
walk, environments, path conditions, one-hot returns, unrolled `for`. The backend is builder.tern for gates and
lo.tern for values, intervals and the arithmetic. This is what tlower is. For it:

- the interval discipline and every trainer op come for free;
- the program arrays are the executor's own;
- the size bar is reachable by construction: the hand-built tick is lo.tern calls, so a source written in the same
  ops compiles to the same gates, plus control;
- the proof bears this out: within 2% on the PRNG, which needed only two compiler techniques. The first is demanded
  bits: under a mask 2^n − 1, inner masks of at least n bits are dropped, so mul32 written with 16-bit halves becomes
  ops.tern's one mulmod. The second is narrowing a lone wire's interval on a fact.

**Recommendation: (b).** Then, once both have settled, factor out the front end the two lowerings share (≈ 400 lines
are parallel today) behind a small backend interface:

- forms: add, scale and constant;
- gate(l, g), relu and select;
- facts;
- the bits of a value;
- read and write ports.

lower.tern keeps its layered backend, and tlower uses tbuild. That refactor touches lower.tern, so it is a proposal to
the looped-wire session, not done here.

## 3. The proof

`tfs/tbuild/prog_prng_walk.tern` is plain tern, the file the interpreter runs:

- `mul32`, `lowbias32` and `prng_key`, the trainer's counter-based PRNG (`tern/intref_bwd.py`), written as in
  LANGUAGE.md;
- `walk(seed, thr, want, n, tbl)`: a `while` that stops after n passes or once `want` draws fall below thr. Each pass
  draws 4 values from the step's key (a constant-bound `for`) and salts its counter from memory
  (`tbl[bit_and(i, 7)]`). The loop states `invariant` domains and `decreases n - i`.

The pipeline:

1. **Compile.** `tfs/tbuild/tlower_cli.tern SRC walk OUT seed=0:1000000000000 thr=0:256 want=0:160 n=0:40
   tbl=@8:0:4294967295`, compiled with ternc. It writes the program arrays (builder.finish) and `layout.txt`: the
   registers with their domains, the region, the port, the observers and the budget.
2. **Run.** `tfs/tbuild/tlower_exec.py` binds `tfs/reglu_mem.c`: register ports, one read port and the region. It
   runs ticks until done = 1, and raises past the budget.
3. **Reference.** It runs the same source in the interpreter, with one call added to the loop's condition that prints
   the state at every check.
4. **Lockstep.** Tick k ≥ 1 must start from the interpreter's k-th state. The tick with done = 1 must be the last
   check, and its result must be the function's value. dom must stay 0, with no executor fault.

| | result |
|---|---|
| the walk's tick | 4,345 gates, 4,539 wires, 13,432 edges; registers pc, dom, 4 parameters, 3 state, 1 address; budget 41 passes |
| lockstep | 10 random cases and 4 at the bounds (n = 0; seed, thr, want, n at their maxima; early stops by `want`): equal at every tick |
| sensitivity | one edge's sign flipped mid-program fails the lockstep |
| budget | a run capped below its pass count raises "pass budget exhausted" |
| refusals | an interval past 2^62 (x⁴ for x < 2^20); an address computed in the pass; a state without a domain |
| second program (`prog_sum_until.tern`) | 32 gates: reads at the counter, if / else through a called function with two returns, a next value whose interval passes its domain (clipped, counted into dom, never firing in a correct run), an epilogue with two returns. 12 random cases equal at every tick |
| build | interpreted and compiled builds give the same program digest |

**Size against the hand-built ops** (`tlower_cmp.tern`; each program after DCE, input x in [0, 2^32)):

| op | tlower gates | hand gates | ratio | tlower edges | hand edges |
|---|---:|---:|---:|---:|---:|
| lowbias32(x) | 665 | 650 | 1.023 | 1,988 | 1,943 |
| prng_key(123456789012, ctr) | 1,141 | 1,160 | 0.984 | 3,448 | 3,494 |
| lowbias32((key + 3) mod 2^32) | 671 | 656 | 1.023 | 2,005 | 1,960 |
| x · 0x7FEB352D mod 2^32 | 405 | 406 | 0.998 | 1,147 | 1,148 |

Before demanded bits, the same source was 1.75× (lowbias32: 1,140 gates), because each 16-bit half of mul32 was
decomposed separately.

The remaining 15 gates on lowbias32 come from the final value: tlower writes it as 32 terms
bit_i·2^i, while `ops.value32` uses `m32 − m16 + 16 terms`. A rule for this is left out: it is 2%.

How tlower lowers each construct:

- **Forms.** + − and constant multiples are free until a gate reads them. A coefficient of ±2 repeats the edge;
  larger ones cost one shared gate x·relu(c).
- **Comparisons.** x ≥ t is relu(d + 1) − relu(d), or one gate when d's interval allows.
- **Bits.** ubits (ops.tern) makes a value's bits once, and they stay with the value. Shifts and masks of known bits
  are free. xor, or and and cost one gate per bit.
- **CSE.** Every gate and every materialized form is memoized by its terms.

**Not shown by the proof.** Tensors, writes, and scale: the 8 M-gate tick. tlower's memo keys are strings, which is
fine at thousands of gates and too costly at millions.

## 4. The phased plan

Rough sizes, in lines of tern, and what checks each step:

| phase | what | size | check |
|---|---|---|---|
| 1 (this) | assessment; tlower: scalar subset, `while` across passes, read ports, intervals, demanded bits | 1.3 k | lockstep against the interpreter; ops within 2% of hand-built |
| 2 | **tensor values and intrinsics**. Forms over lo.tern `IV` arrays, vectorized gates through `builder.gate_cols`, tern's tensor builtins mapped to lo.tern ops (table above), narrow dtypes saturating only where the interval doesn't fit. Integer CSE keys. One lockstep case per intrinsic on random inputs at its bounds | 1.5 k | each intrinsic: interpreter = executor; gates = the lo.tern op's |
| 3 | **memory writes and ports as the tick uses them**. Write ports with enables, block reads (rows), the zero page, read-after-write in a pass refused, path-gated assumes for narrowing. A `tick(S, R) → (S', W)` form for units that a counter schedules, not one `while` | 0.8 k | the S unit and U's row rule (`srm_row`) written in tern from `tfs/reglu_tick_ref.py`, in lockstep with the existing gate tick and the reference at tiny shapes |
| 4 | **the tick's units in tern**. F, H, B, DW, U, Z, the schedule decode, the benign page and enables. The source is the tern port of `reglu_tick_ref.py` (568 lines of numpy → ~1 k of tern), which the interpreter runs as the spec. Data-dependent addresses (the token's E row) as a two-tick pipeline. The interval-only dry run | 1–1.5 k + the source | per unit: lockstep every tick at the three tiny shapes of `test_reglu_tick.py`, and gates within 20–30% of `tick.tern`'s spans (`stage_counts`) |
| 5 | **d128**. The unified program at ~8 M gates, at tbuild's per-gate cost (≈ 210 B/gate, ~2 s): array forms, no per-element objects, keys as ints. Then the 6,381-tick lockstep of one step against `Trainer.step`, as `lockstep_agent.py` does now | perf work | the step's end state equals the Trainer's; size bar met; then retire `tick.tern` / `parts.tern` (and the Python lowering stays the reference until then) |

**Risks.**

- **The size bar depends on the source.** The hand-built tick contains tuned splits that a natural source wouldn't
  write: `xh_mu`'s 12-bit split, `s2_of`'s limbs, value32. The tern source of the tick must express the same
  algorithms. They are part of the spec anyway, since they decide which intervals fit int64.
- **Exactness traps.** tern's `/` rounds to nearest with ties toward zero, and `%` is balanced. lo.tern's `rdivs_c`
  breaks ties away from zero. The compiler supports only the explicit ops (`floordiv`, `rshr`, …) until each has
  a lockstep case.
- **Speculative work.** Every unit runs every tick. Ports read in a disabled unit or a not-taken branch must be in
  range (the benign page), and their assumes must be gated by the enable. tlower already gates checks by
  pc / go / done.

## Files

- `tfs/tbuild/tlower.tern`: the compiler (front end plus the tbuild backend).
- `tfs/tbuild/tlower_cli.tern`: its command line.
- `tfs/tbuild/tlower_exec.py`: the C executor binding, the interpreter trace, and the lockstep. Python because it
  spawns tern and loads C.
- `tfs/tbuild/tlower_cmp.tern`: the op-level size comparison.
- `tfs/tbuild/prog_prng_walk.tern`, `tfs/tbuild/prog_sum_until.tern`: the proof programs.
- `tests/test_tlower.py`.
