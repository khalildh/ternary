# From tern programs to ReGLU gates

Status: **phases 1–2 done, phase 3 in part** (sections 5 and 6).
- Phase 1: the assessment, the plan, and a small end-to-end proof.
- Phase 2: tensor values.
- Phase 3: memory writes, the S unit's decode, and the U row rule after the normalizer. Branch `tern-to-reglu`, which contains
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
| phases 2–3 | tensors (41 intrinsic cases, sizes equal to lo.tern's on 29 of 31), memory writes and block reads, the S unit's decode (+8% gates at d128) and the U row rule after the normalizer (+9% at d128), each equal to the interpreter and the Python reference | sections 5, 6 |
| not done | the normalizer's int128 (wide-int lowering), records / modules, data-dependent addresses, path-sensitive intervals, builds at 8 M gates | section 6's plan |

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

## 5. Phase 2: tensor values

### The mapping

A tensor value is a lo.tern `IV` (a wire array with one interval) together with its tern dtype. Each tern tensor
builtin is one lo.tern op, the op the hand-built tick calls, followed by the dtype's rule from `tern/tensor.py`:

| tern | lo.tern |
|---|---|
| `+ - *`, unary `-` (scalar operands cast into the dtype first) | `add` `sub` `mul` / `mulc` `neg` |
| `abs`, `sign`, `min`, `max`, `clamp` | `absval` `sign` `minimum` `maximum` `clip` |
| `floordiv` by a constant (either sign) / by a tensor (a ≥ 0, b ≥ 1) | `fdiv_c` / `udivq` |
| `rshr`, `shl` by a constant / by a tensor or an int wire | `rshr_c`, `mulc` / `rshr_v`, `shl_v` |
| `isqrt`, `bitlen`, `iexp` | `isqrt`, `bitlen(absval)`, `iexp_neg(neg)` |
| `lt le gt ge eq ne` (scalars compared exactly, not cast) | `gt2` `ge2` `eq` `bnot`, broadcast |
| `where` (mask nonzero) | `select` (`bnot(eq(m, 0))` unless the mask is 0 / 1) |
| `cast` to an integer dtype | `clip`, only where the interval passes the range |
| `tsum`, `tmax`, `tmin` (rank 1 gives an int) | `sumax`, `maxax` |
| `@`: (m, k)@(k, n), (m, k)@(k), (k)@(k, n), (k)@(k), batched | `matmul` |
| `take`: a constant rank-1 table / rows by a wire index | `table` / `onehot` + `mul` |
| `rand32(shape, seed, ctr)`, constant seed | `key`, `hash`, `hval` |
| `reshape`, `transpose`, `t[i]`, `t[a..b]`, `shape(t)[i]`, `len`, `tensor(...)`, `zeros` | views and constants: no gates |

### The dtype rules, and why they stay exact

- **Narrow dtypes saturate.** int8 / int16 / int32 / trit saturate after every op, so each result is clipped to its
  dtype. The clip costs gates only where the proved interval passes the range.
- **int64 can't wrap.** int64 wraps in tern, but no interval within 3·2^61 reaches 2^63, so it never does here.
- **Out-of-domain inputs count into `dom`.** For `isqrt` of a value that might be negative, or `iexp` of one that
  might be positive (the interpreter would stop), the compiler emits an assume: a clip, with the violation counted
  into dom.

The front end also gained:
- vector registers;
- compile-time constant parameters;
- `fn` mode, which compiles a plain function as one tick (its value is the observer "result");
- tensor returns and tensor selects across branches.

### Results

| | result |
|---|---|
| exactness | 41 cases (`prog_tensor_ops.tern`, one per builtin, plus scalar `/` `%`, a softmax row and qerr8's quantizer), each equal to the interpreter on 42 draws: random values, all-low and all-high corners | 
| sensitivity | one saturation bound off by one (`clip(lo − 1, hi)`) fails the int8 cases |
| size | `tlower_tcmp.tern`, 31 rows: **equal gates** to the hand-built lo.tern calls on 29. rshr by a tensor is +1.0%: shr_v's interval passes int32 after the half is added, so the compiler emits a clip that never acts. The softmax row is +0.6%: it doesn't know x − tmax(x) ≤ 0, so `iexp`'s assume costs a clip |

### Compiling the trainer's own source

`examples/int_tensor.tern` itself does not compile yet, and the reasons are findings, not bugs:

- **`iln`** forms `shl(S, max(30 − k, 0))` with k = bitlen(S) − 1. Its interval is 2^70, so the build refuses it:
  the fact that S·2^(30−k) < 2^31 is relational. The next step, `rshr(u * -18698223, 30)`, would need u < 2^31,
  which is relational again.
- **`qerr8` at full int32 errors** forms r·m with r < 2^32 and m < 2^31. That is up to 2^63, genuinely past the
  circuit's bound, and the build refuses it (`test_trainer_bound_refused`). With |e| ≤ 10^6 the same code compiles
  (1,084 gates) and is equal to the interpreter. The tick's reference (`reglu_tick_ref.rows_q8`) first shifts the
  errors to 30 bits: that formulation is the one a tick source must use.
- **Missing constructs:** records (`Norm`, `Loss`), modules (`import`), lists as parameters, and `if GPU` branches on
  run-time flags. The int128 sums of the parameter rule are the subject of section 6.

So the tick's source should be written to the circuit's bound, as `reglu_tick_ref.py` is. Where a value's bound is
relational, it states the bound with an assert, which is an assume counted into dom (section 6) or a `clamp`.

## 6. Phase 3: memory, and the S and U units

### Memory

- **Regions.** A region can be an int64 tensor parameter (`P=@T:SIZE:LO:HI`).
- **Reads.** `R[a..a + n]` is a block read port of n cells, n a constant; `R[a]` reads one cell.
- **Writes.** `R[a] = v` and `assign(R[a..a + n], v)` are write ports.
  - The enable is `go` and-ed with the path's conditions, so a write under an untaken `if` is dropped, as in the
    interpreter.
  - The value's interval must lie inside the region's declared range.
- **Addresses.** Write addresses come from registers too, so like reads they must be functions of the pass's
  starting state. The tick computes them on the next state for the next tick.
- **Ordering.** The interpreter writes in place. A read of a region after a write to it in the same pass is
  therefore refused, so the interpreter's reads see the pass's starting memory, as the executor's do. Two writes that
  overlap within one tick are the executor's overlap fault.
- **Lockstep.** The lockstep now compares every region after every tick, as well as the state.

`prog_rows.tern` is the unit form: counters in the loop's state select the rows. Sweep 0 writes each row's sum of
squares into S; sweep 1 reads all of S as one block and steps each row of P. It compiles to 754 gates with 3 read
ports (4, 6 and 4 cells) and 2 write ports, and six random runs of 14 ticks are equal to the interpreter in state and
memory at every tick.

**Not built:**
- the executor's zero-page register. The source expresses a reset by a select, or by a region row that is never
  written; the register is an optimization of the latter;
- data-dependent addresses: a two-tick pipeline, as before.

### The S unit: the schedule decode

`prog_decode.tern` writes `reglu_tick_ref.decode` in tern. For tick τ it gives each unit's enable and its (token,
layer, …) fields, 0 when the unit is off, which is what `decode_gates` emits.

tern has no floor division on ints, so the source uses `fdiv(a, b) = (2a − b + 1) / (2b)` (floor for a ≥ 0). The
compiler turns that into one restoring division. The remainders are stated with
`assert(0 <= r & r < TL, ...)`, which is the new **narrowing assert**: it clips r to the interval and counts a
violation into dom under the enable and the path. The other conjuncts of an assert are checks.

| | result |
|---|---|
| values | every tick of a step equal to the interpreter **and** to `reglu_tick_ref.decode`, at two tiny shapes (109 and 137 ticks) |
| size, tiny shape (T 3, NL 2, B 2) | **227 gates vs decode_gates' 207** for the same fields (+9.7%) |
| size, d128 (T 40, NL 4, B 16) | **326 vs 302** (+7.9%) |

The overhead is the three remainder clips. A `floordiv` on ints in tern (or a divmod), with its remainder's interval
from the division itself, would remove them. That is a language change, so it is a proposal.

### The U unit: the row rule after the normalizer

`prog_srm.tern` is `srm_row` from z on, written with the tern trainer's own formulas (`examples/int_params.tern`
`update_m` and `finish16`) on one row:

- the normalized gradient z = sat32(⌊g·K / 2^S⌋), with a variable S;
- the 7/8 momentum, with 3 hash bits;
- the step;
- the int16 master row rounded by the hash's low 16 or 17 bits;
- the row scale's doubling and halving.

| | result |
|---|---|
| values | the circuit equals the interpreter, and the interpreter equals `reglu_tick_ref.srm_row`'s arithmetic (given K, S), on 80 random rows at the full input intervals, the halving and doubling paths included |
| size, row of 8 | **10,734 gates vs 9,361** for `srm_update`'s lines from z on (+14.7%) |
| size, d128 row of 128 | **152,934 vs 140,401** (+8.9%) |

The hash is a 32-bit port in both, so the hand version decomposes it once. Most of the overhead is h mod 2^16 / 2^17,
which the tern formulas take by variable shifts of h. A bit cache on tensors (the scalar one exists) would make those
free. These are not checks against the gate tick itself: the gate tick's U unit includes the normalizer. They are
checks against the reference the gate tick equals at every tick.

**The normalizer is the next gap.**
- In tern it is int128:
  - msq is ⌊(Σ g²)·2^8 / n⌋, up to 2^70;
  - r2 is up to 2^72, kept as two 36-bit limbs in the tick's memory;
  - rms is isqrt(⌊r2·2^32 / c⌋·2^8);
  - and from rms come K and S.
- The hand-built tick does this bit-serially: `msq_bits`, ripple adders, `rms_stream` and `ks_const`.
- The compiler needs **wide-int lowering**: int128 values carried as bit vectors (the scalar `V.bits` idea on tensors),
  with + by ripple adds, division by restoring streams, isqrt digit by digit, and shifts as reindexing. With that,
  `int_params.tern`'s normalizer becomes compilable as it is written.

### The normalizer: int128 as bit vectors

**Representation.** An int128 tensor's elements can pass 2^62, so tlower keeps them as bit vectors: per element its
bits, LSB first, each a 0 / 1 array over the tensor's shape. This is the representation the hand-built normalizer
uses (`msq_bits`, `ripple`, `rms_stream`). The ops:

| int128 op | lowering |
|---|---|
| `cast(x, "int128")` of an int64 value ≥ 0 | its bits (ubits) |
| `tsum(cast(x * x, "int128"))` | limbs: \|x\| = h·2^k + l, the int64 sums of h·h, h·l and l·l, combined in bits |
| `+`, `-` | ripple carry / borrow. a − b needs a ≥ b: proved by the intervals, or because b = ⌊a / 2^k⌋ of the same a |
| `shl` / `floordiv` by 2^k | free: the bits move |
| `floordiv` by a constant or an int64 array | restoring division from the top bit, the remainder an int64 array |
| `shl` by a small variable | the shift's one-hot and-ed with the bits |
| `isqrt` | digit by digit |
| `min(x, 2^m − 1)` | the top bits' OR selects |
| `cast` down | the bits' weighted sum, when the interval fits |

Parameters and results that are int128 are 36-bit limbs, as the tick's memory keeps r2. Negative int128 values are
refused. The front end also gained modules (`import … as`, qualified calls and constants), records and list literals.

**The program.** `prog_norm.tern` imports `examples/int_params.tern` and compiles:
- update_m's mean square, as written;
- `IP.fold`, as written;
- `IP.mult`, in a form written to the bound.

The bias weight after a fold is assumed to lie in [2^25, 2^32]. That is an assert (counted into dom), the same
assume the hand-built `rms_stream` makes.

**`IP.mult` itself is refused** (`test_mult_as_written_refused`). At these bounds (rms < 2^43.5) its `if tmax(rms) > 2^46` folds to the
int64 branch. That branch forms q·2^j, 2^62 − q·r1 and r1·2^−j, which fit only through relations between
r1 and j = bitlen(r1 − 1) − 32 that intervals don't see. `mult_b` is mult's own int128 branch,
⌊2^(S+24) / max(rms, 1)⌋, with K < 2^31 stated by a `min` that never acts. It equals `IP.mult` in the interpreter
(`test_mult_b_equals_mult`). The general fix would be relational intervals: case splits on a small-range variable
such as j. It is not built.

| | result |
|---|---|
| values | the circuit equals the interpreter, and both equal `intref_params.Normalizer` (msq, fold, mult) on 60 rows: gradients up to ±(2^31 − 1), r2 up to 2^72 − 1, every c |
| size, row of 8 | **5,216 gates vs the hand-built normalizer's 5,276** |
| size, d128 row of 128 | **15,144 vs 15,116** |

**The bit cache, and the trainer's floor-shift idiom.** Two changes recover the rule's overhead:
- **A bit cache on tensors.** A tensor ≥ 0 is decomposed into bits once, and every ⌊x / 2^k⌋ after that is a sum of
  its bits. This saves 272 gates on a row of 8.
- **The floor-shift idiom.** `clamp(rshr(x − 2^(S−1), S), lo, hi)` is the tern trainer's way of writing
  clamp(⌊x / 2^S⌋), where 2^(S−1) is made by `shl(1, S − 1)`. tlower lowers it as one restoring division of |x|
  with only as many quotient bits as the clamp keeps (`parts.tern clamp_shr`, the hand-built tick's).

With both, the whole U row, normalizer plus rule, is smaller than the hand-built one:

| U row (normalizer + rule) | tlower | hand-built |
|---|---:|---:|
| row of 8 | **14,004** | 14,637 |
| d128 row of 128 | **143,812** | 155,517 |

### Int `floordiv` in tern, and path narrowing

`floordiv(a, b)` on ints is a language change, landed on main as PR #446: the interpreter, compiler.py and ternc
stay byte-identical, with LANGUAGE.md updated and differential tests added. It was accepted on the targeted tests;
the full check was not run, at the user's instruction.

In tlower:
- `floordiv(a, c)` is one restoring division, and `a − c·floordiv(a, c)` is that division's remainder, in
  [0, c − 1], with no multiply.
- **Path narrowing.** In an `if`'s branch, an int variable compared with a constant in the condition is clipped to the
  interval the branch runs under. That is the identity wherever the branch's results are used, and the select drops
  the other lanes.

| S unit's decode | tiny shape | d128 |
|---|---:|---:|
| hand-built `decode_gates` | 207 | 302 |
| before (rounding division + narrowing asserts, no path narrowing) | 227 | 326 |
| the same source with path narrowing | 145 | 289 |
| **written with `floordiv`** | **111** | **252** |

floordiv saves 34–37 gates against the assert version under the same compiler. Both versions equal the interpreter
and the Python reference at every tick, at two shapes.

### Relational bounds by case splits

**The problem.** Some ops are bounded only through relations between their operands:
- in `int_params.mult`, j = bitlen(r1 − 1) − 32 and q = ⌊2^62 / r1⌋, so q·2^j < 2^31 even though q < 2^62 and j ≤ 12;
- in `iln`, k = bitlen(S) − 1, so S·2^(30−k) < 2^31.

**The rule.** When an op's interval, computed from its operands, passes 3·2^61, tlower looks for a small-range variable
s in the code before it. s must be defined as `bitlen(base ± c) ± c′`, and the op must depend on it.
- **Cases.** Every value v of s's proved interval is a case. More than 256 values is refused; a subset is never
  taken.
- **Each case.** s is v, and the base is narrowed by bitlen's inverse. An empty base means no element is in that case.
  The function's lets after the base are lowered again, and then the op.
- **The result.** The op's interval is the hull of the cases' intervals.

**Soundness.** The split is sound for elementwise code: each element of the result depends on one element of s, and
that element is in one case. So a case run refuses ops that mix elements: reductions, products, gathers, reshapes and
transposes.

**Gates.** The cases' gates only give intervals: nothing reads them, `builder.finish` drops them, and every memo is
restored afterwards. The op itself is emitted once, with the plain lowering's gates and the hull as its interval: one
uniform circuit with no per-case copies.

**Related changes:**
- `a − q·b` with q = `floordiv(a, b)` of tensors is the division's remainder.
- A 63-bit quotient (a / 1 with a up to 2^62) is taken apart, because lo.tern's restoring division can't form its top
  trial divisor.
- Top-level env flags (`let GPU = env(...) == ...`) are decided at compile time.
- `&` and `|` work on trit tensors.
- A `panic` is a dom check.
- Tensor literals can be built from wires.

**Results:**

| | result |
|---|---|
| `int_params.mult` as written | circuit = interpreter = `intref_params.Normalizer` = the int128 form, on 83 rows across every bit length of r2 (so j > 0 and j ≤ 0) plus the edges |
| `int_tensor.iln` unchanged, over 0 < S < 2^62 | circuit = interpreter = `intref_train.iln` on 61 inputs, every bit length |
| regression | the program digests of the 50 programs that compiled before are unchanged (`scripts/research_tlower/digests.py`) |
| normalizer, mult as written | 5,793 gates vs the hand-built 5,276 (+9.8%); d128 row: 15,721 vs 15,116 (+4.0%) |
| the whole U row, mult as written | 14,581 vs 14,637; d128 row: 144,389 vs 155,517 |

### The trainer's own source, unchanged

This section covers the work since the first case splits.

**The compiler.**
- **Case splits.**
  - **Candidates.** Names defined by `bitlen(..)` (± c, and `max(bitlen(B) − c, 0)`) are split on their values. Wide
    names (a row maximum, a root) are split on their bit length.
  - **Pushing a case back.** A case's knowledge flows back through the definitions: names, ± c, `max`, `cast`,
    `col`/`reshape`, `abs`, `tmax`, `isqrt`, `bitlen`, and any pure subexpression by its key.
  - **Per-row split variables.** Every value made from the split variable must keep its rows on axis 0: elementwise
    ops of the same rank, reductions over the last axis, reshapes that keep axis 0, a product's left side. Anything
    else fails the case run.
  - **Failure.** A failing case run gives its split up, and the next candidate is tried.
  - **`where` tightening.** A `where` whose mask depends on a split variable gets the hull of its cases' sides.
- **Expression-level common subexpressions.** A pure tensor expression over the same bound values is lowered once.
- **Path narrowing.** In an `if` branch, `v < c`, `v != c` at an interval end, and `tmax(X) < c` / `tmin(X) >= c` clip
  the variable. A `panic` ends its path and counts into dom.
- **Module-global int arrays** (`int_tensor`'s saturation counter SAT) are state registers when code the entry
  reaches writes them. Otherwise they are their initial constants: `int_params.RULE` folds unless `set_rule` is
  reachable.
- **Effects** (memory and global writes, checks) run under the path, the conditions earlier returns exclude, and the
  call sites' paths.
- **Shared values.** `assign(t, v)` into a tensor and `l[i] = v` into a list give the caller's variable the new value,
  as tern shares them.
- **Other additions:**
  - records in declaration order;
  - list values: `push`, indexing, `len`;
  - ptrit as trits;
  - batched matrix products;
  - signed tensor division, with b ≥ 1 assumed into dom where the interval allows 0;
  - exact intervals for tensors of constant cells;
  - compile-time env flags (`let GPU = env(...) == ...`).
- **qerr8, qerr8w, qerr3** use PR #449's bit-identical comparison (every intermediate below 2^48).

**Checks.** Every function below equals the interpreter on random inputs plus the corners:
- the value;
- the state after the call;
- in-place updates;
- the saturation counter.

Functions that take records are called through entries that build the records (`tfs/tbuild/trainer_wrap.tern`,
`params_wrap.tern`), appended to an unchanged copy of the file. The 50 programs that compiled before keep their
program digests, except qerr8q, which CSE takes from 1,084 to 1,030 gates.

**examples/int_tensor.tern**

| function | compiles as written | gates (example shape) | vs hand-built |
|---|---|---:|---|
| rdivs, sat32, pow2t, arange, col, pow2, ibitlen, wide, fits | yes | 0 – 1,248 | — |
| satc, addc, count_sat, at_bound, sat_count | yes (SAT is a register) | 0 – 115 | — |
| silu_bwd, mul_bwd, err_rescale | yes | 1.7 k – 3.2 k | — |
| inorm (3×8) | yes | 14,754 | — |
| bitlinear16, residual (2×8 → 6) | yes | 2,894 / 2,954 | — |
| lin_bwd | yes | 39,265 | — |
| rope, rope_bwd (B 2, T 2, H 2, D 8); swapped, heads, tr, bth, ctx_of inside them | yes | 3,312 / 12,007 | — |
| attend (probs inside it) | yes | 20,337 (25,921 before the quotient rule below) | — |
| loss, iln | yes | 43,151 / 7,356 | — |
| unheads | yes | 551 | — |
| embed, head (a < 2^28), silu, glu_bwd, head_bwd | yes | 664 – 19,799 | — |
| qerr8, qerr8w, qerr3 (after PR #449) | yes | 16.3 k / 20.7 k / 17.7 k | — |
| idot, dot_into, dot16_into (the callers' shifts 24, 16) | yes | 5.1 k – 8.1 k | — |
| norm_sr | yes (passes the forward's s, r through) | 0 | — |
| norm_bwd (h as the GPU norm leaves it: s, r recomputed from x) | yes | 47,185 | — |
| attn_bwd | yes | 45,808 | — |
| **idot with a variable shift** | no | — | the sum's bound is the caller's: with s a wire in [0, 62], lo.tern's variable shift overflows; with the callers' constant shifts it compiles |
| view, view_t, model, refresh, refresh_t, lin (the builtin model as a record, below) | yes | 0 (views) | — |
| glu (4×8, FFN 8) | yes | 165,576 (the SiLU table lookups: ~160 k) | — |
| head_loss (4×8, V 5) | yes | 51,171 | — |
| body, forward (1 layer, D 8, 2 heads, FFN 8, N 4, V 5) | yes | 308,541 / 315,281 | — |

**examples/int_params.tern**

| function | compiles as written | gates (one row of 8) | vs hand-built |
|---|---|---:|---|
| fdiv, col, rule_cfg, set_rule (RULE a register when reachable), pstate_at (inside the entries) | yes | ≤ 134 | — |
| fold + mult (the normalizer) | yes | 5,793; d128 row: 15,719 | 5,276; 15,116 (+9.8%, +4.0%) |
| update_m's rule from z on (`prog_srm.tern`, its formulas) | yes | 8,788; d128: 128,668 | 9,361; 140,401 |
| normalizer + rule (the U row) | yes | 14,581; d128: 144,387 | 14,637; 155,517 |
| finish16 | yes | 4,464 | — |
| hashes | yes | 6,396 (2×4) | — |
| update, fixed, embed16, embed (int8) (c ≥ 2^25, as after a first step) | yes | 18.2 k / 18.9 k / 21.3 k / 21.0 k | — |
| embed16m + update_m (the whole int16 rule: normalizer, momentum, rounding, hashes from (seed, t), clip count) | yes | 20,685; d128: 220,453 | parts.tern `srm_update` with the key from (seed, t): 22,645; 269,725 (−8.7%, −18%) |

The +41% reported before compared embed16m with a hand-built U row that had no hashes (`hand_srm` takes h as a
port). Like for like, against the tick's own rule `srm_update` (normalizer, momentum, rounding, row scale, its hashes
from `L.key`), tlower is smaller (`tlower_ucmp.tern`, rows `int16_rule` and `hashes`):

| part (n = 8; n = 128) | tlower | hand-built |
|---|---:|---:|
| the normalizer (fold + mult as written) | 5,791; 15,719 | 5,276; 15,116 |
| the key and the hashes | 6,396; 85,116 | 6,525; 87,165 |
| the rest (momentum, rounding, clip, row scale) | 8,498; 119,618 | 10,844; 167,444 |
| the whole int16 rule | 20,685; 220,453 | 22,645; 269,725 |

(The parts are compiled separately, so they add up to the whole only roughly.)

### A term ≤ its non-negative sum

- **Value provenance.** Each tensor value's definition is kept by its wires, for the ops a bound can be pushed back
  through: `tsum` of terms ≥ 0 or of `b * b` (one value times itself), `isqrt`, `floordiv` by a constant or of a
  constant, `+`, `−`, `*` / `shl` by a constant, `rshr`. Only exact results count: int64 (never saturated), or a
  result whose interval shows no clip.
- **Backward.** In a case run, a bound on a value narrows what it was made of, wherever that was computed (a callee's
  lets too: the AST trace stops at a call). The narrowed intervals are facts by wires, applied wherever the value
  recurs. `tsum(b * b) ≤ hi` gives `|b| ≤ isqrt(hi)`. This is what bounds norm_bwd's `x >> s` by the root r.
- **Forward.** `floordiv(c T + floordiv(S, k), S)` with S = `tsum(T)`, T ≥ 0, k ≥ 2, is in [0, c]: the softmax's
  probabilities ≤ 2^15. The division's quotient bits come from that bound.
- **Supporting changes:**
  - a let gets the hull of the splits that bounded its nodes (a product's shift);
  - `col(bitlen(..) − c)` and `bitlen(X) + Y` (Y one value in the case) are split candidates;
  - splits within a case, depth 1;
  - a negative tensor shift is assumed away into dom (the interpreter stops on one);
  - `rshr` by a variable shift of |x| up to 3·2^61 (halved first where lo.tern's would pass the bound).
- **A record's wide fields.** A tensor field past 2^40 that leaves its function in a record is bounded by the
  function's splits, nested one deep. inorm's `a = m 2^31 / (127 rms)` goes from 2^62 to 2^21 (s, the root's bit
  length, the sum of squares). bitlinear16's `a * scale` then fits, and body compiles.
- **Case runs:**
  - a division by zero is outside the domain;
  - an empty case is skipped, and its emptiness no longer leaks into the enclosing case;
  - constants are not row-dependent;
  - elementwise ops keep their shape where lo.tern dropped a zero term;
  - nested and tightening splits replay only what the node needs.

The 50 regression digests are unchanged. Every other trainer function keeps its gates and digest, except attend
(25,921 → 20,337, from the quotient rule).

### The builtin model as a record

The model-object functions read `load_imodel`'s builtin model: ints vectors, trits matrices and BitLinears' integers.
tlower takes it as a record of the same fields (`trainer_wrap.tern`'s `WModel`, `WLayer`, `WBit`), built from tensors:
- ints and trits are the tensors of their values: `tensor_of`, `to_ints`, `to_trits` and `packed` are views;
- a string literal is only a message (`fits`'s, `lin`'s panics);
- the BitLinear's `bits` is a constant, so `lin`'s width check is static.

The interpreter runs the same functions on the same record, untyped, so the lockstep compares them as written.

The SiLU table is a constant tensor parameter (`C:DTYPE:SHAPE:PATH`), as the model's table is fixed, so its lookups
are tables (lo.tern `table`). A table that is a port would cost a 65,536-way select per element.

What this leaves open for the tick: the trainer's update writes the model in place (`packed` shares the trits' storage
with TModel's views). As state, M's tensors are memory regions or registers that both views name. The tick form needs
that aliasing (one storage, two names) before `train_step` compiles.

### The trainer's train(), as written

`examples/int_tensor_trainer.tern`'s `train()` compiles whole: its closures, the builtin model, the data, the trit
updates in place, the integer SR rules, the saves (`tfs/tbuild/train_lockstep.py`, `tests/test_tlower.py`
`test_train_step`). At vocab 8, D 8, 1 layer, 2 heads, FFN 8, the step lines, the saved model and every trit-update
state equal the interpreter's:

| run | gates | compile |
|---|---:|---|
| B 1, T 2, 1 step | 1,177,230 | ~2 min |
| B 1, T 2, 2 steps | 2,313,460 | 5 min, 4.4 GB |
| B 1, T 2, 3 steps | 3,516,762 | 9 min, 5.2 GB |
| B 2, T 3, seed 5, 2 steps | 4,715,878 | — |

These run in fn mode: the whole run is one function, the loop unrolled (its trip count is a constant). One trainer
source change: `trit_update.tern`'s K = min(.., 2^31 - 1), bit-identical (PR #452).

**What it took.**
- **The heap.** tern's tensors, lists (ints arrays) and int128 values are shared objects. Once bound (a name, a
  parameter, a list element, a record field), they are heap cells, and a write through any reference is seen
  through all.
  - Writes are gated by the path and the callers' paths.
  - `packed(w)` is the cell itself.
  - reshape, transpose, a slice or a row of a cell is a view, recomputed when the cell changes; a write through
    one is refused.
  - A name bound to two cells on an if's branches is a select view; a write goes to both under the condition.
  - A branch's tmax narrowing is a clip view.
- **Closures.** A function with nested functions keeps its variables in variable cells, which its closures share.
- **The builtin model** is a parameter: a record of cells from a description file. Its fields have declared domains
  (gains [0, 2^17], scales [1, 2^19], embedding scales [1, 2^32)); a write outside them counts into dom.
  `u16_len` / `load_u16` read a data tensor. `iembed_get` / `iembed_put` / `iset_scale` read and write the cells.
  `save_imodel`, `save_ragged` and `print` are outputs. `clock_ns` and `isat_count` are 0 (timing only, so PROF
  is not compared).
- **Control flow and builtins:**
  - while loops inside functions, unrolled as nested ifs until the intervals end them;
  - match; block expressions (`fused`);
  - logic and trit literals; `-b` of a logic;
  - an if on a constant runs only its live branch;
  - for over a list; `ints_zeros`; `scatter_add`;
  - int128 compare, reshape, tsum and element reads;
  - int `/` by an int wire, and q·b of that quotient without a wide product;
  - pure user functions (`col`) are common subexpressions.
- **Wide forms.** min / max of a difference past 3·2^61 is computed by its parts. A select avoids a wide
  difference. A form with wide terms is made one wire before it is scaled. A branch's narrowing of `d` also bounds
  `a = c d + k`.
- **Soundness.** A case run's value definitions (vdefs) used to leak into later cases, which could give an interval
  tighter than the value. Found by checking `inorm`'s rms on random inputs: the interval claimed ≤ 2^31, the value
  reached 2^37. Case-run definitions are now journaled and undone after each case, squares included.

**Size per unit, one step at the tiny shape** (gates made outside case runs, before dead-gate removal: 1.66 M for
1.18 M live):

| unit | gates |
|---|---:|
| the 7 trit updates (`trit_update.update`, 8×8 each) | 810 k (116 k each: the 62-step search for S is int128 compares; rand32 ~650 per weight) |
| backward (lin_bwd ×7, norm_bwd ×5, glu_bwd, attn_bwd, rope_bwd) | 489 k (glu_bwd 115 k: the SiLU' table) |
| non-ternary rule (embed int8, gains, scales, clip) | 232 k |
| forward (body) + head_loss | 129 k |

**d128.** The per-step costs scale with the weights and tokens:
- The trit update costs ~1 k gates per weight plus a fixed search per tensor. About 400 k weights gives ~0.4 G.
- The matmuls are ~N·out·in. With N = 1024 that is ~1 G.

One step is therefore ~10^9 gates. That is far past the tick's ~8 M, so the step must be split across ticks by
counters, as the hand-built tick splits its step (6,381 ticks at d128, one uniform function). That split is the
next compiler item: a loop over rows or tiles run one per tick, its state in memory regions. The tick form of
train() (the loop as passes, the heap cells as state) comes before it.

### train() in the tick form

The loop's body is one pass per tick (`tlower.tern build_heap`; `test_train_tick`, `TLOWER_SLOW=1`). At the tiny
shape, with B 1 and T 2, a tick is 2,429,643 gates. Over 2 steps, after every step the model, the trit-update
states and the step line equal `intref_trainstep.Trainer` stepped as many times, and the saves at the end equal
the interpreter's.

- **State.** The state is the graph the function's variables reach at the loop: cells, records and lists. Every
  leaf is a register, and a cell reached twice is one register. The prologue's values are taken on the first tick
  (pc). At the pass's end, the same walk must reach the same structure.
- **Liveness.** A variable the pass assigns before it reads it is not state (UT, QS, DD, flips, ...).
- **Domains.** A leaf's domain comes from, in order:
  - the model's declared domains;
  - a state file (here the embedding's row scales, ES and TM.ES);
  - the dtype's range for small dtypes;
  - otherwise the initial interval, widened by builds. The same step twice means a counter: its domain becomes
    the initial value plus one step per pass for the budget. A shrinking step means a contraction (an EMA, r2): the
    domain jumps to its extrapolated fixed point.

  A value past its domain counts into dom.
- **Rebuilds.** Constants the pass writes become registers on the next build. The loop's condition clips its
  variables where the pass runs.

**Builtins lowered without their runtime value.** Each is justified, not assumed:

| builtin | lowered as | why it is sound |
|---|---|---|
| `clock_ns` | an input register (any value) | the compiled graph's dependents of the clock inputs are found (`tlower_exec.timing_outputs`); a compared output among them is refused (`test_clock_refused`: a branch on it) |
| `isat_count` | 0 | only the builtin int kernels and GPU primitives count into its counter, and each is refused (`COUNTED`, `tgpu_*`; `test_counted_kernel_refused`) |
| `print` | an output | its ints are observed; the step line is compared |
| `save_imodel`, `save_ragged` | outputs | compared with the interpreter's files |
| `gpu_batch_begin` / `_end` | refused | behind `if BATCH`, constant false |

**A while inside a function** is unrolled as nested ifs until the intervals prove its condition false. The S search
in `trit_update.params` is proved within 63. Past 128 levels the compile is refused; a while is never truncated.

Two trainer source changes, both bit-identical, each its own PR: `trit_update`'s K bound (#452) and
`int_tensor_trainer`'s fdiv as floordiv (#453).

### The hybrid trainer's CPU step

One training step of the integer hybrid, compiled as the trainer has it: `HM.cpu_forward`, `cpu_backward` and
`cpu_update` with clipping, from `examples/hybrid_int_model.tern` unchanged. The entry
`tfs/tbuild/hyb_wrap.tern hstep` takes every parameter as an input and returns the whole state after the step.
`tfs/tbuild/hyb_lockstep.py` runs it in the circuit, in the interpreter, and as `tern/intref_hybrid.py`'s
`Trainer.step`.

- **Shape:** V 8, D 8, 1 layer, H 2, F 2, KVQ 1, B 1, T 2.
- **Size:** 1,445,704 gates.
- **What is compared:** the loss, gmul and the clip count; for every matrix, P, e, the momentum, the rule's r2
  (hi / lo at 2^62), c and t; for every gain, g, the momentum, r2, c and t.
- **Result:** on random parameters and batches (several seeds), the circuit equals the interpreter, and both equal
  the reference.

**Size per part** (`scripts/research_tlower/hyb_sizes.py`). The entries are `hfwd` (forward and loss), `hbwd`
(with the backward) and `hstep`. Gates are live gates; each row changes one dimension from the first:

| shape (V D NL H F KVQ B T) | forward + loss | backward | update | step |
|---|---:|---:|---:|---:|
| 8 8 1 2 2 1 1 2 | 116,278 | 509,440 | 819,986 | 1,445,704 |
| D 16 | 212,142 | 1,148,082 | 2,227,353 | 3,587,577 |
| F 4 | 125,966 | 595,030 | 1,008,463 | 1,729,459 |
| T 4 | 232,602 | 816,568 | 822,034 | 1,871,204 |
| V 16 | 137,760 | 569,798 | 946,602 | 1,654,160 |

- **The update.** ≈ 217 k + 1.57 k per weight. It fits 384 weights (the first row), 1,280 (D 16) and 512 (F 4,
  within 1.3%). Each weight pays for its rand32 rounding bits and the srm rule; each tensor pays for the
  normalizer's int128 search.
- **Forward and backward.** These grow with the tokens (T 2 → 4: +106%, +60%) and with the widths. At these widths
  the cost is mostly per activation element (the stochastic int8 quantizers' rand32, about 650 gates each), not
  the matmuls' products (one or two gates each).

**d128** (D 128, 4 layers, B 16, T 40: N = 640; F 8, V 1024 assumed; about 430 k weights):
- the update: ~0.7 G;
- the matmuls: ~6 gates per token-weight, ~1.7 G with the head;
- the quantizers: ~1.7 M activation elements per step at ~1 k gates each, ~1.7 G.

That is a few times 10^9 per step, about 500 times the tick's ~8 M. So the step has to be split across ticks by
counters, as for train(): rows or tiles one per tick, their state in memory regions.

What tlower needed for it. Each item is checked, or refused when it can't be:

| what | how | refused |
|---|---|---|
| strings (`rule_k(c, "qkv", l)`, `kind == "E"`) | a string's text when it is known at compile time; `==` and `+` of known strings are constants | a comparison with a string not known when compiling |
| module globals (`LRM`, `INFER`, `ATT`, `WCAP`, ... about 80) | a cell made from the global's initializer, in its module, the first time code names it; writes from any function go through the heap, under the path | a global that a top-level statement changes |
| global int arrays in fn mode | their initial values, writes tracked; registers only in the tick form (state across ticks) | — |
| views (`cols(t, lo, hi) = transpose(transpose(t)[lo..hi])`, `transpose(X.AC[l])[h]`, `reshape`) | an index map into the cell's elements; a read gathers, a write scatters, no gates. Before, a write through a view chain was silently lost | a slice with bounds not known at compile time (a copy: reads only) |
| int128 values known at compile time (`ropeint`'s RoPE tables) | exact rationals, `+ - *`, `floordiv`, `shl`, `clamp`, `cast` | mixing a negative one with a value not known |
| `tconcat`, `shape`, `assign(t[a..b], v)`, `len` of int128, a bare `return` | as the interpreter | — |
| `&&` / `||` | stop at a decided operand, as the interpreter does | — |
| logic parameters and returns (`-gpu`) | from the annotations | — |

New relational rules, each the guard the trainer's code already relies on:

- **A row's absmax against its l2 norm.** `floordiv(c·max|P|, q·isqrt(ΣP² + E))` is in [0, ⌊c/q⌋], because
  max|P|² ≤ ΣP². These are the code units.
- **The absmax quantizer's product.** `|P|·floordiv(K, max(max|P|, 1))` (or with the l2 norm as the divisor, P
  signed) is within K.
- **A normalizing shift.** With `k = max(bitlen(max|w|) − B, 0)`, per row or per column, `|rshr(w, k)| ≤ 2^B`.
- **A bitlen-guarded product.** With `t = max(bitlen(max|a|) + bitlen(R) − C, 0)`, `|a·floordiv(R, 2^t)| < 2^C`.
  This is the codes' backward.
- **An int128's low bits.** `x − shl(floordiv(x, 2^k), k)` is x's low k bits.

These rules read definitions (`rdefs`) kept apart from the case splits' `vdefs`, whose narrowing they would
otherwise join.

**One declared domain.** The norms' units (`X.HA`, `X.MA`, `X.FA`: 2^31 m / (127 rms)) are declared in
[0, 2^31 − 1] by `tl_domain` in the entry. In the circuit, a write past that counts into dom. In the interpreter,
`tl_domain` checks the value at that point.

The true bound is about 2^27 for gains below 2^17: m ≤ √D·rms·g. Proving it needs |x_i| ≤ √n·rms carried through
the gain's product, which tlower doesn't yet have. Without the declaration, `rshr(col(a)·M.e, 24)` would pass int64
for row scales up to 2^29.

**A soundness bug found on the way, now fixed.** Two ints whose forms cancel exactly (`k == k`, `y == 2*k` with
`y = k*2`) compared wrong: 0 where the interpreter has 1. `_fadd` kept the summed interval on a form with no terms
left, and such a form reads as 0 in the gates. A cancelled form is now its constant. No earlier result depended on
it, since the digests and the earlier locksteps are unchanged by the fix.

### The hybrid's training loop in the tick form

`hyb_wrap.tern htrain` runs the steps over batches `toks[t]`, `tgts[t]`. The lr is scheduled as the trainer's.
Each step is the same `cpu_forward`, `cpu_backward` and `cpu_update`, in a closure (`test_hybrid_tick`,
`TLOWER_SLOW=1`).

**3,539,660 gates per tick** at the tiny shape. Over 3 steps (seeds 0, 5, 9), after every tick, the model and
rule state equal `Trainer` stepped as many times: every matrix's P, e, momentum, c and t; every gain's g,
momentum, c and t. At the end, the returned state (with r2) equals the interpreter's htrain and the reference's.
dom stays 0.

How the step got into one tick:

- **The first step runs in the prologue, the rest one per tick.** The rule's first step folds from c = 0, its
  only step with t = 0. The tick's intervals don't relate c to t, so a uniform pass would see c ∈ [0, 2^32] and t
  unknown together, and refuse the normalizer's division. The prologue's step runs with both as constants, and
  every later pass has c ≥ 2^25 and t ≥ 1 by its domains.
- **A fresh context per step.** `X` (the activations) and `Bw` are made inside the step, so they aren't state.
  The trainer keeps one `X` across steps, but every buffer in it is written before it is read on the CPU path.
  The lockstep against `Trainer` checks that this changes nothing.
- **Declared state domains.** The row scales are in [1, 2^29) (the trainer stops at 2^29) and the gains in
  [0, 2^17]. A value past either counts into dom. The row scales otherwise widen by a doubling step, which the
  widening never closes.
- **A reference chosen at the entry is collapsed.** `P.gains[i] = Gain { st: st, ..g }` after a check that
  panics leaves a select of two references, valid where the check passed. It becomes the selected value in a cell
  of its own. This is refused if either reference is also reached by itself.
- **Views are state through their cell.** A view's index map is part of the walked structure; its cell carries
  the values.
- **A global array's elements are state only where written.** An element no reachable code writes keeps its
  initial value, so `ETR[0] == 1` (trit E: off) stays a constant. Elements that are written are tracked by
  constant index; an array written at a computed index is state whole.
- **A row by an index that is a wire** (`toks[t]`) is the one-hot sum of the rows it can be. An index past the
  rows counts into dom.

### The plan, updated

| step | what | check |
|---|---|---|
| done | wide ints, the normalizer, records / modules, the bit cache, int `floordiv`, path narrowing | above |
| done | relational intervals by case splits (elementwise) | `mult`, `iln` as written |
| done | row-aligned and synthetic case splits, records / ptrit / lists, global arrays as state, in-place updates | the tables above |
| done | "a term ≤ its non-negative sum" from `tsum` provenance; the builtin model as a record | `norm_bwd`, `attn_bwd`, `body`, `forward` as written |
| next | the model's tensors as state shared by M and TModel's views (in-place updates through `packed`) | `train_step` as written |
| next | the tick's units as one program from the trainer's functions | lockstep with the reference, sizes per span |
| next | the tick's units as one program: S + U from tern in the tick form, the remaining units ported from `reglu_tick_ref.py` | lockstep with the reference at the tiny shapes, size per span against `tick.tern` |
| done | int `floordiv` on main (PR #446) | — |

## Files

- `tfs/tbuild/tlower.tern`: the compiler (front end plus the tbuild backend).
- `tfs/tbuild/tlower_cli.tern`: its command line.
- `tfs/tbuild/tlower_exec.py`: the C executor binding, the interpreter trace, and the lockstep. Python because it
  spawns tern and loads C.
- `tfs/tbuild/tlower_cmp.tern`: the op-level size comparison.
- `tfs/tbuild/prog_prng_walk.tern`, `tfs/tbuild/prog_sum_until.tern`: the proof programs.
- `tfs/tbuild/prog_tensor_ops.tern`, `tfs/tbuild/tlower_tcmp.tern`: the tensor intrinsics' cases and their sizes.
- `tfs/tbuild/prog_rows.tern`: memory reads and writes in the unit form.
- `tfs/tbuild/prog_decode.tern`, `tfs/tbuild/prog_srm.tern`, `tfs/tbuild/tlower_ucmp.tern`: the S unit's decode, the
  U row rule, and their sizes against tick.tern.
- `tfs/tbuild/hyb_wrap.tern`, `tfs/tbuild/hyb_lockstep.py`, `scripts/research_tlower/hyb_sizes.py`: the hybrid
  trainer's CPU step as one entry (and its forward and backward parts), its lockstep against the interpreter and
  `tern/intref_hybrid.py`, its sizes.
- `tests/test_tlower.py`.
