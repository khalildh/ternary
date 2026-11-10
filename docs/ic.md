# The Interaction Calculus in tern: superposition by optimal sharing

**Status: steps 1–4 built.**
- **In the language (step 4):** `sup fn` and `sup [gpu] f(&{...})`, lowered at parse time (LANGUAGE.md §35,
  `tern/sup.py`, `tern/std/sup.tern`). See "Superposition in tern" below.
- A reference reducer, `tern/ic_ref.py`.
- The same reducer in tern, `tern/std/ic.tern` (`import ic`).
- A deterministic GPU reducer written as tern `gpu kernel`s, `tern/std/ic_gpu.tern` (`import ic_gpu`). It has been
  verified in the kernels' simulation, in the PTX simulator, and compiled through the fake CUDA driver. It has **not
  yet run or been timed on a real GPU.**

Superposition in the sense of the Interaction Calculus (IC; Lamping's optimal reduction with labeled duplicators,
as in HVM): `&L{a b}` is a value that is `a` and `b` at once. Applying a function to it, or applying it to an
argument, does the work once wherever the branches agree, and duplicating a lambda copies its body lazily, node by
node, so two copies still share whatever doesn't depend on their arguments. That is where the asymptotic wins come
from, and no static circuit (for example a `wire` net, `docs/wire.md`) can have them: the sharing exists only while
the reduction runs.

## Files

| file | what |
|---|---|
| `tern/ic_ref.py` | the spec: parser, compiler to a net, round-by-round reducer, readback, collapse; `python -m tern.ic_ref FILE [--stats] [--collapse]` |
| `tern/std/ic.tern` | the same in tern: `ic.parse`, `ic.compile`, `ic.reduce`, `ic.readback`, `ic.show`, `ic.collapse`, `ic.run` |
| `tern/std/ic_gpu.tern` | the GPU reducer's host side: `ic_gpu.reduce(net, limit)` (a compiled `ic.Net` in, the reduced one out), `ic_gpu.run` |
| `tern/std/ic_kernels.tern` | its gpu kernels and gpu fns (only those, so `python -m tern.gpuk_msl` / the WGSL and PTX emitters take the file as it is) |
| `examples/ic_run.tern` | the CLI: `uv run python -m tern examples/ic_run.tern FILE [--stats] [--collapse] [--limit N]` (prints what `ic_ref` prints) |
| `examples/ic/*.ic` | example programs: `basics`, `three_way`, `church_pow`, `not_tower`, `fib` (recursion by lazy references) |
| `tern/sup.py` | the parse-time lowering of `sup fn` / `sup f(...)` to IC definitions (LANGUAGE.md §35) |
| `tern/std/sup.tern` | the runtime of `sup f(...)`: arguments as superpositions, one reduction, the results row-major; `sup.stats()` |
| `examples/sup_demo.tern` | superposed calls and the interactions they save (or cost) |
| `tern/rt_ic.c` / `tern/ic_native.py` | the CPU reducer in C (the builtins `ic_reduce_native`, `ic_collapse_native`) and the same algorithm in Python for the interpreter |
| `examples/sup_vs_brute.tern` | an iterated-function search: the net against naive brute force and hand-written squaring |
| `examples/sup_lanes_bench.tern` | first-order searches: lanes against a plain compiled loop and the net |
| `examples/sup_dedup_bench.tern` | deep searches (8, 12, 16 steps): decision diagrams against dense lanes and a plain compiled loop |
| `examples/sup_iterate.tern` | higher-order superposition: a permutation iterated 2^n times in interactions linear in n |
| `tests/test_sup_ho.py`, `tests/sup_ho_gen.py` | enums, functions and closures in sup fns; random higher-order programs against the ordinary functions |
| `examples/ic_speed.tern` | interactions per second of the three CPU reducers, and superposed searches end to end |
| `tests/test_sup.py` | superposed calls against the ordinary functions (random functions of the subset, recursion), compiled, GPU, errors |
| `examples/ic_bench.tern` | the benchmarks below (`-- big` for the large sizes, compiled; `gpu`: on the GPU reducer) |
| `tests/test_ic.py` | the reference against known results and a direct evaluator; tern (interpreted and compiled) against the reference |
| `tests/test_ic_gpu.py` | the GPU reducer: the simulation against the reference, the PTX simulator's heap against the simulation's, compiled through the fake CUDA driver, the three emitters |

## The language

```
λx body   \x body          lambda; every variable is affine (used at most once; an unused one is erased)
(f a b)                    application
&L{a b}   &L{a b c}        superposition, label L (an int >= 0), two or three branches
!&L{x y} = v; body         duplication (also three names)
&{a b}    !{x y} = v; b    unlabeled: a fresh label (1000000 + a counter) at each occurrence of each inlined copy
*                          erasure
12  -3  (+ a b) (- a b) (* a b) (/ a b) (% a b)              numbers (40-trit ints, wrapping as tern's do; / rounds
        (== a b) (!= a b) (< a b) (<= a b) (> a b) (>= a b)   to nearest, % is balanced); comparisons give 1 / 0
(? c a b)                  a switch: a if the number c is not 0, else b; the other branch is erased
@name = term               a definition, inlined at each use (a fresh copy; no recursion)
$name                      a lazy reference to a definition: a node that expands into a fresh copy of the
                           definition's net only when it meets an application, an operator or a switch; dups copy
                           it and erasure drops it unexpanded. A switch whose branches are references applied to
                           the arguments, ((? c $then $else) x), expands only the branch taken: recursion
#                          comment to the end of the line
```

The program is `@main`, or a term after the definitions. A label keeps one arity: using label 0 for both a two-way
and a three-way node is an error.

```sh
uv run python -m tern examples/ic_run.tern examples/ic/basics.ic          # &0{8 70}
uv run python -m tern examples/ic_run.tern examples/ic/three_way.ic --collapse
uv run python -m tern examples/ic_run.tern examples/ic/not_tower.ic --stats
```

**Same label, different labels.** A duplication meeting a superposition of its own label pairs the branches up
(`!&0{a b} = &0{1 2}; (+ a b)` is 3). With another label it copies the superposition, and the copies stay correlated
by their label (`!&1{a b} = &0{1 2}; (+ a b)` is `&0{2 4}`, not four results). `collapse` enumerates a term's
branches the same way: a label chosen once takes the same branch everywhere, and only the labels a branch reaches
are enumerated (`&0{1 &1{2 3}}` collapses to 1, 2, 3).

**The known limit.** Labels make IC differ from the λ-calculus when a duplication duplicates a term holding a
duplication of the same label. `(c2 c2)` with one fixed label inside `c2` never reaches a normal form here. With
unlabeled dups every inlined copy gets its own label, so `(@c2 @c2 @c2 succ 0)` is 16. Copies made at run time keep
their label, so a term that duplicates itself into its own body (self-application of one shared numeral) can still
hit the limit. This is the calculus HVM implements, not a bug of this reducer.

## The net and the schedule

Node n has a kind (ROOT, ERA, NUM, CON for λ and application, DUP2 / DUP3 for sups and dups, OP2 / OP1 for
arithmetic), a value (label, op or number), a second value (an OP1's first operand) and four port slots, `p[4n + s]`
with s = 0 the principal port. This flat int layout is the one the GPU reducer will use.

The rules:
- **Annihilation.** Two CON (beta), or two DUPs of one label (the branches pair up).
- **Commutation.** Everything else: m copies of one node at the other's m auxiliary ports and the other way round,
  cross-wired. With a nullary node (ERA, NUM) this erases or copies a number.
- **Arithmetic.** OP2 meeting a number becomes OP1, and OP1 meeting a number gives the result.

Reduction runs in **rounds**. Every active pair present at a round's start is reduced, in node order, and the pairs
a round creates wait for the next round. Nodes freed in a round are reused only from the next one.

Interaction nets are strongly confluent, so the number of interactions to normal form, and the count of each rule,
don't depend on the order (`tests/test_ic.py` shuffles every round). `rounds` is the parallel depth of this
schedule, the number of steps a machine reducing every active pair at once would need. `peak` is the largest node
count of a round before its frees. The tern reducer gives the same normal form text, collapse and all seven counts
as the reference: 55 programs in the tests, interpreted and compiled.

## Results (2026-11-09, x86-64 Linux container, compiled tern)

**Optimal sharing: `not` applied 2^N times to true.** The program is `(Church-N Church-2 not true)`. The nots are
composed symbolically, and `not ∘ not` reduces to the identity's shape:

| N | interactions | rounds | peak | eager applications | time (compiled, incl. parse) |
|---|---|---|---|---|---|
| 16 | 333 | 36 | 86 | 2^16 | 0.3 ms |
| 64 | 1,341 | 132 | 182 | 2^64 | 1.3 ms |
| 256 | 5,373 | 516 | 566 | 2^256 | 5.5 ms |

The count grows by 21 interactions per unit of N, exactly linear (the test checks it). An eager evaluator needs 2^N
applications. This is the benefit a native runtime reducer has and a static circuit doesn't.

**Superposed search.** The candidates are f(x) = op_d(… op_1(x, k_1) …, k_d) with every op one of + − * (a
three-way superposition per level, 3^d candidates). The comparison is against running each candidate separately:

| d | candidates | superposed | separately | ratio |
|---|---|---|---|---|
| 4 | 81 | 648 | 810 | 1.2 |
| 6 | 729 | 5,987 | 10,206 | 1.7 |
| 8 | 6,561 | 54,094 | 118,098 | 2.2 |

The superposed run pays for each distinct prefix once. The ratio grows about linearly in d, but the commutations
cost a constant factor, so it starts below 1. This kind of sharing is prefix sharing only: a static circuit could
get it too (the "lanes" option in the plan). One seed of constants and one input: an illustration, not a measured
search speedup.

**Speed.** The compiled tern reducer does about a million interactions a second on this machine, including parsing
and readback, measured on the tower. That's a list-based CPU implementation that hasn't been optimized. The point of
this step is the exact spec; speed is step 3's job.

## The GPU reducer (step 3)

**The constraint.** tern's GPU model has no atomic exchange and treats any race as an error (LANGUAGE.md §32). The
interpreter's simulation stops on one, and the GPU itself would silently go wrong. So HVM2's way of linking wires by
atomic exchange is ruled out: which thread wins depends on the schedule, and the heap layout differs on every run.

**The design.** The reducer is bulk-synchronous. A round is a fixed sequence of launches, and every thread writes
only locations it owns:

| launch | threads | what it does |
|---|---|---|
| `ic_mark` | one per node | Marks the owner of each active pair (its lower node; the pairs are disjoint, because each node has one principal port), how many nodes its rule makes, and which slots are free. Counts the pairs with an order-free atomic add. |
| `ic_scan_block` / `ic_scan_add`, `ic_total` | 256 per group | Exclusive prefix sums over the capacity, recursive over groups: each pair's first new node, and each free slot's rank. Their totals go into the control words. |
| `ic_plan` | one | Decides the round from the control words: done if no pair is active, halt at the limit or when the new nodes would exceed the capacity, else move the top and count. |
| `ic_slots` | one per node | Lists the free slots in order. The j-th node made in a round is the j-th free slot, then fresh nodes at the top. |
| `ic_rewrite` | one per pair | Kills its two nodes and writes its new ones. For each dead auxiliary port d it leaves a forward entry F[d]: the port that takes d's place, or for an annihilation the port the partner's matching port was wired to. A new principal port copies the old wire, which may still point at a dead port. |
| `ic_resolve` | one per port | Follows F through dead ports to a live one, and rewrites only its own port. |
| `ic_finish` | one | Adds the round's rule counts to the control words and zeroes the counters. |

**Several rounds per wait.** The round's control lives on the device: top, free slots, nodes made, done / halt, and
the counts. So the host never reads in the middle of a round. It queues R rounds in one GPU batch
(`gpu_batch_begin` / `gpu_batch_end`, LANGUAGE.md §19) and reads the control words once per batch, with R doubling
from 4 to 256.
- **Once the net is done,** the rest of the batch's rounds do nothing.
- **A round that would exceed the capacity** halts the batch without rewriting. The host grows the arrays and
  continues, and the round is redone from its mark.

The not tower's 132 rounds take 6 waits (batches of 4, 8, … 128) instead of 132, at the price of 120 rounds of
no-op launches. The kernels' grids cover the capacity, not the top, because the top is now only known on the
device. A round is 10 launches plus the scans' extra levels above 256 nodes. Nodes freed in a round are reused from the next round on, as in the CPU reducers. So the rounds,
all seven counts and `peak` equal the CPU reducers', and the whole heap (every kind, value and port) is a function of
the net alone.

**Numbers.** The device holds int64 values. A + - or * result outside tern's 40-trit range, where the CPU reducers
would wrap, stops the launch instead: `gpu_fail(1)` for + and -, `gpu_fail(2)` for *. This follows the repo's rule
of no silent divergence in exact arithmetic.

**Verified** (`tests/test_ic_gpu.py`; the batching test checks the waits and the growth path, which is
`search(4)`: room for 68 nodes, peak 383; on 28 programs: the examples, Church numerals, a superposed search with 81
branches that crosses 256 nodes and grows the arrays, and 20 random superposed programs):
- the kernels' simulation, which also checks races, barriers and indices, gives the reference's normal forms,
  collapse and counts;
- the NVIDIA backend's PTX in the PTX simulator (`TERN_GPUK_BACKEND=ptx`) gives the same final heap, word for word;
- a compiled program through `tern/rt_cuda.c` and the fake driver (`tests/fake_cuda`, which runs the PTX in the
  simulator) prints the same, also under `TERN_GC_STRESS=1`;
- the kernels emit as Metal (`gpuk_msl`), WGSL (`gpuk_wgsl`) and PTX.

Its first bug was caught by the counts: growing the arrays mid-round dropped that round's marks, so the round
repeated. The normal form was still right.

**Not measured yet.**
- **No GPU run.** This container has no GPU, and no Emscripten for the WebGPU path.
- **Launch overhead on narrow nets.** Unbatched, a Metal launch costs about 0.2–0.4 ms (LANGUAGE.md §32), mostly the
  wait. Batched launches are only encoded, and there is one wait per batch. What a queued launch costs, and so
  whether the not tower beats the CPU reducer's 1.3 ms, needs a Metal run. The GPU should pay off when a round holds
  many pairs: wide superpositions and large nets.
- **Next steps:**
  - follow forward chains by pointer jumping instead of one walk per port;
  - measure interactions per second against round width on Metal and on the NVIDIA box.

## Speed (CPU)

Three CPU reducers, one normal form and one set of order-free counts (interactions and the six rule counts; the
tests check all three against the reference):
- **`ic.reduce`:** rounds, tern. The spec's schedule; `rounds` and `peak` match the GPU's.
- **`ic.reduce_fast`:** a stack of redexes, tern.
- **`ic.reduce_native`:** the same stack schedule in C (`tern/rt_ic.c`), on flat int64 tensors, with an intrusive
  free list and tern's 40-trit arithmetic. The interpreter runs `tern/ic_native.py`, the same algorithm, so `peak`
  agrees between interpreted and compiled runs too.

`sup f(...)` and `sup find f(...)` reduce with the native reducer. When the normal form is a tree of superpositions
over numbers, as a search's is, they also collapse it in C (`ic_collapse_native`), and `find` drops the 0 leaves
there. The definitions are parsed once per file.

`examples/ic_speed.tern`, compiled, x86-64 Linux container (2026-11-09; times are noisy, counts exact):

| | interactions | rounds (tern) | fast (tern) | native (C) |
|---|---|---|---|---|
| fib 22 by lazy references | 716,409 | 3 M/s | 5 M/s | 36–39 M/s |
| not tower, N = 3000 | 62,997 | 4–5 M/s | 6 M/s | 10 M/s |
| a 3^9 superposed search | 103,299 | 4 M/s | 6 M/s | 8–9 M/s |

| search | interactions | time |
|---|---|---|
| `sup find` over 3^8 = 6,561 programs (25 hits) | 54,664 | 2.2–3.0 ms |
| the same, one program per `sup` call | 1,355,940 | 306–366 ms |

**What the numbers say:**
- **The reducers.** The native reducer reduces at 36–39 million interactions per second when the reduction
  dominates (fib). On the tower and the search, copying the net into and out of the C side still costs as much as
  reducing it, because their nets are large and their reductions short.
- **Compiled tern** runs about 5 ns per elementary step (a list access, a call), so a commutation costs about 170 ns
  in tern; that is why the inner loop is in C.
- **Search.** The superposed search beats one call per program by over 100 times: 25 times fewer interactions,
  because the candidates share prefixes, and no per-call setup.
- **Against HVM** (from memory, approximate): HVM2's C runtime is reported at tens of millions of interactions per
  second per core, and its GPU runtime at billions. The native reducer is in that CPU range on reduction-heavy work.
  The GPU reducer here hasn't run on a GPU yet.

## Where superposition wins, and where it doesn't (2026-11-09, compiled, x86-64 container)

The fair baseline is ordinary compiled tern, not one `sup` call per candidate. Compiled tern does an addition in
about a nanosecond, and the net needs several interactions of 25–40 ns for one. So superposition beats brute force
only where sharing saves asymptotically, not by a constant factor.

**It wins: iterating a function** (`examples/sup_vs_brute.tern`). The question is which compositions
f = p1 ∘ p2 ∘ p3 of permutations of {0, 1, 2} (216 candidates) send 0 to 2 when applied 2^N times.
- **The net:** every candidate is one superposed term, f is iterated by a Church numeral, and the permutations are
  Church-encoded trits. Duplicating f then shares f ∘ f symbolically, so the interactions grow linearly in N
  (about 3,900 per doubling of the iterations).
- **Naive brute force** (the same program written plainly in tern, compiled) costs 216 · 3 · 2^N steps.

| N (iterations 2^N) | hits | superposed: interactions | superposed | naive brute force | squaring by hand |
|---|---|---|---|---|---|
| 8 | 36 | 32,980 | 2.5 ms | 0.43 ms | 0.18 ms |
| 16 | 36 | 64,012 | 4.9 ms | 114 ms | 0.21 ms |
| 24 | 36 | 95,044 | 8.3 ms | 30.2 s | 0.29 ms |
| 64 | 36 | 250,204 | 19 ms | 2^73 steps: not run | 0.69 ms |
| 128 | 36 | 498,460 | 31 ms | 2^137 steps: not run | 1.2 ms |

All three methods agree on every candidate wherever they run.
- **The crossover is between N = 8 and N = 16.** At N = 24 the net is about 3,600 times faster than the naive loop,
  and from N = 32 on the naive loop can't finish at all.
- **Hand-written repeated squaring is 15–25 times faster still.** The net found the squaring by itself from the
  naive program; a programmer who sees it can write it directly. That is the honest scope of the win: optimal
  sharing turns a naive program into the efficient one automatically, in programs where duplicating functions is
  the cost.

**First-order prefix sharing: the net lost, lanes win.** `sup find` over 3^8 = 6,561 arithmetic programs (+ − * between eight
constants, 25 hits) takes 2.7–3.2 ms. A plain compiled loop calling the ordinary function on every candidate takes
0.33–0.35 ms, 8–9 times faster. The superposed search does 25 times fewer interactions than one `sup` call per
candidate, but compiled tern's cost per operation is about 100 times lower than an interaction's. Prefix sharing
only saves a constant factor, so the cheaper operations win.

**Lanes.** That first-order case is now compiled instead of reduced. A `sup fn` that is not recursive, holds no
`&{...}` and divides only by nonzero literals (callees included) gets a generated lanes version:
- **Values:** ordinary tern over lane values (a mask of the superposed arguments the value depends on, and one int
  per combination of them), so step i of a search is computed once per distinct choice of steps 1..i.
- **Operations:** C loops (`ic_lane_run`, below); rows run along the merged last axis with the operator hoisted,
  and 64-bit arithmetic is used wherever tern's 40-trit wrap can't apply.
- **`if`:** a condition that is the same in every lane computes one arm; a mixed one computes both and selects.
- **Everything else stays on the net:** recursion (lanes would need different depths), `&{...}` in bodies (their
  branch sets differ per lane), and a division by a variable (a lane its guard rules out could divide by 0).

**Fused evaluation.** A lane operation doesn't compute anything; it appends a node to the call's program. One C call
(`ic_lane_run`) evaluates every pending node when a value is needed: a switch's condition, or the result. Each node
still gets its own lanes in an arena kept across calls, so sharing is kept, and the per-operation cost in tern is
a few list pushes.
- **Merged axes:** adjacent axes that are contiguous in every operand run as one loop.
- **Fused select chains:** an if / else chain (`select(c0, A, select(c1, B, C))`, at most 8 links) runs as one pass
  in which every lane takes its first true condition's value, without materializing the inner selects.

`examples/sup_lanes_bench.tern` (compiled, x86-64 container; the means of 10 runs per row, three runs on a quiet
machine):

| search | hits | lanes | plain compiled loop | | the net |
|---|---|---|---|---|---|
| + − * steps, 3^8 = 6,561 programs | 25 | 0.15–0.20 ms | 0.66–0.72 ms | 3.7–4.5× | 3.1–3.7 ms |
| heavier steps (about 10 ops each), 3^8 | 16 | 0.50–0.63 ms | 1.4–1.9 ms | 2.8–3.0× |  |
| 4 choices per step, 4^8 = 65,536 programs | 27 | 0.84–1.2 ms | 3.8–5.0 ms | 4.2–4.5× |  |

Before fusion (one C call per lane op, a fresh output each time) the same rows were 2.1–2.8×, 1.8–2.6× and
2.9–4.0×.

- **Wider searches gain more,** because more candidates share each prefix.
- **What's left is mostly the elements themselves.** The + − * search touches about 30,000 lanes against about
  52,000 operations for the plain loop. The rest is the walk over the 6,561 results to collect the hits.
- **Lanes do not replace the net for the asymptotic wins.** The iterated-permutation search above needs lazy
  duplication of functions, which lanes don't have.

## Sharing by value (decision diagrams)

Dense lanes compute each step once per distinct *prefix* of choices. Different prefixes often reach the same
intermediate *value*, though, and a pure step given the same value does the same work. In the benchmark searches,
depth 8 has 1,614 distinct values for 6,561 prefixes (+ − *), and 914 (mod steps).

So lanes can also run on decision diagrams (`ic_mdd_run`). Each value is factored into a key and a table:
- **The key** is a multi-valued decision diagram over the superposed arguments (one level per argument), with
  hash-consed nodes, whose terminals are small ids.
- **The table** holds each id's value.

How the operations run:
- **Same key, or a constant operand:** the operation touches only the tables. That is every step derived from the
  same state.
- **Different keys** (the state meets a new argument's choice): the keys are joined by one walk over the reachable
  pairs of ids. Before a join, equal values are merged, so their ids collapse: that is the dynamic-programming step.
- **A select whose condition has a single value** takes that operand without looking at the other.
- **`sup find`** walks the diagram's paths to nonzero values, so its cost depends on the hits, not on the size of
  the space.

`examples/sup_dedup_bench.tern` (compiled, x86-64 container). Each argument picks two steps (9 values, 3 × 3 ops),
so 8 arguments make a 16-step search; diagrams are forced in the "diagrams" column:

| depth (steps) | programs | search | hits | diagrams | dense lanes | plain compiled loop |
|---|---|---|---|---|---|---|
| 8 | 6,561 | + − * | 10 | 5 ms | 1 ms | 0.5 ms |
| 8 | 6,561 | mod steps | 16 | 7 ms | 3 ms | 2 ms |
| 12 | 531,441 | + − * | 212 | 130 ms | 34 ms | 52 ms |
| 12 | 531,441 | mod steps | 299 | 55 ms | 164 ms | 192 ms |
| 16 | 43,046,721 | mod steps | 50,170 | **148 ms** | can't run (gigabytes) | 20.7 s |

All methods find the same hits.
- **Bounded states.** When the states are bounded (each mod step keeps values below about 1,000), the work grows
  with depth instead of with the number of programs: 7, 55 and 148 ms at depths 8, 12 and 16, while brute force
  grows by 81 times every four steps. At depth 16 that is 140 times faster than the plain loop, with no dense
  alternative at all.
- **Values that rarely repeat.** When values rarely repeat (+ − * over growing numbers), diagrams pay for hashing
  without saving work, and dense lanes win.

**The automatic choice:** dense lanes up to 4 million combinations, where they fit, and diagrams above.
`sup.force_mode(1)` or `TERN_SUP_MDD=1` forces diagrams for a smaller search known to have bounded states (`0`
forces dense lanes). I tried an automatic fallback (abandon a diagram that grows too large and rerun dense): it
noticed too late to help, so it was removed.

## Enums and functions (higher-order superposition)

`sup fn` also covers enums (a `type` whose constructors have no fields) and functions. Supported: `match` by
constructors and `_`, constructors as values, nested `fn`s (closures), calls of function values, and parameters and
results annotated as enums or functions (LANGUAGE.md §35 "Enums and functions"). The lowering (`tern/sup.py`):
- **Enums:** an enum value is Scott-encoded: constructor k of n is `λc0 … λc(n-1) ck`.
- **Constructor matches:** a match whose arms are all constructors rearranges the continuations,
  `λd0 λd1 λd2 (s d_img0 d_img1 d_img2)`, so a composition of such functions reduces to one function of the same
  shape.
- **Other matches** apply the value to lazily referenced arms, as `if` does.
- **Closures and function values:** a nested `fn` is a lambda over the variables before it, and a sup fn used as a
  value is a lazy reference.
- **The call boundary** tags enum arguments (their constructor's index) and function arguments (the sup fn), and
  untags an enum result. It applies the result to 0 .. n-1, which reads off its constructor.

These calls run on the net, which is where duplicating a function shares its work. Lanes and diagrams stay
first-order.

**The win: naive iteration of a permutation** (`examples/sup_iterate.tern`, compiled). Three permutations of `T3`,
each applied 2^n times to each of A, B and C. The program doubles a function n times with a closure, and the
ordinary call does 2^n applications:

| n | interactions | superposed | ordinary calls |
|---|---|---|---|
| 16 | 1,108 | 0.11 ms | 3.7 ms |
| 20 | 1,360 | 0.16 ms | 70 ms |
| 64 | 4,132 | 0.22 ms | 2^64 applications |
| 256 | 16,228 | 0.56 ms | 2^256 applications |

That is 63 interactions per step of n, exactly linear; the test checks it.

**The condition: fusibility.** A map that isn't a permutation (sink: A → B, B → C, C → C) needs a duplicated
continuation, and its compositions don't shrink. The interactions then grow exponentially again: 216, 1,312 and
16,808 at n = 4, 8, 12. The results are still right; only the sharing is lost. This is the same condition HVM's
fusion has: the asymptotic win needs functions whose compositions normalize to a constant size. Making non-injective
maps fusible (an encoding whose duplications annihilate under composition) is open work.

**The label limit, tested.** Higher-order code duplicates functions that hold duplications, which is the case where
label-based IC can give wrong answers. 300 random programs were each checked against their ordinary functions:
- maps on `T3`, permutations or not;
- `compose`, `double` and `pow2` by recursion, closures over closures;
- functions superposed in arguments and inside bodies.

None disagreed (`tests/sup_ho_gen.py`; `tests/test_sup_ho.py` runs 13 of them, one compiled). That is evidence, not
a proof: the label limit is real in the calculus, and a program that hits it would give a wrong result rather than
an error.

**Still unmeasured:** the GPU reducer on a real GPU.

## Tables

A sup fn can read a top-level `list[int]`, `T[i]` (LANGUAGE.md §35 "Tables"). The table is filled at run time, and
each read is one node of the lane program (op 20 of `tern/rt_ic.c`). The lowering (`tern/sup.py` `_tables`) gives
every table name a slot, and the call passes the tables it reaches (`lanes_call_t` / `lanes_find_t`). The table is
copied into the arena at its first read in a call. On dense lanes a read is a gather. On decision diagrams it is a
lookup per distinct index: the key stays the same, and the values that become equal are merged before the next join.
Functions that read tables run only as lanes: the net has no tables.

**Relation paths over a triadic memory** (`examples/sup_triadic_paths.tern`, compiled, x86-64 container, one run):
- **The memory:** 256 entities and 8 relations get random sparse ternary codes (n = 200, p = 10), and the 2,048 facts
  of a random graph are written into one triadic memory.
- **The hop table** `NEXT[e * 8 + r]` is filled from 2,048 reads, each snapped to the nearest entity code
  (twohop.py's `snap`). That took 30 ms, and all 2,048 facts were recalled.
- **The search:** every relation path r1 .. rK from entity 0 to a goal (the end of one random path).

| K | paths | hits | loop | hand DP + DFS | sup find |
|---|---|---|---|---|---|
| 6 | 262,144 | 817 | 11 ms | <1 ms | 6 ms (dense lanes), 2 ms (diagrams) |
| 8 | 16,777,216 | 54,616 | 938 ms | 14 ms | 20 ms (diagrams) |

- **loop:** every path walked through the table.
- **hand DP + DFS:** a backward pass marks the entities that reach the goal in t steps, then a depth-first walk
  visits only those.
- **sup find:** the loop's predicate as written, `hop(hop(... hop(START, a) ...), h) == GOAL`, superposed.

On diagrams the paths that reach the same entity share one node per depth, so the work grows like K · E · R, not
R^K. That is the hand-written dynamic programming, found from the brute-force predicate. It's 47x the loop at K = 8
and 1.4x the hand search's time. All four searches return the same paths (the example checks it).

**Limits:**
- the memory reads themselves (dense p² row sums and top-p) are tensor work and stay outside `sup`;
- a table read in an arm an `if` doesn't take must still be in range;
- a `sup fn` has at most 8 parameters, so K ≤ 8 with one argument per hop.

## Plan

1. ~~A reference reducer in Python, with exact interaction counts.~~
2. ~~The reducer in tern (`tern/std/ic.tern`), matching the reference.~~
3. ~~The GPU reducer, as `gpu kernel`s.~~ See "The GPU reducer" below. Next: run and time it on Metal and on an
   NVIDIA GPU, run it on WebGPU through wasm, and batch the launches (below).
4. ~~In the language.~~ Built as a parse-time lowering instead of a `Sup[T]` type (below). Not yet:
   - `sup` in `tern/std/tparse.tern`, the parser written in tern: a file with `sup fn` is a difference in
     `scripts/tparse_corpus.py` until tparse lowers it too;
   - lanes for first-order code, so that independent branches are not paid for in commutations (the collatz row
     below);
   - non-int values (lists, records) in sup fns.

## Superposition in tern (step 4)

```tern
sup fn op(c, x, k) {
    if c == 0 { return x + k }
    if c == 1 { return x - k }
    return x * k
}
sup fn prog(a, b, c, d) { return op(d, op(c, op(b, op(a, 2, 3), 5), 2), 4) }
let r = sup prog(&{0..3}, &{0..3}, &{0..3}, &{0..3})     # 81 programs, one reduction; r[78] == 64 (* * * +)
```

**Choices.** Superposing a `sup fn`'s arguments was chosen over a `Sup[T]` type:
- it needs no change to the type checker or the code generators, because the lowering is ordinary tern (the
  pattern of `learn` and `equations`);
- the same function stays callable the ordinary way, which gives a built-in differential test;
- `sup f(...)` is a `list[int]` in a defined order (row-major over the arguments, then each body choice).

**The lowering** (`tern/sup.py`):
- **Bindings:** parameters and lets become lambdas, and every variable used more than once is duplicated by a
  chain of unlabeled dups.
- **Branches:** `if` / `else`, `&&` and `||` become switches. Their branches are lifted into definitions of their
  free variables, referenced lazily, so the branch not taken is erased before it expands. That is what makes
  recursion terminate, and it keeps `n != 0 && 10 / n > 1` from dividing by zero.
- **Calls** of sup fns become lazy references.
- **Superpositions:** `&{...}` in a body has one label per occurrence. Every call takes the same branch: one choice,
  many uses (label-correlated, as in HVM). For independent choices, superpose arguments.

**Runtime** (`tern/std/sup.tern`):
- each argument becomes a tree of 2- and 3-way superpositions with labels of its own;
- the call is one reduction, on `ic.reduce` or, with `sup gpu`, `ic_gpu.reduce`;
- each combination of argument values is resolved from the normal form, and the remaining body choices are
  collapsed.

**What it saves** (`examples/sup_demo.tern`; interactions, exact):

| call | superposed | one call per value | ratio |
|---|---|---|---|
| a search over 81 programs, `sup prog(&{0..3} ×4)` | 687 | 7,965 | 11.6× fewer |
| collatz steps of 1..12, `sup collatz(&{1..13})` | 2,578 | 2,530 | 1.02× more |

The search shares every prefix of the expression tree. Collatz trajectories share nothing in this encoding, so
superposing them costs the commutations, about 2% more. Superposition pays where the branches share work, and that
is the program's structure, not something the reducer can add. These are one program each, so they illustrate the
mechanism rather than being a measured speedup. The wall-clock time on a GPU is still unmeasured.

**Verified** (`tests/test_sup.py`, interpreted; compiled with compiler.py on Linux):
- 38 random functions of the subset (32 interpreted, 6 compiled), superposed on 5 × 3 argument values, equal the
  ordinary function on every pair;
- recursion: gcd, fib, Ackermann, mutual recursion, a guarded division;
- superpositions in bodies: correlated and independent choices, and 7 branches in one `&{...}`;
- `sup gpu` equals the CPU reducer, in the kernels' simulation;
- the lowering's 12 errors;
- the LANGUAGE.md §35 examples, interpreted and compiled.

**Not run here:** ternc, the compiler written in tern and the default on macOS. It compiles the lowered AST like
any other program, so it should work, but it wasn't run here (Linux).
