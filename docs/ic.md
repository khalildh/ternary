# The Interaction Calculus in tern: superposition by optimal sharing

**Status: steps 1–2 of 4.** A reference reducer (`tern/ic_ref.py`) and the same reducer in tern
(`tern/std/ic.tern`, `import ic`), CPU only. The GPU reducer (step 3) and the language integration (step 4) are the
plan below, not built.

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
| `examples/ic_run.tern` | the CLI: `uv run python -m tern examples/ic_run.tern FILE [--stats] [--collapse] [--limit N]` (prints what `ic_ref` prints) |
| `examples/ic/*.ic` | example programs: `basics`, `three_way`, `church_pow`, `not_tower` |
| `examples/ic_bench.tern` | the benchmarks below (`-- big` for the large sizes, compiled) |
| `tests/test_ic.py` | the reference against known results and a direct evaluator; tern (interpreted and compiled) against the reference |

## The language

```
λx body   \x body          lambda; every variable is affine (used at most once; an unused one is erased)
(f a b)                    application
&L{a b}   &L{a b c}        superposition, label L (an int >= 0), two or three branches
!&L{x y} = v; body         duplication (also three names)
&{a b}    !{x y} = v; b    unlabeled: a fresh label (1000000 + a counter) at each occurrence of each inlined copy
*                          erasure
12  -3  (+ a b) (- a b) (* a b) (== a b) (< a b) (> a b)       numbers (40-trit ints, wrapping as tern's do)
@name = term               a definition, inlined at each use (a fresh copy; no recursion)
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

## Plan

1. ~~A reference reducer in Python, with exact interaction counts.~~
2. ~~The reducer in tern (`tern/std/ic.tern`), matching the reference.~~
3. **The GPU reducer, as `gpu kernel`s.** tern's GPU model has no atomic exchange and treats any race as an error
   (LANGUAGE.md §32), so HVM's linking by atomic exchange is out. The reducer will be bulk-synchronous and
   deterministic. Each round has four phases:
   - find the active pairs, which are disjoint because each node has one principal port;
   - allocate each pair its new nodes by a prefix sum over the rule sizes;
   - rewrite, where each pair writes only the slots it owns and leaves a forward entry for every dead port a
     neighbour points at;
   - resolve forward chains by pointer jumping.

   The interpreter's race checker verifies the design, and the same kernels compile to Metal, PTX and WGSL. The
   result would be the same bits everywhere, including the heap layout. The round schedule here is the one the
   kernels will run, so `rounds` already predicts their number of launches.
4. **In the language.** A `Sup[T]` type. First-order code over it would be lowered to lanes (SIMD / parallel loops,
   shared work hoisted). Higher-order code would be lowered to the net, with tern functions as native call nodes,
   `collapse` back to lists, a purity check for code the net calls, and `auto` choosing between the two by
   measurement.
