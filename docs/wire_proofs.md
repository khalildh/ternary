# wire + adapt: proved gadgets and learned trit layers

The two halves of the project that turn programs into ternary weights meet here. `wire`
([wire.md](wire.md)) compiles tern into exact trit-weight ReGLU nets. `adapt` ([adapt.md](adapt.md)) adds
`theorem`s, specs and `learn` blocks. This page uses the second on the first:

- `examples/wire/proofs.tern`: wire's gadgets as theorems, proved when the file loads.
- `examples/wire/learn_wire.tern`: trit weights learned against specs, then compiled with the wire builders.

Tests: `tests/test_wire.py` (`test_proofs`, `test_learn_wire`), `tests/test_prove.py`.

## Gadgets as theorems

Every wire builder is an integer identity with `relu` in it. `proofs.tern` writes each one as a function
(`g_ge(a, b) = relu(a - b + 1) - relu(a - b)`, ...), states it equal to plain tern (`if a >= b { 1 } else { 0 }`),
and the prover (tern/std/prove.tern) proves it for every 40-trit input that meets the `requires`. Running the file then checks
that the builders compute those formulas: `w_ref` and `w_run` against `g_*` on 162 inputs.

| gadget | formula | bounds |
|---|---|---|
| `w_ge`, `w_gt` | `relu(d + 1) - relu(d)`, `relu(d) - relu(d - 1)`, d = a - b | \|a\|, \|b\| <= 10^18 |
| `w_eq` | `[a >= b] + [b >= a] - 1` | same |
| `w_cmp` | `relu(d + 1) - relu(d - 1) - 1` | same |
| `w_min`, `w_max` | `a - relu(d)`, `b + relu(d)` | same |
| `w_abs` | `relu(a) + relu(-a)` | none |
| `w_select` | `off + (on - off) * relu(c)` | c is 0 or 1 |
| `w_mul` | `a * relu(b) - a * relu(-b)` | none |

**The bounds are needed.** wire.tern says its comparisons are "exact for every pair of integers", and that is
true of mathematical integers. tern's ints wrap at 40 trits, and without bounds the prover refutes `ge`:

    theorem ge_any is false: at a = 0, b = -6078832729528464400: w_ge(a, b) is -6078832729528464400, ge(a, b) is 1

(a - b + 1 wraps.) The compiled nets run in int64, which wraps sooner (about 9.2 · 10^18 against 3^40 / 2), so
in the nets the safe range is the int64 one, |a - b| < 2^63 - 1. `abs`, `select` and `mul` hold with no bounds:
their identities survive wrapping.

The proofs needed three changes to the prover (tern/std/prove.tern). All three are sound and tested in `tests/test_prove.py`:
- `|` in conditions (`requires c == 0 | c == 1` gives two paths; before, only `&` was handled).
- **Pinned variables are substituted.** A one-point interval (`c > 0 & c == 1`), or an end of the interval that
  the linear facts show is also the other end (`b <= 0` with `-b <= 0`, from `relu(-b)`), becomes a constant in
  the difference being checked. Without this, `select` and `mul` were "different polynomials on that path".
- **`a != b` against derived `a == b`.** A path with `a != b` whose linear facts force a == b (`a - b <= 0` and
  `b - a <= 0`) is infeasible. Without this, `eq` could not be proved.

The counterexample search also probes ±INT_MAX for theorems with two or three variables. Before, only
one-variable theorems got the wrap ends, so `ge_any` above failed with "could not prove it" and no
counterexample.

## w_ref on the circuits the builders emit

The theorems above are about the formulas. `proofs.tern` also proves the evaluation of the circuits themselves,
for w_max, w_ge and w_mul: `ref` is w_ref's loop (input, constant or ReGLU operation per wire) over a circuit
written as lists (kind, left wires and coefficients, gate wires and coefficients, constant values), and
`net_max(a, b)` runs it on the exact lists `wire.w_max` builds on a fresh circuit. The prover unrolls the loop
(lists of known length) and proves `net_max(a, b) == ref_max(a, b)` for |a|, |b| <= 10^18,
`net_ge(a, b) == ref_ge(a, b)` likewise, and `net_mul(a, b) == a * b` with no bounds. The run-time half checks
that the builders emit exactly those lists and that `wire.w_ref` gives ref's results on 64 inputs each. Without
the bounds the max theorem is refused at a = 1, b = -INT_MAX, and a wrong product (`a * b + a`) at a = 1, b = 0
(tests/test_wire.py).

What it would take to drop the copy is under "What does not connect yet".

## Learning trit layers with `learn`

`learn_wire.tern` learns one ReGLU layer of two units over [1, a, b] with 12 trit knobs:

    out = sum over units of (l0 + l1 a + l2 b) * relu(g0 + g1 a + g2 b)

It is trained on 49 cases (a, b in -3..3), with the number of nonzero trits as the objective. The result is
built into a wire `Circuit` (`w_reglu`, `w_sum`), compiled, and run with `w_run` on -9..9 x -9..9.

**A loosened spec gives a smaller net.** `must Sign(a <=> b) on net(w, a, b)` asks only for the direction of
a - b. The default coordinate search finds `(a - b) * relu(1)`: 3 trits, 601 evaluations, and the compiled net
agrees on the wider grid. An exact `a <=> b` needs `relu(d + 1) - relu(d - 1) - 1`: more units and more trits.
This is adapt's loosening (docs/adapt.md, where the spec `Near` shortens a program) applied to weights.

**Repair.** The 12 trits start at wire's own `max(a, b) = b * relu(1) + 1 * relu(a - b)` with 2 of them damaged
(miss 134; `knob m[12]: trit from damaged`). Learning under `Exact(max(a, b))` reaches miss 0 with 5 trits, but
with **different weights**: `a * relu(1) + 1 * relu(b - a)`, which is also max. The function comes back, not the
weights. The same thing happens in wire's recovery benchmark, where "function" counts run well above "exact"
counts.

## Proving the learned nets

Both `must` lines are `forall (a, b) in cases requires -K <= a & a <= K & -K <= b & b <= K` with K = 10^18. The
search learns on the 49 cases; then the claim is proved for every pair in the bounds:

    sign(a - b): valid true, 3 nonzero trits [0, 1, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0]; the compiled net agrees on -9..9: true
      proved for |a|, |b| <= 10^18: true (proved: no input reaches any of the 6 cases where it fails)
    repaired: miss 0, 5 nonzero trits [0, 1, 0, 1, 0, 0, 1, 0, 0, 0, -1, 1], ... the compiled net agrees on -9..9: true
      proved for |a|, |b| <= 10^18: true (proved: no input reaches any of the 2 cases where it fails)
    unbounded: proved false, valid after relearning false: refuted at a = 0, b = 0 (counterexamples added to the
      cases: a = 1, b = -6078832729528464400)

How (docs/adapt.md, "Piecewise claims"): the clause calls `net`, which calls `unit` with `max(g, 0)`. The parser
makes twins of both that run on symbolic a and b, with the learned trits as constants, so the claim is the
learned net itself, `max` and `<=>` as branches. `sym` splits it into cases and rules each one out with linear
facts. They hold only where a - b can't wrap, which the bounds guarantee. Without them the max claim is refuted
at a = 1, b = -INT_MAX, where b - a wraps to INT_MAX. That counterexample is added to the cases, and no 12-trit
net fits all of them, so the relearned net is invalid. The "safe range" of the earlier section, now for a
learned net instead of a gadget.

The proof is tern code (std `sym` and `adapt`) that runs when the block runs, after learning, so interpreted
and compiled programs prove the same claim. Only the twins are made at parse time, as tern source.

Limits: products of two inputs on one path (l(a, b) * g(a, b) with both non-constant) are not linear, so such
cases stay open (then the clause is tested at `sym.probe_points()`, and `proved` is unknown when no counterexample
turns up). The learned nets here have constant left or gate parts on every path, so they are linear by case.

Damage the search did not undo (all with the 12-trit layer above, 49 cases):

| damaged trits | `learn` (search) | `explore` (8 tries, kick 3) | `by gradient` |
|---|---|---|---|
| w[2] | exact | | |
| w[6] | exact | | |
| w[2], w[6] | function (other weights) | | |
| w[11] | stalls (miss 28) | | |
| w[2], w[11] | stalls (miss 28) | | |
| w[6], w[11] | stalls (miss 50) | | |
| w[2], w[6], w[11] | stalls (miss 50) | stalls (miss 28, 50 s) | stalls |

Flipping w[11] turns the second gate from relu(a - b) into relu(a + b). The single changes that lower the miss
from there lead away from the original. This matches `recover_bench.tern`, where single-flip search recovers
k = 1 almost always and k >= 4 almost never. Learning an exact `max` from all-zero weights also stalls, under
both the search and `explore`. A product needs both its left and its gate trits set before either one helps.

## A learner for products

`adapt.learn_blocks` (`learn ... by blocks`) moves a whole ReGLU unit at once: each round it re-solves every
unit (all 3^6 = 729 settings of its 6 trits, the other unit fixed) from the current point and makes the best of
those moves, then polishes with the ordinary search. `adapt.learn_beam` (`by blocks` with `beam N`) keeps the N
best new points each round, including ones worse than their parent, so two unit moves that only help together
can be chained. Measured with `examples/wire/learn_bench.tern` (interpreter, 49 cases, objective: nonzero
trits; evaluations of the miss; "function" = an exact max with other weights):

| damaged trits | search | blocks | beam 4 |
|---|---|---|---|
| w[2] | exact, 313 | exact, 2474 | exact, 7554 |
| w[6] | exact, 313 | exact, 2474 | exact, 6830 |
| w[2], w[6] | function, 649 | stalls (miss 28), 3201 | function, 10450 |
| w[11] | stalls (miss 28), 601 | **exact**, 2474 | exact, 6830 |
| w[2], w[11] | stalls (miss 28), 601 | stalls (miss 28), 3201 | stalls (miss 28), 10446 |
| w[6], w[11] | stalls (miss 50), 313 | **exact**, 2474 | exact, 6830 |
| w[2], w[6], w[11] | stalls (miss 50), 313 | stalls (miss 28), 3201 | **function**, 10450 |
| all zero (from scratch) | stalls (miss 28), 865 | stalls (miss 28), 3201 | **function**, 14770 |

Unit moves repair a damaged gate (w[11]) that the search can't. They need about 8 times the evaluations, and
alone they still stall at miss 28 on three cases: from all zeros the best first unit move is `relu(a)`, the next
`relu(b)`, and relu(a) + relu(b) (miss 28) is a local optimum for one-unit moves, since leaving it needs both
units to change. A beam of 4 gets out of it: it solves 7 of the 8 rows, including the triple damage and max from
scratch (as a + relu(b - a) or b + relu(a - b)), at 7k-15k evaluations. w[2] with w[11] still stalls at miss 28
under every learner. The first version (re-solving units in turn, greedily) stalled on w[11] too: re-solving
unit 0 against the damaged unit 1 led away from the repair, which is why a round makes only the best move.
The table took about 20 minutes per row group in the interpreter (6 rows in parallel); compiled it would be far
faster, and the learners are deterministic, so the results are the same.

## A wire cost model for the rule database

`sym.optimize_with(db, e, cost_fn)` rewrites with the proved rules wherever a rewrite lowers `cost_fn` of the
subexpression it replaces, then proves the result equal to the input end to end (`sym.discover_with` likewise).
`examples/wire/wire_opt.tern` gives it the cost of what wire actually emits: each candidate is built as a circuit,
one builder per operation (`w_add`, `w_sub`, `w_neg`, `w_addk`, `w_scale` by a constant, `w_mul`), compiled, and
counted with `w_stats` (cost = 64 · nonzero weights + layers). So `w_mul` counts its 2 layers and 7 weights, and
`w_scale` by k its balanced-ternary ladder (3 operations, 8 weights, 2 layers per trit position of k, shared
within one circuit). Every result is proved equal to its input by `sym`, and both nets are run (`w_run`) on a
grid of inputs (8 values per variable) and compared with each other and with `sym.eval`.

| expression | wire model: result | layers | weights | sym.cost model: result | layers | weights |
|---|---|---|---|---|---|---|
| `x * y + x * z` | `x * (y + z)` | 3 -> 3 | 17 -> 10 | `x * (y + z)` | 3 | 10 |
| `(x * 1 + 0) * 3 + 2` | `x * 3 + 2` | 6 -> 4 | 17 -> 13 | `(x << 1) + 2` | 4 | 13 |
| `-(-x) * y + (z - z)` | `x * y` | 5 -> 2 | 15 -> 7 | `x * y` | 2 | 7 |
| `(x << 1 << 1) + x * -3` | `(x << 2) + x * -3` | 7 -> 6 | 25 -> 23 | `(x << 2) - (x << 1)` | 6 | 23 |
| `x * 3 + x * 3` | `x * 3 + x * 3` | 4 -> 4 | 15 -> 15 | `(x << 1) + (x << 1)` | 4 | 15 |
| `x + -(y * 2)` | `x - (y - -y)` | 5 -> 3 | 16 -> 8 | `x - (y + y)` | 4 | 14 |
| `x * 2 + y * -2` | `x - -x + (-y - y)` | 4 -> 3 | 25 -> 13 | `x + x + (-y - y)` | 4 | 19 |

In total 130 -> 89 nonzero weights under the wire model (the CPU model `sym.cost` reaches 101). Findings:
- **The ladder is expensive.** `x * 2` as `w_scale` is 2 = 3 - 1 over the ladder: 11 weights, 3 layers.
  `x - (-x)` is `w_neg` + `w_sub`: 5 weights, 2 layers. `sym.discover_with(db, 1, [0, 1, 2, 3, -1], 2, wire_cost)`
  finds that rule (`x * 2 => x - -x`) among 392 (3 minutes in the interpreter); the two doubling rules are added
  to the database in the example directly, proved on admission. `x + x` doesn't help: wire merges it into
  `x * 2` and builds the ladder anyway.
- **Factoring can lose to sharing.** `x * 3 + x * 3` stays: `x * 6` needs a 2-level ladder (19 weights), while
  the two `x * 3` share one ladder level (15).
- **The balanced-ternary rules the CPU model likes are neutral here**: `x * 3` and `x << 1` build the same net.
- discover also shows that `(3 - 0) * x`, a product with an unfolded constant, is cheaper than `3 * x`: `w_mul`
  with a constant wire is 7 weights and 2 layers whatever the constant, while the ladder grows with log3 |k|. So
  for |k| >= 3 the builder `w_scale` itself could use `w_mul` with a constant cell; that's a change to wire, not a
  rewrite rule (`optimize` folds constants), and not made here.

## What does not connect yet

- **Proving `w_run` itself.** The prover has no tensors, so `w_run` (`@`, `scatter_add` on int64 tensors) is
  only checked at run time. Proving it would mean a tensor value in tern/prove.py (a matrix of Polys with the
  same wrapping, `@` as sums of products, `max(t, 0)` as a per-element case split): the case split is the hard
  part, since every element of every layer forks the path (2^ops paths). The int64 wrap (2^63, not 3^40) would
  also need its own arithmetic. Not attempted.
- **`wire.w_ref` itself.** The theorems above are about `ref`, a copy of w_ref's loop over lists. Proving
  wire's own function needs records, tuples and calls into another module in the prover; with those, the
  circuit could also be built inside the theorem (that needs maps and `sort_by`, used by the builders).
- **Speed.** Everything here runs in the interpreter (the search over 12 knobs takes seconds; `explore` takes
  close to a minute). Compiled (Apple Silicon) the same code runs unchanged, but the tests that compare compiled
  output are skipped where native code can't be built.

