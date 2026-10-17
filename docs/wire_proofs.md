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
and `tern/prove.py` proves it for every 40-trit input that meets the `requires`. Running the file then checks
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

The proofs needed three changes to the prover. All three are sound and tested in `tests/test_prove.py`:
- `|` in conditions (`requires c == 0 | c == 1` gives two paths; before, only `&` was handled).
- **Pinned variables are substituted.** A one-point interval (`c > 0 & c == 1`), or an end of the interval that
  the linear facts show is also the other end (`b <= 0` with `-b <= 0`, from `relu(-b)`), becomes a constant in
  the difference being checked. Without this, `select` and `mul` were "different polynomials on that path".
- **`a != b` against derived `a == b`.** A path with `a != b` whose linear facts force a == b (`a - b <= 0` and
  `b - a <= 0`) is infeasible. Without this, `eq` could not be proved.

The counterexample search also probes ±INT_MAX for theorems with two or three variables. Before, only
one-variable theorems got the wrap ends, so `ge_any` above failed with "could not prove it" and no
counterexample.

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

## What does not connect yet

- **Proving `w_run` itself.** The prover has no tensors. The theorems cover the formulas, and the run-time check
  in `proofs.tern` ties the builders to them on sample inputs.
- **Speed.** Everything here runs in the interpreter (the search over 12 knobs takes seconds; `explore` takes
  close to a minute). Compiled (Apple Silicon) the same code runs unchanged, but the tests that compare compiled
  output are skipped where native code can't be built.
- **The rule database.** `sym.optimize` with a wire cost model (layers and nonzero trits per operation) could
  shrink a circuit before it is compiled. Not done here.
