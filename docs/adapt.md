# Adaptive programs: specs, knobs, objectives (`import adapt`)

`tern/std/adapt.tern` adapts the Ink language's ideas to tern: a program states what must stay the same, what
may change, and what "better" means, and lets the program rewrite itself toward that.
(Ink: https://github.com/siliconjungle/ink-lang. It keeps checked contracts, `trainable state`, `learn change`
actions and programmable objectives. Reference: LANGUAGE.md §34. Demo: `examples/adapt_demo.tern`. Tests:
`tests/test_adapt.py`.)

## The three parts

| question | Ink | tern (`adapt`) |
|---|---|---|
| what is a valid program? | `ensures`, approximation contracts (`within absolute`, `relative`, `ulps`) | `Spec` / `SeqSpec` values: `Exact`, `OneOf`, `Within`, `Near`, `Sign`, `AnyInt`; `Equal`, `Unordered`, `Ascending`, `Descending`, `Each`, `Length`, `Every` |
| what may change? | `trainable state`, `--freeze-roots` | knobs: ints in `[lo, hi]` (trit knobs: -1..1), each free or frozen (`fixed`, `freeze`, `thaw`) |
| what is better? | an ordinary Ink objective fn, retargetable | any function of the knob values, lower is better; `weighted(terms, weights)` with weights the program holds |

**Loosening** is the point of the spec types. `Exact(y)` is ordinary equality. `OneOf`, `Within` and `Near`
accept more values, `Sign` keeps only the direction (a ternary contract: `'-'`, `'0'` or `'+'`), and `AnyInt`
drops the constraint. On lists, `Unordered` drops the order and keeps the items, while `Ascending` keeps an
order and not the items. Every looser spec admits more programs, and some of those are cheaper. In the demo,
the 3-instruction program for `3x + 2` becomes 2 instructions under `Near(3x + 2, 1)`.

**Graded validity.** `miss(spec, v)` is not just pass/fail. It is the distance to the nearest valid value
(for lists, the number of offending items or positions), so an invalid program has a direction to improve in.
The learner minimizes the pair `(total miss, objective)` lexicographically. Validity always comes first. Once
every spec holds, no change that breaks one is ever accepted, and only the objective moves. That is the
counterpart of Ink's "learned scores cannot waive exact semantics".

**Frozen vs free.** A frozen knob is part of the program that must stay the same. The learner never writes it.
`thaw(k, i, lo, hi)` makes it learnable again, and `freeze_all` fixes a learned program in place.

**Changing the objective.** The objective is an ordinary value, so a program can rebuild it, change the data
it reads (the demo raises the price of `inc`, and the learner moves from `tri inc inc` to `inc tri dec`), or
keep its weights in knobs of its own. The specs stay fixed through all of this, so a new objective can only
choose among programs that are still valid.

## The learner

`learn(k, miss_fn, score_fn, rounds)` is deterministic coordinate search:
1. Each round tries every candidate value of every free knob in turn and keeps the best. Small ranges (≤ 9
   values) are tried in full. Larger ones are tried at the current value ±1, ±2, ±4, … plus both ends.
2. When no single change helps, it tries every pair of free knobs. This only applies while there are at most
   24 free knobs (`learn_with` sets the limit) and keeps the best pair.
3. It stops after a round that changes nothing, or after `rounds` rounds.

`learn_blocks(k, m, s, rounds, blocks)` moves whole blocks of knobs (lists of indices): each round re-solves every
block (all combinations of its values, at most 6561) from the current point, makes the best of those moves, and
finally polishes with `learn`. `learn_beam(k, m, s, rounds, blocks, width)` keeps the `width` best new points
each round. They are for knobs that only help together, like the left and gate trits of a ReGLU unit
(`consecutive_blocks(n, size)` gives the units; `learn ... by blocks` with `block N` and `beam N` in learn blocks;
measured in docs/wire_proofs.md).

`explore(k, m, s, rounds, tries, kick, seed)` is iterated local search, for programs several changes away.
It sets `kick` random free knobs to random values, learns again, and keeps the result if it is better. Its
PRNG is internal and seeded, so it does not touch `rand_seed`.

`anneal(k, m, s, rounds, tries, temp, seed)` is simulated annealing, for landscapes where a better program is
behind a ridge: every program a few changes away is worse, so the coordinate search (and a kick that lands
back in the same basin) stops there. It starts with `learn`, then makes `tries` runs from the best program so
far. Each run makes rounds × (free knobs) Metropolis moves: one random free knob gets another value (a random
one in small ranges, else ±1, 2, 4, …), a move that is not worse is taken, and a worse one with probability
exp(-Δ / T). Δ is the change in the miss, or in the objective when the miss stays the same (the learner's order).
T falls linearly from `temp` to 0 over the run; `temp` ≤ 0 sets it to the mean uphill Δ of 16 trial moves at
the start. The best program a run visits is polished by `learn` and kept when it is better, so the result is
never worse than `learn`'s. exp is computed in integers (`adapt.exp_neg_q30`: exp(-x / 2^16) in Q30), and the
PRNG is the same internal LCG, read from its high bits.

All three are written in tern without randomness from the runtime, so a program learns the same knob values
interpreted and compiled.

## Demo (`examples/adapt_demo.tern`)

```text
exact 3x+2      : valid true, price 3: tri inc inc
3x+2 within 1   : valid true, price 2: tri inc
sign of 3x+2    : valid true, price 2: dbl inc
exact, s0 = neg : valid true, price 5: neg neg tri inc inc
s0=4* s1=4 s2=5 s3=1 s4=1
exact, inc costs 3: valid true, price 5: inc tri dec
sorting network: valid true, 5 comparators: 0<1 2<3 0<2 1<3 1<2
[-1, 2, 3, 7] [-5, 0, 9, 9]
```

The sorting network has 12 trit knobs, one per comparator slot: `'+'` sorts the pair up, `'-'` sorts it down
and `'0'` leaves the slot empty. It is learned against `Every([Ascending, Unordered(input)])` on the 16 0/1
inputs (the 0-1 principle), with the number of comparators as the objective. It finds 5 comparators, the
optimum for 4 inputs.

## `learn` blocks: the same thing as syntax

```text
learn fit by gradient {                       # or by search (default) / by explore / by anneal
    knob a in -9..10                          # free: -9 <= a < 10
    knob w[4]: trit                           # a knob vector (a list after the block)
    frozen b = 2                              # must stay the same
    must Near(3 * x + 2, 1) on a * x + b forall x in xs    # every int x: learned on xs, then proved
    must Ascending on f(w, ys) for ys in cases             # on these cases
    minimize abs(a) + abs(b)
}
# here: fit.valid / fit.proved / fit.proofs / fit.miss / fit.evals ..., and a, w, b hold the learned values
```

`tern/learn.py` lowers the block at parse time, like `equations { ... }`, into closures for the miss, the
objective, the gradients and the claims, then a call of `adapt.fit` and `let` bindings of the knobs. The
generated code is tern source with the user's expressions spliced in as AST, so their error positions are
kept, and the interpreter and the compiler run the same thing. The parser adds private imports of `adapt` and
`sym`.

**Knobs are read-only.** After the block, `a = 1`, `w[0] = 1` and `push(w, x)` are parse errors (in nested
functions too) until the name is declared again: `check_writes` runs on every block of statements. This is
the counterpart of Ink's rule that ordinary `change` actions can't write `trainable state`. The library form
(`adapt.knobs()`) still lets any code write `k.vals`; the syntax is what closes that gap.

## Proofs

`forall x in xs` claims a spec for **every 40-trit int** x. tern's `+ - * <<` are the ring operations of
Z/3^40 (they wrap). So an expression built from them is a polynomial over Z/3^40, and two such expressions are
equal for every input exactly when their normal forms agree (`sym.nf`, computed with the same wrapping
arithmetic). After learning, the block turns each `forall` clause into a `sym` claim with the learned knob
values filled in:

| spec | claim | proved when |
|---|---|---|
| `Exact(t)` | `Equal(on, t)` | `on - t` normalizes to 0 |
| `Near(t, tol)` | `Close(on, t, tol)` | `on - t` normalizes to a constant c with \|c\| <= tol |
| `Within(lo, hi)` | `Between(on, lo, hi)` | all three normalize to constants in order |
| `Sign(t)` | `SignIs(on, t)` | `on` normalizes to a constant of that sign |

Otherwise `sym.prove` searches for a counterexample at `sym.probe_points()`: small ints, powers of 3, ±INT_MAX
(for two or three variables, pairs and triples of them). A clause `sym` can't express is tested at the same
points by the program's own code.

**Piecewise claims.** A clause whose code uses `max`, `min`, `abs`, `sign`, `<=>`, an `if` or calls of the file's
functions (a ReGLU layer, `relu` written with `if`) becomes `sym.Holds(req, cond)`. Its `Pw` expressions have
branches (`PIf`), and `prove` splits req and the negation of cond into cases, one per path through the branches
and comparisons, then rules out each case:
- comparisons of constants, and `==` / `!=` whose sides have the same normal form (or differ by a constant), are
  decided exactly;
- other comparisons are linear facts over the integers when both sides are linear and can't wrap, given the
  bounds the case itself puts on each variable (`requires -K <= a & a <= K`); the facts are decided by
  Fourier-Motzkin elimination over rationals (bignums, so nothing overflows);
- anything else is dropped. That can leave a case open, but it never proves a false claim.

Calls run through *twins*, made by the parser at the end of the file (tern/learn.py, `Twin`). A twin is the same
function with the values that depend on the clause's variables held as `Pw`. Everything else runs as it is,
including loops over knob-independent ranges and indexing by them, so a twin of `net(w, a, b)` builds the
expression for the learned weights when the claim is made. An `if` on a dynamic value must be in the form
`if c { return a } ... return b`. A twin of a function that is defined more than once, redefines a builtin, is
recursive, or puts a dynamic value in a loop bound, an index, a `match` or a call for effect returns `PBad`, and the
claim is tested instead. A `learn` block inside a function makes no twins, since a local could shadow a function
name. The proof or refutation of a piecewise claim is also compared with the clause's own code at
`sym.check_points()`: the code's answer wins where they differ.

**When it runs.** The proof is ordinary tern code (std `sym`, `adapt`) that runs when the block runs, after the
knobs are learned, in the interpreter and in compiled code alike. Only the twins come from the parser, as tern
source, so both implementations run the same twins. The demo is `examples/wire/learn_wire.tern`: the learned
2-unit sign and max nets are proved for |a|, |b| <= 10^18 (docs/wire_proofs.md).

A counterexample is added to the clause's cases and the knobs are learned again, up to 8 times. This is
counterexample-guided inductive synthesis: in the demo, `a * x + b` must equal `2x + 4`, learned from the single
case x = 0. The first answer (a = 0, b = 4) is refuted at x = 1, and the second (a = 2, b = 4) is proved.

`fit.proved` is logic:
- **true**: everything quantified over is established. `for` clauses were checked on all their cases, and
  `forall` clauses were proved.
- **false**: something fails, i.e. the result is invalid, or it has a counterexample that relearning could not
  remove.
- **unknown**: a `forall` claim is neither proved nor refuted.

Proofs are about tern's real semantics, wrap-around included. `Within(3x, 3x + 2)` can't hold for every x,
because 3x + 2 wraps to -INT_MAX where 3x = INT_MAX - 1; `x * x + 1 > 0` fails at x = INT_MAX. State bounds as
differences (`Near(3 * x + 1, 1)`) when that matters.

## The rule database

`sym` keeps rewrite rules as data (`Rule { name, lhs, rhs, why }`, with `V(i)` as pattern variables) in a
`RuleDB`.
- **Admission.** A rule is admitted only with a proof: lhs and rhs have the same normal form, and rhs binds no
  new variable. Substituting expressions into a polynomial identity keeps it an identity, so every instance of
  the rule holds. Refusals are recorded in `db.rejected`.
- **Storage.** `save_rules` / `load_rules` keep the database in a text file, and loading proves every rule
  again. As in Ink, storage grants no authority.
- **Optimizing.** `optimize(db, e)` rewrites with cost-lowering rules, innermost first, under a cost model
  where `*` costs 4 and `+ - << unary-` cost 1. Balanced ternary makes `x * 3^k` a trit shift. Then it
  **proves the result equal to the input end to end**, so a wrong rule could only cost speed, never
  correctness.
- **Discovery.** `discover(db, nvars, consts, ops)` is the self-improvement loop in miniature. It enumerates
  small expressions, groups them by normal form, and admits (after proving them) the rules that turn an
  expression into the cheapest one of its group, unless the database can already do that.

`optimize_with(db, e, cost_fn)` and `discover_with(...)` take another cost model: any function of an Expr. The
proof doesn't depend on it. examples/wire/wire_opt.tern uses the size of the trit-weight net that wire builds
for the expression (docs/wire_proofs.md).

The database works on `sym` expressions: programs a learner builds as data (the demo optimizes a learned
`(x * 1 + 0) * 3 + 2` to `(x << 1) + 2`). It does not rewrite the compiler's own code.

## Backends chosen by measurement

`auto parallel for i in lo..hi { body }` and `auto gpu parallel for ...` (tern/autofor.py) lower to one
sequential `for`, one `parallel for` (CPU cores) and, with `gpu`, one `gpu parallel for` (Metal), all over the
same body. The parallel-loop rules (tern/parallel.py) guarantee that every iteration order gives the same
result. That guarantee is the equivalence proof, so the choice only affects time.

The std module `backend` times each form twice per loop and size class (n's power of 3), the parallel forms
first so that an illegal body fails on the first run, then runs the fastest. Every 64 runs it times the
runner-up again. `TERN_BACKEND=seq|cpu|gpu` forces one, and `backend.report()` lists the measurements. In the
interpreter every form runs sequentially, so the choice only matters compiled. Reductions have no `auto` form.

## Gradients

`learn ... by gradient` differentiates the block's expressions at parse time: reverse mode, emitted as tern
code, over `+ - *`, `<<` by a constant, unary `-`, `abs`, `min`, `max`, knobs and knob-vector elements.
Knob-free subexpressions are constants. The miss becomes the sum of squared misses, whose gradient (miss ×
`adapt.slope`, an exact integer) says how far each case is off. `adapt.descend` runs iRprop⁻ on fixed-point
latent knobs (×3^6) with straight-through rounding. That is the latent approach the project's ternary training
compares against, here used for integer knobs. It keeps the best rounded point, finishes with ±1 moves, and
falls back to the search if the result still misses. `sym.diff` / `sym.gradient` give symbolic derivatives of
`sym` expressions.

Measured on y = w · f with ternary features (interpreter, evaluations of the miss):

| problem | by gradient | by search | by explore | by anneal |
|---|---|---|---|---|
| 4 knobs, 8 cases (LANGUAGE.md §34) | 127, exact | 2394, exact | 26641, exact | 9530, exact |
| 6 knobs, 12 cases | 161, exact | 14898, stalls (miss > 0) | 152886, exact | |
| 12 knobs, 20 cases | 12977, stalls | 72497, stalls | | |
| cubic w0 x + w1 x² + w2 + w3 x³, 6 points | stalls | stalls | | |
| 6 knobs, 12 cases, a second instance (w = [7, -3, 12, 5, -9, 4]) | 115, exact | 4090, exact | 42540, exact | 20594, exact |
| moat: 6 trit knobs, miss d (d = Σ \|t − 1\|), d + 3 for 1 ≤ d ≤ 4 | 26, exact | 85, stalls (miss 5) | 717, stalls (miss 5) | 2125, exact |

`by anneal` spends its whole budget (`tries` runs of rounds × free knobs moves, plus a `learn` per run) even when
the search would have been enough, so on the linear fits it costs 4-5× the search. It earns that on ridges like
the moat, where every program 1 to 4 changes away from the search's stopping point is worse: the search and
explore's kicks fall back into the same basin, the annealing walks across. (The gradient gets the moat too:
its finite differences over the trits point the right way from the start.)

Where features differ in scale by orders of magnitude (x against x³), rounding one knob flips every knob's
gradient sign, and the descent stalls like the search does. `valid` reports it.

## Theorems about programs

`theorem NAME(x, ...) { requires ...; ensures A == B; decreases m }` is proved when the file is parsed, for every
40-trit input that satisfies `requires`, or the file does not load (LANGUAGE.md §34). The prover is written in tern
(tern/std/prove.tern, on sym's polynomials); tern/prove.py hands it the theorems and the functions they reach when
the file is parsed, and caches its verdicts (docs/selfhost.md). It runs the functions symbolically, as polynomials
over Z/3^40 with tern's wrapping. `if` splits the run into paths,
and calls of the file's functions are inlined.

- **Loops** (`for` and `while`) are proved by induction on their `invariant` lines. What the body assigns
  becomes unknowns at the top of an iteration. Equations `c * v == E` (c invertible because it is not a multiple
  of 3) define some of them, and every invariant, inequalities included, is a fact. The invariants must hold on
  entry and after the body. A `while` loop needs `decreases m`: m is >= 0 at the top and smaller after the body.
- **Recursion** is functional induction. Inside the subject function's body, a recursive call f(a) is replaced
  by what the theorem says about f(a). That requires the theorem's `requires` to hold at a, and its measure to be
  >= 0 at a and smaller than at the theorem's own variables.
- **Lists of known length**: literals, `len`, indexing by a value the prover knows, `push` / `a[i] = v` on a list
  no other variable shares (aliasing is refused), and `for x in xs`. Constant-bound loops are unrolled.
- **Inequalities.** Linear facts are decided by Fourier-Motzkin over the integers (strict inequalities tightened,
  gcd rounding), together with intervals (with `!=` tightening an end) and variable equalities. A comparison
  states something about *wrapped* values, so a side like `i + 1` is used as the integer i + 1 only once the
  facts show it can't wrap. That's sound for tern's arithmetic; it's also why a counter usually needs
  `invariant 0 <= i`.
- **Counterexamples.** When an obligation fails, the functions run concretely at probe inputs (for two or more
  variables these include ±INT_MAX, where sums and differences wrap), following loops and recursion (with the
  executor's semantics, on ints; a run longer than 5000 statements decides nothing at its input). Off-by-one
  versions of the examples are refused with their counterexamples (n = 1, n = -2), and so is a `while` loop that
  steps by 2 (n = 1).

`invariant` and `decreases` lines are also checked at run time (`decreases`: the measure is >= 0).

Proved in the docs and tests (LANGUAGE.md §34, tests/test_prove.py):
- 2·Σ = n² − n for a `for` loop and for a `while` loop;
- Nicomachus's 4·Σi³ = (n² − n)², with two coupled invariants;
- 2·tri(n) = n² + n for the recursive tri;
- absdiff(a, b) = absdiff(b, a);
- facts about functions on lists.

## The compiler uses the rule database

`TERN_RULES=default` (or a file from `sym.save_rules`) turns on a rewrite pass between type checking and code
generation (tern/std/rulepass.tern on `sym`; tern/rules.py finds the int expressions and splices the results back).
The database is the same one `sym` uses (`tern/std/default.rules` is
`sym.save_rules(sym.default_rules())`, which a test checks). The cost model is the compiled code's: `*` and `<<`
are a checked multiply (3), `+ -` an add (1). So the knowledge is shared and the costs are per target, as in Ink.
- **Proofs.** Rules are proved again on loading, and every rewritten expression is proved equal to its original
  before it is used.
- **Effects.** Pattern variables bind only pure subexpressions, so calls are never dropped, duplicated or
  reordered.
- **Types.** A dry run of code generation lists each generic function's instances, and an expression is
  rewritten only if it is int in all of them.

`TERN_RULES_REPORT=1` prints each rewrite (`(a * b) + (a * c)  =>  a * (b + c)  (cost 7 -> 4; rules factor;
proved: same normal form)`). The tests run the rewritten AST in the interpreter and compare outputs.

**Measured, not trusted.** With `TERN_RULES_MEASURE=1` the cost model only proposes. Each rewrite is timed
against its original by a generated native benchmark: both expressions are evaluated n times on the same varying
inputs, which come from a seed read at run time so nothing folds, alternating, best of 5. The rewrite is kept
only at <= 97% of the original's time, and only if both versions sum to the same value. Timings are cached per
machine. Where native code can't be built (as in this repository's Linux CI container), measured rewrites are not
applied. The benchmark program is tested in the interpreter, and the keep / reject logic with simulated
timings; real timings come from a Mac.

## Choosing how a whole program runs

`python -m tern.tune prog.tern [-- args]` is tern's version of Ink's per-program lowering choice (tern/tune.py).
It runs the program in every configuration the machine offers:
- the interpreter;
- native code without the rewrite pass, with it, and with measured rewrites;
- each `auto`-loop backend, forced or chosen per loop.

The interpreter's output is the reference, and a configuration whose output differs is rejected. The fastest
accepted one is chosen. `prog.tune.json` keeps the evidence: the source hash, the arguments, the machine, every
configuration's times and verdict, and the choice. `python -m tern.run prog.tern` replays the choice without
measuring, after checking the source hash.

## Gradients through any code

In `learn ... by gradient`, subexpressions outside the reverse-mode rules get discrete central differences per
knob they use: (f(k + 1) − f(k − 1)) / 2, one-sided at range ends, with a knob vector perturbed element by
element. That covers calls of functions with loops and branches, indexing by knob-dependent values, anything.
The 4-knob fit written as `clip(dot(w, r.0))`, through two functions, converges in the same 127 evaluations as
the inline expression.

## Backends for reductions

`let s = auto gpu parallel sum i in lo..hi { ... }` (and `min max all any`, or `s = ...`) chooses between the
CPU cores and the GPU by measured time, like `auto parallel for`. Both forms combine exactly the same values.

## Still not here, compared to Ink

- **Proof scope.** The prover handles ints and lists of known length. It has no maps, strings, floats or lists of
  unknown length, no `break` / `return` inside loops it proves by induction, and no recursion except a theorem's
  own subject. Its arithmetic is linear Fourier-Motzkin plus polynomial identities; nonlinear inequalities (a
  product of two variables that is >= 0) need to be stated as invariants or `requires`.
- **Native timings in this container.** Measured rewrites and native `tune` configurations need clang on Apple
  Silicon. Here they are skipped (rewrites) or listed as unavailable (`tune`), and their logic is tested with
  simulated timings.
- **Lowering choice inside the native code.** `tune` chooses among whole configurations. Ink can mix lowerings
  per function, and tern mixes them only per `auto` loop and reduction.
