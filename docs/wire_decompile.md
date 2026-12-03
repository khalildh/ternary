# wire decompile: ternary ReGLU nets back into tern

`examples/wire/decompile.tern` is the reverse of [wire](wire.md): it takes a net whose weights are
trits and whose activations are integers, every layer

    v[idx] += (Wl @ v) * relu(Wg @ v)          Wl, Wg: trit matrices over the wire vector v

and writes a tern function that computes the same outputs on a declared input domain, then checks
it. On nets compiled by `wire.tern` it gives back the program the net was built from (all ten
round trips exact and one line long, except the unrolled gcd, one `let` per half-step); on perturbed
nets it shows what the perturbation did; on nets trained from scratch it is exact but the code is
only as readable as the function the net learned.

```sh
uv run python -m tern examples/wire/decompile_eval.tern OUTDIR a      # tier a (b, c, all)
for f in OUTDIR/check_*.tern; do uv run python -m tern $f; done      # fidelity of each
uv run python -m tern.test examples/wire/test_decompile.tern         # tern tests (~30 s)
uv run pytest -q tests/test_wire_decompile.py                        # + runs every emitted program
```

`decompile_eval.tern` writes, per net, `<name>_dec.tern` (the emitted function),
`<name>_net.txt` (the net, one line per unit) and `check_<name>.tern`, a program that imports the
emitted function and compares it with the net's outputs on every point of the domain (or a seeded
sample of 4096 points of a larger one), printing `fidelity ok/n`. Tier b and c also train nets
(`examples/wire/trit_train.tern`), so they take 20-60 minutes in the interpreter.

## Example

The net `wire.tern` compiles for `if a > 4 { 10 } else { 12 }` (`<name>_net.txt`, constant cells
folded into the sums):

```text
w3 = (1) * relu(a - 4)
w5 = (1) * relu(a - 5)
w6 = (w3 - w5) * relu(1)
w9 = (-2) * relu(w6)
w10 = (w9 + 12) * relu(1)
```

decompiled for `a` in -20..20:

```tern
fn select(a: int) -> int {
    return match a > 4 { true => 10, _ => 12 }
}
```

## Method

**Reading.** A net is a list of steps; each unit of a step reads the wire values from before the
step and adds `(left) * relu(gate)` into its output wire (`Raw`, `Unit`). `dc_from_net` reads a
wire `Net` (dense trit matrices; a weight on a wire that is not computed yet reads 0, as in
`w_run`), `dc_from_layers` plain lists of trit rows. The inputs are declared with ranges or value
sets (`dc_in("a", 0, 7)`, `dc_in_vals("p", [-1, 0, 1])`): the code is valid on that domain.

**1. Lift.** Every wire becomes an affine form (`Aff`: integer coefficients over atoms, plus a
constant) by substituting the forms of the wires it reads. The atoms are the inputs and the
nonlinear units in a canonical, hash-consed form: `R(g) = relu(g)` with the first coefficient of
`g` positive (`relu(-g) = relu(g) - g`) and the gcd of `g` taken out, `M(l, g) = l * g`, and
`P(l, g) = l * relu(g)`. Each unit is decided by the range of its gate: a gate that is never
positive gives 0, one that is never negative a plain product (an affine form when a factor is
constant), and a relu that is only ever 0 or 1 makes the product a select. So affine chains, the
`3^k` ladders of balanced-ternary coefficients and the `relu(1)` gates of plain sums all collapse,
and both copies of a duplicated relu (the `-2` of `w_index`) meet in one atom.

Ranges are exact when the domain has at most 40000 points: every atom carries its vector of values
on the whole domain (tensors), so "always on", "always off", "constant" and "only 0 or 1" are
decided on the domain itself. Otherwise they are intervals, with one refinement that keeps the
compiler's idioms exact: a family of relus of one argument, `sum c_i relu(h + k_i)` (plus any
multiple of `h` among the other terms), is evaluated as a function of `h` at its breakpoints, so a
comparison bit has the range [0, 1] and a one-hot "hat" is never negative.

In exact mode a unit whose tree holds no named value is also **re-expressed from its values**
(`dc_semantic`) when that is smaller: as an affine form of its inputs, or as a piecewise-linear
function of one input, or of the sum or difference of two, written `g0 + s h + sum c relu(h - k)`
with a relu at each kink. It is used when it has no more relus than the unit has nonlinear atoms
(fewer if the unit has no product), and checked on the whole domain. This is what turns a broken
select into `a == 5` below, and `(b - a) * [b > a]` into `relu(b - a)`.

**2. Names.** A wire read by two or more live units, whose form has two nonlinear terms or a
product, becomes a named value (a `V` atom, a `let`). A `let` that the emitted text uses only once
is un-named and the net decompiled again (up to three times), so the idioms can look through it.
Plain relu and product atoms that the text uses twice are also emitted once, as `let`s.

**3. Idioms.** Each form is read in three passes:

| pattern in the form (integers, on the domain) | emitted |
|---|---|
| `c * l * bit` with a 0/1 factor `bit`, rest `y` | `match cond { true => c*l + y, _ => y }` |
| the same with `x - y = h - t (+1)` for `bit = [h >= t]` | `max(x, y)` (or `min`) |
| `l relu(g) - l relu(-g)` | `l * g` |
| `c relu(x - y)` with `c y` in the rest | `c * max(x, y)` |
| `c relu(x - y)` with `-c x` in the rest | `-c * min(x, y)` |
| `2c relu(g) - c g` | `c * abs(g)` |
| `relu(h - t + 1) - relu(h - t)` (a step of `h` at `t`) | `bit(h >= t)`, as `p > n + k`, `p >= n` ... |
| `relu(h + 1) - 2 relu(h) + relu(h - 1)` | `bit(h == 0)` |
| `relu(h + 1) - relu(h - 1) - 1` | `int(p <=> n)` |
| equal unit steps at consecutive `t` | `min(max(h - t + 1, 0), w)` (a clamp) |
| any other step function of one `h` | `match h { t => v, ..., _ => v }` (a lookup) |
| a lone bit plus a constant | `match cond { true => k1, _ => k0 }` |
| what is left | `max(g, 0)`, `l * g`, `l * max(g, 0)` |

Products go first (a select takes its arms from the rest), then relus with a slope, latest atom
first (so the outer `max` of a tree takes the inner ones as its arguments), each in the rendering
that leaves the fewest terms, then the step functions. A relu family is a step function when, on
the range of `h`, its tails are flat; the range is what makes a clipped `relu(i + 1)` of `w_index`
part of the table instead of a stray term. A comparison of `h = p - n` is printed with the positive
terms on the left: `[a - b - 1 >= 0]` is `a > b`.

**4. Tables.** An output or `let` that depends on few inputs (at most 256 domain points) and whose
text is larger than a decision tree over those inputs becomes a helper function holding the tree.
The tree splits on `x <= t`, `x <= y` and `x < y`; its leaves are `c`, `x + c` or `-x + c`. This is
the fallback for units no idiom explains (the truth table read back as code).

**Verification.** The emitted function is run, never trusted: `dc_check_source` writes a program
that calls it on every point and compares with `dc_eval` (the net run on the points, batched, the
same arithmetic as `w_run`), and `tests/test_wire_decompile.py` runs those programs. In addition
`dc_lift_check` counts the points where the lifted forms (before rendering) agree with the net.

## Results

Fidelity is the fraction of domain points where the emitted function, run by the interpreter,
gives the net's outputs. It was **100% for every one of the 54 nets** below (10 + 36 + 8; all
points of each domain, a 4096-point sample for `max8`). Size is the emitted function's body: lines
and operators (arithmetic, comparisons, calls, match arms). Idioms are counted in the emitted text
(`relu`: a `max(expression, 0)` left over; `mul`: a product of two non-constants).

### Tier a: nets compiled by wire.tern

| net | program | layers / units / weights | ranges | lines / ops | idioms |
|---|---|---|---|---|---|
| select | `a > 4 ? 10 : 12`, a in -20..20 | 4 / 5 / 16 | exact | 1 / 3 | select, compare |
| compare | `>= > <= < == <=>`, min, max, abs, `*`; x, y in -9..9 | 3 / 31 / 100 | exact | 1 / 16 | compare 5, cmp3, min, max, abs, mul |
| kleene | `p & q`, `p \| q`, `-p`, `(p & q) \| -r` on trits | 4 / 10 / 28 | exact | 1 / 6 | min 2, max 2 |
| max8 | tree max of 8 inputs in -50..50 | 6 / 14 / 42 | intervals | 1 / 7 | max 7 |
| lookup | `[28, -44, 0, 60, 7][i]`, i in -3..8 | 3 / 20 / 85 | exact | 1 / 6 | lookup |
| gcd | gcd by subtraction, 12 steps unrolled, a, b in 1..12 | 48 / 144 / 456 | exact | 21 / 105 | select 21, compare 21, let 20 |
| poly | `3x^2 - 10xy + 7`, x, y in -20..20 | 7 / 16 / 43 | exact | 1 / 7 | mul 2 |
| affine | `9a - 5b + 42`, `1000a`, `-81b` (3^k ladders) | 13 / 33 / 93 | exact | 1 / 8 | |
| clamp_pick | `min(max(x, 0), 9)`, `x < y ? x + y : x - y` | 4 / 11 / 34 | exact | 1 / 8 | select, compare, min, max |
| max3 | `m = a; if b > m {m = b}; if c > m {m = c}`, in 0..7 | 8 / 10 / 32 | exact | 1 / 2 | max 2 |

Every net decompiles to the program it came from, in one line, except gcd (one `let` per
half-step). Before and after for max3 (the net as `<name>_net.txt` prints it):

```text
w4 = (1) * relu(-a + b)                 w10 = (1) * relu(c - w9)
w6 = (1) * relu(-a + b - 1)             w11 = (1) * relu(c - w9 - 1)
w7 = (w4 - w6) * relu(1)                w12 = (w10 - w11) * relu(1)
w8 = (-a + b) * relu(w7)                w13 = (c - w9) * relu(w12)
w9 = (a + w8) * relu(1)                 w14 = (w9 + w13) * relu(1)
```

```tern
fn max3(a: int, b: int, c: int) -> int {
    return max(c, max(a, b))
}
```

`w7` is the bit `[b > a]`, `w8 = (b - a) * [b > a]` a select whose arms differ by the compared
difference, so `w9` is `max(a, b)`; the same again with `c`. The other one-liners:

```tern
return [bit(x >= y), bit(x > y), bit(x <= y), bit(x < y), bit(x == y), int(x <=> y), min(x, y), max(x, y), abs(x), x * y]
return [min(p, q), max(p, q), -p, max(min(p, q), -r)]                       # Kleene and / or / not
return max(max(max(a, b), max(c, d)), max(max(e, f), max(g, h)))
return match i { 0 => 28, 1 => -44, 3 => 60, 4 => 7, _ => 0 }               # 20 units, 85 weights
return 3 * x * x - 10 * x * y + 7
return [9 * a - 5 * b + 42, 1000 * a, -81 * b]                              # 33 units of ladders
return [min(max(x, 0), 9), match x >= y { true => x - y, _ => x + y }]
```

and the unrolled gcd (144 units):

```tern
fn gcd(a: int, b: int) -> int {
    let v1 = match a > b { true => a - b, _ => a }
    let v2 = match a >= b { true => b, _ => b - a }
    let v3 = match v1 > v2 { true => v1 - v2, _ => v1 }
    let v4 = match v1 >= v2 { true => v2, _ => v2 - v1 }
    ...
    let v20 = match v17 >= v18 { true => v18, _ => v18 - v17 }
    return match v19 > v20 { true => v19 - v20, _ => v19 }
}
```

The 12th step never changes anything for inputs in 1..12, so it is gone (its gates are never
positive on the domain), and of the 11th only the update of `a`, the output, is left. Conditions
come out in whichever orientation the canonical form has (`a >= b` with swapped arms instead of
`b > a`), and `match` replaces the ternary operator tern does not have. With interval ranges
instead of exact ones (`exact_limit: 0`) `compare` decompiles to the same text (a tern test), and
`max8` (101^8 points) only ever uses intervals.

### Tier b: compiled nets, perturbed and retrained

Each net got 1, 3 or 6 weights set to a random other trit (`tt_perturb`), was decompiled, then
retrained toward the original program on the whole domain (`tt_train`: 20000 steps of trit
coordinate descent with annealing) and decompiled again.

| net | flips | perturbed net = program | decompiled (lines / ops) | idioms | retrained: wrong points | decompiled (lines / ops) | idioms |
|---|---|---|---|---|---|---|---|
| select | 1 | 0.0% | 1 / 3 | select 1, compare 1 | 0 | 1 / 3 | select 1, compare 1 |
| select | 3 | 61.0% | 1 / 3 | select 1, compare 1 | 15 | 1 / 3 | min 1 |
| select | 6 | 0.0% | 1 / 0 |  | 16 | 1 / 0 |  |
| max3 | 1 | 78.1% | 1 / 4 | compare 1, max 1 | 0 | 1 / 2 | max 2 |
| max3 | 3 | 48.4% | 1 / 4 | select 1, compare 1 | 0 | 1 / 2 | max 2 |
| max3 | 6 | 5.5% | 2 / 15 | select 1, compare 1, min 1, max 1, relu 1, mul 1, let 1 | 251 | 7 / 162 | select 10, compare 10, min 1, relu 6, mul 9, let 6 |
| clamp_pick | 1 | 3.2% | 1 / 12 | select 1, compare 1, min 1, max 1 | 0 | 1 / 12 | select 1, compare 1, min 1, max 3 |
| clamp_pick | 3 | 80.7% | 1 / 16 | select 1, compare 1, max 2, relu 1, mul 1 | 263 | 2 / 34 | select 1, compare 3, min 2, relu 2, mul 1, let 1 |
| clamp_pick | 6 | 1.7% | 1 / 8 | min 1, max 1 | 565 | 1 / 64 | min 6, max 2, relu 6, mul 3 |
| kleene | 1 | 33.3% | 1 / 9 | min 1, max 2, relu 1 | 5 | 3 / 28 | min 2, max 1, relu 2, mul 4, let 2 |
| kleene | 3 | 77.8% | 1 / 18 | select 1, compare 1, min 1, max 2, relu 1 | 2 | 3 / 29 | min 3, max 1, relu 4, mul 3, let 2 |
| kleene | 6 | 18.5% | 1 / 7 | min 1, max 1 | 12 | 6 / 71 | min 2, max 3, relu 4, mul 5, let 5 |
| lookup | 1 | 66.7% | 1 / 16 | lookup 1, compare 1, relu 1 | 3 | 1 / 4 | lookup 1 |
| lookup | 3 | 25.0% | 1 / 21 | lookup 1, compare 1 | 2 | 1 / 4 | lookup 1 |
| lookup | 6 | 33.3% | 1 / 11 | lookup 1, compare 1 | 2 | 1 / 4 | lookup 1 |
| gcd | 1 | 11.1% | 5 / 28 | select 5, compare 5, let 4 | 66 | 13 / 497 | select 25, compare 28, cmp3 2, min 24, max 43, relu 10, mul 13, let 12 |
| gcd | 3 | 10.4% | 5 / 36 | select 5, compare 7, let 4 | 65 | 17 / 575 | select 28, compare 37, cmp3 3, min 10, abs 1, max 4, relu 19, mul 14, let 16 |
| gcd | 6 | 0.0% | 3 / 42 | select 3, compare 3, min 2, max 1, relu 3, mul 1, let 2 | 96 | 13 / 285 | select 17, compare 21, cmp3 2, min 13, max 2, relu 10, mul 11, let 12 |

All 36 decompilations are exact. A perturbed net decompiles almost as small as the original: the
code says what the flipped weight did.

```tern
return match a > 4 { true => 6, _ => 8 }        # select, 1 flip: both arms 4 lower (0% of points right)
return match a == 5 { true => 4, _ => 12 }      # select, 3 flips: the gate became a hat at 5
return max(c, a + bit(a < b))                    # max3, 1 flip: -w6 added to w9 (78% right)
return match a >= b { true => a, _ => a + b }    # max3, 3 flips
let v1 = match a > b { true => a - 2 * b, _ => a - b }   # gcd, 1 flip: the first step subtracts b twice
```

The 4 retrainings that reached the program exactly decompile back to it (`select`, and max3
twice: `max(c, max(a, b))`, `max(max(a, b), c)`) or to an equivalent with a redundant piece (`clamp_pick`:
`match x >= y { true => max(x - y, -1), _ => max(2 * x, x + y) }`, equal to `x - y` / `x + y` under
the condition, which the range analysis, not being path-sensitive, cannot see). The ones that stay
wrong spread the function over many weights, and the code grows with them (gcd: 13-17 lines and
285-575 operators, against 3-5 lines for the perturbed nets); small ones still read well
(`lookup` with 2 wrong points: `match i { 0 => 28, 1 => -44, _ => 0 }`).

### Tier c: trained from scratch

Nets of 1-2 hidden ReGLU layers (every unit reads every earlier wire), random sparse trit starts,
the best of up to 4 runs of 60000 coordinate-descent steps (`decompile_eval.tern c`), decompiled as
trained and after `tt_prune` (weights set to 0 while no output changes on the domain).

| task | net (layers / units / weights) | wrong points | decompiled (lines / ops) | idioms | pruned net | decompiled (lines / ops) | idioms |
|---|---|---|---|---|---|---|---|
| max3 | 3 / 13 / 115 | 14 / 125 | 1 / 6 | max 2 | 3 / 5 / 25 | 1 / 6 | max 2 |
| sort3 | 2 / 11 / 78 | 46 / 64 | 7 / 112 | select 3, compare 3, min 1, relu 8, mul 10, let 6 | 2 / 10 / 63 | 5 / 108 | select 4, compare 4, min 1, relu 8, mul 9, let 4 |
| absdiff | 2 / 4 / 22 | 0 / 64 | 1 / 3 | abs 1 | 2 / 3 / 15 | 1 / 3 | abs 1 |
| piecewise | 3 / 9 / 61 | 7 / 19 | 1 / 7 | lookup 1 | 3 / 6 / 29 | 1 / 22 | min 1, max 1, relu 2, mul 2 |

All 8 decompilations are exact; how clean they are follows what the net learned, not its size:

```tern
fn absdiff_tr(a: int, b: int) -> int {          # 4 units, 22 weights, exact on 0..7
    return abs(a - b)
}
fn max3_tr(a: int, b: int, c: int) -> int {     # 13 units, 115 weights, 14 of 125 points wrong
    return max(-c, -a) + max(a + c, b)
}
fn piecewise_tr(x: int) -> int {                # min(2 max(x, 0), 12 - x) on -6..12, 7 of 19 wrong
    return match x { 1 => 2, 2 => 4, 3 => 7, 4 => 8, 5 => 7, 6 => 4, _ => 0 }
}
```

The max3 net (a dozen dense units of products and relus, `max3_tr_net.txt`) computes
`max(a + c, b) - min(a, c)`: wrong exactly when b is the largest and a and c are both positive,
its 14 errors. sort3 (stable rank of three numbers, 46 of 64 points wrong) is the failure case: its
units are products of relus that correspond to nothing, and the code is 6 `let`s of
`(a + 1) * max(c - a - b, 0)` and the like: 112 operators for the net's 78 weights, a
transcription rather than an explanation. Pruning keeps the function; it shrinks the net (115 to 25 weights for max3) but not
always the code: the pruned piecewise net ends in a product whose piecewise-linear re-expression
has more kinks than the product has atoms, so it prints as products (22 operators) instead of the
7-arm lookup the unpruned net gave.

## Data domains and large learned nets

A net whose inputs are real data (images) has a box of input ranges far too large to enumerate, and intervals
cannot see that a gate is off on every real input. `dc_opts_points(pts)` makes the domain a list of points: every
atom's values are vectors over those points (mode 2), so ranges are exact on them, and the code is claimed equal to
the net there, not on the box (`dc_lift_check` on the same points). Semantic re-expression and tables, which need the
box, are off in that mode. Used on MNIST nets with all 70,000 images as points ([written_digits.md](written_digits.md)).

Two rendering rules keep learned nets over many inputs at their own size (`DC_WIDE = 16`): a relu whose argument has
more terms keeps its sign (the canonical `relu(-g) = relu(g) - g` would copy g into every form reading the unit) and is
rendered plainly, so it is shared as one atom; and an affine value with more terms read twice or more is a `let`. A
784-pixel MLP of 64 units went from 1 line of 1,055,506 operators to 66 lines and 60,596 (its 64 pixel sums, their
total, the scores over `max(64 * v_k - total, 0)`), exact on 70,000 / 70,000 images. An atom's inputs are a bit mask
up to `DC_SUPBITS = 62` inputs; with more they are "many" (-1) and the steps that need the inputs (semantic,
tables) are skipped.

## Where it breaks down

- **It needs the structure the compiler leaves.** The idioms are exact algebraic patterns on
  canonical forms (pairs of relus at consecutive offsets, a product with a 0/1 factor, a relu
  whose argument's parts are in the rest). Compiled and lightly perturbed nets are full of them;
  trained nets mostly are not, and their units come out as plain `max(g, 0)` and `l * max(g, 0)`.
- **Truth tables only help small functions.** The fallback (re-expression of a unit from its
  values, decision trees of outputs) works on few inputs (at most 4096 / 256 points) and only wins
  when the function is simple in one direction or has few pieces; sort3's ranks are neither in its
  learned form. There is no search for a better decomposition (e.g. sorting networks).
- **Valid on the declared domain only**, and found by enumerating it: with more than 40000 points
  the ranges are intervals (exact for the compiler's idioms, loose for trained nets), and fidelity
  is measured on a sample. Values are int64 in the net and 40-trit ints in tern: a net that
  overflows int64 on the domain would not round-trip.
- **No path-sensitive simplification**: inside `match x >= y { true => ..., }` the ranges are not
  narrowed by the condition, so redundant clamps survive (`max(x - y, -1)` above).
- **Readability is heuristic**: the scores (fewest leftover terms) choose `max(a, b)` over
  `b + max(a - b, 0)` reliably, but conditions come in the canonical orientation, `match`
  stands in for `if` expressions, and lets are numbered, not named.
- **Training is the weak part of tiers b and c**: the latent-free trit coordinate descent here
  rarely reaches exact nets from scratch (absdiff only), so tier c measures decompiling *wrong*
  nets: the code is exact for the net and shows its mistakes, but it is not the task's program.

## API

```text
from decompile import dc_in, dc_in_vals, dc_from_net, dc_from_layers, dc_opts, dc_decompile
let raw = dc_from_net(net, [out_wire, ...])                 # or dc_from_layers(n, inputs, consts, layers, outs)
let d = dc_decompile(raw, [dc_in("a", 0, 7), ...], "f", dc_opts())
write_file("f_dec.tern", d.source)                          # fn f(a: int, ...) -> int (list[int] for several outputs)
print(d.lines, d.ops, d.stats)                              # body lines, operators, idiom counts
let pts = dc_points(ins, 4096, seed)                        # the domain, or a sample
write_file("check_f.tern", dc_check_source(d, "f_dec", pts, dc_eval(raw, pts)))
```

- `Raw { n, inputs, consts: [(wire, value)], steps: [[Unit { out, left, gate }]], outs }`: any
  net of ReGLU steps can be built directly; terms are `(wire, coefficient)`, coefficients any
  integers (not only trits).
- `Opts { exact_limit, table_limit, tables, points }`: domain points for exact ranges (40000), for tables
  (256), tables on / off, a data domain (`dc_opts_points(pts)`; empty: the box of the declared ranges).
- `dc_analyze(raw, ins, opts)` gives the atom state and the outputs as affine forms (stages 1-2),
  for other renderers; `dc_aff_at(D, x, point)` evaluates a form at one point.
- `trit_train.tern`: `tt_new_net`, `tt_train` (coordinate descent on trits, optional annealing),
  `tt_perturb`, `tt_prune` on wire `Net`s.
