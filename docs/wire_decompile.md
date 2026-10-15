# wire decompile: ternary ReGLU nets back into tern

`examples/wire/decompile.tern` is the reverse of [wire](wire.md): it takes a net whose weights are
trits and whose activations are integers, every layer

    v[idx] += (Wl @ v) * relu(Wg @ v)          Wl, Wg: trit matrices over the wire vector v

and writes a tern function that computes the same outputs on a declared input domain, then checks
it. On nets compiled by `wire.tern` it gives back the program the net was built from (all ten
round trips exact and one line long, except the unrolled gcd, one `let` per step); on perturbed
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

RESULTS_PLACEHOLDER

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
- `Opts { exact_limit, table_limit, tables }`: domain points for exact ranges (40000), for tables
  (256), tables on / off.
- `dc_analyze(raw, ins, opts)` gives the atom state and the outputs as affine forms (stages 1-2),
  for other renderers; `dc_aff_at(D, x, point)` evaluates a form at one point.
- `trit_train.tern`: `tt_new_net`, `tt_train` (coordinate descent on trits, optional annealing),
  `tt_perturb`, `tt_prune` on wire `Net`s.
