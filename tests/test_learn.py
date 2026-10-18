"""`learn` blocks (tern/learn.py), the sym std module (normal forms, proofs, the rule database, derivatives),
gradient learning (adapt.descend), `auto parallel for` (tern/autofor.py, std backend): interpreter results, the
compiler's checker on every program, parse-time errors, compiled vs interpreted where the native compiler runs
(LANGUAGE.md §18, §34; docs/adapt.md)."""

import os
import subprocess
from pathlib import Path

import pytest

from tern import target
from tern.check import check_source
from tern.compiler import build
from tern.interp import Interpreter
from tern.runtime import TernError

ROOT = Path(__file__).resolve().parent.parent
native = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang on Apple Silicon",
)


def run(src, env=None):
    out = []
    old = {k: os.environ.get(k) for k in (env or {})}
    os.environ.update(env or {})
    try:
        Interpreter(out=out.append).run(src)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return "".join(line + "\n" for line in out)


def checks(src, path=None):
    errs = [d for d in check_source(src, path) if d.severity == "error"]
    assert not errs, errs


def fails(src, msg):
    with pytest.raises(TernError) as e:
        run(src)
    assert msg in e.value.msg, e.value.msg
    errs = [d for d in check_source(src) if d.severity == "error"]
    assert errs and any(msg in d.message for d in errs), errs


# ---------------------------------------------------------------- learn blocks

BASIC = """
let xs = [-2, 0, 3]
learn fit {
    knob a in -9..10
    knob t: trit = 1
    knob w[2] in 0..4 = 3
    frozen b = 1
    must Near(3 * x + 2, 1) on a * x + b for x in xs
    must Exact(0) on t
    must Ascending on [w[0], w[1], 2]
    minimize abs(a) + w[0] + w[1]
}
print(fit.valid, fit.proved, fit.miss, fit.score, a, t, w, b, len(fit.proofs))
"""


def test_learn_basic():
    assert run(BASIC) == "true true 0 3 3 0 [0, 0] 1 0\n"
    checks(BASIC)


PROOFS = """
learn line {
    knob a in -9..10
    knob b in -9..10
    must Exact(2 * x + 4) on a * x + b forall x in [0]
    minimize abs(a) + abs(b)
}
print(a, b, line.added, line.proved, line.proofs)
learn near {
    knob k in -9..10
    must Near(3 * x + 1, 1) on k * x + 1 forall x in -2..3
    minimize abs(k)
}
print(k, near.proved, near.proofs)
learn wraps {
    knob kw in -9..10
    must Within(3 * x, 3 * x + 2) on kw * x + 1 forall x in -2..3
}
print(wraps.valid, wraps.proved, wraps.added)
learn sgn {
    knob s in -5..6
    must Sign('+') on s * s + 1 forall x in [1]
    minimize abs(s - 3)
}
print(s, sgn.proved, sgn.proofs)
learn shift {
    knob m in -9..10
    must Exact(x << 2) on m * x forall x in [1, 2]
}
print(m, shift.proved, shift.proofs)
learn odd {
    knob q in -9..10
    must Exact(6 * x) on abs(x) * q forall x in 0..3
}
print(odd.valid, odd.proved, odd.proofs)
learn open {
    knob o in 0..3
    must Exact(0) on o * (x % 3 - x % 3) forall x in [1]
}
print(open.proved, open.proofs)
learn wrap {
    knob z in 0..3
    must Exact(x) on x + z * INT_MAX * 3 forall x in [5]
}
print(z, wrap.proved)
"""


def test_learn_proofs():
    # wraps: 3x + 2 wraps to -INT_MAX where 3x = INT_MAX - 1, so no kw makes kw * x + 1 lie between 3x and 3x + 2
    # for every int (forall includes the wrap-around); the prover finds that x, and relearning can't remove it
    assert run(PROOFS) == (
        '2 4 1 true ["proved: 2 * x + 4 - (2 * x + 4) normalizes to 0"]\n'
        '3 true ["proved: 3 * x + 1 - (3 * x + 1) normalizes to 0, |0| <= 1"]\n'
        'false false 1\n'
        '3 true ["proved: 10 normalizes to 10"]\n'
        '9 true ["proved: 9 * x - (x << 2) normalizes to 0"]\n'
        'false false ["refuted at x = -1"]\n'
        'unknown ["open: outside what sym can prove (holds on the cases and at sym.probe_points())"]\n'
        '0 true\n'
    ), run(PROOFS)
    checks(PROOFS)


PIECEWISE = """
import sym
from sym import Proved, Refuted, Unproved
let x = sym.pvar(0)
let one = sym.lift(1)
fn show(p) {
    return match p {
        Proved(_) => "proved"
        Refuted(env) => format("refuted at {}", env)
        Unproved(why) => "open: " + why
    }
}
# false: x + 1 wraps at INT_MAX
print(show(sym.prove(sym.holds(sym.c_true(), sym.cmp(">", sym.PAdd(x, one), x)), 1)))
print(show(sym.prove(sym.holds(sym.cmp("<", x, sym.lift(INT_MAX)), sym.cmp(">", sym.PAdd(x, one), x)), 1)))
# false: 2x >= x for x >= 0 (2x wraps); true below 1000
let two = sym.PMul(sym.lift(2), x)
print(show(sym.prove(sym.holds(sym.cmp(">=", x, sym.lift(0)), sym.cmp(">=", two, x)), 1)))
print(show(sym.prove(sym.holds(sym.CAnd(sym.cmp(">=", x, sym.lift(0)), sym.cmp("<=", x, sym.lift(1000))), sym.cmp(">=", two, x)), 1)))
# x * x >= 0 is false (wraps); never proved (nonlinear)
print(show(sym.prove(sym.holds(sym.c_true(), sym.cmp(">=", sym.PMul(x, x), sym.lift(0))), 1)))
# abs(x) >= 0 holds for every int (abs(-INT_MAX) = INT_MAX)
print(show(sym.prove(sym.holds(sym.c_true(), sym.cmp(">=", sym.pabs(x), sym.lift(0))), 1)))
# relu(x) - relu(-x) == x for every int; relu(x) + relu(-x) == abs(x)
print(show(sym.prove(sym.holds(sym.c_true(), sym.c_exact(sym.PSub(sym.prelu(x), sym.prelu(sym.PNeg(x))), x)), 1)))
print(show(sym.prove(sym.holds(sym.c_true(), sym.c_exact(sym.PAdd(sym.prelu(x), sym.prelu(sym.PNeg(x))), sym.pabs(x))), 1)))
# Near: |max(x, 0) - x| <= 0 is false for x < 0
print(show(sym.prove(sym.holds(sym.c_true(), sym.c_near(sym.prelu(x), x, 0)), 1)))
# Near with k: |x - (x + 1)| <= 1 for x < INT_MAX
print(show(sym.prove(sym.holds(sym.cmp("<", x, sym.lift(INT_MAX)), sym.c_near(x, sym.PAdd(x, one), 1)), 1)))
print(show(sym.prove(sym.holds(sym.c_true(), sym.c_near(x, sym.PAdd(x, one), 1)), 1)))
# a branch the prover can't express: open, and the claim's evaluation still works
print(show(sym.prove(sym.holds(sym.c_true(), sym.c_exact(sym.PBad("why not"), x)), 1)))
"""


def test_piecewise_claims():
    """sym.Holds: relu / max / abs / if split into cases; false claims (most of them false only because of
    wrap-around) are refuted, never proved."""
    i = "6078832729528464400"
    assert run(PIECEWISE) == (
        f"refuted at [{i}]\nproved\nrefuted at [{i}]\nproved\nrefuted at [{i}]\nproved\nproved\nproved\n"
        f"refuted at [-1]\nproved\nrefuted at [{i}]\nopen: why not\n"), run(PIECEWISE)
    checks(PIECEWISE)


TWINS = """
fn relu(x) {
    if x > 0 { return x }
    return 0
}
fn clamp3(x: int) -> int {
    if x > 3 { return 3 } else {
        if x < -3 { return -3 }
    }
    return x
}
fn layer(w: list[int], x: int) -> int {
    let s = 0
    for i in 0..2 {
        s = s + w[2 * i] * relu(w[2 * i + 1] * x)
    }
    return s
}
fn down(n, x) {
    if n == 0 { return x }
    return down(n - 1, x)
}
learn ab {
    knob w[4]: trit
    must Exact(abs(x)) on layer(w, x) forall x in -3..4
    minimize abs(w[0]) + abs(w[1]) + abs(w[2]) + abs(w[3])
}
print(ab.valid, ab.proved, w, ab.proofs)
learn cl {
    knob c in -5..6
    must Within(-3, 3) on clamp3(x) + c forall x in [0]
    minimize -c
}
print(cl.proved, c, cl.proofs)
learn bnd {
    knob b in -5..6
    must Sign('+') on x + b forall x in [0, 5] requires 0 <= x & x <= 1000
    minimize b
}
print(bnd.proved, b, bnd.added, bnd.proofs)
learn rec {
    knob r in 0..3
    must Exact(x) on down(2, x) + r forall x in [1]
}
print(rec.proved, r, rec.proofs)
learn sum3 {
    knob s in -3..4
    must Exact(max(a, max(b, c3))) on max(max(a, b), c3) + s forall (a, b, c3) in [(1, 2, 3)]
}
print(sum3.proved, s, sum3.proofs)
fn inside() {
    learn nested {
        knob n in 0..3
        must Exact(x) on relu(x) + relu(-x) * n - relu(-x) forall x in [1, -1]
    }
    print(nested.proved, nested.proofs)
}
inside()
"""


def test_learn_proofs_through_code():
    """forall clauses through calls, relu written with if, clamps, loops over static ranges, bounds (requires),
    several variables; recursion and learn blocks inside functions stay open."""
    assert run(TWINS) == (
        'true true [1, -1, 1, 1] ["proved: no input reaches any of the 6 cases where it fails"]\n'
        'true 0 ["proved: no input reaches any of the 4 cases where it fails"]\n'
        'true 1 0 ["proved: no input reaches any of the 2 cases where it fails"]\n'
        'unknown 0 ["open: down is recursive (holds on the cases and at sym.probe_points())"]\n'
        'true 0 ["proved: no input reaches any of the 24 cases where it fails"]\n'
        'unknown ["open: outside what sym can prove (holds on the cases and at sym.probe_points())"]\n'
    ), run(TWINS)
    checks(TWINS)


MAX_NET = """
fn unit(w: list[int], u: int, a: int, b: int) -> int {
    let o = u * 6
    let l = w[o] + w[o + 1] * a + w[o + 2] * b
    let g = w[o + 3] + w[o + 4] * a + w[o + 5] * b
    return l * max(g, 0)
}
fn net(w: list[int], a: int, b: int) -> int { return unit(w, 0, a, b) + unit(w, 1, a, b) }
let K = 1000000000000000000
learn bounded {
    knob w[12]: trit from [0, 1, 0, 1, 0, 0, 1, 0, 0, 0, -1, 1]
    frozen dummy = 0
    must Exact(max(a, b)) on net(w, a, b) forall (a, b) in [(0, 0), (1, 2)] requires -K <= a & a <= K & -K <= b & b <= K
}
print(bounded.proved, bounded.proofs)
learn wrong {
    knob v[12]: trit from [0, 1, 0, 1, 0, 0, 1, 0, 0, 0, -1, 1]
    must Exact(min(a, b)) on net(v, a, b) + dummy * 0 forall (a, b) in [(0, 0)] requires -K <= a & a <= K & -K <= b & b <= K
    rounds 0
}
print(wrong.proved, wrong.proofs)
"""


def test_learned_max_net():
    """The 2-unit ReGLU max net a * relu(1) + relu(b - a) (docs/wire_proofs.md): exact max for |a|, |b| <= 10^18,
    proved through the calls; the same net claimed to be min is refuted with a counterexample that meets the
    bounds."""
    out = run(MAX_NET)
    assert out.startswith('true ["proved: no input reaches any of the 2 cases where it fails"]\nfalse ["refuted at a = '), out
    checks(MAX_NET)


def test_sign_of_a_static_trit_wraps():
    """Sign(t) with a trit variable t (lifted with int()); max(x, 0) + 1 wraps at x = INT_MAX, and with c = 0 the
    sign at x = 0 is '0': no c works for every int."""
    src = """
let t = '+'
learn q {
    knob c in 0..3
    must Sign(t) on max(x, 0) + c forall x in [0]
    minimize c
}
print(q.proved, c, q.proofs)
"""
    assert run(src) == ('false 0 ["refuted at x = 0 (counterexamples added to the cases: '
                        'x = 6078832729528464400)"]\n')
    checks(src)


def test_twins_of_redefined_builtins():
    src = """
fn max(a, b) { return a }
learn sh {
    knob t in 0..2
    must Exact(x) on max(x, t) forall x in [0, 1]
}
print(sh.proved, sh.proofs)
"""
    assert run(src) == 'unknown ["open: max is redefined in this file (holds on the cases and at sym.probe_points())"]\n'


BLOCKS = """
# a lock: 0 only when all three trits are 1 together; every partial step looks worse
fn lock(w: list[int]) -> int {
    if w[0] == 1 & w[1] == 1 & w[2] == 1 { return 0 }
    return 10 + abs(w[0]) + abs(w[1]) + abs(w[2])
}
learn s1 {
    knob w[3]: trit
    must Exact(0) on lock(w)
}
print(s1.valid, w, s1.evals)
learn s2 by blocks {
    knob v[3]: trit
    must Exact(0) on lock(v)
    block 3
}
print(s2.valid, v, s2.evals)
learn s3 by blocks {
    knob u[6]: trit
    must Exact(0) on lock(u) + lock(u[3..6])
    block 3
    beam 2
}
print(s3.valid, u, s3.evals)
"""


def test_learn_by_blocks():
    """by blocks re-solves blocks of knobs jointly (adapt.learn_beam): a 3-trit lock the search can't open."""
    assert run(BLOCKS) == "false [0, 0, 0] 19\ntrue [1, 1, 1] 46\ntrue [1, 1, 1, 1, 1, 1] 250\n"
    checks(BLOCKS)


KNOB_ERRORS = [
    ("b = 3", "'b' is a frozen knob of learn q: it must stay the same"),
    ("a = 3", "'a' is a knob of learn q: only learning changes it"),
    ("w[0] = 1", "'w' is a knob vector of learn q: only learning changes it"),
    ("push(w, 1)", "'w' is a knob vector of learn q"),
    ("fn g() {\n    b = 2\n}", "'b' is a frozen knob of learn q"),
    ("if true {\n    a = 1\n}", "'a' is a knob of learn q"),
]


@pytest.mark.parametrize("stmt,msg", KNOB_ERRORS)
def test_knobs_are_read_only(stmt, msg):
    src = f"learn q {{\n    knob a in 0..3\n    knob w[2]: trit\n    frozen b = 1\n    minimize a + w[0]\n}}\n{stmt}\n"
    fails(src, msg)


SHADOW = """
learn q {
    knob a in 0..3
    minimize a
}
fn f(a) {
    a = a + 1
    return a
}
let a = 5
a = a + 1
print(f(1), a)
"""


def test_knob_names_can_be_declared_again():
    assert run(SHADOW) == "2 6\n"
    checks(SHADOW)


@pytest.mark.parametrize("src,msg", [
    ("learn q {\n    minimize 1\n}", "learn q: declare at least one knob"),
    ("learn q {\n    knob a in 0..3\n}", "learn q: say what to learn"),
    ("learn q {\n    knob a\n    minimize a\n}", "knob a: give its range"),
    ("learn q {\n    knob a in 0..3\n    knob a in 0..3\n    minimize a\n}", "knob 'a' declared twice"),
    ("learn q {\n    knob a in 0..3\n    must Exact(1) a\n}", "must: expected `must SPEC on EXPR`"),
    ("learn q by magic {\n    knob a in 0..3\n    minimize a\n}", "unknown method 'magic' (by search, by explore, by gradient, by anneal or by blocks)"),
    ("learn q {\n    knob a in 0..3\n    minimize a\n    temperature 3\n}", "rounds, tries, seed, temp, block or beam, got 'temperature'"),
    ("learn q {\n    knob a in 0..3\n    minimize a forall x in [1]\n}", "minimize: use `for x in ...`"),
    ("learn q {\n    knob a in 0..3\n    must Exact(x) on a forall (x) in [1]\n}", "forall (a, b, ...): two or more"),
    ("learn q {\n    knob a in 0..3\n    must Exact(x) on a forall (x, y) in 0..3\n}", "give a list of tuples"),
    ("learn q {\n    knob w[2]: trit from [1]\n    minimize w[0]\n}", "knob w[2] from a list of another length"),
    ("learn q by gradient {\n    knob a in 0..9\n    must Exact(a) on 4\n}", "the spec of a must line can't depend"),
    ("learn q by gradient {\n    knob a in 0..9\n    must Ascending on [a, 1]\n}", "Ascending is a spec on lists"),
    ("let s = auto parallel sum i in 0..3 { i }", "auto parallel reductions choose between the CPU cores and the GPU"),
])
def test_learn_errors(src, msg):
    with pytest.raises(TernError) as e:
        run(src)
    assert msg in e.value.msg, e.value.msg


GRADIENT = """
let rows = [([1, 0, 1, 0], 19), ([1, 1, 1, 1], 21), ([-1, 0, -1, 1], -14), ([-1, -1, -1, 0], -16), ([0, -1, 0, 1], 8), ([-1, 1, -1, -1], -27), ([1, -1, 0, 0], 10), ([-1, 0, -1, -1], -24)]
learn g by gradient {
    knob w[4] in -20..21
    must Exact(r.1) on w[0] * r.0[0] + w[1] * r.0[1] + w[2] * r.0[2] + w[3] * r.0[3] for r in rows
}
print(g.valid, w, g.evals < 500)
learn m by gradient {
    knob a in -20..21
    knob b in -20..21
    minimize abs(a - 7) + max(b, 3) - min(a, 0) + (a - b) * (a - b)
}
print(m.score, m.evals < 200)
"""


ANNEAL = """
fn moat(v) {
    let d = 0
    for x in v {
        d = d + abs(x - 1)
    }
    if d >= 1 & d <= 4 { return d + 3 }
    return d
}
learn s {
    knob t[6]: trit
    must Exact(0) on moat(t)
}
print(s.valid, s.miss, t)
learn a by anneal {
    knob u[6]: trit
    must Exact(0) on moat(u)
    seed 2
}
print(a.valid, u)
learn h by anneal {
    knob v[6]: trit
    must Exact(0) on moat(v)
    seed 2
    temp 3
    tries 4
}
print(h.valid, v, h.evals < a.evals)
"""


def test_learn_by_anneal():
    # moat: the valid program (all 1) is behind a ridge the coordinate search can't cross (it stalls at miss 5)
    assert run(ANNEAL) == ("false 5 [1, 0, 0, 0, 0, 0]\ntrue [1, 1, 1, 1, 1, 1]\n"
                           "true [1, 1, 1, 1, 1, 1] true\n")
    checks(ANNEAL)
    assert run(ANNEAL) == run(ANNEAL)   # deterministic: an internal seeded PRNG


def test_learn_by_gradient():
    # the plateau objective has its minimum 7 along a = b in 3..7
    assert run(GRADIENT) == "true [7, -3, 12, 5] true\n7 true\n"
    checks(GRADIENT)


THROUGH = """
fn dot(w, f) {
    let s = 0
    for i in 0..len(w) {
        s = s + w[i] * f[i]
    }
    return s
}
fn clip(x) {
    if x > 50 { return 50 }
    if x < -50 { return -50 }
    return x
}
let rows = [([1, 0, 1, 0], 19), ([1, 1, 1, 1], 21), ([-1, 0, -1, 1], -14), ([-1, -1, -1, 0], -16), ([0, -1, 0, 1], 8), ([-1, 1, -1, -1], -27), ([1, -1, 0, 0], 10), ([-1, 0, -1, -1], -24)]
learn fitd by gradient {
    knob w[4] in -20..21
    must Exact(r.1) on clip(dot(w, r.0)) for r in rows
}
print(fitd.valid, w, fitd.evals < 500)
fn bump(x) {
    if x > 3 { return x * x }
    return 3 * x
}
learn m by gradient {
    knob a in -30..31
    knob v[2] in 0..5
    must Exact(64) on bump(a) + v[v[0] % 2] * 0
}
print(m.valid, a)
"""


def test_gradient_through_calls():
    # dot / clip / bump are ordinary functions (loops, branches): differentiated by central differences
    assert run(THROUGH) == "true [7, -3, 12, 5] true\ntrue 8\n", run(THROUGH)
    checks(THROUGH)


def test_descend_direct():
    src = """
import adapt
let k = adapt.knobs()
let a = adapt.knob(k, "a", 0, -50, 50)
let b = adapt.knob(k, "b", 0, -50, 50)
fn miss(v) { return abs(v[a] + v[b] - 30) + abs(v[a] - v[b] - 4) }
fn score(v) { return 0 }
fn grad(v) {
    let s1 = int(sign(v[a] + v[b] - 30))
    let s2 = int(sign(v[a] - v[b] - 4))
    return ([s1 + s2, s1 - s2], [0, 0])
}
let r = adapt.descend(k, miss, score, grad, 100)
print(r.miss, adapt.show(k), adapt.slope(adapt.Within(0, 3), 5), adapt.slope(adapt.Sign('+'), -2), adapt.slope(adapt.Exact(4), 4))
"""
    assert run(src) == "0 a=17 b=13 1 -1 0\n"
    checks(src)


# ---------------------------------------------------------------- sym

SYM = """
import sym
let x = sym.V(0)
let y = sym.V(1)
let e = sym.Add(sym.Mul(x, sym.C(3)), sym.C(2))
print(sym.show(e), sym.show_poly(sym.nf(e)), sym.eval(e, [5]), sym.compile(e)([-1]), sym.cost(e), sym.size(e))
print(sym.show(sym.Neg(sym.Sub(x, y))), sym.show(sym.Shl(sym.Add(x, sym.C(1)), 2)), sym.show(sym.Mul(sym.C(-2), x)))
print(sym.show_poly(sym.nf(sym.Mul(sym.Add(x, y), sym.Sub(x, y)))), sym.show_poly(sym.nf(sym.Sub(x, x))))
print(sym.equiv(sym.Shl(x, 1), sym.Add(sym.Add(x, x), x)), sym.equiv(x, y))
print(sym.equiv(sym.Mul(sym.C(INT_MAX), sym.C(3)), sym.C(INT_MAX * 3)))
print(sym.prove(sym.Equal(sym.Mul(x, y), sym.Mul(y, x)), 2))
print(sym.prove(sym.Close(sym.Add(x, sym.C(2)), x, 1), 1), sym.prove(sym.Between(x, sym.C(0), sym.C(5)), 1))
print(sym.prove(sym.SignIs(sym.Add(sym.Mul(x, x), sym.C(1)), '+'), 1))
print(sym.verdict(sym.Proved("")), sym.verdict(sym.Refuted([1])), sym.verdict(sym.Unproved("")))
print(sym.show(sym.diff(sym.Mul(sym.Mul(x, x), y), 0)), sym.show(sym.diff(sym.Shl(sym.Mul(x, y), 1), 1)))
print(sym.parse_expr(str(sym.Shl(sym.Neg(sym.C(-3)), 2))), sym.parse_expr("Mul(V(0)"), sym.parse_expr("Add(V(0), C(1)) x"))
print(sym.show(sym.fold(sym.Add(sym.Mul(sym.C(2), sym.C(3)), x))), sym.show(sym.simplify(sym.Sub(sym.Add(x, y), y))))
"""

SYM_OUT = """x * 3 + 2 3x + 2 17 -1 5 2
-(x - y) (x + 1) << 2 -2 * x
x^2 - y^2 0
true false
true
Proved("x * y - (y * x) normalizes to 0")
Refuted([0]) Refuted([-1])
Refuted([6078832729528464400])
true false unknown
2 * x * y 3 * x
Ok(Shl(Neg(C(-3)), 2)) Err("expected ',' at byte 8 in Mul(V(0)") Err("unexpected text at byte 16: Add(V(0), C(1)) x")
6 + x x
"""


def test_sym():
    assert run(SYM) == SYM_OUT, run(SYM)
    checks(SYM)


RULES = """
import sym
let x = sym.V(0)
let y = sym.V(1)
let db = sym.default_rules()
let n0 = len(db.rules)
let o = sym.optimize(db, sym.Add(sym.Mul(sym.Add(x, sym.C(0)), sym.C(9)), sym.Neg(sym.Neg(y))))
print(sym.show(o.expr), o.before, o.after, o.applied, sym.verdict(o.proof))
print(sym.add_rule(db, "bad", sym.Mul(x, sym.C(2)), sym.Shl(x, 1)))
print(sym.add_rule(db, "free", sym.Mul(x, sym.C(0)), sym.Sub(y, y)))
print(sym.add_rule(db, "mul1", x, x), len(db.rejected), len(db.rules) == n0)
let found = sym.discover(db, 1, [0, 1, -1, 3], 1)
print(found > 0, len(db.rules) == n0 + found)
let path = PATH
sym.save_rules(db, path)
let db2 = sym.rules_new()
print(sym.load_rules(db2, path) == Ok(len(db.rules)), len(db2.rejected))
write_file(path, "ok|Add(V(0), C(0))|V(0)\\nwrong|Mul(V(0), C(2))|Shl(V(0), 1)\\n")
let db3 = sym.rules_new()
print(sym.load_rules(db3, path), db3.rejected)
write_file(path, "broken line\\n")
print(sym.load_rules(sym.rules_new(), path))
"""


def test_rule_database(tmp_path):
    src = RULES.replace("PATH", repr(str(tmp_path / "rules.txt")).replace("'", '"'))
    assert run(src) == (
        '(x << 2) + y 8 2 ["add0", "mul9-shl", "negneg"] true\n'
        'Err("rule bad: x * 2 != x << 1 at x = 1")\n'
        'Err("rule free: y on the right is not bound on the left")\n'
        'Err("rule mul1: name already used") 2 true\n'
        'true true\n'
        'true 0\n'
        'Ok(1) ["rule wrong: x * 2 != x << 1 at x = 1"]\n'
        'Err("bad rule line: broken line")\n'
    ), run(src)
    checks(src)


# ---------------------------------------------------------------- auto parallel for

AUTO = """
import backend
fn sq(i) { return i * i }
let total = 0
for _ in 0..7 {
    let n = 30
    let a = ints_zeros(n)
    auto parallel for i in 0..n {
        a[i] = sq(i)
    }
    let b = ints_zeros(n)
    auto gpu parallel for i in 0..n {
        b[i] = i + 1
    }
    total = total + a[29] + b[29]
}
print(total, backend.size_class(1), backend.size_class(3), backend.size_class(26), backend.size_class(27))
print(len(split(backend.report(), "\\n")))
print(backend.choice("8:5", 30, 2) != "measuring", backend.choice("1:1", 5, 2))
"""


def test_auto_parallel_for():
    assert run(AUTO) == "6097\t0 1 2 3\n2\ntrue measuring\n".replace("\t", " "), run(AUTO)
    checks(AUTO)
    forced = run(AUTO.replace('print(backend.choice("8:5", 30, 2) != "measuring", backend.choice("1:1", 5, 2))',
                              "print(backend.report())"), env={"TERN_BACKEND": "cpu"})
    assert "(TERN_BACKEND)" in forced and "seq" not in forced.split("\n", 2)[2], forced


AUTO_REDUCE = """
let xs = [3, 1, 4, 1, 5, 9, 2, 6]
let out = []
for _ in 0..5 {
    let s = auto gpu parallel sum i in 0..len(xs) { xs[i] * xs[i] }
    let m = 0
    m = auto gpu parallel max i in 0..len(xs) { xs[i] }
    let ok = auto gpu parallel all i in 0..len(xs) { xs[i] > 0 }
    push(out, format("{} {} {}", s, m, ok))
}
print(join(out, ","))
"""


def test_auto_reductions():
    assert run(AUTO_REDUCE) == ",".join(["173 9 true"] * 5) + "\n"
    checks(AUTO_REDUCE)


def test_auto_body_rules():
    with pytest.raises(TernError) as e:
        run("let a = ints_zeros(3)\nlet s = 0\nauto parallel for i in 0..3 {\n    s = s + i\n}\n")
    assert "parallel" in e.value.msg or "assign" in e.value.msg, e.value.msg


# ---------------------------------------------------------------- the demos

def test_learn_demo():
    path = ROOT / "examples" / "learn_demo.tern"
    src = path.read_text()
    out = run(src).splitlines()
    assert out[0] == "1. a = 2, b = 4: valid true, proved true (counterexamples added: 1)"
    assert out[3].startswith("2. by gradient: w = [7, -3, 12, 5], valid true,"), out[3]
    assert out[5].startswith("3. (x * 1 + 0) * 3 + 2  =>  (x << 1) + 2"), out[5]
    assert "Err(\"rule bogus" in out[7] and "rejected 0" in out[9], out
    assert out[-2].startswith("4. collatz steps of 27, five times: 555"), out[-2]
    assert out[-1].startswith("5. sum_to(100) = 4950"), out[-1]
    checks(src, str(path))


@native
@pytest.mark.parametrize("name", ["BASIC", "PROOFS", "SYM", "GRADIENT", "ANNEAL"])
def test_compiled_matches(name, tmp_path):
    src = globals()[name]
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300, env=dict(os.environ))
    assert r.returncode == 0, r.stderr
    assert r.stdout == run(src)


@native
def test_compiled_auto(tmp_path):
    exe = tmp_path / "prog"
    build(AUTO, exe)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300, env=dict(os.environ))
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines()[0] == run(AUTO).splitlines()[0]
