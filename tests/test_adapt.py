"""The adapt std module (tern/std/adapt.tern, LANGUAGE.md §34, docs/adapt.md): specs and their misses, knobs
(free / frozen), the learner (validity before the objective, frozen knobs untouched, determinism), explore(), anneal(),
examples/adapt_demo.tern; the compiler's checker on every program, compiled vs interpreted where the native
compiler runs."""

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


def run(src):
    out = []
    Interpreter(out=out.append).run(src)
    return "".join(line + "\n" for line in out)


def checks(src, path=None):
    errs = [d for d in check_source(src, path) if d.severity == "error"]
    assert not errs, errs


SPECS = """
import adapt
print(adapt.miss(adapt.Exact(-3), 4), adapt.miss(adapt.OneOf([]), 0) == INT_MAX, adapt.miss(adapt.OneOf([-5, 2, 8]), 6))
print(adapt.miss(adapt.Within(-2, 2), 5), adapt.miss(adapt.Within(-2, 2), -7), adapt.miss(adapt.Within(-2, 2), 1))
print(adapt.miss(adapt.Near(0, 3), -5), adapt.miss(adapt.Sign('0'), -4), adapt.miss(adapt.Sign('+'), -4), adapt.miss(adapt.Sign('+'), 0))
print(adapt.misses([adapt.Exact(1), adapt.Exact(2)], [1, 5]), adapt.misses([adapt.Exact(1)], [1, 1]))
print(adapt.seq_miss(adapt.Equal([1, 2, 3]), [1, 0, 3, 4]), adapt.seq_miss(adapt.Unordered([1, 1, 2]), [1, 2, 2]))
print(adapt.seq_miss(adapt.Descending, [3, 3, 1, 2]), adapt.seq_miss(adapt.Each(adapt.Within(0, 1)), [0, 3, -1]))
print(adapt.seq_miss(adapt.Length(adapt.Exact(2)), [7]), adapt.seq_holds(adapt.Unordered([]), []))
"""


def test_specs():
    assert run(SPECS) == "7 true 2\n3 5 0\n2 4 5 1\n3 1000\n2 2\n1 3\n1 true\n"
    checks(SPECS)


KNOBS = """
import adapt
let k = adapt.knobs()
let a = adapt.knob(k, "a", 2, 0, 4)
let t = adapt.trit_knob(k, "t")
let f = adapt.fixed(k, "f", 7)
print(adapt.show(k), adapt.n_free(k), adapt.index(k, "t"), adapt.value(k, "f"))
adapt.freeze(k, a)
adapt.thaw(k, f, 0, 9)
print(adapt.show(k), adapt.n_free(k))
adapt.freeze_all(k)
print(adapt.n_free(k))
"""


def test_knobs():
    assert run(KNOBS) == "a=2 t=0 f=7* 2 1 7\na=2* t=0 f=7 2\n0\n"
    checks(KNOBS)


@pytest.mark.parametrize("src,msg", [
    ('import adapt\nadapt.knob(adapt.knobs(), "a", 5, 0, 3)', "knob a: initial value 5 outside 0..3"),
    ('import adapt\nadapt.knob(adapt.knobs(), "a", 0, 1, 0)', "knob a: empty range 1..0"),
    ('import adapt\nadapt.index(adapt.knobs(), "z")', "no knob called z"),
    ('import adapt\nlet k = adapt.knobs()\nadapt.thaw(k, adapt.fixed(k, "f", 7), 0, 3)', "thaw f: value 7 outside 0..3"),
])
def test_knob_errors(src, msg):
    with pytest.raises(TernError) as e:
        run(src)
    assert msg in e.value.msg


# Validity first: the objective (prefer a = 9) pulls away from the only valid value; frozen knobs never move.
LEARN = """
import adapt
let k = adapt.knobs()
let a = adapt.knob(k, "a", 0, -9, 9)
let c = adapt.fixed(k, "c", 4)
let z = adapt.knob(k, "z", 0, -100, 100)
fn miss(v) { return adapt.miss(adapt.Exact(-12), v[a] * v[c]) + adapt.miss(adapt.Within(37, 40), v[z]) }
fn far(v) { return 9 - v[a] + abs(v[z] - 50) }
let r = adapt.learn(k, miss, far, 50)
print(r.miss, r.score, adapt.show(k), r.vals[c])
let again = adapt.knobs()
adapt.knob(again, "a", 0, -9, 9)
adapt.fixed(again, "c", 4)
adapt.knob(again, "z", 0, -100, 100)
let r2 = adapt.learn(again, miss, far, 50)
print(r2.evals == r.evals, adapt.show(again) == adapt.show(k))
let w = adapt.weighted([miss, far], [2, -1])
print(w([1, 4, 38]), adapt.no_objective([0]))
"""


def test_learn():
    assert run(LEARN) == "0 22 a=-3 c=4* z=40 4\ntrue true\n12 0\n"
    checks(LEARN)


def test_demo():
    path = ROOT / "examples" / "adapt_demo.tern"
    src = path.read_text()
    out = run(src)
    assert out == (
        "exact 3x+2      : valid true, price 3: tri inc inc\n"
        "3x+2 within 1   : valid true, price 2: tri inc\n"
        "sign of 3x+2    : valid true, price 2: dbl inc\n"
        "exact, s0 = neg : valid true, price 5: neg neg tri inc inc\n"
        "s0=4* s1=4 s2=5 s3=1 s4=1\n"
        "exact, inc costs 3: valid true, price 5: inc tri dec\n"
        "sorting network: valid true, 5 comparators: 0<1 2<3 0<2 1<3 1<2\n"
        "[-1, 2, 3, 7] [-5, 0, 9, 9]\n"
    ), out
    checks(src, str(path))


# Six trit knobs whose valid program (all 1) sits behind a ridge: from d = 5 (the sum of |t - 1|) every program
# 1..4 changes away is worse, so coordinate search (pairs included) stalls at miss 5; annealing crosses it.
ANNEAL = """
import adapt
fn moat(v) {
    let d = 0
    for x in v {
        d = d + abs(x - 1)
    }
    if d >= 1 & d <= 4 { return d + 3 }
    return d
}
fn mk() {
    let k = adapt.knobs()
    for i in 0..6 {
        adapt.trit_knob(k, format("t{}", i))
    }
    return k
}
let k1 = mk()
let s = adapt.learn(k1, moat, adapt.no_objective, 30)
print(s.miss, adapt.show(k1))
let k2 = mk()
let a = adapt.anneal(k2, moat, adapt.no_objective, 30, 8, 0, 1)
print(a.miss, adapt.show(k2))
let k3 = mk()
let b = adapt.anneal(k3, moat, adapt.no_objective, 30, 8, 0, 1)
print(b.evals == a.evals, adapt.show(k3) == adapt.show(k2))
print(adapt.exp_neg_q30(0), adapt.exp_neg_q30(65536), adapt.exp_neg_q30(30 * 65536))
"""


def test_anneal():
    assert run(ANNEAL) == ("5 t0=1 t1=0 t2=0 t3=0 t4=0 t5=0\n0 t0=1 t1=1 t2=1 t3=1 t4=1 t5=1\ntrue true\n"
                           "1073741824 395006977 0\n")
    checks(ANNEAL)


@native
@pytest.mark.parametrize("name", ["SPECS", "KNOBS", "LEARN", "ANNEAL"])
def test_compiled_matches(name, tmp_path):
    src = globals()[name]
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120, env=dict(os.environ))
    assert r.returncode == 0, r.stderr
    assert r.stdout == run(src)
