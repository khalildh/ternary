"""`theorem` statements and loop `invariant`s (tern/prove.py) and the compiler's rewrite pass over the proved rule
database (tern/rules.py): proofs, counterexamples, what the prover rejects, run-time invariants, the rewrites
(only pure int expressions, every instance of a generic function int, effects kept), rejected rules, the shipped
database = sym's (LANGUAGE.md §34, docs/adapt.md)."""

import os
import platform
import shutil
import subprocess
from pathlib import Path

import pytest

from tern import compiler as C
from tern import parser as P
from tern import rules as R
from tern.check import check_source
from tern.interp import Interpreter
from tern.prove import Poly, inverse
from tern.runtime import INT_MAX, TernError, wrap

ROOT = Path(__file__).resolve().parent.parent
native = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)


def run(src):
    out = []
    Interpreter(out=out.append).run(src)
    return "".join(line + "\n" for line in out)


def checks(src):
    errs = [d for d in check_source(src) if d.severity == "error"]
    assert not errs, errs


def fails(src, msg):
    with pytest.raises(TernError) as e:
        run(src)
    assert msg in e.value.msg, e.value.msg
    errs = [d for d in check_source(src) if d.severity == "error"]
    assert errs and msg in errs[0].message, errs


# ---------------------------------------------------------------- polynomials

def test_poly_ring():
    x, y = Poly.var("x"), Poly.var("y")
    assert ((x + y) * (x - y) - (x * x - y * y)).is_zero()
    assert (x.scale(3**40)).is_zero()  # 3^40 x wraps to 0
    assert wrap(2 * inverse(2)) == 1 and wrap(5 * inverse(5)) == 1
    assert str(x.scale(inverse(2)) + Poly.const(1)) == "(1/2)x + 1"
    assert Poly.const(INT_MAX + 1).constant() == -INT_MAX


# ---------------------------------------------------------------- theorems

FUNCS = """
fn sum_to(n) {
    let s = 0
    for i in 0..n {
        invariant 2 * s == i * i - i
        s = s + i
    }
    return s
}
fn cubes(n) {
    let s = 0
    let t = 0
    for i in 0..n {
        invariant 2 * t == i * i - i
        invariant s == t * t
        s = s + i * i * i
        t = t + i
    }
    return s
}
fn absdiff(a, b) {
    if a >= b {
        return a - b
    }
    return b - a
}
fn poly(x) {
    let y = x + 1
    y = y * y
    return y - 1
}
fn shifted(x) { return (x << 2) - x * 9 }
"""

PROVED = FUNCS + """
theorem gauss(n) {
    requires n >= 0
    ensures 2 * sum_to(n) == n * n - n
}
theorem nicomachus(n) {
    requires n >= 0
    ensures 4 * cubes(n) == (n * n - n) * (n * n - n)
}
theorem symmetric(a, b) {
    ensures absdiff(a, b) == absdiff(b, a)
}
theorem algebra(x) {
    ensures poly(x) == x * x + 2 * x
    ensures shifted(x) == 0
}
print(sum_to(100), cubes(10), absdiff(3, 10), poly(4))
"""


def test_theorems_proved():
    assert run(PROVED) == "4950 2025 7 24\n"
    checks(PROVED)


@pytest.mark.parametrize("theorem,msg", [
    ("theorem wrong(n) {\n    requires n >= 0\n    ensures 2 * sum_to(n) == n * n + n\n}",
     "theorem wrong is false: at n = 1: 2 * sum_to(n) is 0, n * n + n is 2"),
    ("theorem noreq(n) {\n    ensures 2 * sum_to(n) == n * n - n\n}", "theorem noreq is false: at n = -1"),
    ("theorem asym(a, b) {\n    ensures absdiff(a, b) == a - b\n}", "theorem asym is false: at a = 0, b = 1"),
    ("theorem div(x) {\n    ensures x / 1 == x\n}", "theorem div: can't prove it: operator / is outside the prover"),
    ("fn loop(n) {\n    let s = 0\n    for i in 0..n {\n        s = s + i\n    }\n    return s\n}\n"
     "theorem noinv(n) {\n    requires n >= 0\n    ensures loop(n) == loop(n)\n}",
     "the loop assigns s: give each an invariant"),
    ("fn w(n) {\n    let s = 0\n    while s < n {\n        s = s + 1\n    }\n    return s\n}\n"
     "theorem wh(n) {\n    ensures w(n) == w(n)\n}", "`while` is outside the prover"),
    ("fn r(n) {\n    if n > 0 {\n        return r(n - 1)\n    }\n    return 0\n}\n"
     "theorem rec(n) {\n    ensures r(n) == 0\n}", "r() is recursive"),
    ("fn bad(n) {\n    let s = 0\n    for i in 0..n {\n        invariant 2 * s == i * i\n        s = s + i\n    }\n"
     "    return s\n}\ntheorem badinv(n) {\n    ensures bad(n) == bad(n)\n}",
     "the body does not preserve the invariant for s: after an iteration s is (1/2)i^2 + i, the invariant at i + 1 "
     "gives (1/2)i^2 + i + 1/2"),
    ("fn entry(n) {\n    let s = 1\n    for i in 0..n {\n        invariant s == i\n        s = s + 1\n    }\n"
     "    return s\n}\ntheorem e(n) {\n    ensures entry(n) == entry(n)\n}", "does not hold on entry"),
    ("theorem t(x) {\n    requires x > 0\n}", "state what it proves"),
    ("theorem t(x) {\n    ensures x < 1\n}", "ensures takes an equation"),
    ("fn f() {\n    theorem t(x) {\n        ensures x == x\n    }\n}", "only allowed at the top level"),
])
def test_theorem_errors(theorem, msg):
    fails(FUNCS + theorem + "\n", msg)


def test_wrap_around_is_semantics():
    # x * x + 1 is not always positive (x * x wraps), and theorems are about tern's arithmetic
    src = "fn sq(x) { return x * x }\ntheorem t(x) {\n    ensures sq(x + 1) - sq(x) == 2 * x + 1\n}\nprint(sq(3))\n"
    assert run(src) == "9\n"
    fails("fn f(x) { return INT_MAX + x }\ntheorem t(x) {\n    requires x > 0\n    ensures f(x) - x == INT_MAX\n}\n"
          "theorem u(x) {\n    requires x > 0\n    ensures f(x) == f(x) + 1\n}\n", "theorem u is false")


def test_invariants_at_run_time():
    src = FUNCS + "print(sum_to(5))\n"
    assert run(src) == "10\n"
    bad = "fn f(n) {\n    let s = 0\n    for i in 0..n {\n        invariant s == i * 2\n        s = s + 1\n    }\n" \
          "    return s\n}\nprint(f(3))\n"
    with pytest.raises(TernError) as e:
        run(bad)
    assert "invariant s == i * 2 failed" in e.value.msg
    assert run("let invariant = 3\nprint(invariant)\n") == "3\n"  # still an ordinary name


# ---------------------------------------------------------------- the compiler's rule pass

REWRITES = """
fn f(a, b, c) {
    let x = a * b + a * c
    let y = x * 2 + -(-b)
    let z = g(a) * 0
    let w = float(a) * 2.0
    return x + y + (c - c) + z
}
fn g(n) {
    print("g called")
    return n
}
fn id(v) { return v * 1 }
fn fac(p, q, r) { return p * q + p * r }
print(f(3, 4, 5), id(7), fac(2, 3, 4), fac(0.5, 2.0, 4.0) == 3.0)
"""


def rewritten(src, rules=None):
    """(rewrites made, report, output before, output of the rewritten program): the compiler's pass applied to the
    AST the interpreter then runs."""
    before = run(src)
    cached = P.parse(src)
    orig = P.parse
    P.parse = lambda s, f=None: cached if s == src else orig(s, f)
    try:
        prog = C.load_program(src)
        ck = C.Checker()
        ck.program(prog)
        report = []
        n = R.apply(prog, ck, rules if rules is not None else R.load(R.DEFAULT)[0], report, R.instance_substs(prog, ck))
        after = run(src)
    finally:
        P.parse = orig
    return n, report, before, after, cached


def test_rule_pass():
    n, report, before, after, prog = rewritten(REWRITES)
    assert before == after == "g called\n85 7 14 true\n"
    assert n == 4, report
    text = "\n".join(report)
    assert "((a * b) + (a * c))  =>  (a * (b + c))" in text
    assert "((x * 2) + -(-(b)))  =>  ((x + x) + b)" in text
    assert "(v * 1)  =>  v" in text
    assert "g(" not in text and "(...) * 0" not in text  # g(a) * 0 keeps its call (its print)
    assert "(p * q)" not in text  # fac is also used on floats (not an int identity there): left alone
    f = next(s for s in prog.stmts if isinstance(s, P.Func) and s.name == "f")
    assert f.body.stmts[0].value.op == "*"  # a * (b + c): the AST really changed


def test_rule_database_is_checked(tmp_path):
    path = tmp_path / "my.rules"
    path.write_text("ok|Add(V(0), C(0))|V(0)\nwrong|Mul(V(0), C(2))|Shl(V(0), 1)\n"
                    "free|Mul(V(0), C(0))|Sub(V(1), V(1))\nbroken\n")
    rules, rejected = R.load(path)
    assert [r.name for r in rules] == ["ok"]
    assert any("rule wrong: not an identity" in r for r in rejected)
    assert any("rule free: the right side uses a variable" in r for r in rejected)
    assert any("bad rule line: broken" in r for r in rejected)
    n, report, before, after, _ = rewritten("fn f(a) { return a + 0 }\nprint(f(4))\n", rules)
    assert n == 1 and before == after == "4\n"


def test_shipped_database_is_syms(tmp_path):
    out = tmp_path / "d.rules"
    run(f'import sym\nsym.save_rules(sym.default_rules(), "{out}")\n')
    assert out.read_text() == R.DEFAULT.read_text()
    rules, rejected = R.load(R.DEFAULT)
    assert len(rules) == 22 and not rejected


def test_rule_pass_from_the_compiler(monkeypatch, capsys):
    monkeypatch.setenv("TERN_RULES", "default")
    monkeypatch.setenv("TERN_RULES_REPORT", "1")
    asm = C.compile_source(REWRITES)
    err = capsys.readouterr().err
    assert "rules: 4 expression(s) rewritten with 22 proved rule(s)" in err
    assert "_f_f" in asm or "_f_f_0" in asm
    monkeypatch.setenv("TERN_RULES", "/no/such/file")
    with pytest.raises(TernError) as e:
        C.compile_source(REWRITES)
    assert "TERN_RULES: can't read" in e.value.msg


@native
def test_rule_pass_compiled(tmp_path):
    exe = tmp_path / "prog"
    env = dict(os.environ, TERN_RULES="default")
    C.build(REWRITES, exe)  # without the pass
    plain = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120).stdout
    subprocess.run(["uv", "run", "python", "-c", f"from tern.compiler import build; build({REWRITES!r}, {str(exe)!r})"],
                   env=env, check=True, cwd=ROOT)
    assert subprocess.run([str(exe)], capture_output=True, text=True, timeout=120).stdout == plain == run(REWRITES)
