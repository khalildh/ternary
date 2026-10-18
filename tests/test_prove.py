"""`theorem` statements and loop `invariant`s (tern/prove.py) and the compiler's rewrite pass over the proved rule
database (tern/rules.py): proofs, counterexamples, what the prover rejects, run-time invariants, the rewrites
(only pure int expressions, every instance of a generic function int, effects kept), rejected rules, the shipped
database = sym's (LANGUAGE.md §34, docs/adapt.md)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tern import target
from tern import compiler as C
from tern import parser as P
from tern import rules as R
from tern.check import check_source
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

POLYS = """
import sym
import prove
let x = prove.var("x")
let y = prove.var("y")
let lhs = sym.poly_mul(sym.poly_add(x, y), sym.poly_sub(x, y))
print(sym.poly_is_zero(sym.poly_sub(lhs, sym.poly_sub(sym.poly_mul(x, x), sym.poly_mul(y, y)))))
print(sym.poly_is_zero(sym.poly_scale(sym.poly_scale(x, 1 << 20), 1 << 20)))   # 3^40 x wraps to 0
print(2 * prove.inverse(2), 5 * prove.inverse(5), -7 * prove.inverse(-7))
print(prove.show(sym.poly_add(sym.poly_scale(x, prove.inverse(2)), sym.poly_const(1))))
print(prove.show(sym.poly_sub(sym.poly_mul(y, y), sym.poly_scale(x, 3))), sym.poly_constant(sym.poly_const(INT_MAX + 1)))
"""


def test_poly_ring():
    # the prover's polynomials (sym.Poly over Z/3^40, tern/std/prove.tern): ring identities, wrapping, inverses
    assert run(POLYS) == "true\ntrue\n1 1 1\n(1/2)x + 1\ny^2 - 3x Some(-6078832729528464400)\n"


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


SHORT_CIRCUIT = """
fn clamp(x) {
    if x >= 0 && x <= 10 {
        return x
    }
    if x < 0 || x == 0 {
        return 0
    }
    return 10
}
fn count_up(n) {
    let i = 0
    while i < n {
        invariant 0 <= i && i <= n
        decreases n - i
        i = i + 1
    }
    return i
}
theorem clamp_low(x) {
    requires x < 0
    ensures clamp(x) == 0
}
theorem clamp_mid(x) {
    requires 0 <= x && x <= 10
    ensures clamp(x) == x
}
theorem clamp_high(x) {
    requires x > 10
    ensures clamp(x) == 10
}
theorem counts(n) {
    requires n >= 0
    ensures count_up(n) == n
}
print(clamp(-3), clamp(4), clamp(12), count_up(5))
"""


def test_short_circuit_conditions():
    # && / || in conditions, requires and invariants: proved like & / | (int comparisons are never unknown)
    assert run(SHORT_CIRCUIT) == "0 4 10 5\n"
    checks(SHORT_CIRCUIT)


MORE = """
fn sum_while(n) {
    let s = 0
    let i = 0
    while i < n {
        invariant 2 * s == i * i - i
        invariant 0 <= i & i <= n
        decreases n - i
        s = s + i
        i = i + 1
    }
    return s
}
fn tri(n) {
    if n <= 0 {
        return 0
    }
    return n + tri(n - 1)
}
fn power3(k) {
    if k == 0 {
        return 1
    }
    return 3 * power3(k - 1)
}
fn total(xs) {
    let s = 0
    for x in xs {
        s = s + x
    }
    return s
}
fn dot3(a, b, c) {
    let v = [a, b, c]
    let w = [2, -1, 3]
    let acc = 0
    for i in 0..len(v) {
        acc = acc + v[i] * w[i]
    }
    return acc
}
fn stack(a, b) {
    let l = []
    push(l, a)
    push(l, b)
    l[0] = l[0] + l[1]
    return l[0] * len(l)
}
theorem while_gauss(n) {
    requires n >= 0
    ensures 2 * sum_while(n) == n * n - n
}
theorem tri_formula(n) {
    requires n >= 0
    decreases n
    ensures 2 * tri(n) == n * n + n
}
theorem lists(a, b, c) {
    ensures total([a, b, c]) == a + b + c
    ensures dot3(a, b, c) == 2 * a - b + 3 * c
    ensures stack(a, b) == 2 * a + 2 * b
}
print(sum_while(10), tri(10), power3(4), total([1, 2, 3]), dot3(1, 1, 1), stack(1, 2))
"""


def test_while_recursion_lists():
    # while: by induction with an inequality invariant and a measure; tri: by induction on n (the theorem stands
    # for the recursive call); lists of known length: literals, len, indexing, push, a[i] = v, for x in list
    assert run(MORE) == "45 55 81 6 4 6\n"
    checks(MORE)


MORE_BASE = MORE[:MORE.index("theorem while_gauss")]


@pytest.mark.parametrize("theorem,msg", [
    ("theorem t1(n) {\n    requires n >= 0\n    decreases n\n    ensures 2 * tri(n) == n * n - n\n}",
     "theorem t1 is false: at n = 1: 2 * tri(n) is 2, n * n - n is 0"),
    ("theorem t2(n) {\n    requires n >= 0\n    ensures tri(n) == tri(n)\n}",
     "tri() is recursive: add `decreases EXPR` to theorem t2"),
    ("theorem t3(n) {\n    requires n >= 0\n    decreases 5 - n\n    ensures 2 * tri(n) == n * n + n\n}",
     "can't show the measure 5 - n is >= 0 and smaller at the recursive call tri(n - 1)"),
    ("theorem t3b(n) {\n    decreases n\n    ensures 2 * tri(n) == n * n + n\n}", "theorem t3b is false: at n = -2: 2 * tri(n) is 0, n * n + n is 2"),
    ("theorem t4(k) {\n    requires k >= 0\n    decreases k\n    ensures power3(k) == power3(k)\n}",
     "must determine power3(...) for the induction"),
    ("fn al(a) {\n    let l = [a]\n    let m = l\n    push(l, 1)\n    return len(m)\n}\n"
     "theorem t5(a) {\n    ensures al(a) == 2\n}", "'l' is shared with another variable or list (aliasing)"),
    ("fn w2(n) {\n    let i = 0\n    while i < n {\n        invariant 0 <= i\n        decreases n - i\n"
     "        i = i + 2\n    }\n    return i\n}\ntheorem t6(n) {\n    requires n >= 0\n    ensures w2(n) == n\n}",
     "theorem t6 is false: at n = 1: w2(n) is 2, n is 1"),
    ("fn w3(n) {\n    let i = 0\n    while i < n {\n        invariant i <= n\n        decreases n - i\n"
     "        i = i + 1\n    }\n    return i\n}\ntheorem t7(n) {\n    requires n >= 0\n    ensures w3(n) == n\n}",
     "can't show the measure n - i is >= 0 at the top of an iteration"),
    ("fn ix(a) {\n    let l = [a, a]\n    return l[a]\n}\ntheorem t8(a) {\n    ensures ix(a) == a\n}",
     "an index that is not a constant"),
])
def test_more_errors(theorem, msg):
    fails(MORE_BASE + theorem + "\n", msg)


@pytest.mark.parametrize("theorem,msg", [
    ("theorem wrong(n) {\n    requires n >= 0\n    ensures 2 * sum_to(n) == n * n + n\n}",
     "theorem wrong is false: at n = 1: 2 * sum_to(n) is 0, n * n + n is 2"),
    ("theorem noreq(n) {\n    ensures 2 * sum_to(n) == n * n - n\n}", "theorem noreq is false: at n = -1"),
    ("theorem asym(a, b) {\n    ensures absdiff(a, b) == a - b\n}", "theorem asym is false: at a = 0, b = 1"),
    ("theorem div(x) {\n    ensures x / 1 == x\n}", "theorem div: can't prove it: operator / is outside the prover"),
    ("fn loop(n) {\n    let s = 0\n    for i in 0..n {\n        s = s + i\n    }\n    return s\n}\n"
     "theorem noinv(n) {\n    requires n >= 0\n    ensures loop(n) == loop(n)\n}",
     "s: computed by a loop whose invariants don't determine it: add `invariant c * s == ...`"),
    ("fn w(n) {\n    let s = 0\n    while s < n {\n        s = s + 1\n    }\n    return s\n}\n"
     "theorem wh(n) {\n    ensures w(n) == w(n)\n}", "a while loop needs `decreases EXPR`"),
    ("fn r(n) {\n    if n > 0 {\n        return r(n - 1)\n    }\n    return 0\n}\n"
     "theorem rec(n) {\n    ensures r(n) == 0\n}", "r() is recursive: add `decreases EXPR` to theorem rec"),
    ("fn bad(n) {\n    let s = 0\n    for i in 0..n {\n        invariant 2 * s == i * i\n        s = s + i\n    }\n"
     "    return s\n}\ntheorem badinv(n) {\n    ensures bad(n) == bad(n)\n}",
     "the invariant 2 * s == i * i is not preserved by the body: 2 * s is i^2 + 2i, i * i is i^2 + 2i + 1"),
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


def test_verdict_cache(tmp_path, monkeypatch):
    # the prover's verdicts (tern/std/prove.tern) are cached by a hash of the text handed over and of the prover
    from tern import prove
    monkeypatch.setenv("TERN_PROOF_CACHE", str(tmp_path))
    monkeypatch.setattr(prove, "_memo", {})
    src = FUNCS + "theorem cached(n) {\n    requires n >= 0\n    ensures 2 * sum_to(n) == n * n - n\n}\nprint(sum_to(4))\n"
    assert run(src) == "6\n"
    files = list(tmp_path.iterdir())
    assert len(files) == 1 and files[0].read_text() == ""
    files[0].write_text("2 3 planted verdict")  # a cached verdict is used as it is
    prove._memo.clear()
    with pytest.raises(TernError) as e:
        run(src)
    assert e.value.msg == "planted verdict" and e.value.pos == (2, 3)
    monkeypatch.setenv("TERN_PROOF_CACHE", "off")
    prove._memo.clear()
    assert run(src) == "6\n" and len(list(tmp_path.iterdir())) == 1


def test_no_theorem_no_prover():
    # a file without theorems never starts the tern prover (nor imports the in-process runner)
    code = ("import sys\nfrom tern.interp import Interpreter\nInterpreter().run('fn f(x) { return x }\\nprint(f(2))\\n')\n"
            "print('tern.inproc' in sys.modules)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert r.stdout == "2\nFalse\n", r.stderr


RELU = "fn relu(x) {\n    if x > 0 { return x }\n    return 0\n}\n"


def test_pinned_variables_or_and_contradictions():
    # c == 0 | c == 1 splits into paths; c pinned to a constant (c > 0 & c == 1, or b <= 0 & -b <= 0) is
    # substituted; a != b on a path whose linear facts force a == b is infeasible (examples/wire/proofs.tern)
    src = RELU + (
        "fn sel(c, on, off) { return off + (on - off) * relu(c) }\n"
        "fn pick(c, on, off) {\n    if c == 1 { return on }\n    return off\n}\n"
        "fn eq(a, b) {\n    if a == b { return 1 }\n    return 0\n}\n"
        "fn g_eq(a, b) { return relu(a - b + 1) - relu(a - b) + relu(b - a + 1) - relu(b - a) - 1 }\n"
        "theorem s(c, on, off) {\n    requires c == 0 | c == 1\n    ensures sel(c, on, off) == pick(c, on, off)\n}\n"
        "theorem m(a, b) {\n    ensures a * relu(b) - a * relu(-b) == a * b\n}\n"
        "theorem e(a, b) {\n    requires -1000 <= a & a <= 1000\n    requires -1000 <= b & b <= 1000\n"
        "    ensures g_eq(a, b) == eq(a, b)\n}\n"
        "print(sel(1, 5, 7), sel(0, 5, 7))\n")
    assert run(src) == "5 7\n"
    checks(src)
    fails(RELU + "theorem s(c, on, off) {\n    requires c == 0 | c == 2\n"
          "    ensures off + (on - off) * relu(c) == on\n}\n", "theorem s is false: at c = 0")


def test_counterexamples_at_the_wrap_ends():
    # two-variable theorems are probed at +-INT_MAX too: a - b + 1 wraps at a = 0, b = -INT_MAX
    fails(RELU + "fn ge(a, b) {\n    if a >= b { return 1 }\n    return 0\n}\n"
          "theorem t(a, b) {\n    ensures relu(a - b + 1) - relu(a - b) == ge(a, b)\n}\n",
          "theorem t is false: at a = 0, b = -6078832729528464400")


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
