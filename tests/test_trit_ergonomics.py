"""Small ternary ergonomics: `Lt` / `Eq` / `Gt` (the trits '-' / '0' / '+'), `trit_values()` /
`logic_values()`, and `c?` on logic (unknown returns from the function). The interpreter defines
the output; the compiler must type-check and generate code for the same programs, and (where
ARM64 programs run) print the same."""

import subprocess

import pytest

from tern import target
from tern.compiler import build, compile_source
from tern.diagnostics import hint_for
from tern.interp import Interpreter
from tern.runtime import TernError

needs_clang = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)


def interpret(src):
    out = []
    Interpreter(out=out.append).run(src)
    return out


PROGRAMS = {
    "orderings": ("""
fn name(a, b) { return match a <=> b { Lt => "lt", Eq => "eq", Gt => "gt" } }
print(name(1, 2), name("x", "x"), name(2.5, 0.5), name('+', '-'))
fn rev(a, b) { return match a <=> b { Lt => Gt, Eq => Eq, Gt => Lt } }
print(sorted_by([2, 9, 4], rev), Lt, Eq, Gt, Lt == '-', Gt != '+')
print(match sign(0) { Lt => 1, '0' => 2, '+' => 3 }, match 7 <=> 1 { Eq => 0, _ => 1 })
let t = Gt
print(-t, logic(Lt), int(Eq), [Lt, Gt])
""", ["lt eq gt gt", "[9, 4, 2] '-' '0' '+' true false", "2 1", "'-' false 0 ['-', '+']"]),
    "lowercase_still_names": ("""
let lt = 1
let gt = 3
fn eq(a, b) { return a == b }
print(match 5 { lt => lt + gt }, eq(lt, 1))
""", ["8 true"]),
    "values": ("""
let n = 0
for t in trit_values() {
    for b in logic_values() {
        if logic(t) == b { n = n + 1 }
    }
}
let ts = trit_values()
push(ts, '0')
print(n, len(ts), len(trit_values()), logic_values())
""", ["3 4 3 [false, unknown, true]"]),
    "logic_try": ("""
fn reading(x) { if x == 0 { return unknown }; return x > 0 }
fn all_up(xs) {
    for x in xs {
        if -reading(x)? { return false }
    }
    return true
}
print(all_up([1, 2]), all_up([1, -2, 0]), all_up([1, 0, -2]))
fn both(a, b) {
    let x = a?
    let y = b?
    return x & y
}
print(both(true, true), both(false, true), both(true, unknown), both(unknown, false))
fn outer(c) {
    fn inner(d) { return -(d?) }
    return match inner(c) { true => "t", false => "f", unknown => "u" }
}
print(outer(true), outer(false), outer(unknown))
fn in_match(t) {
    let r = match t { Lt => false, Eq => unknown, Gt => true }
    let s = match r? { true => 1, false => 2, unknown => 3 }
    return s > 1
}
print(in_match(Lt), in_match(Eq), in_match(Gt))
""", ["true false unknown", "true false unknown unknown", "f t u", "true unknown false"]),
}


@pytest.mark.parametrize("name", PROGRAMS)
def test_interpreter(name):
    src, want = PROGRAMS[name]
    assert interpret(src) == want


@pytest.mark.parametrize("name", PROGRAMS)
def test_compiler_generates_code(name):
    assert compile_source(PROGRAMS[name][0])


def test_logic_try_codegen():
    """`c?` on logic: a branch to the function's return on 0 (unknown), the value kept otherwise."""
    asm = compile_source("fn f(c) { let x = c?; return -x }\nprint(f(true))\n")
    assert "cbz x0, Lret_f" in asm


@needs_clang
@pytest.mark.parametrize("name", PROGRAMS)
def test_compiled_matches(name, tmp_path):
    src, want = PROGRAMS[name]
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert (r.returncode, r.stdout.splitlines()) == (0, want)


ERRORS = [
    ("type Ord = Lt | Eq | Gt\n", "1:12: Lt is a reserved word, the trit '-'"),
    ("let Gt = 1\n", "1:5: Gt is a reserved word, the trit '+'"),
    ("fn Eq() { return 1 }\n", "1:4: Eq is a reserved word, the trit '0'"),
    ("print(match 1 <=> 2 { Lt => 1, Gt => 2 })\n", "non-exhaustive match: missing '0'"),
    ("print(match 1 <=> 2 { Lt => 1, '0' => 2, Gt => 3, true => 4 })\n", "match patterns mix logic and trit"),
    ("let c = unknown\nlet x = c?\n", "'?' outside a function"),
    ("fn f(c) {\n    if c? { print(1) }\n}\nf(true)\n", "f() uses '?' but never returns a value"),
]


@pytest.mark.parametrize("src,message", ERRORS)
def test_static_errors_in_both(src, message):
    with pytest.raises(TernError) as e:
        interpret(src)
    assert message in str(e.value)
    with pytest.raises(TernError) as e:
        compile_source(src)
    assert message in str(e.value)


COMPILE_ERRORS = [
    ("fn f(c) {\n    if c? { return 1 }\n    return 0\n}\nprint(f(true))\n",
     "'?' on logic returns unknown, so the function must return logic, not int"),
    ("fn f(n) {\n    if n > 0 { return Some(1) }\n    let x = (n < 0)?\n    return None\n}\nprint(f(1))\n",
     "'?' on logic returns unknown, so the function must return logic, not Option[int]"),
    ("fn f(n) {\n    let x = (n > 0)?\n    if x { return Some(1) }\n    return None\n}\nprint(f(1))\n",
     "this function returns logic because it uses '?', but this return gives Option[int]"),
    ("fn f(n) {\n    let x = (n + 1)?\n    return x\n}\nprint(f(1))\n",
     "'?' needs an Option, a Result or logic, got int"),
    ("fn f(t) {\n    let x = (t <=> 0)?\n    return x\n}\nprint(f(1))\n",
     "'?' needs an Option, a Result or logic, got trit"),
]


@pytest.mark.parametrize("src,message", COMPILE_ERRORS)
def test_compile_errors(src, message):
    with pytest.raises(TernError) as e:
        compile_source(src)
    assert message in str(e.value)


def test_interpreter_dynamic_check():
    with pytest.raises(TernError) as e:
        interpret("fn f(t) {\n    let x = t?\n    return x\n}\nprint(f('+'))\n")
    assert "2:14: '?' needs an Option, a Result or logic, got trit" in str(e.value)


@pytest.mark.parametrize("message", [
    "Lt is a reserved word, the trit '-' (Lt / Eq / Gt are '-' / '0' / '+'): it can't be used as a name",
    "'?' on logic returns unknown, so the function must return logic, not int",
    "this function returns logic because it uses '?', but this return gives int",
    "'?' needs an Option, a Result or logic, got int",
])
def test_hints(message):
    assert hint_for(message)
