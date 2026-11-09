"""Higher-order superposition (LANGUAGE.md §35 "Enums and functions"): enums and match, functions as values and
closures in sup fns, enum and function arguments at a sup call; checked against the ordinary functions, interpreted
and compiled; iterating permutations stays linear (optimal sharing); the errors."""

import subprocess

import pytest

from sup_ho_gen import program
from tern import target
from tern.compiler import build
from tern.interp import Interpreter
from tern.runtime import TernError

native = pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs a target that runs compiled programs")


def interp(src):
    out = []
    Interpreter(out=out.append).run(src)
    return out


def compiled(src, tmp_path):
    exe = str(tmp_path / "ho")
    build(src, exe)
    r = subprocess.run([exe], capture_output=True, text=True, timeout=600 * target.TIME_SCALE)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


BASICS = """
type T3 = A | B | C
sup fn turn(t: T3) -> T3 { return match t { A => B, B => C, C => A } }
sup fn swap(t: T3) -> T3 { return match t { A => B, B => A, C => C } }
sup fn twice(f: fn(T3) -> T3, x: T3) -> T3 { return f(f(x)) }
sup fn score(t: T3) { return match t { A => 1, B => 10, _ => 100 } }
sup fn adder(n) {
    fn add(x) { return x + n }
    return add
}
sup fn use(n, x) {
    let g = adder(n)
    return g(g(x))
}
sup fn pick(x: T3) -> T3 { return twice(&{turn, swap}, x) }
sup fn lands_on(f: fn(T3) -> T3, x: T3, y: T3) { return match twice(f, x) { A => match y { A => 1, _ => 0 }, B => match y { B => 1, _ => 0 }, C => match y { C => 1, _ => 0 } } }
print(twice(turn, A), sup turn(&{A, B, C}), sup twice(&{turn, swap}, &{A, C}))
print(sup score(&{A, B, C}), use(3, 1), sup use(&{1, 2}, &{0, 10}))
print(sup pick(&{A, B}), sup find lands_on(&{swap, turn}, &{A, B, C}, C))
"""


def test_basics(tmp_path):
    out = interp(BASICS)
    assert out == ["C [B, C, A] [C, B, A, C]", "[1, 10, 100] 7 [2, 12, 4, 14]", "[C, A, A, B] [[0, 2, 0], [1, 0, 0]]"]  # (positions in the &{...}: swap's C, turn's A)
    if target.RUNS_COMPILED:
        assert compiled(BASICS, tmp_path) == out


ITERATE = """
import sup
type T3 = A | B | C
sup fn turn(t: T3) -> T3 { return match t { A => B, B => C, C => A } }
sup fn flip(t: T3) -> T3 { return match t { A => C, B => B, C => A } }
sup fn double(f: fn(T3) -> T3) -> fn(T3) -> T3 {
    fn g(x: T3) -> T3 { return f(f(x)) }
    return g
}
sup fn pow2(f: fn(T3) -> T3, n) -> fn(T3) -> T3 {
    if n == 0 { return f }
    return pow2(double(f), n - 1)
}
sup fn iterate(f: fn(T3) -> T3, n, x: T3) -> T3 {
    let h = pow2(f, n)
    return h(x)
}
for n in [3, 6, 12, 24] {
    let r = sup iterate(&{turn, flip}, n, &{A, B, C})
    print(n, r, sup.stat("interactions"))
}
print(iterate(turn, 3, A), iterate(flip, 6, B))
"""


def test_iterating_permutations_is_linear():
    """f applied 2^n times, written with closures: the results of the ordinary function (2^n mod 3 for turn, the
    identity for flip), and interactions linear in n."""
    out = interp(ITERATE)
    rows = [line.split(" ", 1) for line in out[:4]]
    expect = {3: "[C, A, B, A, B, C]", 6: "[B, C, A, A, B, C]", 12: "[B, C, A, A, B, C]", 24: "[B, C, A, A, B, C]"}
    counts = {}
    for n, rest in rows:
        assert rest.rsplit(" ", 1)[0] == expect[int(n)]
        counts[int(n)] = int(rest.rsplit(" ", 1)[1])
    step = (counts[6] - counts[3]) / 3
    assert counts[12] - counts[6] == 6 * step and counts[24] - counts[12] == 12 * step  # exactly linear
    assert out[4] == "C B"


@pytest.mark.parametrize("seed", range(12))
def test_random_higher_order(seed):
    """Random programs: maps on an enum (permutations or not), compose / double / pow2 by recursion, closures, functions
    superposed in arguments and in bodies: the superposed calls equal the ordinary functions."""
    assert interp(program(seed)) == ["true true true"]


@native
def test_random_higher_order_compiled(tmp_path):
    src = program(1000)
    assert compiled(src, tmp_path) == interp(src) == ["true true true"]


def test_higher_order_stays_off_lanes():
    from tern import parser as P

    names = {s.name for s in P.parse(BASICS).stmts if isinstance(s, P.Func)}
    assert not any(n.startswith("_lanes_") for n in names)
    assert {"_sup_tag_T3", "_sup_untag_T3"} <= names


ENUM = "type T3 = A | B | C\ntype P = Pt(int)\n"


@pytest.mark.parametrize("src,msg", [
    (ENUM + "sup fn f(t: T3) { return match t { A => 1, B => 2 } }\nprint(sup f(A))", "non-exhaustive match: missing C"),
    (ENUM + "sup fn f(t: T3) { return match t { A => 1, _ if 1 > 0 => 2, _ => 3 } }\nprint(sup f(A))", "no guards"),
    (ENUM + "sup fn f(p) { return match p { Pt(x) => x } }\nprint(sup f(1))", "only constructors without fields"),
    (ENUM + "sup fn f(t: T3) { return match t { A => 1, Q => 2, _ => 3 } }\nprint(sup f(A))", "Q is not a constructor"),
    (ENUM + "sup fn g(x) { return x }\nsup fn f(n) -> fn(int) -> int { return g }\nprint(sup f(1))", "returns ints or an enum"),
    (ENUM + "sup fn f(g: fn(int) -> int) { return g(1) }\nfn h(x) { return x }\nprint(sup f(h))", "a sup fn's name"),
    (ENUM + "sup fn f(t: T3) { return 1 }\nprint(sup f(&{0..3}))", "takes values, not a range"),
    (ENUM + "sup fn f(s: str) { return 1 }\nprint(sup f(1))", "ints, enums"),
    (ENUM + "sup fn f(t: T3) -> T3 { return t }\nprint(sup find f(&{A, B}))", "needs an int result"),
])
def test_errors(src, msg):
    with pytest.raises(TernError, match=msg):
        interp(src)
