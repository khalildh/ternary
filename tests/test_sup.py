"""Superposition in tern (`sup fn`, `sup f(...)`, LANGUAGE.md §35; tern/sup.py, tern/std/sup.tern): a superposed call
gives what the ordinary function gives on every combination of the arguments, on random functions of the subset and
on recursive ones; interpreted and compiled; on the GPU reducer's simulation; the lowering's errors."""

import random
import subprocess

import pytest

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
    exe = str(tmp_path / "sup_prog")
    build(src, exe)
    r = subprocess.run([exe], capture_output=True, text=True, timeout=600 * target.TIME_SCALE)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


# ---------------------------------------------------------------- random functions of the subset


def _int(rng, vs, d):
    r = rng.random()
    if d == 0 or r < 0.3:
        return rng.choice(vs) if vs and rng.random() < 0.7 else str(rng.randint(-4, 9))
    if r < 0.75:
        op = rng.choice(["+", "-", "*", "+", "-"])
        return f"({_int(rng, vs, d - 1)} {op} {_int(rng, vs, d - 1)})"
    if r < 0.85:
        return f"({_int(rng, vs, d - 1)} {rng.choice(['/', '%'])} {rng.choice([2, 3, -3, 5])})"
    return f"-{_int(rng, vs, d - 1)}"


def _cond(rng, vs, d):
    c = f"{_int(rng, vs, d)} {rng.choice(['==', '!=', '<', '<=', '>', '>='])} {_int(rng, vs, d)}"
    r = rng.random()
    if r < 0.15:
        return f"{c} && {_int(rng, vs, d)} != 0"
    if r < 0.3:
        return f"{c} || {_int(rng, vs, d)} > 2"
    return c


def _body(rng, vs, d, ind):
    sp = "    " * ind
    r = rng.random()
    if d == 0 or r < 0.25:
        return f"{sp}return {_int(rng, vs, 2)}\n"
    if r < 0.5:
        v = f"t{rng.randrange(1000)}"
        return f"{sp}let {v} = {_int(rng, vs, 2)}\n" + _body(rng, vs + [v], d - 1, ind)
    if r < 0.75:
        return (f"{sp}if {_cond(rng, vs, 1)} {{\n" + _body(rng, vs, d - 1, ind + 1) + f"{sp}}} else {{\n"
                + _body(rng, vs, d - 1, ind + 1) + f"{sp}}}\n")
    return f"{sp}if {_cond(rng, vs, 1)} {{\n" + _body(rng, vs, d - 1, ind + 1) + f"{sp}}}\n" + _body(rng, vs, d - 1, ind)


def random_program(seed: int, n: int) -> str:
    """n random sup fns f<i>(a, b) (each may call the earlier ones), and a check per function: the superposed call
    (dense lanes: the functions are first-order), on decision diagrams (sup.force_mode(1)) and `sup net` (the
    Interaction Calculus net) against the ordinary one on every pair of a in A, b in B."""
    rng = random.Random(seed)
    src = ["import sup\n"]
    checks = []
    for i in range(n):
        body = _body(rng, ["a", "b"], 3, 1)
        if i > 0 and rng.random() < 0.5:  # call an earlier function
            body = f"    let c = f{rng.randrange(i)}(a + 1, b)\n" + body.replace("return ", "return c + ", 1)
        src.append(f"sup fn f{i}(a, b) {{\n{body}}}\n")
        checks.append(i)
    src.append("let A = [-3, 0, 1, 2, 7]\nlet B = [-1, 0, 4]\n")
    for i in checks:
        src.append(f"""let s{i} = sup f{i}(&{{-3, 0, 1, 2, 7}}, &{{-1, 0, 4}})
let e{i}: list[int] = []
for a in A {{ for b in B {{ push(e{i}, f{i}(a, b)) }} }}
let n{i} = sup net f{i}(&{{-3, 0, 1, 2, 7}}, &{{-1, 0, 4}})
sup.force_mode(1)
let d{i} = sup f{i}(&{{-3, 0, 1, 2, 7}}, &{{-1, 0, 4}})
sup.force_mode(-1)
print(list_eq(s{i}, e{i}) && list_eq(n{i}, e{i}) && list_eq(d{i}, e{i}), len(s{i}))
""")
    return "".join(src)


@pytest.mark.parametrize("seed", range(8))
def test_random_functions_superposed_equal_ordinary(seed):
    out = interp(random_program(seed, 4))
    assert out == ["true 15"] * 4


@native
def test_random_functions_compiled(tmp_path):
    src = random_program(100, 6)
    assert compiled(src, tmp_path) == interp(src) == ["true 15"] * 6


# ---------------------------------------------------------------- recursion and superpositions in bodies

RECURSIVE = """
sup fn gcd(a, b) {
    if b == 0 { return a }
    return gcd(b, a % b)
}
sup fn fib(n) {
    if n < 2 { return n }
    return fib(n - 1) + fib(n - 2)
}
sup fn ack(m, n) {
    if m == 0 { return n + 1 }
    if n == 0 { return ack(m - 1, 1) }
    return ack(m - 1, ack(m, n - 1))
}
sup fn even(n) {
    if n == 0 { return true }
    return odd(n - 1)
}
sup fn odd(n) {
    if n == 0 { return false }
    return even(n - 1)
}
sup fn guarded(n) {
    if n != 0 && 12 / n > 2 { return 1 }
    if n == 0 || 12 % n == 0 { return 2 }
    return 3
}
let xs = [0, 1, 2, 5, 9, 12]
let ys = [1, 3, 4, 8]
let g: list[int] = []
for x in xs { for y in ys { push(g, gcd(x, y)) } }
print(list_eq(sup gcd(&{0, 1, 2, 5, 9, 12}, &{1, 3, 4, 8}), g))
print(sup fib(&{0..15}))
print(sup ack(&{0..3}, &{0..3}))
print(sup even(&{0..7}), sup odd(7))
print(sup guarded(&{-7..8}))
"""


def test_recursive():
    out = interp(RECURSIVE)
    fib = [0, 1]
    while len(fib) < 15:
        fib.append(fib[-1] + fib[-2])

    def ack(m, n):
        return n + 1 if m == 0 else ack(m - 1, 1) if n == 0 else ack(m - 1, ack(m, n - 1))

    assert out[0] == "true"
    assert out[1] == str(fib)
    assert out[2] == str([ack(m, n) for m in range(3) for n in range(3)])
    assert out[3] == "[1, 0, 1, 0, 1, 0, 1] [1]"
    assert out[4] == str(interp_ordinary_guarded())


def interp_ordinary_guarded():
    """guarded() called the ordinary way on -7..7 (its && keeps 12 / 0 from running)."""
    src = RECURSIVE.split("let xs")[0] + "let r: list[int] = []\nfor n in -7..8 { push(r, guarded(n)) }\nprint(r)\n"
    return eval(interp(src)[0])


@native
def test_recursive_compiled(tmp_path):
    assert compiled(RECURSIVE, tmp_path) == interp(RECURSIVE)


def test_superpositions_in_bodies():
    src = """
sup fn pick(a, b) { return &{a + b, a - b, a * b} }
sup fn two(x) { return &{1, 2} * 10 + &{1, 2} + x }
sup fn step(x, k) { return &{x + k, x - k, x * k} }
sup fn same(x) { return step(step(x, 3), 5) }
sup fn many(x) { return &{1, 2, 3, 4, 5, 6, 7} + x }
sup fn twice_pick(a) { return pick(a, 1) + pick(a, 100) }
print(sup pick(&{1, 2}, 10))
print(sup two(100))
print(sup same(2))
print(sup many(&{0, 10}))
print(sup twice_pick(5))
"""
    assert interp(src) == [
        "[11, -9, 10, 12, -8, 20]",
        "[111, 112, 121, 122]",  # two &{...}: independent choices
        "[10, -6, 30]",  # one &{...}, two calls: the same branch (+ +, - -, * *)
        "[1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 15, 16, 17]",  # 7 branches: a tree of 2- and 3-way nodes
        "[111, -91, 505]",  # pick chooses once for both calls: 6 + 105, 4 + -95, 5 + 500
    ]


def test_gpu_equals_cpu():
    src = """
sup fn tri(n) {
    if n <= 0 { return 0 }
    return n + tri(n - 1)
}
sup fn pick(a, b) { return &{a + b, a - b, a * b} }
print(sup tri(&{0, 3, 5}), sup gpu tri(&{0, 3, 5}))
print(sup pick(&{1, 2}, 10), sup gpu pick(&{1, 2}, 10))
"""
    out = interp(src)
    assert out == ["[0, 6, 15] [0, 6, 15]", "[11, -9, 10, 12, -8, 20] [11, -9, 10, 12, -8, 20]"]


@pytest.mark.parametrize("src,msg", [
    ("sup fn p(a) { return &{a, 2} }\nprint(p(1))", "p() superposes"),
    ("fn g(x) { return x }\nprint(sup g(1))", "g is not a sup fn of this file"),
    ("sup fn h(x) { return x }\nprint(sup h(1, 2))", "sup h: 1 argument expected, got 2"),
    ("sup fn h(x) { while x > 0 { x = x - 1 }; return x }", "loops: write recursion"),
    ("sup fn h(x) { return len([x]) }", "len(...) is not a sup fn"),
    ("print(&{1, 2})", "only allowed in a sup fn's body"),
    ("sup fn h(x) { return &{x} }", "needs two or more values"),
    ("sup fn h(x) { if x > 0 { return 1 } }\nprint(sup h(1))", "every path must end in return"),
    ("sup fn h(x) { return y }", "unknown name y"),
    ("fn k() { sup fn h(x) { return x } }", "only allowed at the top level"),
    ("sup fn d(x) { return 10 / x }\nprint(sup d(&{0, 1}))", "sup d: division by zero"),
    ("sup fn h(x) { return x }\nsup fn h(y) { return y }", "defined twice"),
])
def test_errors(src, msg):
    with pytest.raises(TernError, match=msg.replace("(", r"\(").replace(")", r"\)").replace("[", r"\[")):
        interp(src)


def test_ordinary_code_is_unchanged():
    """`sup` stays an ordinary name elsewhere, and records still parse."""
    src = """
let sup = 3
fn f(x) { return x + sup }
type P = { x: int }
print(f(1), sup + 1, P { x: sup })
"""
    assert interp(src) == ["4 4 P { x: 3 }"]


FIND = """
sup fn op(c, x, k) {
    if c == 0 { return x + k }
    if c == 1 { return x - k }
    return x * k
}
sup fn p4(a, b, c, d) { return op(d, op(c, op(b, op(a, 2, 3), 5), 2), 4) }
sup fn hit(a, b, c, d, t) { return p4(a, b, c, d) == t }
let all = sup p4(&{0..3}, &{0..3}, &{0..3}, &{0..3})
for t in [all[0], all[40], all[80], 64, -999] {
    let found = sup find hit(&{0..3}, &{0..3}, &{0..3}, &{0..3}, t)
    let want: list[list[int]] = []
    for a in 0..3 { for b in 0..3 { for c in 0..3 { for d in 0..3 {
        if p4(a, b, c, d) == t { push(want, [a, b, c, d, t]) }
    } } } }
    let same = len(found) == len(want)
    if same { for i in 0..len(want) { if list_eq(found[i], want[i]) == false { same = false } } }
    print(t, len(found), same)
}
print(sup find hit(&{0, 2}, 2, &{0..3}, 0, &{16, 64}))
print(sup gpu find hit(&{0, 2}, 2, 2, 0, 64))
"""


def test_find():
    """sup find: the argument values where the result is not 0, row-major, equal to a brute-force search."""
    out = interp(FIND)
    assert out[:5] == ["16 2 true", "-12 2 true", "240 1 true", "64 1 true", "-999 0 true"]
    assert out[5] == "[[2, 2, 2, 0, 64]]" and out[6] == "[[2, 2, 2, 0, 64]]"


@native
def test_find_compiled(tmp_path):
    src = FIND.replace('print(sup gpu find hit(&{0, 2}, 2, 2, 0, 64))\n', "")
    assert compiled(src, tmp_path) == interp(src)


# ---------------------------------------------------------------- where superposition beats brute force


def test_permutation_search_matches_brute_force():
    """examples/sup_vs_brute.tern's search (compositions of permutations of {0, 1, 2}, iterated 2^N times) in the
    reference reducer: every candidate's result equals brute force, and the interactions grow linearly in N."""
    import itertools

    from tern import ic_ref

    perms = list(itertools.permutations(range(3)))
    names = "abc"

    def church(n):
        s, cur, ns = "λf ", "f", []
        for i in range(n - 1):
            s += f"!{{f{i} r{i}}} = {cur}; "
            ns.append(f"f{i}")
            cur = f"r{i}"
        ns.append(cur)
        body = "x"
        for nm in reversed(ns):
            body = f"({nm} {body})"
        return s + "λx " + body

    def six(lab):
        terms = [f"λt λa λb λc (t {names[p[0]]} {names[p[1]]} {names[p[2]]})" for p in perms]
        return f"&{lab}{{&{lab + 1}{{{' '.join(terms[:3])}}} &{lab + 1}{{{' '.join(terms[3:])}}}}}"

    def program(n, k):
        body = "t"
        for i in range(k):
            body = f"({six(10 * i + 10)} {body})"
        return f"@c2 = λf !{{a b}} = f; λx (a (b x))\n@main = (({church(n)} @c2 λt {body} λa λb λc a) 0 1 2)\n"

    counts = {}
    for n, k in [(2, 1), (3, 2), (5, 1), (4, 2), (8, 1), (16, 1)]:
        defs, main = ic_ref.parse(program(n, k))
        net = ic_ref.compile_term(defs, main)
        st = ic_ref.reduce(net)
        got = [int(ic_ref.show(b)) for b in ic_ref.collapse(ic_ref.readback(net))]
        want = []
        for combo in itertools.product(range(6), repeat=k):
            v = 0
            for _ in range(2 ** n):
                for i in reversed(range(k)):
                    v = perms[combo[i]][v]
            want.append(v)
        assert got == want, (n, k)
        counts[(n, k)] = st["interactions"]
    assert counts[(16, 1)] < 2 * counts[(8, 1)]  # linear in n (2^n iterations): doubling n less than doubles it


@native
def test_sup_vs_brute_example(tmp_path):
    from ternary.paths import ROOT

    exe = str(tmp_path / "svb")
    build((ROOT / "examples" / "sup_vs_brute.tern").read_text(), exe, str(ROOT / "examples" / "sup_vs_brute.tern"))
    r = subprocess.run([exe, "quick"], capture_output=True, text=True, timeout=600 * target.TIME_SCALE)
    assert r.returncode == 0, r.stderr
    rows = r.stdout.splitlines()[2:]
    assert len(rows) == 3 and "MISMATCH" not in r.stdout
    assert [row.split()[0] for row in rows] == ["4", "8", "16"]


def test_lanes_eligibility():
    """First-order sup fns get a lanes version (compiled tern over lane values); recursive ones, ones holding &{...}
    and ones dividing by a variable run as nets; the results are the ordinary function's either way."""
    from tern import parser as P

    src = """
sup fn op(c, x, k) {
    if c == 0 { return x + k }
    return x * k
}
sup fn uses(a, b) { return op(a, b, 3) / 2 }
sup fn rec(n) {
    if n <= 0 { return 0 }
    return n + rec(n - 1)
}
sup fn calls_rec(n) { return rec(n) + 1 }
sup fn body_sup(x) { return &{x, x + 1} }
sup fn guarded(n) {
    if n != 0 && 10 / n > 1 { return 1 }
    return 0
}
print(sup uses(&{0, 1}, &{4, 5}), sup rec(&{0..5}), sup calls_rec(&{2, 3}), sup body_sup(&{1, 10}), sup guarded(&{0..6}))
print(sup net uses(&{0, 1}, &{4, 5}))
"""
    names = {s.name for s in P.parse(src).stmts if isinstance(s, P.Func)}
    assert {"_lanes_op", "_lanes_uses"} <= names
    assert not names & {"_lanes_rec", "_lanes_calls_rec", "_lanes_body_sup", "_lanes_guarded"}
    assert interp(src) == ["[3, 4, 6, 7] [0, 1, 3, 6, 10] [4, 7] [1, 2, 10, 11] [0, 1, 1, 1, 1, 1]", "[3, 4, 6, 7]"]  # (15 / 2 == 7)


def test_lanes_order_and_masks():
    """Arguments a result doesn't depend on, constants, and a uniform condition (one arm only): row-major as the net."""
    src = """
sup fn f(a, b, c) {
    let k = 7
    if k > 3 { return a * 10 + c }
    return b
}
sup fn g(a, b) { return 5 }
print(sup f(&{1, 2}, &{0..3}, &{4, 5}))
print(sup net f(&{1, 2}, &{0..3}, &{4, 5}))
print(sup g(&{1, 2}, &{3, 4, 5}), sup net g(&{1, 2}, &{3, 4, 5}))
"""
    out = interp(src)
    assert out[0] == out[1] == "[14, 15, 14, 15, 14, 15, 24, 25, 24, 25, 24, 25]"
    assert out[2] == "[5, 5, 5, 5, 5, 5] [5, 5, 5, 5, 5, 5]"


CHAINS = """
sup fn op4(c, x, k) {
    if c == 0 { return x + k }
    if c == 1 { return x - k }
    if c == 2 { return x * k }
    return x * x - k
}
sup fn ten(c, x) {
    if c == 0 { return x }
    if c == 1 { return x + 1 }
    if c == 2 { return x + 2 }
    if c == 3 { return x + 3 }
    if c == 4 { return x + 4 }
    if c == 5 { return x + 5 }
    if c == 6 { return x + 6 }
    if c == 7 { return x + 7 }
    if c == 8 { return x + 8 }
    return x * 100
}
sup fn two(a, b, c) { return op4(a, op4(b, c, 3), 5) + ten(c, a) }
print(sup two(&{0..4}, &{0..4}, &{-2..3}))
print(sup net two(&{0..4}, &{0..4}, &{-2..3}))
print(sup ten(&{0..10}, &{1, 50}))
print(sup net ten(&{0..10}, &{1, 50}))
"""


def test_select_chains(tmp_path):
    """if / else chains as fused select chains in C (one pass; longer than 8: cut), materialized in the interpreter:
    the same values, and the net's."""
    out = interp(CHAINS)
    assert out[0] == out[1] and out[2] == out[3]
    if target.RUNS_COMPILED:
        assert compiled(CHAINS, tmp_path) == out


def test_find_on_decision_diagrams(tmp_path):
    """sup find on decision diagrams (forced) against dense lanes and brute force, interpreted and compiled."""
    src = "import sup\n" + FIND.replace('print(sup find hit(&{0, 2}, 2, &{0..3}, 0, &{16, 64}))\n', "").replace(
        'print(sup gpu find hit(&{0, 2}, 2, 2, 0, 64))\n', "").replace(
        "let found = sup find hit(", "sup.force_mode(1)\n    let found = sup find hit(").replace(
        "    let want: list[list[int]] = []", "    sup.force_mode(-1)\n    let want: list[list[int]] = []")
    out = interp(src)
    assert out == ["16 2 true", "-12 2 true", "240 1 true", "64 1 true", "-999 0 true"]
    if target.RUNS_COMPILED:
        assert compiled(src, tmp_path) == out


@native
def test_dedup_bench_quick(tmp_path):
    """examples/sup_dedup_bench.tern quick: decision diagrams, dense lanes and a plain loop find the same hits."""
    from ternary.paths import ROOT

    exe = str(tmp_path / "sdb")
    build((ROOT / "examples" / "sup_dedup_bench.tern").read_text(), exe, str(ROOT / "examples" / "sup_dedup_bench.tern"))
    r = subprocess.run([exe, "quick"], capture_output=True, text=True, timeout=600 * target.TIME_SCALE)
    assert r.returncode == 0, r.stderr
    assert "MISMATCH" not in r.stdout and r.stdout.count("hits") == 4
