"""Tables in sup fns (`T[i]` on a top-level list[int]; tern/sup.py `_tables`, tern/std/sup.tern `lv_gather`, op 20 of
tern/rt_ic.c's lanes and decision diagrams): superposed calls on dense lanes and on decision diagrams give what the
ordinary function gives, interpreted and compiled; the errors."""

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
    exe = str(tmp_path / "sup_tab")
    build(src, exe)
    r = subprocess.run([exe], capture_output=True, text=True, timeout=600 * target.TIME_SCALE)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


def _int(rng, vs, d):
    r = rng.random()
    if d == 0 or r < 0.3:
        return rng.choice(vs) if rng.random() < 0.7 else str(rng.randint(-4, 9))
    if r < 0.55:
        return f"({_int(rng, vs, d - 1)} {rng.choice(['+', '-', '*'])} {_int(rng, vs, d - 1)})"
    if r < 0.85:  # a table read, its index kept in range
        t, m = rng.choice([("T", 7), ("U", 15)])  # (% is balanced: x % 7 is in -3..3)
        return f"{t}[{_int(rng, vs, d - 1)} % {m} + {m // 2}]"
    return f"({_int(rng, vs, d - 1)} % 3)"


def _body(rng, vs, d):
    if d == 0 or rng.random() < 0.3:
        return f"    return {_int(rng, vs, 3)}\n"
    if rng.random() < 0.5:
        v = f"t{rng.randrange(1000)}"
        return f"    let {v} = {_int(rng, vs, 3)}\n" + _body(rng, vs + [v], d - 1)
    c = f"{_int(rng, vs, 2)} {rng.choice(['==', '<', '>='])} {_int(rng, vs, 2)}"
    return f"    if {c} {{\n    {_body(rng, vs, d - 1).strip()}\n    }}\n" + _body(rng, vs, d - 1)


def random_program(seed, n):
    """n random sup fns over two tables (each may call an earlier one), each checked on dense lanes and on decision
    diagrams against the ordinary function on every combination."""
    rng = random.Random(seed)
    T = [rng.randint(-20, 20) for _ in range(8)]
    U = [rng.randint(0, 15) for _ in range(16)]
    src = ["import sup\n", f"let T = {T}\n", f"let U = {U}\n"]
    for i in range(n):
        body = _body(rng, ["a", "b", "c"], 3)
        if i > 0 and rng.random() < 0.5:
            body = f"    let z = g{rng.randrange(i)}(c, a, b)\n" + body.replace("return ", "return z + ", 1)
        src.append(f"sup fn g{i}(a, b, c) {{\n{body}}}\n")
    src.append("let A = [-3, 0, 1, 5]\nlet B = [2, 7, 9]\nlet Cs = [0, 4]\n")
    for i in range(n):
        src.append(f"""let e{i}: list[int] = []
for a in A {{ for b in B {{ for c in Cs {{ push(e{i}, g{i}(a, b, c)) }} }} }}
let s{i} = sup g{i}(&{{-3, 0, 1, 5}}, &{{2, 7, 9}}, &{{0, 4}})
sup.force_mode(1)
let d{i} = sup g{i}(&{{-3, 0, 1, 5}}, &{{2, 7, 9}}, &{{0, 4}})
sup.force_mode(-1)
print(list_eq(s{i}, e{i}) && list_eq(d{i}, e{i}), len(s{i}))
""")
    return "".join(src)


@pytest.mark.parametrize("seed", range(6))
def test_random_table_functions(seed):
    assert interp(random_program(seed, 4)) == ["true 24"] * 4


@native
def test_random_table_functions_compiled(tmp_path):
    src = random_program(50, 6)
    assert compiled(src, tmp_path) == interp(src) == ["true 24"] * 6


PATHS = """
import sup
let NEXT = [1, 2, 0, 2, 0, 1, 0, 1, 2]
let START = [0]
sup fn hop(e, r) { return NEXT[e * 3 + r] }
sup fn hit(a, b, c, d) { return hop(hop(hop(hop(START[0], a), b), c), d) == 2 }
print(sup find hit(&{0..3}, &{0..3}, &{0..3}, &{0..3}))
sup.force_mode(1)
print(sup find hit(&{0..3}, &{0..3}, &{0..3}, &{0..3}))
let ok = []
for a in 0..3 { for b in 0..3 { for c in 0..3 { for d in 0..3 { if hit(a, b, c, d) { push(ok, [a, b, c, d]) } } } } }
print(ok)
NEXT[0] = 2
print(len(sup find hit(&{0..3}, &{0..3}, &{0..3}, &{0..3})))
"""


def test_find_paths(tmp_path):
    """sup find over a table read in a chain: dense and diagrams find the loop's paths; a changed table is read anew."""
    out = interp(PATHS)
    assert out[0] == out[1] == out[2] and out[0].count("[") == 28
    assert int(out[3]) != 27
    if target.RUNS_COMPILED:
        assert compiled(PATHS, tmp_path) == out


@pytest.mark.parametrize("mode", [0, 1])
def test_out_of_range(mode):
    """An index out of range in any lane is the ordinary index error, on both engines (lanes compute both arms of an
    if, so the arm not taken counts too)."""
    src = f"import sup\nlet T = [5, 6]\nsup fn f(x) {{ return T[x] }}\nsup.force_mode({mode})\nprint(sup f(&{{0, 1, 2}}))"
    with pytest.raises(TernError, match="index 2 out of range for length 2"):
        interp(src)


@pytest.mark.parametrize("src,msg", [
    ("let T = [1]\nsup fn f(x) { return T[x] }\nprint(sup net f(0))", "only as lanes, not as a net"),
    ("let T = [1]\nsup fn f(x) { return T[x] }\nprint(sup gpu f(0))", "only as lanes, not as a net"),
    ("let T = [1, 2]\nsup fn f(x) { if x == 0 { return 0 }\n return T[0] + f(x - 1) }\nprint(sup f(1))",
     "so it must run as lanes"),
    ("let T = [1]\nsup fn f(x) { return T[x] + &{0, 1} }\nprint(sup f(0))", "so it must run as lanes"),
    ("sup fn f(x) { let l = x\n return l[0] }", "reads a table: a top-level list[int]"),
    ("let T = [1]\nsup fn g(x) { return T[x] }\nsup fn f(x) { return g(x) + 1 }\nprint(sup net f(0))",
     "reads a table (T[...])"),
])
def test_errors(src, msg):
    with pytest.raises(TernError, match=msg.replace("[", r"\[").replace("(", r"\(").replace(")", r"\)")
                       .replace(".", r"\.")):
        interp(src)


@native
def test_triadic_paths_quick(tmp_path):
    """examples/sup_triadic_paths.tern quick: a triadic memory's hop table; the loop, the hand search and sup agree."""
    from ternary.paths import ROOT

    path = ROOT / "examples" / "sup_triadic_paths.tern"
    exe = str(tmp_path / "stp")
    build(path.read_text(), exe, str(path))
    r = subprocess.run([exe, "quick"], capture_output=True, text=True, timeout=600 * target.TIME_SCALE)
    assert r.returncode == 0, r.stderr
    assert "every search found the same paths" in r.stdout and "K=6" in r.stdout
