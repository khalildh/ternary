"""Maps and sets (tern/maps.py, tern/rt_map.c): interpreter semantics, compiled output equal to the
interpreter's (insertion order included), user-type keys, many keys, GC stress, task boundaries and
static / run-time errors."""

import os
import platform
import shutil
import subprocess

import pytest

from tern.compiler import build, compile_source
from tern.interp import Interpreter
from tern.runtime import TernError

native_only = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)


def run(src):
    out = []
    Interpreter(out=out.append).run(src)
    return out


def interpret(src):
    out = []
    try:
        Interpreter(out=out.append).run(src)
        return "".join(line + "\n" for line in out), 0
    except TernError:
        return "".join(line + "\n" for line in out), 1


def native(src, tmp_path, stress=False):
    exe = tmp_path / "prog"
    build(src, exe)
    env = dict(os.environ, TERN_GC_STRESS="1" if stress else "0")
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(exe)], capture_output=True, text=True,
                       timeout=90, env=env)
    return r.stdout, r.returncode


# ------------------------------------------------------------------ interpreter semantics


def test_map_basics():
    assert run("""
        let m = map_of([("a", 1), ("b", 2)])
        map_set(m, "c", 3)
        map_set(m, "a", 10)
        print(len(m), map_get(m, "a"), map_get(m, "z"), map_get_or(m, "z", 0), map_has(m, "b"), map_has(m, "q"))
        print(map_remove(m, "b"), map_remove(m, "b"), len(m))
        map_set(m, "b", 7)
        print(map_keys(m), map_values(m), map_items(m))
        print(m, map_new())
    """) == ["3 Some(10) None 0 true false", "true false 2",
             "['a', 'c', 'b'] [10, 3, 7] [('a', 10), ('c', 3), ('b', 7)]", '{"a": 10, "c": 3, "b": 7} {}']


def test_set_basics():
    assert run("""
        let s = set_of([3, 1, 3, 2])
        set_add(s, 1)
        set_add(s, 9)
        print(len(s), set_has(s, 2), set_has(s, 5), set_items(s))
        print(set_remove(s, 3), set_remove(s, 3), set_items(s), s)
        set_add(s, 3)
        print(set_items(s))
    """) == ["4 true false [3, 1, 2, 9]", "true false [1, 2, 9] {1, 2, 9}", "[1, 2, 9, 3]"]


def test_maps_are_references():
    assert run("""
        fn add(m, k) { map_set(m, k, len(m)) }
        let a = map_new()
        let b = a
        add(b, "x")
        add(a, "y")
        print(len(a), len(b), map_get_or(b, "y", -1))
    """) == ["2 2 1"]


def test_user_type_keys():
    assert run("""
        type P = { x: int, y: int }
        type Tree = Leaf | Node(Tree, int, Tree)
        let m = map_new()
        map_set(m, P { x: 1, y: 2 }, "a")
        map_set(m, P { x: 1, y: 2 }, "b")
        map_set(m, P { y: 1, x: 2 }, "c")
        print(len(m), map_get_or(m, P { x: 1, y: 2 }, "?"), map_keys(m)[1])
        let t = set_of([Node(Leaf, 1, Leaf), Leaf, Node(Leaf, 1, Leaf), Node(Leaf, 2, Leaf)])
        print(len(t), set_has(t, Leaf), set_has(t, Node(Leaf, 3, Leaf)), set_items(t)[2])
    """) == ["2 b P { x: 2, y: 1 }", "3 true false Node(Leaf, 2, Leaf)"]


def test_unhashable_keys_interpreter():
    for key, typ in (("1.5", "float"), ("[1]", "list"), ("map_new()", "map"), ("(1, 2.5)", "float"),
                     ("rational(1, 2)", "rational"), ("Some(0.5)", "float")):
        with pytest.raises(TernError, match=f"map key: {typ} is not hashable"):
            run(f"let m = map_new()\nmap_set(m, {key}, 1)")
    with pytest.raises(TernError, match="set element: float is not hashable"):
        run("let s = set_new()\nset_add(s, 0.5)")
    with pytest.raises(TernError, match="map_has\\(\\) needs a map, got set"):
        run("print(map_has(set_new(), 1))")
    with pytest.raises(TernError, match="map_of\\(\\) needs a list of \\(key, value\\) tuples"):
        run("let m = map_of([1, 2])")
    with pytest.raises(TernError, match="'==' between map and map"):
        run("let m = map_new()\nprint(m == m)")


# ------------------------------------------------------------------ static errors (compiler)


@pytest.mark.parametrize("src, msg", [
    ("let m = map_new()\nmap_set(m, 1.5, 1)", "map key: float is not hashable"),
    ("let m = map_new()\nmap_set(m, [1], 1)", "map key: list[int] is not hashable"),
    ("let s = set_new()\nset_add(s, (1, 2.5))", "set element: float is not hashable (in (int, float))"),
    ("let m = map_new()\nmap_set(m, map_new(), 1)", "is not hashable"),
    ("let m = map_new()\nmap_set(m, decimal(1), 1)", "map key: decimal is not hashable"),
    ("type B = { f: fn(int) -> int }\nlet m = map_new()\nfn g(x) { return x }\nmap_set(m, B { f: g }, 1)",
     "is not hashable (in B)"),
    ("fn mk() { return map_new() }\nlet m = mk()\nmap_set(m, 0.5, 1)", "map key: float is not hashable"),
    ("let m = map_new()\nmap_set(m, 1, 1)\nprint(m)", "print is not defined on map[int, int]"),
    ("let m = map_new()\nmap_set(m, 1, 1)\nprint(m == m)", "'==' is not defined on map[int, int]"),
    ("let m = map_new()\nmap_set(m, 1, 1)\nmap_set(m, \"a\", 1)", "type mismatch"),
    ("print(map_get(map_of([(1, 2)])))", "map_get() takes 2 arguments, got 1"),
    ("print(map_has(set_new(), 1))", "type mismatch: set[?] vs map[?, ?]"),
    ("let m = map_new()\nmap_set(m, 1, 2)\nprint(m[1])", "cannot index map[int, int]"),
    ("let m = map_new()\nfn f() { map_set(m, 1, 2) }\nlet t = spawn f()\njoin(t)", "would share the map 'm'"),
    ("let s = set_new()\nfn f() { return len(s) }\nlet t = spawn f()\njoin(t)", "would share the set 's'"),
    ("let c = chan()\nlet m = map_of([(1, [2])])\nsend(c, m)", "cannot cross a task boundary"),
    ("let c = chan()\nsend(c, [set_of([1])])", "cannot cross a task boundary"),
    ("let c = chan()\nsend(c, (1, set_of([1])))", "cannot cross a task boundary"),
])
def test_compile_errors(src, msg):
    with pytest.raises(TernError) as e:
        compile_source(src)
    assert msg in str(e.value)


# ------------------------------------------------------------------ compiled == interpreted

PROGRAMS = {
    "basics": """
let m = map_of([("a", 1), ("b", 2)])
map_set(m, "c", 3)
map_set(m, "a", 10)
print(len(m), map_get(m, "a"), map_get(m, "z"), map_get_or(m, "z", 0), map_has(m, "b"))
print(map_remove(m, "b"), map_remove(m, "b"), len(m))
map_set(m, "b", 7)
let items = map_items(m)
let i = 0
while i < len(items) {
    let (k, v) = items[i]
    print(k, v, map_keys(m)[i], map_values(m)[i], items[i])
    i = i + 1
}
let s = set_of([3, 1, 3, 2])
set_add(s, 1)
print(len(s), set_has(s, 2), set_has(s, 5), set_items(s)[0], set_remove(s, 3), set_items(s)[0])
let lm = map_new()
map_set(lm, true, 1)
map_set(lm, unknown, 2)
map_set(lm, false, 3)
let tm = map_of([('+', "p"), ('-', "m"), ('0', "z")])
print(map_get_or(lm, unknown, 0), map_keys(lm)[2], map_get(tm, '0'), len(map_of([])) + len(set_of([])))
""",
    "generic": """
fn counts(xs) {
    let m = map_new()
    let i = 0
    while i < len(xs) {
        map_set(m, xs[i], map_get_or(m, xs[i], 0) + 1)
        i = i + 1
    }
    return m
}
fn show_counts(m) {
    let items = map_items(m)
    let i = 0
    while i < len(items) {
        let (k, n) = items[i]
        print(k, n)
        i = i + 1
    }
}
show_counts(counts([3, 1, 3, 3, 2, 1]))
show_counts(counts(["b", "a", "b", ""]))
show_counts(counts([(1, '+'), (1, '-'), (1, '+')]))
let groups = map_new()
let i = 0
while i < 10 {
    let k = i % 3
    if map_has(groups, k) == false { map_set(groups, k, []) }
    push(unwrap_or(map_get(groups, k), []), i)
    i = i + 1
}
let g = map_values(groups)
print(len(g[0]), len(g[1]), len(g[2]), g[1][2], map_keys(groups)[1])
let a = map_new()
let b = a
map_set(b, "x", 1.5)
print(len(a), map_get_or(a, "x", 0.0))
""",
    "user_types": """
type P = { x: int, y: int }
type Shape = Circle(int) | Rect(int, int) | Empty
type Tree[a] = Leaf | Node(Tree[a], a, Tree[a])
let m = map_new()
map_set(m, P { x: 1, y: 2 }, "a")
map_set(m, P { x: 1, y: 2 }, "b")
map_set(m, P { x: 2, y: 1 }, "c")
print(len(m), map_get_or(m, P { x: 1, y: 2 }, "?"), map_keys(m)[1])
let sh = set_of([Circle(1), Empty, Rect(1, 2), Circle(1), Rect(2, 1), Empty, Rect(1, 2)])
print(len(sh), set_items(sh)[3], set_has(sh, Rect(2, 1)), set_has(sh, Circle(2)))
let tr = map_new()
map_set(tr, Node(Leaf, "a", Node(Leaf, "b", Leaf)), 1)
map_set(tr, Node(Leaf, "a", Leaf), 2)
map_set(tr, Leaf, 3)
map_set(tr, Node(Leaf, "a", Node(Leaf, "b", Leaf)), 4)
print(len(tr), map_get(tr, Node(Leaf, "a", Node(Leaf, "b", Leaf))), map_get(tr, Node(Leaf, "b", Leaf)))
let nested = map_new()
map_set(nested, (Some((1, "x")), true), 1)
map_set(nested, (Some((1, "y")), true), 2)
map_set(nested, (None, false), 3)
print(map_get_or(nested, (Some((1, "y")), true), 0), map_get_or(nested, (None, false), 0), map_get_or(nested, (None, true), 0))
""",
    "order": """
let m = map_new()
let i = 0
while i < 3000 {
    map_set(m, (i * 7919) % 3001, str(i))
    i = i + 1
}
i = 0
while i < 3000 {
    if i % 4 == 0 { map_remove(m, (i * 7919) % 3001) }
    i = i + 1
}
i = 0
while i < 400 {
    map_set(m, i, "again")
    i = i + 1
}
let ks = map_keys(m)
let vs = map_values(m)
let h = 0
i = 0
while i < len(ks) {
    h = (h * 31 + ks[i]) % 1000000007
    i = i + 1
}
print(len(m), ks[0], vs[0], ks[len(ks) - 1], vs[len(vs) - 1], h)
let s = set_new()
i = 0
while i < 2000 {
    set_add(s, "k" + str(i % 700))
    if i % 5 == 0 { set_remove(s, "k" + str(i % 300)) }
    i = i + 1
}
let it = set_items(s)
print(len(s), it[0], it[len(it) - 1])
""",
    "missing_key_error": """
let m = map_of([(1, "one")])
print(map_get_or(m, 1, "?"))
print(unwrap_or(map_get(m, 2), "none"))
let l = map_keys(m)
print(l[1])
""",
}


@native_only
@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_compiled_matches_interpreter(name, tmp_path):
    src = PROGRAMS[name]
    want = interpret(src)
    assert want[0]
    assert native(src, tmp_path) == want


@native_only
@pytest.mark.parametrize("name", ["generic", "user_types", "order"])
def test_gc_stress(name, tmp_path):
    src = PROGRAMS[name]
    assert native(src, tmp_path, stress=True) == interpret(src)


TASKS = """
fn worker(c, c2, out) {
    let m = recv(c)
    map_set(m, "w", 99)
    send(out, len(m))
    let s = recv(c2)
    send(out, len(set_items(s)))
}
fn build(n) {
    let m = map_new()
    let i = 0
    while i < n {
        map_set(m, i, str(i))
        i = i + 1
    }
    return m
}
let c = chan()
let c2 = chan()
let out = chan()
let m = map_of([("a", 1), ("b", 2)])
let t = spawn worker(c, c2, out)
send(c, m)
map_set(m, "z", 3)
print(recv(out), len(m), map_has(m, "w"))
send(c2, set_of([1, 2, 3]))
print(recv(out))
join(t)
let t2 = spawn build(1000)
let big = join(t2)
print(len(big), map_get_or(big, 999, "?"), map_keys(big)[500])
"""


@native_only
def test_maps_cross_tasks_by_copy(tmp_path):
    want = interpret(TASKS)
    assert want == ("3 3 false\n3\n1000 999 500\n", 0)
    assert native(TASKS, tmp_path) == want


@native_only
def test_many_keys(tmp_path):
    """100k int keys and 5000 string keys in compiled code (the interpreter is too slow for this
    size; the expected output comes from a Python dict, which has the same insertion order)."""
    src = """
let m = map_new()
let i = 0
while i < 100000 {
    map_set(m, i * 7919 % 1000003, i)
    i = i + 1
}
let removed = 0
i = 0
while i < 100000 {
    if i % 3 == 0 {
        if map_remove(m, i * 7919 % 1000003) { removed = removed + 1 }
    }
    i = i + 1
}
let s = 0
let hits = 0
i = 0
while i < 200000 {
    let v = map_get_or(m, i * 7919 % 1000003, -1)
    if v >= 0 {
        s = s + v
        hits = hits + 1
    }
    i = i + 1
}
let ks = map_keys(m)
print(len(m), removed, hits, s, ks[0], ks[len(ks) - 1])
let words = map_new()
i = 0
while i < 50000 {
    let w = "w" + str(i % 5000)
    map_set(words, w, map_get_or(words, w, 0) + 1)
    i = i + 1
}
print(len(words), map_get_or(words, "w42", 0), map_keys(words)[4999])
"""

    def bmod(a, b):  # tern's balanced %
        r = a % b
        return r - b if r > b // 2 else r

    d = {}
    for i in range(100000):
        d[bmod(i * 7919, 1000003)] = i
    removed = 0
    for i in range(0, 100000, 3):
        removed += d.pop(bmod(i * 7919, 1000003), None) is not None
    vals = [d.get(bmod(i * 7919, 1000003), -1) for i in range(200000)]
    hits = [v for v in vals if v >= 0]
    ks = list(d)
    words = {}
    for i in range(50000):
        w = f"w{bmod(i, 5000)}"
        words[w] = words.get(w, 0) + 1
    want = (f"{len(d)} {removed} {len(hits)} {sum(hits)} {ks[0]} {ks[-1]}\n"
            f"{len(words)} {words['w42']} {list(words)[4999]}\n")
    assert native(src, tmp_path) == (want, 0)
