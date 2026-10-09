"""Prelude collections: sorting, list utilities, Deque, Heap, and the pop / fail builtins.
Differential: the compiled program's stdout and exit code must equal the interpreter's, and the
results are checked against Python references (sorted() is stable, heapq, collections.deque)."""

import collections
import os
import heapq
import platform
import random
import shutil
import subprocess

import pytest

from tern.compiler import build
from tern.interp import Interpreter
from tern.runtime import TernError
from tern.stdlib import TernExit

pytestmark = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)


# 10^5 items compiled (n log n sanity); fewer when every allocation collects (TERN_GC_STRESS) and
# in the interpreter
BIG = 2000 if os.environ.get("TERN_GC_STRESS") else 100000
INTERP_BIG = min(BIG, 20000)


def interpret(src, argv=()):
    out = []
    err = None
    try:
        Interpreter(out=out.append, argv=argv).run(src)
        code = 0
    except TernError as e:
        code, err = 1, str(e)
    except TernExit as e:
        code = e.code & 0xFF
    return "".join(line + "\n" for line in out), code, err


def native(src, tmp_path, argv=()):
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(exe), *argv], capture_output=True, text=True,
                       timeout=90)
    return r.stdout, r.returncode, r.stderr


def same(src, tmp_path, argv=()):
    """Both implementations' output (which must be equal), as a list of lines."""
    out, code, _ = interpret(src, argv)
    nout, ncode, nerr = native(src, tmp_path, argv)
    assert (nout, ncode) == (out, code), nerr
    assert code == 0
    return out.splitlines()


def tern_list(xs):
    return "[" + ", ".join(xs) + "]"


def show_floats(xs):
    return [repr(x) for x in xs]


PRINT_ALL = "fn print_all(l) {\n    let i = 0\n    while i < len(l) {\n        print(l[i])\n        i = i + 1\n    }\n}\n"


# ------------------------------------------------------------ sorting


def test_sort_every_ordered_type(tmp_path):
    src = PRINT_ALL + """
let a = [5, -3, 0, 12, -3, 7]
sort(a)
print_all(a)
let s = ["pear", "Fig", "apple", "", "äpfel", "app"]
sort(s)
print_all(s)
let f = [2.5, -0.5, 1.0, -7.25]
sort(f)
print_all(f)
let t = ['+', '-', '0', '-']
sort(t)
print_all(t)
let r = [rational(1, 3), rational(-1, 2), rational(1, 4)]
sort(r)
print_all(r)
let d = sorted([decimal("0.3"), decimal("0.1"), decimal("0.2")])
print_all(d)
let tf = sorted([tfloat(2), tfloat(-1), tfloat(1)])
print(int(tf[0]), int(tf[1]), int(tf[2]))
print(is_sorted(a), is_sorted([2, 1]), is_sorted(range(0)))
"""
    lines = same(src, tmp_path)
    want = [str(x) for x in sorted([5, -3, 0, 12, -3, 7])]
    want += sorted(["pear", "Fig", "apple", "", "äpfel", "app"], key=lambda w: w.encode())
    want += show_floats(sorted([2.5, -0.5, 1.0, -7.25]))
    want += ["'-'", "'-'", "'0'", "'+'"]
    want += ["-1/2", "1/4", "1/3", "0.1", "0.2", "0.3", "-1 1 2", "true false true"]
    assert lines == want


def test_sort_by_key_reverse_and_search(tmp_path):
    src = PRINT_ALL + """
fn desc(a, b) { return b <=> a }
let l = [3, 1, 2, 3]
sort_by(l, desc)
print_all(l)
fn by_len(w) { return len(w) }
let ws = ["ccc", "a", "bb", "dd", "e", "fff"]
sort_key(ws, by_len)
print_all(ws)
let r = reversed(ws)
reverse(ws)
print(list_eq(r, ws), ws[0], len(reversed(range(0))))
let s = sorted([9, 4, 4, 4, 1, 7])
print(binary_search(s, 4), binary_search(s, 5), binary_search(s, 9), binary_search(s, 0), binary_search(range(0), 1))
print(lower_bound(s, 4), lower_bound(s, 5), lower_bound(s, 100), lower_bound(s, -1))
print(binary_search_by(sorted_by([1, 5, 3], desc), 3, desc))
print(cmp_then('0', '-'), cmp_then('+', '-'), cmp_then('0', '0'))
let o = [4, 2]
let c = sorted(o)
print(o[0], c[0])
"""
    lines = same(src, tmp_path)
    assert lines == ["3", "3", "2", "1", "a", "e", "bb", "dd", "ccc", "fff", "true fff 0",
                     "Some(1) None Some(5) None None", "1 4 6 0", "Some(1)", "'-' '+' '0'", "4 2"]


def test_sort_stability_and_identical_comparisons(tmp_path):
    """Equal keys keep their order (sorted() is stable too), and both implementations call the
    comparator on the same pairs in the same order: a counting comparator and an inconsistent
    one give the same results."""
    rng = random.Random(5)
    n = 300
    keys = [rng.randint(0, 6) for _ in range(n)]
    pairs = ", ".join(f"({k}, {i})" for i, k in enumerate(keys))
    src = f"""
let ps = [{pairs}]
let calls = 0
fn by_key(p, q) {{
    calls = calls + 1
    return p.0 <=> q.0
}}
let a = sorted_by(ps, by_key)
let i = 0
let line = ""
while i < len(a) {{
    line = line + str(a[i].1) + " "
    i = i + 1
}}
print(line)
print(calls)
fn first(p) {{ return p.0 }}
let b = copy(ps)
sort_key(b, first)
print(list_eq(a, b))
let tick = 0
fn wobbly(x, y) {{
    tick = tick + 1
    if tick % 3 == 0 {{ return '+' }}
    return x.1 <=> y.1
}}
sort_by(b, wobbly)
line = ""
i = 0
while i < len(b) {{
    line = line + str(b[i].1) + " "
    i = i + 1
}}
print(line, tick)
"""
    lines = same(src, tmp_path)
    want = [i for _, i in sorted(((k, i) for i, k in enumerate(keys)), key=lambda p: p[0])]
    assert lines[0].split() == [str(i) for i in want]
    assert int(lines[1]) <= n * 9  # n log2 n comparisons at most
    assert lines[2] == "true"


def test_sort_large(tmp_path):
    """10^5 items: merge sort's n log n (interpreted sort / sort_key use Python's sort when the
    order is plain <=>; the compiled sort_by is tern code)."""
    src = """
rand_seed(11)
let n = parse_int(args()[0])
let l = []
let i = 0
while i < n {
    push(l, rand_int(-1000000, 1000000))
    i = i + 1
}
let s = sorted(l)
fn neg(x) { return -x }
let k = copy(l)
sort_key(k, neg)
print(is_sorted(s), s[0], s[n - 1], k[0] == s[n - 1], len(s))
let h = 0
i = 0
while i < n {
    h = (h * 31 + s[i]) % 1000000007
    i = i + 1
}
print(h)
"""
    out, code, err = interpret(src, [str(INTERP_BIG)])
    assert code == 0, err
    nout, ncode, nerr = native(src, tmp_path, [str(INTERP_BIG)])
    assert (nout, ncode) == (out, 0), nerr
    assert out.split()[0] == "true"
    nout, ncode, nerr = native(src, tmp_path, [str(BIG)])
    assert ncode == 0 and nout.split()[0] == "true" and nout.split()[-2] == str(BIG), nerr
    by = """
rand_seed(3)
let l = []
let i = 0
while i < BIG {
    push(l, rand_int(0, 50))
    i = i + 1
}
fn desc(a, b) { return b <=> a }
sort_by(l, desc)
print(is_sorted(reversed(l)), l[0], l[BIG - 1])
"""
    nout, ncode, nerr = native(by.replace("BIG", str(BIG)), tmp_path)
    assert (nout, ncode) == ("true 50 0\n", 0), nerr


def test_sort_errors():
    out, code, err = interpret("let l = [[2], [1]]\nprint(1)\nsort(l)\n")
    assert code == 1 and err == "3:5: '<=>' between list and list"
    out, code, err = interpret("fn bad(a, b) { return 1 }\nsort_by([2, 1], bad)\n")
    assert code == 1 and "comparator must return a trit, got int" in err and err.startswith("2:8: ")


# ------------------------------------------------------------ list utilities


def test_list_utilities(tmp_path):
    src = PRINT_ALL + """
print(sum(range(10)), sum([]), len(range(0)), len(range(-3)))
print(min_of([3, -1, 2]), max_of(["b", "c", "a"]), min_of(range(0)), max_of([2.5]))
print(index_of([4, 5, 5], 5), index_of([4], 9), has([1, 2], 2), has(["a"], "b"))
let z = zip([1, 2, 3], ["a", "b"])
print(len(z), z[0], z[1])
fn dbl(x) { return x * 2 }
fn odd(x) { return x % 2 != 0 }
fn add(a, b) { return a + b }
print_all(map(filter(range(7), odd), dbl))
print(fold(range(5), 100, add), fold(["x", "y"], "", add))
let a = [1, 2]
let b = concat(a, [3])
extend(a, [7, 8])
print(len(a), a[3], len(b), b[2])
let s = slice([10, 20, 30, 40], 1, 3)
print(len(s), s[0], s[1], len(slice(s, 2, 2)))
print(list_eq([1, 2], [1, 2]), list_eq([1], [1, 2]), list_eq(["a"], ["b"]))
let q = [1, 2, 3]
print(pop(q), pop(q), len(q), q[0])
let c = copy(q)
push(c, 9)
print(len(q), len(c))
print(str((1, "a")), str(Some(Some(2))), format("{} and {}", None, Ok(1.5)))
"""
    lines = same(src, tmp_path)
    assert lines == ["45 0 0 0", "Some(-1) Some(\"c\") None Some(2.5)", "Some(1) None true false",
                     "2 (1, \"a\") (2, \"b\")", "2", "6", "10", "110 xy", "4 8 3 3", "2 20 30 0",
                     "true false false", "3 2 1 1", "1 2", "(1, \"a\") Some(Some(2)) None and Ok(1.5)"]


@pytest.mark.parametrize("src,msg", [
    ("print(1)\nprint(len(slice([1, 2], 1, 3)))\n", "slice(1, 3) out of range for length 2"),
    ("let l = [1]\npop(l)\npop(l)\n", "pop from an empty list"),
    ("panic(\"stop \" + str(3))\n", "stop 3"),
    ("let d = deque_new()\ndeque_push_back(d, 1)\nprint(deque_get(d, 1))\n", "deque index 1 out of range for length 1"),
])
def test_runtime_errors(src, msg, tmp_path):
    out, code, err = interpret(src)
    assert code == 1 and err.endswith(msg)
    line = src.count("\n")
    assert err.startswith(f"{line}:"), err  # the user's call, not a line in the prelude
    nout, ncode, nerr = native(src, tmp_path)
    assert (nout, ncode) == (out, 1) and nerr.strip() == f"error: {err}"  # the same position


def test_user_definitions_win(tmp_path):
    """A program's own sort / map is used; prelude functions keep using their private helpers."""
    src = """
fn map(l, f) { return "mine" }
fn sort(l) { return "my sort" }
fn cmp3(a, b) { return a <=> b }
let l = [3, 1, 2]
sort_by(l, cmp3)
print(map([1], cmp3), sort(l), sorted([5, 4])[0], l[0])
"""
    assert same(src, tmp_path) == ["mine my sort 4 1"]


# ------------------------------------------------------------ Deque and Heap vs Python


def random_deque_ops(seed, n):
    """(op, value) pairs; op 5 / 6 (get / set) carry an index valid at that point."""
    rng, size, ops = random.Random(seed), 0, []
    for _ in range(n):
        op = rng.choice([0, 0, 1, 1, 2, 3, 4, 5, 6])
        if op in (5, 6) and size == 0:
            op = 0
        v = rng.randrange(size) if op in (5, 6) else rng.randint(-50, 50)
        size += 1 if op in (0, 1) else -1 if op in (2, 3) and size else 0
        ops.append((op, v))
    return ops


def test_deque_random_ops(tmp_path):
    ops = random_deque_ops(1, 600)
    src = """
let ops = OPS
let d = deque_new()
let i = 0
while i < len(ops) {
    let op = ops[i]
    if op.0 == 0 { deque_push_back(d, op.1) }
    if op.0 == 1 { deque_push_front(d, op.1) }
    if op.0 == 2 { print(deque_pop_back(d)) }
    if op.0 == 3 { print(deque_pop_front(d)) }
    if op.0 == 4 { print(deque_front(d), deque_back(d), deque_len(d)) }
    if op.0 == 5 { print(deque_get(d, op.1)) }
    if op.0 == 6 { deque_set(d, op.1, i) }
    i = i + 1
}
let rest = deque_list(d)
print(len(rest), sum(rest))
""".replace("OPS", "[" + ", ".join(f"({a}, {b})" for a, b in ops) + "]")
    lines = same(src, tmp_path)
    d, want = collections.deque(), []

    def some(x):
        return f"Some({x})"

    for i, (op, v) in enumerate(ops):
        if op == 0:
            d.append(v)
        elif op == 1:
            d.appendleft(v)
        elif op == 2:
            want.append(some(d.pop()) if d else "None")
        elif op == 3:
            want.append(some(d.popleft()) if d else "None")
        elif op == 4:
            want.append(f"{some(d[0]) if d else 'None'} {some(d[-1]) if d else 'None'} {len(d)}")
        elif op == 5:
            want.append(str(d[v]))
        else:
            d[v] = i
    want.append(f"{len(d)} {sum(d)}")
    assert lines == want


def heap_program(ops, by=False):
    head = "fn later(a, b) { return cmp_then(b.0 <=> a.0, a.1 <=> b.1) }\nlet h = heap_by(later)\n" if by \
        else "let h = heap_new()\n"
    return head + """let ops = OPS
let i = 0
let out = ""
while i < len(ops) {
    let op = ops[i]
    if op.0 == 0 { heap_push(h, PUSHED) }
    if op.0 == 1 { out = out + str(heap_pop(h)) + " " }
    if op.0 == 2 { out = out + str(heap_peek(h)) + "/" + str(heap_len(h)) + " " }
    i = i + 1
}
print(out)
let rest = 0
while heap_len(h) > 0 { rest = rest + 1 + 0 * len(str(heap_pop(h))) }
print(rest)
""".replace("OPS", "[" + ", ".join(f"({a}, {b})" for a, b in ops) + "]").replace(
        "PUSHED", "(op.1, i)" if by else "op.1")


def random_heap_ops(seed, n, lo=-20, hi=20):
    rng = random.Random(seed)
    return [(rng.choice([0, 0, 0, 1, 1, 2]), rng.randint(lo, hi)) for _ in range(n)]


def test_heap_random_ops(tmp_path):
    ops = random_heap_ops(2, 500)
    lines = same(heap_program(ops), tmp_path)
    h, want = [], []
    for op, v in ops:
        if op == 0:
            heapq.heappush(h, v)
        elif op == 1:
            want.append(f"Some({heapq.heappop(h)})" if h else "None")
        else:
            want.append(f"{f'Some({h[0]})' if h else 'None'}/{len(h)}")
    assert lines == [" ".join(want) + " ", str(len(h))]


def test_heap_with_comparator_and_ties(tmp_path):
    """A max-heap on the first item, ties by push order: pops equal Python's order exactly."""
    ops = random_heap_ops(3, 400, 0, 4)
    lines = same(heap_program(ops, by=True), tmp_path)
    h, want = [], []
    for i, (op, v) in enumerate(ops):
        if op == 0:
            heapq.heappush(h, (-v, i))
        elif op == 1:
            want.append(f"Some(({-h[0][0]}, {heapq.heappop(h)[1]}))" if h else "None")
        else:
            want.append(f"{f'Some(({-h[0][0]}, {h[0][1]}))' if h else 'None'}/{len(h)}")
    assert lines == [" ".join(want) + " ", str(len(h))]


def test_heap_large_compiled(tmp_path):
    """Heap sort of 10^5 items, compiled: n log n, and the order is right."""
    src = """
rand_seed(9)
let h = heap_new()
let i = 0
while i < BIG {
    heap_push(h, rand_int(-1000000, 1000000))
    i = i + 1
}
let out = []
while heap_len(h) > 0 { push(out, unwrap_or(heap_pop(h), 0)) }
print(len(out), is_sorted(out))
let d = deque_new()
i = 0
while i < BIG {
    deque_push_front(d, i)
    deque_push_back(d, i)
    i = i + 1
}
let s = 0
while deque_len(d) > 0 { s = s + unwrap_or(deque_pop_front(d), 0) - unwrap_or(deque_pop_back(d), 0) }
print(s)
"""
    nout, ncode, nerr = native(src.replace("BIG", str(BIG)), tmp_path)
    assert (nout, ncode) == (f"{BIG} true\n0\n", 0), nerr
