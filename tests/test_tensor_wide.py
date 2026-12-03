"""int128 tensors (docs/LANGUAGE.md §31 "Wide integers"): exact wide sums (tsum(cast(x, "int128")), fused
into one pass) and the arithmetic on them, as the integer parameter rule's normalizers need
(examples/int_params.tern). The interpreter against Python ints, compiled == interpreted at the
extremes (near +-2^127), fused == unfused, independence of TERN_THREADS, errors."""

import math
import os

import numpy as np

from tern.check import check_source
from test_tensors import compiled, interpret, native, run, same

M128 = 1 << 128


def w(x):
    return ((x + (1 << 127)) % M128) - (1 << 127)


def parts(v):
    """v (a signed 128-bit int) as (h, m, l): v = h 2^84 + m 2^42 + l, 0 <= m, l < 2^42 (tern ints)."""
    l = v & ((1 << 42) - 1)
    m = (v >> 42) & ((1 << 42) - 1)
    return v >> 84, m, l


def build(name, vals):
    """tern code making an int128 tensor `name` holding vals."""
    hs, ms, ls = zip(*(parts(v) for v in vals))
    t = lambda xs: f'cast(tensor({list(xs)}, "int64"), "int128")'
    return f"let {name} = shl({t(hs)}, 84) + shl({t(ms)}, 42) + {t(ls)}\n"


def extremes(rng, n):
    top = (1 << 127) - 1
    special = [0, 1, -1, 2, top, -top - 1, top - 1, -top, 1 << 126, -(1 << 126), (1 << 64) - 1, 1 << 64, -(1 << 64),
               (1 << 63) - 1, -(1 << 63), 1 << 63, 3 ** 40, -(3 ** 40)]
    rand = [int(rng.integers(-(1 << 62), 1 << 62)) << int(rng.integers(0, 66)) for _ in range(n - len(special))]
    return [w(v) for v in special + rand]


def show(xs):
    return "[" + ", ".join(str(x) for x in xs) + "]"


def values(line):
    """The elements of a printed rank-1 tensor."""
    return [int(v) for v in line.split(": [", 1)[1].rstrip("]>").split(", ")]


def test_interpreter_matches_python_ints():
    rng = np.random.default_rng(1)
    a = extremes(rng, 40)
    b = list(reversed(extremes(rng, 40)))
    exprs = ["a + b", "a - b", "a * b", "floordiv(a, nz)", "a / nz", "isqrt(max(a, 0))", "bitlen(a)", "shl(a, 5)",
             "rshr(a, 70)", 'cast(a, "int64")', 'cast(a, "int8")', "-a", "abs(a)"]
    src = build("a", a) + build("b", b) + "let nz = where(eq(b, 0), 1, b)\n" + "".join(f"print({e})\n" for e in exprs)
    src += "print(tsum(reshape(a, [4, 10])), a[4], a[5])\n"
    out = run(src)
    nz = [y if y else 1 for y in b]

    def bdiv(x, y):
        q, r = divmod(abs(x), abs(y))
        q += 2 * r > abs(y)
        return q if (x < 0) == (y < 0) else -q
    vals = [values(line) for line in out[:-1]]
    assert vals[0] == [w(x + y) for x, y in zip(a, b)]
    assert vals[1] == [w(x - y) for x, y in zip(a, b)]
    assert vals[2] == [w(x * y) for x, y in zip(a, b)]
    assert vals[3] == [w(x // y) for x, y in zip(a, nz)]
    assert vals[4] == [w(bdiv(x, y)) for x, y in zip(a, nz)]
    assert vals[5] == [math.isqrt(max(x, 0)) for x in a]
    assert vals[6] == [abs(x).bit_length() for x in a]
    assert vals[7] == [w(x << 5) for x in a]
    assert vals[8] == [(x >> 70) + ((x >> 69) & 1) for x in a]
    assert vals[9] == [min(max(x, -(1 << 63)), (1 << 63) - 1) for x in a]
    assert vals[10] == [min(max(x, -128), 127) for x in a]
    assert vals[11] == [w(-x) for x in a] and vals[12] == [w(abs(x)) for x in a]
    sums = [w(sum(a[10 * i:10 * i + 10])) for i in range(4)]
    from tern.runtime import wrap
    assert out[-1] == f"<tensor int128 [4]: {show(sums)}> {wrap(a[4])} {wrap(a[5])}"


@native
def test_compiled_equals_interpreted_at_the_extremes(tmp_path):
    rng = np.random.default_rng(2)
    a = extremes(rng, 24)
    b = list(reversed(extremes(rng, 24)))
    src = build("a", a) + build("b", b) + """
let nz = where(eq(b, 0), 1, b)
let r = reshape(a, [4, 6])
fn p(t: tensor[int128, 1]) {
    for i in 0..4 { print(t[6 * i..6 * i + 6]) }
}
p(a + b)
p(a - b)
p(a * b)
p(-a)
p(abs(a))
p(sign(a))
p(floordiv(a, nz))
p(a / nz)
p(floordiv(a, 3))
p(min(a, b))
p(max(a, b))
p(clamp(a, -1000, 1000))
p(isqrt(max(a, 0)))
p(bitlen(a))
for s in [0, 1, 5, 63, 64, 65, 126, 127, 128, 200] {
    p(shl(a, s))
    p(rshr(a, s))
}
p(shl(a, cast(abs(floordiv(b, shl(cast(tensor([1], "int64"), "int128"), 121))), "int64")))
p(cast(cast(a, "int64"), "int128"))
p(cast(cast(a, "int32"), "int128"))
p(cast(cast(a, "trit"), "int128"))
print(lt(a, b), le(a, b), gt(a, b), ge(a, b), eq(a, b), ne(a, b), gt(a, 0), lt(a, -5))
p(where(gt(a, b), a, b))
p(where(gt(a, 0), a, 7))
print(tsum(r), tmax(r), tmin(r), targmax(r))
print(tsum(a[0..6]), tmax(a[0..6]), tmin(a[0..6]), targmax(a[0..6]), a[4], a[5], a[6])
print(tsum(cast(transpose(reshape(cast(a, "int64"), [4, 6])), "int128")))
print(a == b, a == a, a != b, zeros("int128", [2]), tensor([[1, -2]], "int128"))
let z = zeros("int128", [2, 6])
z[1] = a[0..6]
z[0] = tensor([5], "int128")
let y = zeros("int128", [3])
y[2] = -7
print(z[1], z[0], y, contiguous(transpose(z))[2], take(a, tensor([4, 5], "int64")))
"""
    out = same(src, tmp_path)
    assert "error" not in out


@native
def test_wide_sums_fused_threads(tmp_path):
    """tsum(cast(x, "int128")) of a chain (fused: one pass, an int128 accumulator per row) and of a leaf
    (rt_t_reduce op 4), exact where an int64 sum wraps: compiled fused == unfused == interpreted, for
    1, 3 and 10 threads; the sums against numpy (object)."""
    rng = np.random.default_rng(3)
    g = rng.integers(-(1 << 31) + 1, 1 << 31, (6, 50000))
    g[0] = (1 << 31) - 1
    g[1] = -(1 << 31) + 1
    x = rng.integers(-(1 << 63), (1 << 63) - 1, (3, 70000), dtype=np.int64)
    np.save(tmp_path / "g.npy", g.astype(np.int32))
    np.save(tmp_path / "x.npy", x)
    src = f"""
let g = load_tensor("{tmp_path}/g.npy", "int32", 2)
let x = load_tensor("{tmp_path}/x.npy", "int64", 2)
let s = tsum(cast(cast(g, "int64") * cast(g, "int64"), "int128"))
print(s)
print(tsum(cast(x, "int128")), tsum(cast(g, "int128")), tsum(cast(x[0], "int128")))
print(tsum(cast(rshr(cast(g, "int64") * cast(g, "int64"), 24), "int128")))
print(floordiv(shl(s, 8), 50000), tsum(s))
"""
    want = interpret(src)
    sq = (g.astype(object) ** 2).sum(axis=1)
    assert want[0].splitlines()[0] == f"<tensor int128 [6]: {show(sq)}>"
    assert f"<tensor int128 [3]: {show(x.astype(object).sum(axis=1))}>" in want[0]
    import tern.tensor_types as TY
    old = TY.FUSE_OFF
    try:
        for threads, off in (("1", False), ("3", False), ("10", False), ("10", True)):
            TY.FUSE_OFF = off
            assert compiled(src, tmp_path, {"TERN_THREADS": threads}) == want, (threads, off)
    finally:
        TY.FUSE_OFF = old


@native
def test_checker_and_runtime_errors(tmp_path):
    for src, msg in [
        ('let a = zeros("int128", [2])\nprint(a @ a)', "'@' between"),
        ('let a = zeros("int128", [2])\nprint(cast(a, "float64"))', "int128 converts only to and from the integer"),
        ('let a = zeros("float32", [2])\nprint(cast(a, "int128"))', "int128 converts only to and from the integer"),
        ('let a = zeros("int128", [2])\nprint(cast(a, "q8"))', "int128 converts only to and from the integer"),
        ('let a = zeros("int128", [2])\nprint(to_ints(a))', "to_ints() is not defined on tensor[int128, 1]"),
        ('let a = zeros("int128", [2])\nprint(iexp(a))', "iexp() is not defined on int128 tensors"),
        ('let a = zeros("int128", [2])\nprint(a & a)', "needs dtype trit"),
        ('let a = load_tensor("x.npy", "int128", 1)', "load_tensor() is not defined on int128 tensors"),
        ('let a = zeros("int64", [2])\nprint(take(a, zeros("int128", [1])))', "not int128"),
    ]:
        errs = check_source(src)
        assert errs and msg in errs[0].message, (src, errs)
    for src, msg in [('print(zeros("int128", [2]) / 0)', "division by zero"),
                     ('print(floordiv(tensor([5], "int128"), zeros("int128", [1])))', "division by zero"),
                     ('print(isqrt(tensor([-3], "int128")))', "isqrt: negative argument -3"),
                     ('print(shl(tensor([1], "int128"), -1))', "shl: negative shift -1"),
                     ('save_tensor("/tmp/never.npy", zeros("int128", [2]))', "save_tensor() is not defined on int128")]:
        out, code = interpret(src)
        assert code == 1 and msg in out, (src, out)
        got, code2 = compiled(src, tmp_path)
        assert code2 != 0 and msg in got, (src, got)


@native
def test_assign_wide_views_and_saturation(tmp_path):
    src = build("a", extremes(np.random.default_rng(91), 25)) + '''
let b = zeros("int128", [5, 5])
assign(transpose(b), reshape(a, [5, 5]))
print(b)
assign(b[1..5], b[0..4])
print(b)
let narrow = zeros("int64", [5, 5])
assign(narrow, cast(b, "int64"))
print(narrow)
let small = zeros("int8", [5, 5])
assign(transpose(small), cast(b, "int8"))
print(small)
assign(b[2..4], tensor([-17], "int128"))
print(b)
'''
    expected = interpret(src)
    assert expected[1] == 0
    assert compiled(src, tmp_path, {"TERN_GC_STRESS": "1"}) == expected
