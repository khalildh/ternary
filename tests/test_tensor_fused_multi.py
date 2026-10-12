"""`fused { ... }` blocks (docs/LANGUAGE.md §31 "Several outputs from one pass") and rand32 inside fused passes.

A fused block's lets, assigns and final value are one pass (tern/tensor_types.py fused_block, tern/rt_tensor.c
rt_t_fused_multi): new tensors, stores into existing tensors and reductions over the last axis. The interpreter
runs the block statement by statement; compiled fused == compiled unfused (TERN_FUSE=0) == interpreted, for
TERN_THREADS 1 / 3 / 10 (integer reductions split rows over work items, float ones keep whole rows), on the GPU
(TERN_DEVICE=gpu), with stores into views, stores that alias what the block reads, and errors at the operator
that fails. rand32 in a fused expression is computed per element from its index, never materialized."""

import os
import subprocess

import numpy as np
import pytest

from tern.check import check_source
from tern.compiler import compile_source
from test_tensors import compiled, interpret, native

import tern.tensor_types as TY


def asm(src):
    return compile_source(src)


def all_modes(src, tmp_path, threads=("1", "3", "10"), extra_env=None):
    """interpreted == compiled fused (each thread count) == compiled unfused; returns the output."""
    want = interpret(src)
    assert want[1] == 0, want[0]
    old = TY.FUSE_OFF
    try:
        for off in (False, True):
            TY.FUSE_OFF = off
            for t in threads if not off else threads[-1:]:
                got = compiled(src, tmp_path, {"TERN_THREADS": t, **(extra_env or {})})
                assert got == want, (t, off, got, want)
    finally:
        TY.FUSE_OFF = old
    return want[0]


UPDATE = """
let R = {R}
let C = {C}
let g = cast(rshr(rand32([R, C], 3, 9), 1) - 1073741824, "int32")
let acc = cast(rshr(rand32([R, C], 4, 9), 29) - 4, "int8")
let w = cast(rshr(rand32([R, C], 5, 9), 31) * 2 - 1, "trit")
let K = 12345
let S = 20
let (acc2, flips, sumsq, mx, nt) = fused {{
    let u = cast(clamp(cast(acc, "int64") * 60000 + rshr(cast(g, "int64") * K, S), -2147483648, 2147483647), "int32")
    let nt = w - (gt(u, 131072) - lt(u, -131072))
    let moved = ne(nt, w)
    (cast(clamp(rshr(shl(cast(where(moved, 0, u), "int64"), 16) + rand32([R, C], 7, 2) - 2147483648, 32), -4, 4), "int8"),
     tsum(tsum(cast(moved, "int64"))), tsum(cast(cast(g, "int64") * cast(g, "int64"), "int128")),
     tmax(abs(u)), nt)
}}
print(tsum(tsum(cast(acc2, "int64"))), flips, sumsq, tsum(mx), tsum(tsum(cast(nt, "int64"))))
print(acc2[R - 1][C - 9..C], nt[0][0..9])
"""


@native
@pytest.mark.parametrize("R,C", [(37, 1531), (3, 40000), (200, 64)])
def test_update_like_block(tmp_path, R, C):
    """A trit-update-shaped block: two new tensors (int8, trit), a count, an int128 sum of squares per row and a
    row max from one pass, rand32 inside it; rows that straddle work items, rows longer than one, short rows."""
    src = UPDATE.format(R=R, C=C)
    assert asm(src).count("bl _rt_t_fused_multi") == 1
    out = all_modes(src, tmp_path)
    acc, g = interpret(src.split("let (acc2")[0] + "print(to_ints(reshape(acc, [-1])))\n")[0], None
    assert out.count("\n") == 2


@native
def test_reductions_split_and_whole_rows(tmp_path):
    """Integer reductions of one long row (split over items: partials combined in item order), max / min,
    float reductions (whole rows, the left fold), outer reductions applied after the pass, rank-1 results."""
    src = """
let v = rand32([100003], 1, 1)
let (a, b, c) = fused { (tsum(v * 3 - 7), tmax(v - 5), tmin(v + 1)) }
print(a, b, c)
let m = reshape(rand32([5, 70001], 8, 8), [5, 70001])
let (s, mx, mn, t) = fused { let d = m - 2147483648; (tsum(d), tmax(tmax(d)), tmin(d), tsum(tsum(d * d))) }
print(s, mx, mn, t)
let f = cast(rand32([3, 40000], 2, 2), "float32")
let (fs, fm) = fused { let h = f * cast(tensor([0.5], "float64"), "float32"); (tsum(h), tmax(h - f)) }
print(fs, fm)
let x8 = cast(rand32([4, 33333], 3, 3) - 2147483648, "int8")
let (w, n) = fused { (tsum(cast(cast(x8, "int64") * 1000003, "int128")), tsum(cast(gt(x8, 0), "int64"))) }
print(w, n, tmax(x8), tmin(x8))
"""
    assert asm(src).count("bl _rt_t_fused_multi") == 4
    all_modes(src, tmp_path)


@native
def test_stores_views_and_aliasing(tmp_path):
    """assign inside a fused block: into views (a transpose, a slice), into what the block reads (the same view:
    in the pass; a different view of it, or read after the store: op by op), the later store wins."""
    src = """
let x = tensor([[1, 2, 3], [4, 5, 6]], "int64")
let y = zeros("int64", [3, 2])
let z = fused {
    assign(transpose(y), x * 10)
    assign(x, x + 1)
    x * 2
}
print(x, y, z)
let e = fused { let p = x + 1; assign(x, p * p); tsum(x) }
print(e, x)
let a = tensor([[1, 2], [3, 4]], "int32")
let r = fused { assign(a, transpose(a) + 1); a * 1 }
print(a, r)
let big = cast(rand32([300, 300], 9, 9) - 2147483648, "int64")
let s = fused { assign(big, big - 1); assign(big[1..3], big[1..3] * 0 + 7); tsum(big[2]) }
print(s, tsum(tsum(big)), big[1][0])
let q = zeros("int16", [2, 3])
let k = fused { let t = tensor([[1, 2, 3], [4, 5, 6]], "int64") * 20000; assign(q, cast(t, "int16")); tmax(t) }
print(q, k)
let fl = zeros("float32", [3])
fused { assign(fl, cast(tensor([1, 2, 3], "int64"), "float32") / cast(tensor([3.0], "float64"), "float32")) }
print(fl)
"""
    all_modes(src, tmp_path)


@native
def test_rand32_fused(tmp_path):
    """rand32 inside a fused expression (a single chain, a reduction, a block): the same bits as rand32's tensor,
    with its own index space broadcast against the others (rank 1 against rank 2, rank 3)."""
    src = """
let x = reshape(cast(rand32([6, 1000], 1, 2), "int64"), [6, 1000])
let a = rshr(rand32([6, 1000], 3, 4), 16) + x
let b = rshr(rand32([6, 1000], 3, 4), 16)
print(a == b + x, tsum(rand32([6, 1000], 5, 5) - 7) == tsum(rand32([6, 1000], 5, 5) + 0) - 7000)
let c = x - rand32([1000], 2, 2)
print(c == x - rand32([1, 1000], 2, 2), c[5] == x[5] - rand32([1000], 2, 2))
print(tsum(tsum(tsum(rand32([2, 3, 70000], 9, 1) * 1))), tsum(rand32([4, 2], 1, 0) - 0))
let (r, s) = fused { let q = rand32([6, 1000], 7, 7); (q + 0, tsum(q)) }
print(r == rand32([6, 1000], 7, 7), s == tsum(rand32([6, 1000], 7, 7)))
let (m1, m2) = fused { let q = rand32([5000], 3, 3); (tmax(q), tmin(q)) }
print(m1 == tmax(rand32([5000], 3, 3)), m2 == tmin(rand32([5000], 3, 3)))
"""
    code = asm(src)
    assert "bl _rt_t_rand_lazy" in code
    out = all_modes(src, tmp_path)
    assert "false" not in out


@native
def test_errors_at_the_operator(tmp_path):
    """A failure inside a fused block is reported at its operator, as without fusion: the pass returns 0 and the
    block's ops run one by one from the evaluated leaves (stores before it done, as in order)."""
    for src, line, msg in [
        ("let a = tensor([[1, 2, 3], [4, 5, 6]], \"int64\")\nlet z = tensor([1, 0, 2], \"int64\")\n"
         "let b = zeros(\"int64\", [2, 3])\nlet (p, q) = fused {\n    let u = a * 2 + 1\n    assign(b, u)\n"
         "    let v = floordiv(u, z)\n    (v + 1, tsum(u))\n}\nprint(p, q)\n", 7, "division by zero"),
        ("let a = zeros(\"int64\", [2, 3])\nlet b = zeros(\"int64\", [3, 2])\nlet r = fused {\n    let u = a + 1\n"
         "    (u * 2, b + u)\n}\n", 5, "do not broadcast"),
        ("let a = zeros(\"int64\", [4])\nlet r = fused {\n    let u = a - 1\n    (tsum(u), shl(u, u))\n}\n", 4,
         "negative shift"),
        ("let r = fused { rand32([2, -1], 1, 1) + 1 }\n", 1, "bad dimension"),
    ]:
        want, code = interpret(src)
        assert code == 1 and msg in want, (src, want)
        exe = tmp_path / "prog"
        from tern.compiler import build
        build(src, exe)
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        assert r.returncode != 0 and msg in r.stderr and f"error: {line}:" in r.stderr, (src, r.stderr)


def test_syntax_and_checking():
    """`fused` is a block expression only before `{` outside if / while / for / match headers; the block holds lets,
    assign calls and a final value; its names are local to it."""
    out, code = interpret("let fused = true\nif fused { print(1) }\nlet v = fused { let a = 2; a * 3 }\nprint(v)\n")
    assert (out, code) == ("1\n6\n", 0)
    for src, msg in [("let r = fused { print(1)\n 2 }\n", "a fused block holds"),
                     ("let r = fused { let a = 1 }\nprint(a)\n", "undefined"),
                     ("let r = fused { while true { }\n1 }\n", "a fused block holds")]:
        out, code = interpret(src)
        assert code == 1 and msg in out, (src, out)
        errs = check_source(src)
        assert errs and msg in errs[0].message, (src, errs)


GPU = pytest.mark.skipif(os.environ.get("TERN_NO_GPU_TESTS") == "1", reason="TERN_NO_GPU_TESTS")


@native
@GPU
def test_gpu_multi_output(tmp_path):
    """Several outputs and rand32 in one Metal kernel (TERN_DEVICE=gpu): the same bits as the CPU and the
    interpreter; the log shows the multi-output kernels ran."""
    src = """
let x = reshape(cast(rand32([300, 700], 1, 2), "int64"), [300, 700]) - 2147483648
let y = zeros("int32", [700, 300])
let (a, b) = fused {
    let u = rshr(x * 3 + rand32([300, 700], 4, 4), 7)
    assign(transpose(y), cast(u, "int32"))
    (cast(clamp(u, -100, 100), "int8"), max(u, 0) - rand32([700], 1, 1))
}
print(tsum(tsum(cast(a, "int64"))), tsum(tsum(b)), tsum(tsum(cast(y, "int64"))), a[3][0..5], b[299][690..700])
let (c, d) = fused { (x + 1, x * x) }
print(tsum(tsum(c)), tsum(tsum(d)))
let v = rand32([300007], 2, 3)
let (s1, s2, s3, s4) = fused { let h = v - 2147483648; (tsum(h * h), tmax(h), tmin(cast(rshr(h, 20), "int16")), tsum(cast(h * 977, "int128"))) }
print(s1, s2, s3, s4)
let (t1, t2, t3) = fused { let h = cast(x, "int32"); (tsum(cast(h, "int128")), tmax(h), tmin(cast(gt(h, 0), "int8"))) }
print(t1[0..3], tsum(t2), t3[5])
let (k1, k2) = fused { (tsum(x[0..3] - 1), tmax(x[0..3] * 2)) }
print(k1, k2)
let bad = fused { let h = x[0] - 1; (tsum(shl(h, h)), h) }
"""
    want = interpret(src)
    exe = tmp_path / "prog"
    from tern.compiler import build
    build(src, exe)
    for dev in ("cpu", "gpu"):
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120,
                           env={**os.environ, "TERN_DEVICE": dev, "TERN_GPU_FUSED_MIN": "1", "TERN_GPU_LOG": "1"})
        got = (r.stdout + ("error: " + r.stderr.strip().splitlines()[-1].split(": ", 2)[-1] + "\n" if r.returncode else ""),
               r.returncode)
        assert got == want, (dev, r.stderr)
        if dev == "gpu" and "Metal" not in r.stderr and "gpu:" in r.stderr:
            assert "3 outputs" in r.stderr and "4 outputs" in r.stderr and "(failed: CPU)" in r.stderr, r.stderr
