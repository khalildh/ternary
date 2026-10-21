"""take_wsum / scatter_wadd / topk (docs/LANGUAGE.md §31, the triadic memory's sparse read and write): equal to
take + a weighted sum and to scatter_add of the weighted rows for every integer dtype (repeated rows,
zero weights, saturation, wrapping), compiled == interpreted (and with TERN_THREADS=1, and on the GPU), errors."""

import numpy as np
import pytest

from tern import tensor as TT
from tern.check import check_source
from test_tensors import compiled, interpret, native, same

DTYPES = ["trit", "int8", "int16", "int32", "int64"]


def test_reference_matches_take_and_scatter_add():
    rng = np.random.default_rng(3)
    for d in DTYPES:
        lo, hi = (-1, 2) if d == "trit" else (-100, 100)
        t = TT.Tensor(rng.integers(lo, hi, (13, 7)).astype(np.int64), "int64")
        t = TT.cast(t, d)
        idx = TT.Tensor(rng.integers(0, 13, (9, 5)).astype(np.int64), "int64")
        w = TT.Tensor(rng.integers(-3, 4, (9, 5)).astype(np.int64), "int64")
        src = TT.Tensor(rng.integers(-50, 50, (9, 7)).astype(np.int64), "int64")
        want = np.einsum("bk,bkn->bn", w.a, t.a.astype(np.int64)[idx.a])
        assert TT.take_wsum(t, idx, w).a.tolist() == want.tolist()
        rows = (w.a[:, :, None] * src.a[:, None, :]).reshape(-1, 7)
        ref = TT.scatter_add(TT.cast(t, "int64"), TT.Tensor(idx.a.reshape(-1), "int64"), TT.Tensor(rows, "int64"))
        assert TT.scatter_wadd(t, idx, w, src).a.tolist() == TT.cast(ref, d).a.tolist()


PROG = """
fn check(C, b, k, seed) {
    let n = shape(C)[1]
    let idx = floordiv(rand32([b, k], seed, 1), 4294967296 / len(C) + 1)
    let w = floordiv(rand32([b, k], seed, 2), 1073741824) - 2
    let src = floordiv(rand32([b, n], seed, 3), 16777216) - 128
    let G = cast(take(C, idx), "int64")
    let r = take_wsum(C, idx, w)
    let s = scatter_wadd(C, idx, w, src)
    print(r == reshape(reshape(w, [b, 1, k]) @ G, [b, n]), tsum(tsum(r)), tsum(tsum(cast(s, "int64"))), s[0])
}
let base = floordiv(rand32([40, 37], 9, 0), 16777216) - 128
check(cast(base, "trit"), 23, 6, 1)
check(cast(base, "int8") * 2, 23, 6, 2)
check(cast(base * 300, "int16"), 64, 9, 3)
check(cast(base * 100000, "int32"), 5, 40, 4)
check(base * 1000000000000, 31, 3, 5)
check(cast(base, "int32"), 1, 1, 6)
"""


@native
def test_compiled_equals_interpreted(tmp_path):
    out = same(PROG, tmp_path)
    assert "error" not in out and out.count("true ") == 6, out
    assert compiled(PROG, tmp_path, {"TERN_THREADS": "1"})[0] == out
    assert compiled(PROG, tmp_path, {"TERN_DEVICE": "gpu"})[0] == out   # tern/metal/twsum.metal


@pytest.mark.parametrize("src, msg", [
    ('print(take_wsum(zeros("int32", [3, 2]), tensor([[0, 3]], "int64"), tensor([[1, 1]], "int64")))',
     "take_wsum(): index 3 out of range for length 3"),
    ('print(take_wsum(zeros("int32", [3, 2]), tensor([[0, -1]], "int64"), tensor([[1, 1]], "int64")))',
     "take_wsum(): index -1 out of range for length 3"),
    ('print(take_wsum(zeros("int32", [3, 2]), tensor([[0, 1]], "int64"), tensor([[1, 1, 1]], "int64")))',
     "take_wsum(): indices [1, 2] and weights [1, 3] differ in shape"),
    ('print(scatter_wadd(zeros("int8", [3, 2]), tensor([[0]], "int64"), tensor([[1]], "int64"), zeros("int64", [1, 3])))',
     "scatter_wadd(): src has shape [1, 3], expected [1, 2] (rows of idx, columns of t)"),
    ('print(scatter_wadd(zeros("int8", [3, 2]), tensor([[5]], "int64"), tensor([[1]], "int64"), zeros("int64", [1, 2])))',
     "scatter_wadd(): index 5 out of range for length 3"),
])
def test_runtime_errors(src, msg, tmp_path):
    out, code = interpret(src)
    assert code == 1 and msg in out, out
    if native.args[0]:
        return
    got, code = compiled(src, tmp_path)
    assert code == 1 and got.endswith(out.split("error: ")[-1]), (got, out)


@pytest.mark.parametrize("src, msg", [
    ('let a = take_wsum(zeros("float32", [2, 2]), tensor([[0]], "int64"), tensor([[1]], "int64"))',
     "take_wsum(): table must be a rank-2 integer tensor"),
    ('let a = take_wsum(zeros("int8", [2, 2]), tensor([0], "int64"), tensor([[1]], "int64"))',
     "take_wsum(): indices must be a rank-2 integer tensor"),
    ('let a = scatter_wadd(zeros("int8", [2, 2]), tensor([[0]], "int64"), tensor([[1.5]], "float64"), zeros("int8", [1, 2]))',
     "scatter_wadd(): weights must be a rank-2 integer tensor"),
    ('let a = scatter_wadd(zeros("int8", [2, 2]), tensor([[0]], "int64"), tensor([[1]], "int64"), zeros("int8", [2]))',
     "scatter_wadd(): src must be a rank-2 integer tensor"),
])
def test_checker_errors(src, msg):
    diags = check_source(src)
    assert diags and msg in diags[0].message, diags


def test_topk_reference():
    rng = np.random.default_rng(8)
    for d in DTYPES:
        lo, hi = (-1, 2) if d == "trit" else (-5, 6)                 # many ties
        a = rng.integers(lo, hi, (7, 30)).astype(np.int64)
        t = TT.cast(TT.Tensor(a, "int64"), d)
        for k in (0, 1, 5, 30):
            want = [sorted(range(30), key=lambda c: (-int(row[c]), c))[:k] for row in t.a.astype(np.int64)]
            assert TT.topk(t, k).a.tolist() == want


TOPK = """
let r = floordiv(rand32([40, 300], 5, 6), 16777216) - 128
let t = cast(r, "trit")
let e = shl(tensor([5, -1, 2, 0], "int64"), tensor([0, 63, 0, 0], "int64"))
print(topk(r, 10)[3], tsum(tsum(topk(r, 100))), tsum(tsum(topk(abs(t), 120))), topk(e, 4), topk(cast(r, "int16"), 300)[0][0..8])
print(topk(reshape(r, [4, 10, 300]), 3)[2][7], topk(r[5], 2))
"""


@native
def test_topk_compiled_equals_interpreted(tmp_path):
    out = same(TOPK, tmp_path)
    assert "error" not in out, out
    assert compiled(TOPK, tmp_path, {"TERN_THREADS": "1"})[0] == out


@pytest.mark.parametrize("src, msg", [
    ('print(topk(tensor([[1, 2]], "int8"), 3))', "topk(): k = 3 outside 0..2"),
    ('print(topk(tensor([[1, 2]], "int8"), -1))', "topk(): k = -1 outside 0..2"),
])
def test_topk_runtime_errors(src, msg, tmp_path):
    out, code = interpret(src)
    assert code == 1 and msg in out, out
    if native.args[0]:
        return
    got, code = compiled(src, tmp_path)
    assert code == 1 and got.endswith(out.split("error: ")[-1]), (got, out)


def test_topk_checker_error():
    diags = check_source('let a = topk(tensor([1.5], "float32"), 1)')
    assert diags and "topk(): needs an integer tensor" in diags[0].message, diags


RAND_AT = """
let f = rand32([2000], 11, 12)
let idx = floordiv(rand32([30, 50], 3, 4), 2147483648) * 0 + floordiv(rand32([30, 50], 3, 5), 2147484)
let r = rand32_at(idx, 11, 12)
print(r[2][0..4], tsum(tsum(r)), rand32_at(tensor([-1, 4294967295, 3], "int64"), 1, 2), rand32_at(tensor([1, -1], "trit"), 1, 2))
print(r == take(f, idx), rand32_at(cast(idx, "int16"), 11, 12) == r, shape(rand32_at(reshape(idx, [3, 10, 50]), 1, 1)))
print(rand32_at(idx + 4294967296, 11, 12) == r, rand32_at(transpose(idx), 11, 12) == transpose(r))
"""


def test_rand32_at_reference():
    """rand32_at(idx, seed, ctr) is rand32's stream at the flat indices idx (mod 2^32)."""
    f = TT.rand32([5000], 9, 10)
    idx = TT.Tensor(np.array([[0, 17, 4999], [3, 3, 2]], np.int64), "int64")
    assert TT.rand32_at(idx, 9, 10).a.tolist() == f.a[idx.a].tolist()
    big = TT.Tensor(np.array([4294967296 + 5, -4294967296 + 6], np.int64), "int64")
    assert TT.rand32_at(big, 9, 10).a.tolist() == [int(f.a[5]), int(f.a[6])]


@native
def test_rand32_at_compiled_equals_interpreted(tmp_path):
    out = same(RAND_AT, tmp_path)
    assert "error" not in out and out.count("true") == 4, out
    assert compiled(RAND_AT, tmp_path, {"TERN_THREADS": "1"})[0] == out


def test_rand32_at_checker_error():
    diags = check_source('let a = rand32_at(tensor([1.5], "float32"), 1, 2)')
    assert diags and "rand32_at(): indices must be an integer tensor" in diags[0].message, diags
