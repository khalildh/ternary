"""Tensor ops for the integer training step (stage 4; docs/LANGUAGE.md §31): elementwise comparisons
(lt le gt ge eq ne -> 0 / 1 trit masks), where, isqrt, bitlen, scatter_add, rand32, and int8 x int8
matrix products by SDOT. Interpreter semantics against references (math.isqrt, the trainer's PRNG and
embedding backward), compiled == interpreted (fused and unfused, CPU and GPU), TERN_THREADS
independence, errors."""

import math
import os

import numpy as np
import pytest

from tern import intref as R
from tern import intref_bwd as B
from tern import tensor as TT
from tern.check import check_source
from test_tensors import compiled, interpret, native, run, same


def test_comparisons_and_where():
    assert run("""
let a = tensor([[1, -2, 3], [127, -128, 0]], "int8")
print(lt(a, 1), ge(a, tensor([0, -2, 9], "int8")), eq(a, 1000), ne(0, a), gt(a, -1000))
print(where(gt(a, 0), a, 0), where(lt(a, 0), -1, a), where(tensor([[1], [0]], "trit"), a, tensor([7, 8, 9], "int8")))
let f = tensor([0.5, -1.0, 2.0], "float32")
let z = tensor([0.0], "float64")
print(le(f, 0.5), where(gt(f, 0.0), f, f * 2.0), eq(z / z, z / z), ne(z / z, z / z), lt(f, 0.1))
print(gt(cast(tensor([1.5, 2.0], "float64"), "q8"), 1), bitlen(tensor([-1, -128, 127, 0], "int8")))
""") == ["<tensor trit [2, 3]: [[0, 1, 0], [0, 1, 1]]> <tensor trit [2, 3]: [[1, 1, 0], [1, 0, 0]]> "
         "<tensor trit [2, 3]: [[0, 0, 0], [0, 0, 0]]> <tensor trit [2, 3]: [[1, 1, 1], [1, 1, 0]]> "
         "<tensor trit [2, 3]: [[1, 1, 1], [1, 1, 1]]>",
         "<tensor int8 [2, 3]: [[1, 0, 3], [127, 0, 0]]> <tensor int8 [2, 3]: [[1, -1, 3], [127, -1, 0]]> "
         "<tensor int8 [2, 3]: [[1, -2, 3], [7, 8, 9]]>",
         "<tensor trit [3]: [1, 1, 0]> <tensor float32 [3]: [0.5, -2.0, 2.0]> <tensor trit [1]: [0]> "
         "<tensor trit [1]: [1]> <tensor trit [3]: [0, 1, 0]>",
         "<tensor trit [2]: [1, 1]> <tensor int8 [4]: [1, 8, 7, 0]>"]


def test_isqrt_bitlen_exact():
    rng = np.random.default_rng(5)
    v = np.concatenate([rng.integers(0, 1 << 62, 300), np.arange(0, 70), [(1 << 62) - 1, 1 << 62, (1 << 63) - 1],
                        [int(k) * int(k) - 1 for k in rng.integers(1, 1 << 31, 50)]]).astype(np.int64)
    t = TT.Tensor(v, "int64")
    assert TT.t_isqrt(t).a.tolist() == [math.isqrt(int(x)) for x in v]
    assert TT.t_isqrt(t).a[:-1].tolist() == R.isqrt(v[:-1]).tolist()  # the trainer's isqrt (intref, < 2^62 + 1)
    assert TT.t_bitlen(TT.Tensor(-v, "int64")).a.tolist() == [int(x).bit_length() for x in v]
    assert TT.t_bitlen(TT.Tensor(np.array([np.iinfo(np.int64).min]), "int64")).a.tolist() == [64]


@native
def test_iexp_is_the_spec_exp(tmp_path):
    """iexp (NEON on the CPU, long arithmetic on the GPU) == intref.iexp on its whole domain, d in
    [-41 ln2, 0] (Q16); below it 0; a positive argument is an error."""
    src = f"""
let n = 1862470
let d = zeros("int64", [n + 3])
for i in 0..n {{ d[i] = -i }}
d[n] = -6078832729528464400
d[n + 1] = -4611686018427387904
save_tensor("{tmp_path}/e.npy", iexp(d))
save_tensor("{tmp_path}/f.npy", iexp(d * 1) + 0)
"""
    d = np.concatenate([-np.arange(1862470), [-6078832729528464400, -4611686018427387904, 0]])
    want = np.where(d < -41 * 45426, 0, R.iexp(np.maximum(d, -41 * 45426)))
    assert np.array_equal(want[:1862470], R.iexp(d[:1862470]))
    for env in ({}, {"TERN_DEVICE": "gpu", "TERN_GPU_FUSED_MIN": "1"}):
        out, code = compiled(src, tmp_path, env)
        assert code == 0, out
        assert np.array_equal(np.load(tmp_path / "e.npy"), want) and np.array_equal(np.load(tmp_path / "f.npy"), want)
    assert np.array_equal(TT.t_iexp(TT.Tensor(d, "int64")).a, want)
    out, code = interpret('print(iexp(tensor([0, -5, 1], "int64")))')
    assert code == 1 and "iexp: positive argument 1" in out


def test_rand32_is_the_trainer_stream():
    out = run("print(to_ints(rand32([2, 3], 4294967301, 77))[5], tsum(rand32([4, 1000], 9, 1))[3])")[0].split()
    assert int(out[0]) == int(B.rnd32(np.arange(6), B.prng_key(4294967301, 77))[5])
    assert int(out[1]) == int(B.rnd32(np.arange(3000, 4000), B.prng_key(9, 1)).sum())


def test_scatter_add_is_the_embedding_gradient():
    rng = np.random.default_rng(2)
    dE = rng.integers(-2**40, 2**40, (13, 5))
    tok = rng.integers(0, 13, 40)
    dx = rng.integers(-2**31, 2**31, (40, 5))
    got = TT.scatter_add(TT.Tensor(dE, "int64"), TT.Tensor(tok, "int64"), TT.Tensor(dx, "int64"))
    assert np.array_equal(got.a, B.iembed_bwd(dE, tok, dx))
    assert run("""
let t = tensor([[100, -100], [0, 0], [5, 5]], "int8")
let s = tensor([[[20, -20], [20, -20]], [[1, 2], [-3, 4]]], "int8")
print(scatter_add(t, tensor([[0, 0], [2, 1]], "int64"), s))
let f = tensor([1.0, 0.0], "float32")
print(scatter_add(f, tensor([0, 0, 0], "int8"), tensor([100000000.0, -100000000.0, 0.5], "float32")))
""") == ["<tensor int8 [3, 2]: [[127, -128], [-3, 4], [6, 7]]>",  # exact sums, saturated once
         "<tensor float32 [2]: [0.5, 0.0]>"]  # float rows added in index order


NEW_OPS = """
let a = tensor([[1, -2, 3, 120], [-128, 7, -9, 64]], "int8")
let w = cast(a, "int64")
let t = tensor(['+', '0', '-', '+'], "trit")
print(where(gt(w * 3, 10), w - 1, w * w) + 1, cast(lt(0, a - 1), "int64") * 5 + w)
print(where(eq(t, '-'), t, -t) * t, ne(t, '0'), where(ge(a, tensor([0, 0, 100, 64], "int8")), 1000, -a - 1))
print(isqrt(abs(w) * 1000) + bitlen(w * 77), bitlen(rshr(w, 2) - 1), isqrt(cast(abs(a), "int16") + 1) * 2)
let f = tensor([[0.1, -2.5, 3.0, 1.0], [7.25, 0.0, -0.5, 2.0]], "float32")
print(where(le(f * 2.0, 0.2), f + 1.0, 0.5), cast(gt(f, 0.5), "int8") + a, where(lt(w, 0), f, f * f))
let q = cast(tensor([0.5, -1.75, 3.25, 100.0], "float64"), "q12")
print(gt(q * q, 2), where(lt(q, 0), q, q * q), lt(a, 1000), gt(a, -1000))
let big = tensor([4611686018427387904, 7, 0, 2465528894 * 2465528894 - 1], "int64")
print(isqrt(big), bitlen(-big - 1), isqrt(big + 0) - 1, bitlen(tensor([0, 1, -1], "int64") - 1))
let E = zeros("int16", [4, 3])
print(scatter_add(E, tensor([1, 3, 1], "int64"), cast(tensor([[1, 2, 3], [4, 5, 6], [30000, 30000, -40000]], "int32"), "int16")))
print(scatter_add(cast(E, "float64"), tensor([[0], [0]], "int32"), tensor([[[0.1, 0.2, 0.3]], [[0.2, 0.2, 0.2]]], "float64")))
print(rand32([2, 3], 5, 7), tsum(rand32([4], 1, 2)), rand32([1, 2, 2], -1, 4294967297))
let X = tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17], [-128, 127, 0, 5, -5, 9, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -128]], "int8")
let Wt = tensor([[1, 0, -1, 1, 1, 0, -1, 1, 1, 0, -1, 1, 1, 0, -1, 1, 1], [0, 1, 1, -1, 0, 1, 1, -1, 0, 1, 1, -1, 0, 1, 1, -1, 0], [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]], "trit")
print(X @ transpose(Wt), X @ transpose(X), transpose(X) @ X == cast(transpose(X), "int64") @ cast(X, "int64"))
print(contiguous(transpose(X)) @ X == cast(transpose(X), "int64") @ cast(X, "int64"))
let Y = cast(X, "int64") * 3000000000000
print(Y @ contiguous(transpose(X)), transpose(Y) @ X == transpose(Y) @ cast(X, "int64"), Y @ transpose(Wt))
"""


@native
def test_new_ops_compiled_equals_interpreted(tmp_path):
    import tern.tensor_types as TTY
    from tern.compiler import compile_source
    assert compile_source(NEW_OPS).count("bl _rt_t_fused") >= 10
    out = same(NEW_OPS, tmp_path)
    assert "error" not in out
    for env in ({"TERN_DEVICE": "gpu", "TERN_GPU_FUSED_MIN": "1"}, {"TERN_THREADS": "1"}):
        assert compiled(NEW_OPS, tmp_path, env)[0] == out
    saved = TTY.FUSE_OFF
    try:  # unfused: the same results
        TTY.FUSE_OFF = True
        assert compiled(NEW_OPS, tmp_path)[0] == out
    finally:
        TTY.FUSE_OFF = saved


@native
def test_new_ops_do_not_depend_on_threads(tmp_path):
    src = """
let n = 200000
let r = rand32([n], 12, 34)
let x = cast(r, "float32") * 0.000000001
let idx = rshr(r, 26)
let E = scatter_add(zeros("float32", [64, 1]), idx, reshape(x, [n, 1]))
let I = scatter_add(zeros("int8", [64]), idx, cast(rshr(r, 29) - 4, "int8"))
print(tsum(reshape(E, [64])), tsum(I), tsum(isqrt(r * 1000)), tsum(bitlen(r - 2147483648)))
print(tsum(cast(gt(r, 2147483648), "int64")), tsum(where(lt(r, 1000000000), r, 0)), tsum(iexp(rshr(r, 11) * -1)))
print(tsum(floordiv(r, 45426)), tsum(floordiv(shl(r, 15), rshr(r, 3) + 2)), tsum(iexp(-r)))
let A = cast(clamp(reshape(r, [400, 500]) - 2147483648, -127, 127), "int8")
print(tsum(tsum(A @ transpose(A))), tsum(tsum(transpose(A) @ A)))
"""
    outs = {compiled(src, tmp_path, {"TERN_THREADS": t, "TERN_PAR_MIN": "0"})[0] for t in ("1", "3", "8")}
    assert len(outs) == 1
    assert outs.pop() == interpret(src)[0]


FUSED_REDUCE = """
let a = tensor([[1, -2, 3, 120], [-128, 7, -9, 64]], "int8")
let w = cast(a, "int64")
print(tsum(w * w), tmax(abs(a)), tmin(a * 3), tsum(gt(abs(w), 5)), tsum(tsum(rshr(w * 77, 3))))
print(tmax(rshr(w, 1)), tmin(-w), tsum(a + a), tsum(w * 3037000499 * 3), tmax(abs(w) - 1000))
let f = tensor([[0.1, -2.5, 3.0, 1.0, 16777216.0, 1.0, 1.0], [7.25, 0.0, -0.5, 2.0, 0.3, 0.3, 0.3]], "float32")
let z = tensor([0.0], "float64")
print(tsum(f * 1.0), tsum(f + 0.0), tmax(f * f), tmin(-f), tsum(cast(f, "float64") * 0.1))
print(tmax(cast(f, "float64") * (z / z)), tmin(cast(f, "float64") - 1.0), tsum(f[1] * 2.0), tmax(f[0] - 1.0))
let r = rand32([3, 5, 1000], 4, 5)
print(tsum(tsum(tsum(r * r))), tmax(tmax(rshr(r, 3))), tmin(tmin(r - 7)), tsum(tsum(cast(lt(r, 1000000000), "int64"))))
let q = cast(tensor([0.5, -1.75, 3.25, 100.0], "float64"), "q12")
print(tsum(q * q), tmax(q * 3), tmin(abs(q)))
let t = tensor(['+', '0', '-', '+'], "trit")
print(tsum(t * t), tmax(-t), tmin(t & -t), tsum(zeros("int64", [2, 0]) + 1))
"""


@native
def test_fused_reductions(tmp_path):
    """tsum / tmax / tmin of an elementwise expression: folded row by row as it is computed (rt_t_fused_reduce),
    with the bits of the unfused reduction (float32 left folds, nan, first extreme), for every thread count."""
    import tern.tensor_types as TTY
    from tern.compiler import compile_source
    assert compile_source(FUSED_REDUCE).count("bl _rt_t_fused_reduce") >= 25
    out = same(FUSED_REDUCE, tmp_path)
    assert "error" not in out
    for env in ({"TERN_THREADS": "1"}, {"TERN_THREADS": "7", "TERN_PAR_MIN": "0"}, {"TERN_DEVICE": "gpu"}):
        assert compiled(FUSED_REDUCE, tmp_path, env)[0] == out
    saved = TTY.FUSE_OFF
    try:
        TTY.FUSE_OFF = True
        assert compiled(FUSED_REDUCE, tmp_path)[0] == out
    finally:
        TTY.FUSE_OFF = saved


@pytest.mark.parametrize("src, msg", [
    ('let w = tensor([1, 2], "int64")\nprint(tsum(w / (w - w)))', "division by zero"),
    ('let w = tensor([1, 2], "int64")\nprint(tmax(rshr(w, w - 5) + 1))', "rshr: negative shift -4"),
    ('let e = zeros("int64", [2, 0])\nprint(tmin(e * 2))', "tmin() of an empty tensor"),
])
def test_fused_reduction_errors(src, msg, tmp_path):
    out, code = interpret(src)
    assert code == 1 and msg in out, out
    if native.args[0]:
        return
    got, code = compiled(src, tmp_path)
    assert code == 1 and got.endswith(out.split("error: ")[-1]), (got, out)


@pytest.mark.parametrize("src, msg", [
    ('print(isqrt(tensor([4, -9], "int64")))', "isqrt: negative argument -9"),
    ('print(isqrt(tensor([4, -9], "int64") * 1) + 1)', "isqrt: negative argument -9"),
    ('print(scatter_add(zeros("int64", [3]), tensor([3], "int64"), tensor([1], "int64")))',
     "scatter_add(): index 3 out of range for length 3"),
    ('print(scatter_add(zeros("int64", [3, 2]), tensor([1], "int64"), tensor([[1, 2, 3]], "int64")))',
     "scatter_add(): src has shape [1, 3], expected [1, 2]"),
    ('print(where(tensor([1, 0, 1], "trit"), tensor([1, 2], "int8"), 0))', "where(): shapes [3] and [2] do not broadcast"),
    ('print(lt(tensor([1, 2], "int8"), tensor([1, 2, 3], "int8")))', "lt(): shapes [2] and [3] do not broadcast"),
    ('print(rand32([2, -1], 1, 1))', "rand32(): bad dimension -1"),
])
def test_new_ops_runtime_errors(src, msg, tmp_path):
    out, code = interpret(src)
    assert code == 1 and msg in out, out
    if native.args[0]:
        return
    got, code = compiled(src, tmp_path)
    assert code == 1 and got.endswith(out.split("error: ")[-1]), (got, out)


@pytest.mark.parametrize("src, msg", [
    ('let a = where(tensor([1.0], "float32"), 1, 2)', "the mask must be an integer tensor"),
    ('let a = where(tensor([1], "int8"), 1, 2)', "one of the two values must be a tensor"),
    ('let a = where(tensor([1], "int8"), tensor([1], "int8"), tensor([1], "int16"))', "dtypes differ"),
    ('let a = lt(tensor([1], "int8"), 1.5)', "a scalar operand must be int"),
    ('let a = isqrt(tensor([1.0], "float64"))', "needs an integer tensor"),
    ('let a = scatter_add(zeros("int8", [2, 2]), tensor([0], "int8"), tensor([[1, 1]], "int16"))', "dtypes differ"),
    ('let a = scatter_add(zeros("int8", [2, 2]), tensor([0], "int8"), tensor([1, 1], "int8"))', "src must have rank 2"),
    ('let a = rand32(4, 1, 2)', "the shape must be a list literal"),
])
def test_new_ops_checker_errors(src, msg):
    diags = check_source(src)
    assert diags and msg in diags[0].message, diags


def test_user_functions_shadow_the_new_builtins(tmp_path):
    src = """
fn lt(a, b) { return a + b }
fn isqrt(n) { return n * 2 }
print(lt(1, 2), isqrt(5), where(gt(tensor([1, 2], "int8"), 1), 1, tensor([0, 0], "int8")))
"""
    assert run(src) == ["3 10 <tensor int8 [2]: [0, 1]>"]
    if not native.args[0]:
        assert compiled(src, tmp_path)[0] == "3 10 <tensor int8 [2]: [0, 1]>\n"
