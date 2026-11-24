"""Tensors (`tensor[dtype, rank]`, tern/tensor.py, tern/rt_tensor.c, tern/tensor_types.py):
interpreter semantics, compiled vs interpreted (bit for bit), dtype / overflow edge cases,
broadcasting, reductions that do not depend on TERN_THREADS, kernel dispatch equal to the
existing builtins, checker errors, and the tensor rewrite of the integer forward pass."""

import os
import subprocess

import numpy as np
import pytest

from tern import target
from tern import intref as R
from tern.check import check_source
from tern.compiler import build
from tern.interp import Interpreter
from tern.runtime import TernError
from ternary.paths import ROOT

native = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)


def interpret(src):
    out = []
    try:
        Interpreter(out=out.append).run(src)
        return "".join(line + "\n" for line in out), 0
    except TernError as e:
        return "".join(line + "\n" for line in out) + f"error: {e.msg}\n", 1


def compiled(src, tmp_path, env=None):
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120,
                       env={**os.environ, **(env or {})})
    out = r.stdout
    if r.returncode:
        msg = r.stderr.strip().split(": ", 2)[-1] if r.stderr else ""
        out += f"error: {msg}\n"
    return out, r.returncode


def same(src, tmp_path):
    want = interpret(src)
    got = compiled(src, tmp_path)
    assert got == want
    return want[0]


# ---------------------------------------------------------------- interpreter semantics


def run(src):
    out, code = interpret(src)
    assert code == 0, out
    return out.splitlines()


def test_construction_and_printing():
    assert run("""
let a = tensor([[1, 2, 3], [4, 5, 6]], "int8")
print(a, shape(a)[0], shape(a)[1], len(a))
print(zeros("float32", [2]), tensor(['+', '0', '-'], "trit"), tensor([1.5, -2.5], "int16"))
print(zeros("int64", [100]))
""") == ["<tensor int8 [2, 3]: [[1, 2, 3], [4, 5, 6]]> 2 3 2",
         "<tensor float32 [2]: [0.0, 0.0]> <tensor trit [3]: [1, 0, -1]> <tensor int16 [2]: [2, -2]>",
         "<tensor int64 [100]>"]


def test_overflow_per_dtype():
    assert run("""
print(tensor([100, -100], "int8") * 2, tensor([127], "int8") + 1, -tensor([-128], "int8"))
print(tensor([3074457345618258602], "int64") * 3, tensor([3074457345618258602], "int64") * 4)
print(tensor([1, -1, 0], "trit") + tensor([1, -1, 1], "trit"), abs(tensor([-32768], "int16")))
print(cast(tensor([300, -300], "int64"), "int8"), cast(tensor([1000000.0], "float64"), "int16"))
""") == ["<tensor int8 [2]: [127, -128]> <tensor int8 [1]: [127]> <tensor int8 [1]: [127]>",
         "<tensor int64 [1]: [9223372036854775806]> <tensor int64 [1]: [-6148914691236517208]>",
         "<tensor trit [3]: [1, -1, 1]> <tensor int16 [1]: [32767]>",
         "<tensor int8 [2]: [127, -128]> <tensor int16 [1]: [32767]>"]


def test_rounding_rules():
    assert run("""
let a = tensor([7, -7, 5, -5, 8], "int64")
print(a / 2, floordiv(a, 2), rshr(a, 1))
print(cast(tensor([0.5, 1.5, 2.5, -0.5, -1.5], "float64"), "int8"))
print(rshr(tensor([5], "int64"), 0), rshr(tensor([-1], "int64"), 64), shl(tensor([3], "int8"), 6))
print(cast(tensor([1.0, -0.25], "float32"), "q8"), tensor([1, 2], "q8"), cast(tensor([384], "int32"), "q8"))
let q = cast(tensor([1.5, -0.5], "float64"), "q16")
print(q * q, q / q, cast(q * q, "float64"))
""") == ["<tensor int64 [5]: [3, -3, 2, -2, 4]> <tensor int64 [5]: [3, -4, 2, -3, 4]> "
         "<tensor int64 [5]: [4, -3, 3, -2, 4]>",
         "<tensor int8 [5]: [0, 2, 2, 0, -2]>",
         "<tensor int64 [1]: [5]> <tensor int64 [1]: [0]> <tensor int8 [1]: [127]>",
         "<tensor q8 [2]: [256, -64]> <tensor q8 [2]: [256, 512]> <tensor q8 [1]: [98304]>",
         "<tensor q16 [2]: [147456, 16384]> <tensor q16 [2]: [65536, 65536]> <tensor float64 [2]: [2.25, 0.25]>"]


def test_broadcasting_and_views():
    assert run("""
let m = tensor([[1, 2, 3], [4, 5, 6]], "int32")
print(m + tensor([10, 20, 30], "int32"), m * tensor([[2], [3]], "int32"), 1 - m)
let t = transpose(m)
print(t, t[2], reshape(m, [3, -1])[2])
let v = reshape(m, [6])
m[0] = tensor([7, 8, 9], "int32")
print(v, m[0][1..3])
let w = reshape(t, [6])
t[0][1] = 100
print(w, m[1][0])
""") == ["<tensor int32 [2, 3]: [[11, 22, 33], [14, 25, 36]]> <tensor int32 [2, 3]: [[2, 4, 6], [12, 15, 18]]> "
         "<tensor int32 [2, 3]: [[0, -1, -2], [-3, -4, -5]]>",
         "<tensor int32 [3, 2]: [[1, 4], [2, 5], [3, 6]]> <tensor int32 [2]: [3, 6]> <tensor int32 [2]: [5, 6]>",
         "<tensor int32 [6]: [7, 8, 9, 4, 5, 6]> <tensor int32 [2]: [8, 9]>",
         "<tensor int32 [6]: [7, 4, 8, 5, 9, 6]> 100"]


def test_reductions_and_matmul():
    assert run("""
let a = tensor([[3, -1, 3], [0, 5, 5]], "int8")
print(tsum(a), tmax(a), tmin(a), targmax(a), tsum(a[0]), targmax(a[1]))
let f = tensor([0.1, 0.2, 0.3], "float32")
print(tsum(f), f @ f)
let w = tensor([[1, 0, -1], [1, 1, 1]], "trit")
let x = tensor([3, 4, 5], "int8")
print(w @ x, transpose(w) @ tensor([1, 2], "int8"), w @ transpose(tensor([[3, 4, 5], [1, 1, 1]], "int8")))
print(cast(a, "int64") @ transpose(a), x @ x)
""") == ["<tensor int64 [2]: [5, 10]> <tensor int8 [2]: [3, 5]> <tensor int8 [2]: [-1, 0]> "
         "<tensor int64 [2]: [0, 1]> 5 1",
         "0.6000000238418579 0.14000001549720764",
         "<tensor int64 [2]: [-2, 12]> <tensor int64 [3]: [3, 2, 1]> <tensor int64 [2, 2]: [[-2, 0], [12, 3]]>",
         "<tensor int64 [2, 2]: [[19, 10], [10, 50]]> 50"]


def test_stochastic_rounding_is_unbiased_and_reproducible():
    out = run("""
let x = zeros("float64", [4000])
for i in 0..4000 { x[i] = 0.25 }
let a = cast_sr(x, "int8", 7, 1)
let b = cast_sr(x, "int8", 7, 1)
let c = cast_sr(x, "int8", 7, 2)
print(a == b, a == c, tsum(a))
let r = rshr_sr(cast(zeros("int32", [4000]) + 1, "int32"), 2, 3, 4)
print(tsum(r))
""")
    same_, diff, ones = out[0].split()
    assert same_ == "true" and diff == "false" and 850 < int(ones) < 1150
    assert 850 < int(out[1]) < 1150


@pytest.mark.parametrize("src, msg", [
    ('print(tensor([1], "int8") / tensor([0], "int8"))', "division by zero"),
    ('print(tensor([1, 2], "int8")[2])', "index 2 out of range for length 2"),
    ('print(tensor([1, 2], "int8") + tensor([1, 2, 3], "int8"))', "'+': shapes [2] and [3] do not broadcast"),
    ('print(reshape(tensor([1, 2, 3], "int8"), [2, 2]))', "reshape(): cannot reshape [3] into [2, 2]"),
    ('print(tensor([[1, 2]], "int8") @ tensor([1, 2, 3], "int8"))', "'@': shapes [1, 2] and [3] do not match"),
    ('print(take(tensor([1, 2], "int8"), tensor([2], "int64")))', "take(): index 2 out of range for length 2"),
    ('print(cast(tensor([0.0], "float64") / 0.0, "int8"))', "cast: cannot convert nan to an integer dtype"),
    ('print(rshr(tensor([1], "int8"), -1))', "rshr: negative shift -1"),
])
def test_runtime_errors(src, msg, tmp_path):
    out, code = interpret(src)
    assert code == 1 and out.endswith(msg + "\n"), out
    if native.args[0]:
        return
    got, code = compiled(src, tmp_path)
    assert code == 1 and msg in got, got


@pytest.mark.parametrize("src, msg", [
    ('let a = tensor([1], "int8") + tensor([1.0], "float32")', "dtypes differ"),
    ('let a = tensor([1], "int8") + 1.5', "a scalar operand must be int"),
    ('let d = "int8"\nlet a = zeros(d, [2])', "the dtype must be a string literal"),
    ('let s = [2]\nlet a = zeros("int8", s)', "the shape must be a list literal"),
    ('let a = tensor([1.0], "float32") & tensor([1.0], "float32")', "needs dtype trit"),
    ('let a = tensor([1], "int8")\nlet b: tensor[int8, 2] = a', "b is annotated"),
    ('let a = tensor([1], "q8") @ tensor([1], "q8")', "'@' between"),
    ('let x: tensor[int9, 1] = zeros("int8", [1])', "tensor dtype must be"),
    ('let a = rshr(tensor([1.0], "float64"), 1)', "needs an integer tensor"),
    ('let v = to_trits(tensor([1], "int8"))', "to_trits() is not defined on tensor[int8, 1]"),
    ('let v = to_trits(zeros("trit", [1, 1, 1]))', "to_trits() is not defined on tensor[trit, 3]"),
])
def test_checker_errors(src, msg):
    diags = check_source(src)
    assert diags and msg in diags[0].message, diags


# ---------------------------------------------------------------- compiled vs interpreted

PROGRAMS = [
    # every integer dtype through every elementwise op, with scalars on both sides and broadcasting
    """
    let ds = ["trit", "int8", "int16", "int32", "int64", "q8"]
    fn show(d) {
        print(d)
    }
    let vals = [[-128, -127, -3, -2, -1, 0, 1, 2, 3, 100, 127], [3074457345618258602, -3074457345618258602, 7]]
    for i in 0..1 { show(i) }
    let a8 = tensor(vals[0], "int8")
    let b8 = tensor([[3], [-2]], "int8")
    print(a8 + b8, a8 - b8, a8 * b8, a8 / b8, floordiv(a8, b8), min(a8, b8), max(a8, 5), -a8, abs(a8), sign(a8))
    let a16 = cast(a8, "int16") * 300
    print(a16, a16 * 300, a16 / 7, rshr(a16, 3), shl(a16, 5), clamp(a16, -1000, 1000))
    let a32 = cast(a16, "int32") * 70000
    print(a32, a32 + 2147483647, a32 - 2147483647, rshr(a32, 31), shl(a32, 40))
    let a64 = tensor(vals[1], "int64")
    print(a64 * 5, a64 + a64 + a64 + a64, -a64, abs(a64), floordiv(a64, -3), a64 / -3, rshr(a64, 62), shl(a64, 3))
    let t = tensor(['+', '0', '-', '+'], "trit")
    let u = tensor(['-', '-', '+', '0'], "trit")
    print(t & u, t | u, -t, rot t, t * u, t + u, t - u)
    let q = cast(tensor([1.5, -2.25, 0.001, 30000.0], "float64"), "q16")
    print(q, q + q, q * q, q / tensor([0.5], "q16"), q * 3, cast(q, "q8"), cast(q, "int32"), cast(q, "float32"))
    """,
    # floats: float32 rounding at every op, IEEE specials, casts both ways
    """
    let f = tensor([0.1, 0.2, 1.0, -3.5, 16777217.0], "float32")
    let g = tensor([3.0, 7.0, 0.0, 2.0, 1.0], "float32")
    print(f + g, f - g, f * g, f / g, -f, abs(f), sign(f), min(f, g), max(f, 0.5))
    let d = cast(f, "float64")
    print(d, d * 3.0, cast(d * 3.0, "float32"), cast(f, "int32"), cast(tensor([2.5, 3.5, -2.5, 1000.0], "float64"), "int8"))
    let z = tensor([0.0, -0.0], "float64")
    print(tensor([1.0, -1.0], "float64") / z, cast(tensor([16777217, -9007199254740993], "int64"), "float32"))
    print(tsum(tensor([0.1, 0.2, 0.3, 0.4, 100000000.0], "float32")), tsum(tensor([100000000.0, 0.1, 0.2, 0.3, 0.4], "float32")))
    print(tmax(tensor([1.0, 3.0, 3.0, 2.0], "float64")), targmax(tensor([1.0, 3.0, 3.0, 2.0], "float64")))
    """,
    # views, aliasing, reshape copy vs view, row assignment, take, slices of views
    """
    let m = zeros("int16", [3, 4])
    for i in 0..3 {
        for j in 0..4 { m[i][j] = i * 10 + j }
    }
    let t = transpose(m)
    let v = reshape(m, [12])
    let c = reshape(t, [12])
    m[1][1] = -5
    t[3][2] = 99
    print(m, v, c, t[1..3], m[2][1..4])
    let x = reshape(m, [2, 2, 3])
    let p = transpose(x, [2, 0, 1])
    print(shape(p)[0], p[1], contiguous(p) == p, p[0][1][1])
    m[0] = tensor([1, 2, 3, 4], "int16")
    m[2] = m[0]
    print(m, take(tensor([5, 6, 7], "int32"), tensor([[2, 0], [1, 1]], "int64")), take(m, tensor([2, 0], "int8")))
    let k = tensor([1, 2, 3], "int8")
    print(k == tensor([1, 2, 3], "int8"), k != k, k == tensor([[1, 2, 3]], "int8")[0], k == tensor([1, 2], "int8"))
    """,
    # matmul in every shape combination and dtype pair
    """
    let w = tensor([[1, 0, -1, 1], [0, 1, 1, -1], [-1, -1, 0, 1]], "trit")
    let x = tensor([3, -128, 127, 9], "int8")
    let X = tensor([[1, 2, 3, 4], [-5, 6, -7, 8]], "int8")
    print(w @ x, w @ transpose(X), transpose(w) @ tensor([1, -2, 3], "int8"), X @ x, x @ x)
    let a = tensor([[1, 2], [3, 4], [5, 6]], "int64")
    let b = tensor([[1, -1, 2], [0, 3, 1]], "int16")
    print(a @ b, b @ a, a @ tensor([7, 8], "int8"), tensor([7, 8, 9], "int32") @ a)
    let A = reshape(cast(tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], "int64"), "int64"), [2, 3, 2])
    let B = reshape(tensor([1, 0, 0, 1, 1, 1, 2, 2], "int64"), [2, 2, 2])
    print(A @ B, A @ tensor([[1, 2], [3, 4]], "int64"), A @ tensor([1, -1], "int64"))
    let f = tensor([[0.1, 0.2, 0.3], [1.0, 2.0, 3.0]], "float32")
    let g = tensor([[1.0, 2.0], [3.0, 4.0], [0.5, 0.25]], "float32")
    print(f @ g, cast(f, "float64") @ cast(g, "float64"), f @ tensor([1.0, 1.0, 1.0], "float32"))
    """,
    # conversions with ints / floats / trits / tvec, construction from nested lists
    """
    let iv = ints_zeros(3)
    iv[0] = 5
    iv[2] = -7
    let fv = floats_zeros(2)
    fv[1] = 2.5
    let tw = ints_zeros(6)
    tw[0] = 1
    tw[4] = -1
    let W = ints_trits(tw, 3)
    print(tensor_of(iv), tensor_of(fv), tensor_of(W), tensor_of(tvec(['+', '-', '0'])))
    let back = to_ints(tensor_of(iv) * 2)
    print(back[2], len(to_floats(cast(tensor_of(iv), "float32"))), to_floats(tensor_of(fv))[1])
    let W2 = to_trits(tensor_of(W))
    let xs = ints_zeros(3)
    xs[0] = 2
    xs[1] = 3
    xs[2] = 4
    print(matvec(W2, xs)[0], matvec(W2, xs)[1], tensor_of(W) @ cast(tensor_of(xs), "int8"))
    let n3 = tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], "int16")
    print(n3, n3[1][0], tsum(n3), tmax(tmax(n3)))
    """,
    # to_trits of rank-1 trit / ptrit tensors: tvecs (views, strided columns, more than 64 trits)
    """
    let n = 70
    let xs = []
    let i = 0
    while i < n {
        push(xs, (i + i / 3) % 3)        # balanced %: -1, 0 or 1
        i = i + 1
    }
    let t = cast(tensor(xs, "int64"), "trit")
    let v = to_trits(t)
    print(v, tvec_len(v), tensor_of(v) == t, to_trits(t[60..70]), to_trits(t[3..3]))
    let m = cast(tensor([[1, -1, 0], [0, 1, 1], [-1, 0, -1]], "int8"), "trit")
    let p = cast(m, "ptrit")
    print(to_trits(m[1]), to_trits(transpose(m)[2]), to_trits(p[2]), to_trits(transpose(p)[0]))
    print(to_trits(cast(tensor(xs, "int64"), "ptrit")) == v, to_trits(gt(tensor([5, -3, 0], "int32"), 0)))
    """,
]


@native
@pytest.mark.parametrize("i", range(len(PROGRAMS)))
def test_compiled_equals_interpreted(i, tmp_path):
    src = "\n".join(line[4:] if line.startswith("    ") else line for line in PROGRAMS[i].splitlines())
    out = same(src, tmp_path)
    assert "error" not in out, out


@native
def test_files_round_trip(tmp_path):
    a = np.arange(-6, 6, dtype=np.int16).reshape(3, 4)
    np.save(tmp_path / "a.npy", a)
    np.save(tmp_path / "f.npy", np.array([0.5, 1.25], dtype=np.float32))
    np.savez(tmp_path / "z.npz", w=np.array([[1, -1], [0, 1]], dtype=np.int8), s=np.array(7))
    from tern import storage
    storage.save(tmp_path / "w.t5", {"m": np.array([[1, 0, -1, 1, 1, 0, -1]], dtype=np.int8)})
    src = f"""
let a = load_tensor("{tmp_path}/a.npy", "int32", 2)
let f = load_tensor("{tmp_path}/f.npy", "float64", 1)
let w = load_tensor("{tmp_path}/z.npz#w", "trit", 2)
let s = load_tensor("{tmp_path}/z.npz#s", "int64", 1)
let t = load_tensor("{tmp_path}/w.t5#m", "trit", 2)
print(a, f, w, s, t)
save_tensor("{tmp_path}/out.npy", a * 2)
save_tensor("{tmp_path}/outq.npy", cast(f, "q4"))
"""
    out = same(src, tmp_path)
    assert out.startswith("<tensor int32 [3, 4]: [[-6, -5, -4, -3]")
    assert np.array_equal(np.load(tmp_path / "out.npy"), a.astype(np.int32) * 2)
    assert np.load(tmp_path / "outq.npy").tolist() == [8, 20]


@native
def test_same_integer_dtype_load_preserves_storage_limits(tmp_path):
    source = []
    expected = {}
    for dtype in ("int8", "int16", "int32", "int64"):
        limits = np.iinfo(dtype)
        values = np.array([limits.min, -1, 0, 1, limits.max], dtype=dtype)
        np.save(tmp_path / f"{dtype}.npy", values)
        expected[dtype] = values
        source.append(f'save_tensor("{tmp_path}/out_{dtype}.npy", load_tensor("{tmp_path}/{dtype}.npy", "{dtype}", 1))')
    assert compiled("\n".join(source), tmp_path) == ("", 0)
    for dtype, values in expected.items():
        assert np.array_equal(np.load(tmp_path / f"out_{dtype}.npy"), values)


@native
@pytest.mark.parametrize("source_dtype,value,target_dtype", [
    ("int16", 128, "int8"), ("int64", -(2**31)-1, "int32"),
    ("uint8", 255, "int8"), ("int8", 2, "trit"), ("int64", 2**31, "q16"),
])
def test_converting_integer_load_still_checks_range(tmp_path, source_dtype, value, target_dtype):
    np.save(tmp_path / "input.npy", np.array([value], dtype=source_dtype))
    out, status = compiled(f'print(load_tensor("{tmp_path}/input.npy", "{target_dtype}", 1))', tmp_path)
    assert status != 0
    assert "outside" in out and "range" in out


@native
def test_saved_files_are_np_saves(tmp_path):
    """Compiled save_tensor writes np.save's bytes: the header's shape is Python's tuple repr ((7,), (3, 5))."""
    shapes = [[7], [3, 5], [2, 3, 4]]
    src = "".join(f'save_tensor("{tmp_path}/s{i}.npy", zeros("float32", {s}) + 1.5)\n' for i, s in enumerate(shapes))
    assert compiled(src, tmp_path) == ("", 0)
    for i, s in enumerate(shapes):
        want = tmp_path / f"w{i}.npy"
        np.save(want, np.full(s, 1.5, np.float32))
        assert (tmp_path / f"s{i}.npy").read_bytes() == want.read_bytes(), s


@native
def test_reload_a_changed_file(tmp_path):
    """load_tensor reads a file saved again, or replaced by a rename, anew (compiled: the runtime keeps files
    mapped for .npz entries loaded one by one, and reuses a mapping only while the file is unchanged)."""
    src = f"""
extern fn rename(src: str, dst: str) -> int32
let p = "{tmp_path}/x.npy"
save_tensor(p, tensor([1], "int64"))
print(load_tensor(p, "int64", 1)[0])
save_tensor("{tmp_path}/tmp.npy", tensor([2, 5], "int64"))
rename("{tmp_path}/tmp.npy", p)
print(load_tensor(p, "int64", 1))
save_tensor(p, tensor([3, 4], "int64"))
print(load_tensor(p, "int64", 1), load_tensor(p, "int64", 1)[1])
"""
    assert same(src, tmp_path) == "1\n<tensor int64 [2]: [2, 5]>\n<tensor int64 [2]: [3, 4]> 4\n"


@native
def test_reductions_do_not_depend_on_threads(tmp_path):
    src = """
let n = 300000
let x = zeros("float32", [n])
let y = zeros("int64", [4, n / 4])
for i in 0..n {
    x[i] = float(i % 1000) * 0.001 + 0.0001
    y[i % 4][i / 4 % (n / 4)] = i * 7919 % 10007 - 5000
}
let m = reshape(x, [600, 500])
let w = cast(m, "float64")
print(tsum(x), tsum(tsum(m)), tmax(x), targmax(tsum(transpose(m))))
print(tsum(tsum(cast(m * m, "float64"))), tsum(tsum(y)), tsum(tmax(y)))
print(tsum(tsum(m @ transpose(m))), tsum(tsum(w @ transpose(w))))
print(tsum(rshr(tsum(y), 3)), tsum(tsum(cast(cast(m, "q12") * cast(m, "q12"), "int64"))))
"""
    outs = {compiled(src, tmp_path, {"TERN_THREADS": t, "TERN_PAR_MIN": "0"})[0] for t in ("1", "3", "8")}
    assert len(outs) == 1
    assert outs.pop() == interpret(src)[0]


@native
def test_kernels_match_builtins(tmp_path):
    rng = np.random.default_rng(1)
    W = rng.integers(-1, 2, (130, 200)).astype(np.int8)
    X = rng.integers(-128, 128, (5, 200)).astype(np.int8)
    E = rng.integers(-127, 128, (300, 200)).astype(np.int8)
    np.save(tmp_path / "w.npy", W)
    np.save(tmp_path / "x.npy", X)
    np.save(tmp_path / "e.npy", E)
    src = f"""
let Wt = load_trits("{tmp_path}/w.npy")
let W = load_tensor("{tmp_path}/w.npy", "trit", 2)
let X = load_tensor("{tmp_path}/x.npy", "int8", 2)
let E = load_tensor("{tmp_path}/e.npy", "int8", 2)
let x0 = to_ints(cast(X[0], "int64"))
print(tensor_of(matvec(Wt, x0)) == W @ X[0])
print(tensor_of(matmul(Wt, to_ints(cast(X, "int64")))) == reshape(transpose(W @ transpose(X)), [5 * 130]))
let e = to_ints(cast(tensor_of(matvec(Wt, x0)), "int64"))
let e8 = cast(clamp(W @ X[0], -128, 127), "int8")
print(tensor_of(matvec_t(Wt, to_ints(cast(e8, "int64")))) == transpose(W) @ e8)
save_tensor("{tmp_path}/sdot.npy", E @ X[1])
save_tensor("{tmp_path}/mm.npy", W @ transpose(X))
"""
    for env in ({}, {"TERN_DEVICE": "gpu"}) if target.METAL else ({},):
        out, code = compiled(src, tmp_path, env)
        assert code == 0 and out == "true\ntrue\ntrue\n", out
        assert np.array_equal(np.load(tmp_path / "sdot.npy"), E.astype(np.int64) @ X[1].astype(np.int64))
        assert np.array_equal(np.load(tmp_path / "mm.npy"), W.astype(np.int64) @ X.T.astype(np.int64))
    assert interpret(src)[0] == "true\ntrue\ntrue\n"


# ---------------------------------------------------------------- the integer forward pass, with tensors


def _forward_program(tmp_path, seed, n_new):
    from test_int_forward import random_float_model
    m = R.quantize_model(random_float_model(seed))
    np.savez(tmp_path / "m.npz", **m)
    prompt = np.random.default_rng(seed).integers(0, 61, 5).astype(np.int64)
    np.save(tmp_path / "p.npy", prompt)
    tokens, logits = R.generate(R.IntModel(m), prompt, n_new)
    src = (ROOT / "examples" / "forward_int_tensor.tern").read_text()
    src = src.replace("data/check/forward_int/model_int.npz", str(tmp_path / "m.npz"))
    src = src.replace("data/check/forward_int/prompt.npy", str(tmp_path / "p.npy"))
    src = src.replace("data/check/forward_int/", f"{tmp_path}/")
    src = src.replace('print("decode_ns", clock_ns() - t0)', "")
    return src.replace("let n_new = 20", f"let n_new = {n_new}"), tokens, logits


def test_forward_tensor_interpreter_matches_intref(tmp_path):
    src, tokens, logits = _forward_program(tmp_path, 3, 6)
    Interpreter(out=lambda s: None).run(src)
    assert np.array_equal(np.load(tmp_path / "tern_tokens_tensor.npy"), tokens)
    assert np.array_equal(np.load(tmp_path / "tern_logits_tensor.npy"), logits)


@native
@pytest.mark.parametrize("seed", [3, 4])
def test_forward_tensor_compiled_matches_intref(tmp_path, seed):
    src, tokens, logits = _forward_program(tmp_path, seed, 6)
    build(src, tmp_path / "prog")
    r = subprocess.run([str(tmp_path / "prog")], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert np.array_equal(np.load(tmp_path / "tern_tokens_tensor.npy"), tokens)
    assert np.array_equal(np.load(tmp_path / "tern_logits_tensor.npy"), logits)


# ---------------------------------------------------------------- fusion (stage 3)

FUSED = """
let a = tensor([[1, -2, 3, 120], [-128, 7, -9, 64]], "int8")
let b = tensor([5, -3, 2, 1], "int8")
let w = cast(a, "int64")
let q = cast(tensor([0.5, -1.75, 3.25, 100.0], "float64"), "q12")
let f = tensor([[0.1, -2.5, 3.0, 1.0], [7.25, 0.0, -0.5, 2.0]], "float32")
print(rshr(w * 77 - cast(b, "int64") * 3, 2) + 1)
print(clamp(a * 2 + b, -50, 50) - b, -(a - b) * b, abs(a - 100) + sign(b))
print(min(max(w, -5) * 3, 9) + floordiv(w, 4) - w / 3, shl(rshr(w, 1), 3) + 1)
print(cast(cast(w * 1000, "int16") + 7, "int32") * 70000, cast(rshr(w, 2), "q12") * cast(b, "q12") + q)
print(q * q - q / cast(tensor([2.0], "float64"), "q12") * 3, f * f + f / 2.0 - f, cast(f * 3.5 - 1.0, "int8") + a)
let t = tensor(['+', '0', '-', '+'], "trit")
print((t & -t) | rot t, t * t - t)
"""


@native
def test_fused_equals_interpreted(tmp_path):
    from tern.compiler import compile_source
    assert compile_source(FUSED).count("bl _rt_t_fused") >= 8  # the chains above are fused
    out = same(FUSED, tmp_path)
    assert "error" not in out
    for env in ({"TERN_DEVICE": "gpu", "TERN_GPU_FUSED_MIN": "1"}, {"TERN_THREADS": "1"}):
        assert compiled(FUSED, tmp_path, env)[0] == out


@native
@pytest.mark.parametrize("src", [
    'let a = tensor([1, 2], "int64")\nlet z = (a + a) * 3 / (a - a) + 1\nprint(z)',
    'let a = tensor([1, 2], "int64")\nlet c = tensor([1, 2, 3], "int64")\nlet z = rshr(a * 2, 1) + c * 5\nprint(z)',
    'let a = tensor([1, 2], "int64")\nlet z = rshr(a * 2 + 1, a - 5) - 1\nprint(z)',
    'let f = tensor([0.0], "float64")\nlet z = cast(f / f + 1.0, "int8") + tensor([1], "int8")\nprint(z)',
])
def test_fused_errors_at_the_failing_operator(src, tmp_path):
    want = None
    try:
        Interpreter(out=lambda s: None).run(src)
    except TernError as e:
        want = str(e)
    assert want is not None
    build(src, tmp_path / "prog")
    r = subprocess.run([str(tmp_path / "prog")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and r.stderr.strip() == f"error: {want}", (r.stderr, want)


@native
def test_fused_large_on_gpu_matches_cpu(tmp_path):
    src = """
let n = 300000
let x = zeros("int32", [3, n])
for i in 0..n {
    x[0][i] = i * 7919 % 100003 - 50000
    x[1][i] = i % 255 - 127
    x[2][i] = abs(i % 17)
}
let y = clamp(rshr(cast(x[0], "int64") * cast(x[1], "int64") + 12345, cast(x[2], "int64")) - cast(x[0], "int64"),
              -1000000, 1000000)
print(tsum(y), tmax(y), tmin(y), y[12345], y[n - 1])
"""
    cpu = compiled(src, tmp_path)
    gpu = compiled(src, tmp_path, {"TERN_DEVICE": "gpu", "TERN_GPU_LOG": "1"})
    assert cpu[1] == 0 and cpu == gpu
    assert cpu[0] == interpret(src)[0]


def test_to_trits_rank1_gives_a_tvec():
    out = run("""
let t = tensor([1, 0, -1, 1], "trit")
let v = to_trits(t)
print(v, tvec_len(v), v == tvec(['+', '0', '-', '+']), to_trits(cast(t, "ptrit")) == v)
print(to_trits(transpose(tensor([[1, -1], [0, 1]], "trit"))[1]), tensor_of(to_trits(t)) == t)
""")
    assert out == ["<tvec 4:+0-+> 4 true true", "<tvec 2:-+> true"]
    out, code = interpret('print(to_trits(tensor([1], "int8")))')
    assert code == 1 and "needs a tensor[trit, 1 or 2]" in out
