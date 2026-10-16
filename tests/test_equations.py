"""Tensor equations (`equations { ... }`, tern/equations.py, LANGUAGE.md §33) and the tensor logic builtins
(texp tlog tsqrt ttanh sigmoid relu step widen tmean shift unfold tconcat, §31): interpreter results against
numpy (random einsums against np.einsum, max / min / avg products against broadcasting), the compiler's
checker on every program, checker / parser / run-time errors, and compiled vs interpreted where the native
compiler runs."""

import os
import platform
import random
import shutil
import subprocess

import numpy as np
import pytest

from tern.check import check_source
from tern.compiler import build
from tern.interp import Interpreter
from tern.runtime import TernError

native = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)


def interpret(src):
    out = []
    try:
        Interpreter(out=out.append).run(src)
        return "".join(line + "\n" for line in out), 0
    except TernError as e:
        return "".join(line + "\n" for line in out) + f"error: {e.msg}\n", 1


def compiled(src, tmp_path):
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120, env=dict(os.environ))
    out = r.stdout
    if r.returncode:
        msg = r.stderr.strip().split(": ", 2)[-1] if r.stderr else ""
        out += f"error: {msg}\n"
    return out, r.returncode


def run(src):
    out, code = interpret(src)
    assert code == 0, out
    return out


def checks(src):
    errs = [d for d in check_source(src) if d.severity == "error"]
    assert not errs, errs[0].message


def ints(xs):
    """A tern tensor literal of an int numpy array."""
    return "[" + ", ".join(ints(x) for x in xs) + "]" if np.ndim(xs) else str(int(xs))


def floats(xs):
    return "[" + ", ".join(floats(x) for x in xs) + "]" if np.ndim(xs) else repr(float(xs))


def values(line):
    """The numbers of a printed tensor."""
    body = line.split(":", 1)[1] if ":" in line else line
    return [float(w) for w in body.replace("[", " ").replace("]", " ").replace(",", " ").replace(">", " ").split()]


# ---------------------------------------------------------------- examples with known results

FAMILY = """
let Parent = zeros("trit", [5, 5])
Parent[0][1] = '+'
Parent[1][2] = '+'
Parent[1][3] = '+'
Parent[3][4] = '+'
let Sister = zeros("trit", [5, 5])
Sister[2][3] = '+'
equations {
    Aunt[x, z] = step(Sister[x, y] Parent[y, z])
    Anc[x, y] max= Parent[x, y]
    Anc[x, z] max= Anc[x, y] Parent[y, z]
    Kids[x] = Parent[x, y]
    Facts = Parent[x, y]
}
print(Aunt[2])
print(Anc)
print(Kids, Facts)
"""


def test_datalog():
    assert run(FAMILY) == ("<tensor trit [5]: [0, 0, 0, 0, 1]>\n"
                           "<tensor int64 [5, 5]: [[0, 1, 1, 1, 1], [0, 0, 1, 1, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 1], "
                           "[0, 0, 0, 0, 0]]>\n"
                           "<tensor int64 [5]: [1, 2, 0, 1, 0]> 4\n")
    checks(FAMILY)


def test_mutual_recursion_and_order():
    # Even / Odd path lengths: a cycle of two tensors; Uses is defined before what it reads
    src = """
let E = zeros("trit", [4, 4])
E[0][1] = '+'
E[1][2] = '+'
E[2][3] = '+'
equations {
    Uses[x, y] = Odd[x, y] + Even[x, y]
    Odd[x, y] max= E[x, y]
    Odd[x, z] max= Even[x, y] E[y, z]
    Even[x, z] max= Odd[x, y] E[y, z]
}
print(Odd[0], Even[0], Uses[0])
"""
    assert run(src) == ("<tensor int64 [4]: [0, 1, 0, 1]> <tensor int64 [4]: [0, 0, 1, 0]> "
                        "<tensor int64 [4]: [0, 1, 1, 1]>\n")
    checks(src)


def test_neural_layers():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(3, 4))
    W1 = rng.normal(size=(5, 4))
    W2 = rng.normal(size=(2, 5))
    src = f"""
let X = tensor({floats(X)}, "float64")
let W1 = tensor({floats(W1)}, "float64")
let W2 = tensor({floats(W2)}, "float64")
let b = 0.25
equations {{
    H[n, j] = relu(W1[j, i] X[n, i] + b)
    Y[n, k.] = softmax(W2[k, j] H[n, j])
    S[n, j] = sig(W1[j, i] X[n, i])
    T[n, j] = tanh(W1[j, i] X[n, i]) * 2.0
    L[n, j.] = norm(W1[j, i] X[n, i])
}}
print(Y)
print(S)
print(T)
print(L)
"""
    lines = run(src).splitlines()
    H = np.maximum(X @ W1.T + 0.25, 0)
    Z = H @ W2.T
    E = np.exp(Z - Z.max(1, keepdims=True))
    np.testing.assert_allclose(values(lines[0]), (E / E.sum(1, keepdims=True)).ravel(), rtol=1e-12)
    A = X @ W1.T
    np.testing.assert_allclose(values(lines[1]), (1 / (1 + np.exp(-A))).ravel(), rtol=1e-12)
    np.testing.assert_allclose(values(lines[2]), (2 * np.tanh(A)).ravel(), rtol=1e-12)
    d = A - A.mean(1, keepdims=True)
    np.testing.assert_allclose(values(lines[3]), (d / np.sqrt((d * d).mean(1, keepdims=True) + 1e-5)).ravel(),
                               rtol=1e-9)
    checks(src)


def test_index_functions():
    rng = np.random.default_rng(5)
    img = rng.integers(-9, 9, size=(6, 6))
    flt = rng.integers(-2, 3, size=(3, 2))
    src = f"""
let Image = tensor({ints(img)}, "int16")
let Filter = tensor({ints(flt)}, "int8")
equations {{
    F[x, y] = Filter[dx, dy] Image[x + dx, y + dy]
    P[x / 2, y / 3] = Image[x, y]
    M[x / 3, y / 2] max= Image[x, y]
    A[x / 2, y / 2] avg= Image[x, y]
    S[x, y] = Image[x, y + 1] - Image[x, y - 2]
}}
print(F)
print(P)
print(M)
print(A)
print(S)
"""
    lines = run(src).splitlines()
    pad = np.zeros((9, 8), dtype=np.int64)
    pad[:6, :6] = img
    F = sum(flt[a, b] * pad[a:a + 6, b:b + 6] for a in range(3) for b in range(2))
    assert values(lines[0]) == list(F.ravel())
    assert values(lines[1]) == list(img.reshape(3, 2, 2, 3).sum(axis=(1, 3)).ravel())
    assert values(lines[2]) == list(img.reshape(2, 3, 3, 2).max(axis=(1, 3)).ravel())
    s = img.reshape(3, 2, 3, 2).sum(axis=(1, 3))
    assert values(lines[3]) == [round_tz(v, 4) for v in s.ravel()]
    shifted = np.zeros_like(img)
    shifted[:, :5] = img[:, 1:]
    back = np.zeros_like(img)
    back[:, 2:] = img[:, :4]
    assert values(lines[4]) == list((shifted - back).ravel())
    checks(src)


def round_tz(a, b):
    """tern int division: to nearest, ties toward zero."""
    q, r = divmod(abs(a), b)
    if 2 * r > b:
        q += 1
    return q if a >= 0 else -q


def test_recurrence_and_concat_and_constants():
    src = """
let U = tensor([[1, 0, 2, 0, 0], [0, 0, 0, 0, 1]], "int64")
let W = tensor([[1, 1], [0, 2]], "int64")
let A = tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], "int8")
let k = 1
equations {
    H[i, t + 1] = W[i, j] H[j, t] + U[i, t + 1]
    Merge[p, dm] = concat(A[h, p, dv])
    Sel[p] = A[(k), p, 0]
    Last = H[1, 4]
}
print(H, Merge, Sel, Last)
"""
    U = np.array([[1, 0, 2, 0, 0], [0, 0, 0, 0, 1]])
    W = np.array([[1, 1], [0, 2]])
    H = np.zeros_like(U)
    prev = np.zeros(2, dtype=np.int64)
    for t in range(5):
        prev = W @ prev + U[:, t]
        H[:, t] = prev
    want = (f"<tensor int64 [2, 5]: {ints(H).replace('], [', '], [')}> "
            "<tensor int8 [2, 4]: [[1, 2, 5, 6], [3, 4, 7, 8]]> <tensor int8 [2]: [5, 7]> " + str(H[1, 4]) + "\n")
    assert run(src) == want
    checks(src)


def test_scalar_terms_and_widening():
    # C is added once (after the projection); trit and int8 operands combine exactly in int64
    src = """
let W = tensor([1, -1, 1], "trit")
let X = tensor([100, 100, 100], "int8")
let C = 7
equations {
    Y = W[i] X[i] + C
    Z[i] = X[i] + X[i] + W[i]
    Q[i] = X[i] / 3
    R[i] = -X[i] * 2
}
print(Y, Z, Q, R)
"""
    assert run(src) == ("107 <tensor int64 [3]: [201, 199, 201]> <tensor int64 [3]: [33, 33, 33]> "
                        "<tensor int64 [3]: [-200, -200, -200]>\n")
    checks(src)


@pytest.mark.parametrize("seed", range(40))
def test_random_einsums(seed):
    """Random products of 1..3 tensors with random index patterns (sum aggregation) against np.einsum."""
    rng = random.Random(seed)
    letters = "ijklm"
    sizes = {c: rng.randint(1, 4) for c in letters}
    nf = rng.randint(1, 3)
    factors = []
    for _ in range(nf):
        r = rng.randint(1, 3)
        factors.append("".join(rng.sample(letters, r)))
    used = sorted(set("".join(factors)), key=letters.index)
    out = "".join(rng.sample(used, rng.randint(0, min(3, len(used)))))
    dtypes = ["trit", "int8", "int16", "int64"]
    arrays, decl = [], []
    for k, f in enumerate(factors):
        d = rng.choice(dtypes)
        lo, hi = (-1, 1) if d == "trit" else (-50, 50)
        a = np.array([rng.randint(lo, hi) for _ in range(int(np.prod([sizes[c] for c in f])))],
                     dtype=np.int64).reshape([sizes[c] for c in f])
        arrays.append(a)
        decl.append(f'let T{k} = tensor({ints(a)}, "{d}")')
    rhs = " ".join(f"T{k}[{', '.join(f)}]" for k, f in enumerate(factors))
    lhs = f"Y[{', '.join(out)}]" if out else "Y"
    src = "\n".join(decl) + f"\nequations {{\n    {lhs} = {rhs}\n}}\nprint(Y)\n"
    want = np.einsum(",".join(factors) + "->" + out, *arrays)
    got = run(src)
    if out:
        assert values(got) == list(want.ravel()), src
        assert f"[{', '.join(str(sizes[c]) for c in out)}]" in got
    else:
        assert int(got) == int(want), src
    checks(src)


@pytest.mark.parametrize("seed", range(20))
def test_random_max_min_products(seed):
    rng = random.Random(100 + seed)
    letters = "ijkl"
    sizes = {c: rng.randint(1, 3) for c in letters}
    f1 = "".join(rng.sample(letters, rng.randint(1, 3)))
    f2 = "".join(rng.sample(letters, rng.randint(1, 3)))
    used = sorted(set(f1 + f2), key=letters.index)
    out = "".join(rng.sample(used, rng.randint(1, len(used))))
    agg = rng.choice(["max", "min"])
    arrs = [np.array([rng.randint(-9, 9) for _ in range(int(np.prod([sizes[c] for c in f])))],
                     dtype=np.int64).reshape([sizes[c] for c in f]) for f in (f1, f2)]
    src = (f'let A = tensor({ints(arrs[0])}, "int8")\nlet B = tensor({ints(arrs[1])}, "int32")\n'
           f"equations {{\n    Y[{', '.join(out)}] {agg}= A[{', '.join(f1)}] B[{', '.join(f2)}]\n}}\nprint(Y)\n")
    # the elementwise product over all indices, reduced over those not in out
    full = np.einsum(f"{f1},{f2}->{''.join(used)}", *arrs)
    red = tuple(i for i, c in enumerate(used) if c not in out)
    r = full.max(axis=red) if agg == "max" else full.min(axis=red)
    kept = [c for c in used if c in out]
    r = np.transpose(r, [kept.index(c) for c in out]) if r.ndim else r
    assert values(run(src)) == list(np.ravel(r)), src
    checks(src)


def test_examples_check():
    root = os.path.join(os.path.dirname(__file__), "..", "examples", "tensor_logic")
    for f in sorted(os.listdir(root)):
        if f.endswith(".tern"):
            with open(os.path.join(root, f)) as fh:
                checks(fh.read())


# ---------------------------------------------------------------- errors

@pytest.mark.parametrize("src,msg", [
    ('let A = zeros("int8", [2, 2])\nequations {\n    B[i, k] = A[i, j]\n}', "index k on the left"),
    ('let A = zeros("int8", [2, 2])\nequations {\n    B[i] sum= A[i, j]\n}', "expected '=', '+=', 'max='"),
    ("let p' = 1", "p' is an index name"),
    ('let A = zeros("int8", [2, 2])\nequations {\n    B[i, j] = B[i, k] A[k, j]\n}', "B has no starting value"),
    ('let A = zeros("int8", [2, 2])\nequations {\n    B[i] = A[i, j]\n    B[i] max= A[j, i]\n}',
     "use different aggregations"),
    ('let A = zeros("int8", [2, 2])\nequations {\n    B[i] = A[i, i]\n}', "an index appears twice"),
    ('let A = zeros("int8", [2, 2])\nequations {\n}', "at least one equation"),
    ('let A = zeros("int8", [2, 2])\nequations {\n    B[i] avg= A[i, j]\n    B[i] avg= A[j, i]\n}',
     "avg= takes one equation"),
    ('let A = zeros("int8", [2, 2])\nequations {\n    B[i, i] = A[i, j]\n}', "index repeated on the left"),
    ('let A = zeros("int8", [2, 2])\nequations {\n    B[i, j] = A[i, j - k]\n    C[k] = A[k, k]\n}',
     "an index appears twice"),
    ('let A = zeros("int8", [2, 2])\nequations {\n    B[i, j] = A[i, j - w] A[w, i]\n}',
     "j - w: an index may be offset"),
    ('let A = zeros("float32", [2, 2])\nequations {\n    B[i, j] = clamp(A[i, j], A[j, i], 1.0)\n}',
     "only the first argument"),
])
def test_parse_errors(src, msg):
    out, code = interpret(src)
    assert code == 1 and msg in out, out


def test_runtime_length_check():
    src = ('let A = zeros("int8", [2, 2])\nlet C = zeros("int8", [3, 3])\nequations {\n'
           '    B[i, k] = A[i, j] C[j, k]\n}')
    out, code = interpret(src)
    assert code == 1 and "index j has length 2 in A (axis 1) and 3 in C (axis 0)" in out
    src2 = ('let A = zeros("int8", [5, 4])\nequations {\n    P[x / 2, y] = A[x, y]\n}')
    out, code = interpret(src2)
    assert code == 1 and "not a multiple of the pooling size 2" in out


# ---------------------------------------------------------------- the builtins

BUILTINS = """
let f = tensor([[0.0, 1.0, -2.0], [3.0, -1000.0, 0.5]], "float32")
print(texp(f), tlog(tensor([0.0, 1.0, -1.0], "float64")), tsqrt(tensor([4.0, 2.0, -1.0], "float64")))
print(ttanh(f), sigmoid(f))
let a = tensor([[1, -2, 3], [-4, 5, -6]], "int8")
print(relu(a), relu(f), step(a), step(f), widen(a), widen(f))
print(tmean(a), tmean(a[0]), tmean(f), tmean(f[1]))
print(shift(a, 1, 1), shift(a, 1, -1), shift(a, 0, 1), shift(a, 1, 5))
print(unfold(tensor([1, 2, 3, 4], "int64"), 0, 2), unfold(a, 0, 3))
print(tconcat(a, a, 0), tconcat(a, a[0..1], 0), tconcat(a, a, 1))
let p = cast(tensor([[1, 0, -1], [0, 1, 1]], "trit"), "ptrit")
print(shift(p, 1, 1), relu(p), step(p), tconcat(p, p, 0))
"""


def test_builtins():
    out = run(BUILTINS).splitlines()
    assert out[0] == ("<tensor float32 [2, 3]: [[1.0, 2.7182817459106445, 0.1353352814912796], [20.08553695678711, "
                      "0.0, 1.6487212181091309]]> <tensor float64 [3]: [-inf, 0.0, nan]> <tensor float64 [3]: [2.0, "
                      "1.4142135623730951, nan]>")
    assert out[3] == ("<tensor int64 [2]: [1, -2]> 1 <tensor float32 [2]: [-0.3333333432674408, "
                      "-332.1666564941406]> -332.1666564941406")
    assert out[4] == ("<tensor int8 [2, 3]: [[-2, 3, 0], [5, -6, 0]]> <tensor int8 [2, 3]: [[0, 1, -2], [0, -4, 5]]> "
                      "<tensor int8 [2, 3]: [[-4, 5, -6], [0, 0, 0]]> <tensor int8 [2, 3]: [[0, 0, 0], [0, 0, 0]]>")
    assert out[5].startswith("<tensor int64 [4, 2]: [[1, 2], [2, 3], [3, 4], [4, 0]]> <tensor int8 [2, 3, 3]: "
                             "[[[1, -2, 3], [-4, 5, -6], [0, 0, 0]], [[-4, 5, -6], [0, 0, 0], [0, 0, 0]]]>")
    assert out[7] == ("<tensor trit [2, 3]: [[0, -1, 0], [1, 1, 0]]> <tensor trit [2, 3]: [[1, 0, 0], [0, 1, 1]]> "
                      "<tensor trit [2, 3]: [[1, 0, 0], [0, 1, 1]]> <tensor trit [4, 3]: [[1, 0, -1], [0, 1, 1], "
                      "[1, 0, -1], [0, 1, 1]]>")
    checks(BUILTINS)


@pytest.mark.parametrize("src,msg", [
    ('print(texp(tensor([1], "int8")))', "texp(): needs a float tensor"),
    ('print(shift(tensor([1], "int8"), 1, 0))', "shift(): axis 1 out of range"),
    ('print(unfold(tensor([1], "int8"), 0, -1))', "unfold(): the window length must be >= 0"),
    ('print(tconcat(tensor([[1, 2]], "int8"), tensor([[1, 2, 3]], "int8"), 0))', "tconcat(): shapes [1, 2] and [1, 3]"),
    ('print(tmean(zeros("int8", [2, 0])))', "tmean() of an empty tensor"),
    ('print(widen(tensor([1], "q8")))', "widen() is not defined on q8 tensors"),
])
def test_builtin_errors(src, msg):
    out, code = interpret(src)
    assert code == 1 and msg in out, out


@pytest.mark.parametrize("src,msg", [
    ('print(texp(tensor([1], "int8")))', "texp(): needs a float tensor"),
    ('print(tconcat(tensor([1], "int8"), tensor([1], "int16"), 0))', "dtypes differ"),
    ('print(tconcat(tensor([1], "int8"), tensor([[1]], "int8"), 0))', "ranks differ"),
    ('print(widen(tensor([1], "q8")))', "widen() is not defined on q8 tensors"),
    ('print(unfold(zeros("int8", [1, 1, 1, 1, 1, 1]), 0, 2))', "unfold(): result rank above 6"),
])
def test_builtin_checker_errors(src, msg):
    diags = check_source(src)
    assert diags and msg in diags[0].message, diags


# ---------------------------------------------------------------- compiled vs interpreted


@native
@pytest.mark.parametrize("src", [FAMILY, BUILTINS], ids=["family", "builtins"])
def test_compiled_same(src, tmp_path):
    assert compiled(src, tmp_path) == interpret(src)


@native
def test_compiled_examples(tmp_path):
    for name in ("exp_datalog.tern", "exp_embed.tern"):
        path = os.path.join(os.path.dirname(__file__), "..", "examples", "tensor_logic", name)
        with open(path) as fh:
            src = fh.read()
        assert compiled(src, tmp_path) == interpret(src)
