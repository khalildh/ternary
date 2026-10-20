"""Tensor equations (`equations { ... }`, tern/equations.py, LANGUAGE.md §33) and the tensor logic builtins
(texp tlog tsqrt ttanh sigmoid relu step widen tmean shift unfold tconcat, §31): interpreter results against
numpy (random einsums against np.einsum, max / min / avg products against broadcasting), the compiler's
checker on every program, checker / parser / run-time errors, and compiled vs interpreted where the native
compiler runs."""

import os
import random
import subprocess

import numpy as np
import pytest

from tern import target
from tern.check import check_source
from tern.compiler import build
from tern.interp import Interpreter
from tern.runtime import TernError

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
    ('let A = zeros("int8", [2, 2])\nequations {\n}', "at least one equation"),
    ('let A = zeros("int8", [2, 2])\nequations {\n    B[i] avg= A[i, j]\n    B[i] avg= A[j, i]\n}',
     "avg= takes one equation"),
    ('let A = zeros("int8", [2, 2])\nequations {\n    B[i, i.] = softmax(A[i, j])\n}', "a diagonal index can't be"),
    ('let A = zeros("int8", [2, 2])\nequations {\n    B[i, j] = A[i + 1, i]\n}',
     "an index with an offset or a window appears twice"),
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


# ---------------------------------------------------------------- Einstein projection, ^, index values

def test_einstein_projection():
    # an index is aggregated at the innermost product holding it, else at the innermost function, else over the
    # whole right side: B is added once per j in Y, but once in Z (W[i] X[i] is a product)
    src = """
let A = tensor([[1, 2, 3], [4, 5, 6]], "int64")
let B = tensor([10, 20], "int64")
let W = tensor([1, 2, 3], "int64")
let X = tensor([1, 1, 1], "int64")
let F = tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]], "float64")
equations {
    Y[i] = A[i, j] + B[i]
    Z = W[i] X[i] + 7
    K[i, i'] = exp(-(F[i, j] - F[i', j])^2 / 2.0)
    P[p: 3, d] = p * 10 + d + 0 * A[0, d]
}
print(Y, Z, P)
print(K)
"""
    out = run(src).splitlines()
    assert out[0] == "<tensor int64 [2]: [36, 75]> 13 <tensor int64 [3, 3]: [[0, 1, 2], [10, 11, 12], [20, 21, 22]]>"
    F = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    want = np.exp(-((F[:, None, :] - F[None, :, :]) ** 2).sum(-1) / 2.0)
    np.testing.assert_allclose(values(out[1]), want.ravel(), rtol=1e-15)
    checks(src)


# ---------------------------------------------------------------- Prolog syntax, queries, backward chaining

PROLOG = """
equations {
    Parent(Alice, Bob)
    Parent(Bob, Chris)
    Parent(Bob, Dan)
    Parent(Ed, Alice)
    Female(Alice)
    Ancestor(x, y) :- Parent(x, y)
    Ancestor(x, z) :- Ancestor(x, y), Parent(y, z)
    Mother(x, y) :- Parent(x, y), Female(x)
    Orphan(x) :- Person(x), not HasParent(x)
    HasParent(y) :- Parent(x, y)
    Person(x) :- Parent(x, y)
    Person(y) :- Parent(x, y)
    Likes(x, Pizza) :- Parent(x, y)
    Ancestor(Alice, Chris)?
    Ancestor(Chris, Alice)?
    Ancestor(Alice, x)?
    Ancestor(x, Dan)?
    Mother(x, y)?
    Orphan(x)?
    Likes(x, y)?
    Nobody(x) :- Parent(x, Chris), Female(x)
    Nobody(x)?
}
print(Alice, Pizza, shape(Ancestor))
"""


def test_prolog():
    assert run(PROLOG) == ("true\nfalse\n{Bob, Chris, Dan}\n{Alice, Bob, Ed}\n{(Alice, Bob)}\n{Ed}\n"
                           "{(Alice, Pizza), (Bob, Pizza), (Ed, Pizza)}\n{}\n0 5 [6, 6]\n")
    checks(PROLOG)


BACKWARD = """
equations backward {
    P(A, B)
    P(B, C)
    P(C, D)
    P(X, Y)
    Anc(x, y) :- P(x, y)
    Anc(x, z) :- Anc(x, y), P(y, z)
    Desc(x, y) :- P(y, x)
    Unused(x) :- P(x, y)
    Anc(A, x)?
    Anc(x, D)?
    Desc(D, x)?
}
"""


def test_backward_chaining():
    assert run(BACKWARD) == "{B, C, D}\n{A, B, C}\n{C}\n"
    checks(BACKWARD)
    from tern import parser as P
    lets = [s.name for s in P.parse(BACKWARD).stmts if isinstance(s, P.Let)]
    assert "Unused" not in lets  # nothing a query does not need
    assert any("Anc_at" in n for n in lets)  # Anc(A, x)?: Alice's row by a fixpoint over vectors
    # (Anc(x, D)? binds the argument the left-recursive rule does not keep in place: the full Anc is computed)
    only_row = BACKWARD.replace("    Anc(x, D)?\n", "")
    assert run(only_row) == "{B, C, D}\n{C}\n"
    lets = [s.name for s in P.parse(only_row).stmts if isinstance(s, P.Let)]
    assert "Anc" not in lets and any("Anc_at" in n for n in lets)


@pytest.mark.parametrize("src,msg", [
    ("equations {\n    E(A, B)\n    Win(x) :- E(x, y), not Win(y)\n}", "negation inside a recursive cycle"),
    ("equations {\n    E(A, B)\n    R(x) :- not E(x, y)\n}", "must appear in a positive atom"),
    ("equations {\n    E(A, B)\n    E(A, B, C)\n}", "E has 2 arguments elsewhere, 3 here"),
    ("equations {\n    E(A, x)\n}", "a fact holds objects"),
    ("equations {\n    E(A, B)\n    R[x] :- E(x, y)\n}", "a rule's head is a relation"),
])
def test_prolog_errors(src, msg):
    out, code = interpret(src)
    assert code == 1 and msg in out, out


# ---------------------------------------------------------------- gradients

@pytest.mark.parametrize("case", sorted(__import__("tests.eq_gradcheck", fromlist=["CASES"]).CASES))
def test_gradients(case):
    from tests.eq_gradcheck import run as grad_run
    res, src = grad_run(case)
    assert isinstance(res, float) and res < 1e-6, (res, src)
    checks(src)


@pytest.mark.parametrize("src,msg", [
    ('let W = zeros("float64", [2])\nequations {\n    L = W[i]\n    grad M wrt W\n}', "M is not a tensor computed"),
    ('fn sq(t) { return t * t }\nlet W = zeros("float64", [2])\nequations {\n    L = sq(W[i])\n    grad L wrt W\n}',
     "no derivative for sq()"),
])
def test_gradient_errors(src, msg):
    out, code = interpret(src)
    assert code == 1 and msg in out, out


# ---------------------------------------------------------------- sparse relations

@pytest.mark.parametrize("seed", range(10))
def test_sparse_vs_dense(seed):
    rng = np.random.default_rng(seed)
    n, m, d = 5, 4, 3
    tuples = sorted({(int(rng.integers(n)), int(rng.integers(m))) for _ in range(7)})
    Z = rng.normal(size=(m, d))
    V = rng.normal(size=(n,))
    dense = np.zeros((n, m))
    for a, b in tuples:
        dense[a, b] = 1.0
    src = f"""
let T = tensor({ints(np.array(tuples))}, "int64")
let Z = tensor({floats(Z)}, "float64")
let V = tensor({floats(V)}, "float64")
let N = {n}
let M = {m}
equations {{
    sparse R(N, M) = T
    Agg[a, k] = R(a, b) Z[b, k]
    Back[b] = R(a, b) V[a]
    Cnt = R(a, b)
    Deg[a] = R(a, b)
}}
print(Agg)
print(Back)
print(Cnt, Deg)
"""
    out = run(src).splitlines()
    np.testing.assert_allclose(values(out[0]), (dense @ Z).ravel(), rtol=1e-14)
    np.testing.assert_allclose(values(out[1]), (dense.T @ V).ravel(), rtol=1e-14)
    assert out[2].startswith(f"{len(tuples)} ")
    assert values(out[2].split(" ", 1)[1]) == list(dense.sum(1))
    checks(src)


# ---------------------------------------------------------------- the tlogic std module, examples

TLOGIC = """
import tlogic
let A = cast(rand32([5, 2], 1, 1), "float64") / 4294967296.0
let B = cast(rand32([4, 2], 2, 1), "float64") / 4294967296.0
let C = cast(rand32([3, 2], 3, 1), "float64") / 4294967296.0
let G0 = tensor([[[1.0, 0.5], [0.2, -1.0]], [[0.3, 2.0], [-0.7, 0.4]]], "float64")
equations {
    T[i, j, k] = G0[a, b, c] A[i, a] B[j, b] C[k, c]
}
let (g, u1, u2, u3) = tlogic.tucker3(T, 2, 2, 2, 40, 2)
print(tlogic.rel_error(T, tlogic.reconstruct3(g, u1, u2, u3)) < 0.000000001)
let (g2, v1, v2) = tlogic.tucker2(reshape(T, [5, 12]), 2, 2, 40)
print(tlogic.rel_error(reshape(T, [5, 12]), tlogic.reconstruct2(g2, v1, v2)) < 0.000000001)
let R = cast(lt(rand32([20, 20], 4, 1), 429496729), "trit")
let E = tlogic.trit_embedding(512, 20, 4, 9)
print(tlogic.decode_relation(tlogic.embed_relation(R, E), E, 1) == R)
"""


def test_tlogic_module():
    assert run(TLOGIC) == "true\ntrue\ntrue\n"
    checks(TLOGIC)


def test_slides_and_learning_examples():
    root = os.path.join(os.path.dirname(__file__), "..", "examples", "tensor_logic")
    with open(os.path.join(root, "slides.tern")) as fh:
        out = run(fh.read())
    assert out.count("true") >= 7 and "false" not in out, out
    with open(os.path.join(root, "learn.tern")) as fh:
        out = run(fh.read())
    assert "< 0.05: true" in out and "every pair right: true" in out, out


@pytest.mark.parametrize("src,msg", [
    ('print(bcast(tensor([1, 2], "int8"), tensor([1, 2, 3], "int8")))', "bcast(): cannot broadcast [2] to [3]"),
    ('print(sum_like(tensor([1, 2], "int8"), tensor([1, 2, 3], "int8")))', "sum_like(): cannot sum [2] down to [3]"),
    ('print(tfold(tensor([[1, 2]], "int8"), 1))', "tfold(): axis 1 out of range"),
    ('print(trange(-1))', "trange(): length -1 < 0"),
    ('print(tzeros(tensor([1], "int8"), [2, -1]))', "tzeros(): bad shape [2, -1]"),
])
def test_helper_builtin_errors(src, msg):
    out, code = interpret(src)
    assert code == 1 and msg in out, out


def test_helper_builtins():
    src = """
let a = tensor([[1, -2, 3], [-4, 5, -6]], "int8")
let f = tensor([[0.5, 1.0, 2.0]], "float32")
print(zeros_like(a), ones_like(f), ones_like(tensor([0], "q8")))
print(bcast(f, a), sum_like(a, tensor([[0], [0]], "int8")), sum_like(a, tensor([0, 0, 0], "int16")))
let u = unfold(tensor([1, 2, 3, 4], "int64"), 0, 2)
print(tfold(u, 0), trange(4), tzeros(f, [2, 2]), tsin(tensor([0.0], "float64")), tcos(tensor([0.0], "float64")))
"""
    assert run(src) == (
        "<tensor int8 [2, 3]: [[0, 0, 0], [0, 0, 0]]> <tensor float32 [1, 3]: [[1.0, 1.0, 1.0]]> <tensor q8 [1]: [256]>\n"
        "<tensor float32 [2, 3]: [[0.5, 1.0, 2.0], [0.5, 1.0, 2.0]]> <tensor int8 [2, 1]: [[2], [-5]]> "
        "<tensor int8 [3]: [-3, 3, -3]>\n"
        "<tensor int64 [4]: [1, 4, 6, 8]> <tensor int64 [4]: [0, 1, 2, 3]> <tensor float32 [2, 2]: [[0.0, 0.0], "
        "[0.0, 0.0]]> <tensor float64 [1]: [0.0]> <tensor float64 [1]: [1.0]>\n")
    checks(src)


@native
@pytest.mark.parametrize("src", [PROLOG, BACKWARD, TLOGIC], ids=["prolog", "backward", "tlogic"])
def test_compiled_same_v2(src, tmp_path):
    assert compiled(src, tmp_path) == interpret(src)


@native
def test_compiled_slides(tmp_path):
    for name in ("slides.tern", "learn.tern"):
        path = os.path.join(os.path.dirname(__file__), "..", "examples", "tensor_logic", name)
        with open(path) as fh:
            src = fh.read()
        assert compiled(src, tmp_path) == interpret(src)


# ---------------------------------------------------------------- diagonals

DIAG = """
let A = tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], "int64")
let T3 = tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], "int64")
let v = tensor([1, 2, 3], "int64")
equations {
    Diag[i] = A[i, i]
    Trace = A[i, i]
    D3[i, k] = T3[i, k, i]
    DiagM[i, i] = v[i]
    Outer[i, i, j] = v[i] v[j]
    Sq[i, j] = A[i, i] A[j, j]
}
print(Diag, Trace, D3, DiagM)
print(Outer[1], Sq[2])
let Edges = tensor([[0, 0], [0, 1], [2, 2], [1, 0]], "int64")
let Z = tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], "float64")
let N = 3
equations {
    sparse E(N, N) = Edges
    Self[n, d] = E(n, n) Z[n, d]
    Loops = E(n, n)
}
print(Self, Loops)
equations {
    Likes(Ann, Ann)
    Likes(Ann, Bob)
    Likes(Bob, Bob)
    Likes(Cy, Ann)
    Narcissist(x) :- Likes(x, x)
    Same(x, x) :- Likes(x, y)
    Narcissist(x)?
    Same(x, y)?
}
"""


def test_diagonals():
    assert run(DIAG) == (
        "<tensor int64 [3]: [1, 5, 9]> 15 <tensor int64 [2, 2]: [[1, 3], [6, 8]]> <tensor int64 [3, 3]: [[1, 0, 0], "
        "[0, 2, 0], [0, 0, 3]]>\n"
        "<tensor int64 [3, 3]: [[0, 0, 0], [2, 4, 6], [0, 0, 0]]> <tensor int64 [3]: [9, 45, 81]>\n"
        "<tensor float64 [3, 2]: [[1.0, 10.0], [0.0, 0.0], [3.0, 30.0]]> 2\n"
        "{Ann, Bob}\n{(Ann, Ann), (Bob, Bob), (Cy, Cy)}\n")
    checks(DIAG)


@pytest.mark.parametrize("seed", range(20))
def test_random_diagonal_einsums(seed):
    """Products with repeated indices (in a factor, and on the left) against np.einsum."""
    rng = random.Random(500 + seed)
    letters = "ijk"
    n = rng.randint(1, 3)
    factors = []
    for _ in range(rng.randint(1, 2)):
        r = rng.randint(1, 3)
        factors.append("".join(rng.choice(letters) for _ in range(r)))
    used = sorted(set("".join(factors)), key=letters.index)
    keep = "".join(rng.sample(used, rng.randint(0, len(used))))
    arrays = [np.array([rng.randint(-9, 9) for _ in range(n ** len(f))], dtype=np.int64).reshape([n] * len(f))
              for f in factors]
    decl = [f'let T{k} = tensor({ints(a)}, "int64")' for k, a in enumerate(arrays)]
    rhs = " ".join(f"T{k}[{', '.join(f)}]" for k, f in enumerate(factors))
    lhs_idx = list(keep) + ([keep[0]] if keep and rng.random() < 0.5 else [])  # sometimes a diagonal on the left
    lhs = f"Y[{', '.join(lhs_idx)}]" if lhs_idx else "Y"
    src = "\n".join(decl) + f"\nequations {{\n    {lhs} = {rhs}\n}}\nprint(Y)\n"
    want = np.einsum(",".join(factors) + "->" + keep, *arrays)
    if len(lhs_idx) > len(keep):  # the repeated index's values on a diagonal (a new last axis)
        full = np.zeros(want.shape + (n,), dtype=np.int64)
        for idx in np.ndindex(*want.shape):
            full[idx + (idx[0],)] = want[idx]
        want = full
    got = run(src)
    if lhs_idx:
        assert values(got) == list(want.ravel()), src
    else:
        assert int(got) == int(want), src
    checks(src)


def test_diagonal_length_check():
    out, code = interpret('let A = zeros("int8", [2, 3])\nequations {\n    D[i] = A[i, i]\n}')
    assert code == 1 and "index i has length 2 in A (axis 0) and 3 in A (axis 1)" in out, out


@pytest.mark.parametrize("src,msg", [
    ('print(tdiag(zeros("int8", [2, 3]), 0, 1))', "tdiag(): axes 0 and 1 have lengths 2 and 3"),
    ('print(tdiag(zeros("int8", [2, 2]), 1, 0))', "tdiag(): axes 1 and 0 must satisfy"),
    ('print(tdiag_embed(zeros("int8", [2]), 0, 2))', "tdiag_embed(): axes 0 and 2 must satisfy"),
])
def test_diag_builtin_errors(src, msg):
    out, code = interpret(src)
    assert code == 1 and msg in out, out


def test_diag_builtins():
    src = """
let a = tensor([[1, 2], [3, 4]], "int8")
print(tdiag(a, 0, 1), tdiag_embed(tensor([5, 6], "int8"), 0, 1), tdiag_embed(a, 0, 2)[1])
"""
    assert run(src) == ("<tensor int8 [2]: [1, 4]> <tensor int8 [2, 2]: [[5, 0], [0, 6]]> "
                        "<tensor int8 [2, 2]: [[0, 3], [0, 4]]>\n")
    checks(src)


@native
def test_compiled_diagonals(tmp_path):
    assert compiled(DIAG, tmp_path) == interpret(DIAG)


def test_triadic_and_htm_as_equations():
    path = os.path.join(os.path.dirname(__file__), "..", "examples", "triadic_htm_equations.tern")
    with open(path) as fh:
        src = fh.read()
    out = []
    Interpreter(out=out.append).run(src, path)  # (imports triadic_memory from examples/)
    text = "\n".join(out)
    assert text.count("true") == 6 and "false" not in text and "48 / 48" in text, text


# ---------------------------------------------------------------- constants on the left, sparse joins

LEFT_CONSTS = """
let Init = tensor([1.0, 0.0], "float64")
let W = tensor([[0.0, 1.0], [1.0, 0.0]], "float64")
let U = tensor([[0.0, 0.5, 0.0, 0.5], [0.0, 0.0, 0.5, 0.0]], "float64")
equations {
    S[i, 0] = Init[i]
    S[i, t + 1] = W[i, j] S[j, t] + U[i, t + 1]
}
print(S)
let v = tensor([7, 8], "int64")
equations {
    E[i, 2] = v[i]
    F[1, i] = v[i]
    G[Bob, i] = v[i]
    G[Alice, i] = v[i] * 2
    One[3] = v[i]
}
print(E, F, G, One)
"""


def test_constants_on_the_left():
    assert run(LEFT_CONSTS) == (
        "<tensor float64 [2, 4]: [[1.0, 0.5, 1.0, 1.5], [0.0, 1.0, 1.0, 1.0]]>\n"
        "<tensor int64 [2, 3]: [[0, 0, 7], [0, 0, 8]]> <tensor int64 [2, 2]: [[0, 0], [7, 8]]> "
        "<tensor int64 [2, 2]: [[7, 8], [14, 16]]> <tensor int64 [4]: [0, 0, 0, 15]>\n")
    checks(LEFT_CONSTS)


@pytest.mark.parametrize("seed", range(10))
def test_sparse_joins_vs_dense(seed):
    rng = np.random.default_rng(seed)
    n = 4
    ta = sorted({(int(rng.integers(n)), int(rng.integers(n))) for _ in range(6)})
    tb = sorted({(int(rng.integers(n)), int(rng.integers(n))) for _ in range(5)})
    wa = rng.normal(size=len(ta))
    A = np.zeros((n, n))
    for (x, y), w in zip(ta, wa):
        A[x, y] = w
    B = np.zeros((n, n))
    for x, y in tb:
        B[x, y] = 1.0
    V = rng.normal(size=n)
    src = f"""
let TA = tensor({ints(np.array(ta))}, "int64")
let WA = tensor({floats(wa)}, "float64")
let TB = tensor({ints(np.array(tb))}, "int64")
let V = tensor({floats(V)}, "float64")
let N = {n}
equations {{
    sparse R(N, N) = TA, WA
    sparse Q(N, N) = TB
    Comp[x, z] = R(x, y) Q(y, z)
    Back[x] = R(x, y) Q(y, x) V[x]
    Cross = R(a, b) Q(c, d)
    Chain[x, w] = Q(x, y) R(y, z) Q(z, w)
}}
print(Comp)
print(Back)
print(Cross)
print(Chain)
"""
    out = run(src).splitlines()
    np.testing.assert_allclose(values(out[0]), (A @ B).ravel(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(values(out[1]), np.diag(A @ B) * V, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(float(out[2]), A.sum() * B.sum(), rtol=1e-12)
    np.testing.assert_allclose(values(out[3]), (B @ A @ B).ravel(), rtol=1e-12, atol=1e-12)
    checks(src)


def test_learning_an_rnn_through_the_fixpoint():
    src = """
let U = tensor([[1.0, 0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0, 0.0]], "float64")
let Tg = tensor([[0.5, -0.5, 0.5, -0.5, 0.5]], "float64")
let W = tensor([[0.1]], "float64")
let V = tensor([[0.1, 0.1]], "float64")
let first = 0.0
let last = 0.0
for step_no in 0..200 {
    equations {
        S[i, t + 1] = tanh(W[i, j] S[j, t] + V[i, k] U[k, t + 1])   # (S at t = -1 reads as 0)
        L = (S[i, t] - Tg[i, t])^2
        grad L wrt W, V
    }
    if step_no == 0 { first = L }
    last = L
    W = W - dW * 0.2
    V = V - dV * 0.2
}
print(first > 0.1, last < 0.000001)
"""
    assert run(src) == "true true\n"
    checks(src)


def test_gradients_through_tensors_without_indices():
    # a block tensor without indices (C) read by later equations is a [1]-shaped tensor inside the block: gradients
    # flow through it, and `grad ... wrt C` gives its (scalar) gradient
    src = """
let W = tensor([1.0, 2.0], "float64")
let X = tensor([3.0, 4.0], "float64")
equations {
    C = W[i] X[i]
    L = C * C + sqrt(C)
    grad L wrt W, C
}
print(C, L, dW, dC)
"""
    assert run(src) == ("11.0 124.3166247903554 <tensor float64 [2]: [66.45226701686664, 88.60302268915552]> "
                        "22.15075567228888\n")
    checks(src)


def test_block_in_a_module(tmp_path):
    # the lowered statements share no nodes: the module resolver renames the top-level names of a module in place
    (tmp_path / "rel.tern").write_text('let W = tensor([1.0, 2.0], "float64")\nequations {\n    Z = W[i] W[i]\n'
                                       '    Y[i] = W[i] * Z\n    grad Z wrt W\n}\n')
    main = tmp_path / "main.tern"
    main.write_text("import rel\nprint(rel.Z, rel.Y, rel.dW)\n")
    out = []
    Interpreter(out=out.append).run(main.read_text(), str(main))
    assert out == ["5.0 <tensor float64 [2]: [5.0, 10.0]> <tensor float64 [2]: [2.0, 4.0]>"]
