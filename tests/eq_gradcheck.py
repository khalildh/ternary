"""Finite-difference checks of `grad` in tensor equations (used by tests/test_equations.py; run directly to
print every case)."""
import numpy as np
from tern.interp import Interpreter
from tern.runtime import TernError

def floats(xs):
    return "[" + ", ".join(floats(x) for x in xs) + "]" if np.ndim(xs) else repr(float(xs))

CASES = {
 "relu_sig_exp": ("L = sig(relu(W[i, j] X[j]) + exp(W[i, j] * 0.1))", {"W": (3, 2)}, {"X": (2,)}),
 "sqrt_div": ("L = sqrt(W[i] W[i] + 1.0) / (W[j] + 3.0)", {"W": (3,)}, {}),
 "norm": ("N[i, k.] = norm(W[i, k] X[k])\n        L = N[i, k] N[i, k] V[i, k]", {"W": (2, 3)}, {"X": (3,), "V": (2, 3)}),
 "maxpool": ("P[x / 2] max= W[x] W[x]\n        L = P[x] V[x]", {"W": (4,)}, {"V": (2,)}),
 "avgpool": ("P[x / 2, y / 2] avg= W[x, y]\n        L = P[x, y] P[x, y]", {"W": (4, 4)}, {}),
 "conv": ("F[x] = K[d] W[x + d]\n        L = F[x] F[x] V[x]", {"W": (5,), "K": (2,)}, {"V": (5,)}),
 "shift_const": ("S[t] = W[t + 1] - W[t - 1] + W[0] * V[t]\n        L = S[t] S[t]", {"W": (4,)}, {"V": (4,)}),
 "concat": ("M[p, dm] = concat(A[h, p, d])\n        L = M[p, dm] V[p, dm]", {"A": (2, 3, 2)}, {"V": (3, 4)}),
 "maxagg": ("M[i] max= W[i, j] X[j]\n        L = M[i] M[i]", {"W": (3, 4)}, {"X": (4,)}),
 "minagg_two": ("M[i] min= W[i, j]\n        M[i] min= X[i]\n        L = M[i]", {"W": (3, 2)}, {"X": (3,)}),
 "multi_eq": ("Y[i] = W[i, j] X[j]\n        Y[i] = W[i, i'] W[i', 0]\n        L = Y[i] Y[i]", {"W": (2, 2)}, {"X": (2,)}),
 "softmax_tanh": ("C[p, q.] = softmax(W[p, d] W[q, d])\n        L = tanh(C[p, q] V[q, p])", {"W": (3, 2)}, {"V": (3, 3)}),
 "pow_log": ("L = log(W[i]^2 + 1.0) * 2.0", {"W": (3,)}, {}),
 "reuse": ("H[i] = W[i, j] X[j]\n        G[i] = H[i] H[i] + H[i]\n        L = G[i] + H[i] V[i]", {"W": (2, 3)}, {"X": (3,), "V": (2,)}),
 "tensor_loss": ("L[i] = W[i, j] X[j]", {"W": (2, 3)}, {"X": (3,)}),
 "sparse": ("sparse R(3, 3) = Edges\n        A[n, d] = R(n, m) W[m, d]\n        L = A[n, d] A[n, d] V[n, d]", {"W": (3, 2)}, {"V": (3, 2)}),
 "sin_cos": ("L = sin(W[i]) cos(W[i] * 2.0)", {"W": (3,)}, {}),
 "diag": ("D[i] = W[i, i] + W[i, j] X[j]\n        L = D[i] D[i] + W[i, i]", {"W": (3, 3)}, {"X": (3,)}),
 "diag_left": ("M[i, i, k] = W[i] V[k]\n        L = M[i, j, k] U[i, j, k] M[i, j, k]", {"W": (3,), "V": (2,)}, {"U": (3, 3, 2)}),
 "sparse_diag": ("sparse R(3, 3) = Edges\n        A[n, d] = R(n, n) W[n, d]\n        L = A[n, d] A[n, d] V[n, d]", {"W": (3, 2)}, {"V": (3, 2)}),
 "sparse_weights": ("sparse R(3, 3) = Edges, Wt\n        A[n, d] = R(n, m) V[m, d]\n        L = A[n, d] A[n, d]", {"Wt": (4,)}, {"V": (3, 2)}),
 "rnn_fixpoint": ("S[i, 0] = Init[i]\n        S[i, t + 1] = tanh(W[i, j] S[j, t] + V[i, k] U[k, t + 1])\n        L = S[i, t] Tg[i, t]", {"W": (2, 2), "V": (2, 3), "Init": (2,)}, {"U": (3, 4), "Tg": (2, 4)}),
 "cycle_fixpoint": ("A[i, t + 1] = sig(W[i, j] B[j, t]) + X[i, t + 1]\n        B[i, t] = tanh(A[i, t] + Vb[i])\n        L = B[i, t] B[i, t] - A[i, t]", {"W": (2, 2), "Vb": (2,)}, {"X": (2, 3)}),
 "lhs_const": ("M[i, 1] = W[i, j] X[j]\n        M[i, 0] = W[i, 0]\n        L = M[i, c] M[i, c] V[i, c]", {"W": (2, 3)}, {"X": (3,), "V": (2, 2)}),
 "sparse_join": ("sparse R(3, 3) = Edges, Wt\n        sparse Q(3, 3) = Edges\n        A[x, z] = R(x, y) Q(y, z) V[z]\n        L = A[x, z] A[x, z]", {"Wt": (4,), "V": (3,)}, {}),
 "scalar_chain": ("C = W[i] X[i]\n        D = tanh(C) * C + sqrt(C * C + 1.0)\n        L = D * D + W[i] D", {"W": (3,)}, {"X": (3,)}),
 "scalar_fixpoint": ("H[0] = Init[0]\n        H[t + 1] = tanh(H[t] * Wv[0] + M) * Mask[t + 1]\n        M = H[0] * 0.5 + Wv[1]\n        L = H[t] H[t] Tg[t]", {"Wv": (2,), "Init": (1,)}, {"Tg": (4,), "Mask": (4,)}),
 "scalar_loss_fixpoint": ("H[0] = Init[0]\n        H[t + 1] = tanh(H[t] * Wv[0] + M) * Mask[t + 1]\n        M = H[0] * Wv[1] + 0.25\n        L = M * M + H[t] H[t]", {"Wv": (2,), "Init": (1,)}, {"Mask": (4,)}),
 "abs_avg": ("M[i] avg= abs(W[i, j] - X[j])\n        L = M[i] M[i]", {"W": (2, 3)}, {"X": (3,)}),
}

def run(case, seed=0):
    eqs, learn, data = CASES[case]
    rng = np.random.default_rng(seed)
    vals = {n: rng.normal(size=s) for n, s in {**learn, **data}.items()}
    if "Mask" in vals:  # 0 at t = 0 (the recurrence leaves the base case alone), else 1
        vals["Mask"] = np.array([0.0] + [1.0] * (len(vals["Mask"]) - 1))
    lines = [f'let {n} = tensor({floats(v)}, "float64")' for n, v in vals.items()]
    lines.append('let Edges = tensor([[0, 1], [1, 2], [2, 0], [2, 2]], "int64")')
    names = list(learn)
    args = ", ".join(names + list(data) + ["Edges"])
    reduce_l = "L" if case != "tensor_loss" else "tsum(L)"
    lines.append(f"fn f({args}) {{\n    equations {{\n        {eqs}\n        grad L wrt {', '.join(names)}\n    }}\n"
                 f"    return ({reduce_l}, {', '.join('d' + n for n in names)})\n}}")
    lines.append(f"let r = f({args})")
    lines.append("let eps = 0.000001\nlet worst = 0.0")
    for k, n in enumerate(names):
        others = lambda rep: ", ".join(rep if m == n else m for m in names + list(data) + ["Edges"])
        lines.append(f"""for q in 0..len(reshape({n}, [-1])) {{
    let a = contiguous({n})
    let fa = reshape(a, [-1])
    fa[q] = fa[q] + eps
    let b = contiguous({n})
    let fb = reshape(b, [-1])
    fb[q] = fb[q] - eps
    let fd = (f({others('a')}).0 - f({others('b')}).0) / (2.0 * eps)
    let g = reshape(r.{k + 1}, [-1])[q]
    let e = abs(fd - g) / (1.0 + abs(fd))
    if e > worst {{ worst = e }}
}}""")
    lines.append("print(worst)")
    src = "\n".join(lines)
    out = []
    try:
        Interpreter(out=out.append).run(src)
    except TernError as e:
        return f"error: {e.msg}", src
    return float(out[-1]), src

if __name__ == "__main__":
    for c in CASES:
        res, src = run(c)
        ok = isinstance(res, float) and res < 1e-6
        print(f"{'ok ' if ok else 'BAD'} {c}: {res}")
