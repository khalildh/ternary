"""How exactly is the integer FFN invariant under a code-basis rotation with compensation in C? Scratch only."""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))
from tern import intref_hybrid as IH
D, F, CQ = int(sys.argv[1]), int(sys.argv[2]), 127
cfg = IH.Cfg(256, D, 1, 2, F, 1, 1, 32)
rng = np.random.default_rng(0)
N = 512
Wxy = rng.uniform(-D ** -0.5, D ** -0.5, (2 * F, D))
C = rng.normal(0, 0.02, (D, F * F))
h = rng.normal(0, 1, (N, D))
def ffn(Wxy, C, h):
    P, e = IH.quantize_rows(Wxy)
    C8P, Ce = IH.quantize_rows(C)
    hq, ha = IH.quant(np.rint(h * 2 ** 16).astype(np.int64))          # h as Q16 -> int8 rows + scales
    p = IH.lin(hq, ha, IH.w8(P), e, 16, IH.P_MAX)
    c8, ac, n = IH.codes(p, cfg)
    xy, axy = IH.pair(c8, ac, cfg)
    return IH.cube(xy, axy, IH.w8(C8P), Ce, np.zeros((N, D), np.int64), cfg)
def rot(k):
    Q, _ = np.linalg.qr(rng.normal(size=(k, k)))
    return Q
def transformed(R, S):
    W2 = Wxy.copy(); W2[:F] = R @ Wxy[:F]; W2[F:] = S @ Wxy[F:]
    C2 = (C.reshape(D, F, F) @ np.kron(np.eye(1), 1)) if False else np.einsum("dij,ki,lj->dkl", C.reshape(D, F, F), R, S).reshape(D, F * F)
    return W2, C2
base = ffn(Wxy, C, h).astype(np.float64)
def rel(a): return float(np.sqrt(((a - base) ** 2).mean()) / np.sqrt((base ** 2).mean()))
# float reference of the same rotation (no rounding) to confirm the identity
def ffn_f(Wxy, C, h):
    x = h @ Wxy[:F].T; y = h @ Wxy[F:].T
    x /= np.linalg.norm(x, axis=1, keepdims=True); y /= np.linalg.norm(y, axis=1, keepdims=True)
    return np.sqrt(D) * (x[:, :, None] * y[:, None, :]).reshape(N, -1) @ C.T
R, S = rot(F), rot(F)
W2, C2 = transformed(R, S)
print("float identity rel err:", np.abs(ffn_f(W2, C2, h) - ffn_f(Wxy, C, h)).max() / np.abs(ffn_f(Wxy, C, h)).max())
print("int: identity (requantize only)      rel rms", rel(ffn(Wxy, C, h)))
sp = np.diag(np.where(rng.random(F) < 0.5, 1, -1))[rng.permutation(F)]
print("int: signed permutation x, y         rel rms", rel(ffn(*transformed(sp, sp.T), h)))
print("int: (-I, -I)                        rel rms", rel(ffn(*transformed(-np.eye(F), -np.eye(F)), h)))
for t in range(3):
    print("int: random rotation (R, S)          rel rms", rel(ffn(*transformed(rot(F), rot(F)), h)))
# scale of the rounding alone: perturb C by one int8 half-level (the rounding floor)
print("int: common scale 1.7 on x half      rel rms", rel(ffn(np.vstack([1.7 * Wxy[:F], Wxy[F:]]), C, h)))
print("int: per-row random scales on x half rel rms", rel(ffn(np.vstack([rng.uniform(0.5, 2, (F, 1)) * Wxy[:F], Wxy[F:]]), C, h)))
