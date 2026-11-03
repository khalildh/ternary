import sys, numpy as np
from fractions import Fraction
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))
from linear import intref as R
rng = np.random.default_rng(0)
T, H, dk, dv = 256, 1, 32, 32
def trits(shape, p=0.15):
    r = rng.random(shape); return ((r < p).astype(np.int64) - (r > 1 - p).astype(np.int64))
qt, kt = trits((T, H, dk)), trits((T, H, dk))
V = rng.integers(-2**23, 2**23, (T, H, dv)).astype(np.int64)
B = rng.integers(32768, 65536, (T, H)).astype(np.int64)
A = (65536 - rng.integers(0, 1024, (T, H))).astype(np.int64)
o_spec, S_spec = R.run(qt, kt, V, B, A)
# 1) the spec's per-step map, applied as an exact rational affine map (no rounding): same math, rounding removed
c = R.inv_sqrt_q16(np.abs(kt).sum(-1))
def exact_seq(T_):
    S = np.zeros((dk, dv), dtype=object); S[:] = Fraction(0)
    outs = []
    for t in range(T_):
        a = Fraction(int(A[t,0]), 65536); g = Fraction(int(B[t,0]) * int(c[t,0]), 2**32); cc = Fraction(int(c[t,0]), 65536)
        k = kt[t,0].astype(object)
        S = a * S
        e = k @ S
        d = V[t,0].astype(object) - cc * e
        w = g * d
        S = S + np.outer(k, w)
        outs.append(qt[t,0].astype(object) @ S)
    return np.array(outs, dtype=object), S
oe, Se = exact_seq(T)
dif = np.array([float(x) for x in (oe - o_spec[:,0]).ravel()])
print("spec (rounded per step) vs exact rational: max |diff| = %.1f Q24 LSB, mean %.2f; outputs ~2^%.0f" % (abs(dif).max(), abs(dif).mean(), np.log2(abs(o_spec).mean())))
# 2) bit growth: exact transition product over a chunk  P = prod_t a_t (I - g_t k k^T) as integers / 2^?
for C in (1, 4, 16, 64):
    P = np.eye(dk, dtype=object); den = 1
    for t in range(C):
        a, Bc, cc = int(A[t,0]), int(B[t,0]) * int(c[t,0]), 1  # g = Bc * c / 2^48 if c folded exactly: use g=Bc*c / 2^48
        k = kt[t,0].astype(object)
        M = np.eye(dk, dtype=object) * 2**48 - Bc * int(c[t,0]) * np.outer(k, k)   # 2^48 (I - g k k^T), exact
        P = a * (M @ P); den *= 2**64
    mx = max(abs(int(x)) for x in P.ravel())
    print(f"chunk {C}: exact transition product needs {mx.bit_length()} bit numerators over 2^{den.bit_length()-1}")
# 3) chunked WY/UT in float64 from chunk-start state, then round: how close to the spec?
def chunked(Cn):
    S = np.zeros((dk, dv)); out = np.zeros((T, dv))
    a = A[:,0] / 65536; g = (B[:,0] * c[:,0]) / 2**32; cc = c[:,0] / 65536
    for s in range(0, T, Cn):
        K = kt[s:s+Cn,0].astype(float); Q = qt[s:s+Cn,0].astype(float); Vc = V[s:s+Cn,0].astype(float)
        la = np.log(a[s:s+Cn]); cum = np.cumsum(la)              # gamma_t = prod_{<=t} a
        G = np.exp(cum[:,None] - cum[None,:])                     # decay from j to t
        Cc = len(K); L = np.tril(G * (K @ K.T), -1) * (g[s:s+Cn]*cc[s:s+Cn]/cc[s:s+Cn])[:,None]
        # u_t = g_t (v_t - cc_t k_t^T S_{t-}); S_{t-} = gam_t S0 + sum_{j<t} G_tj k_j u_j^T ; e uses unnormalized k scaled by cc
        Lm = np.tril(G * (K @ K.T), -1) * (g[s:s+Cn] * cc[s:s+Cn])[:,None]
        rhs = g[s:s+Cn,None] * (Vc - cc[s:s+Cn,None] * (np.exp(cum)[:,None] * (K @ S)))
        U = np.linalg.solve(np.eye(Cc) + Lm, rhs)
        out[s:s+Cn] = np.exp(cum)[:,None] * (Q @ S) + (np.tril(G * (Q @ K.T))) @ U
        S = np.exp(cum[-1]) * S + (np.exp(cum[-1] - cum)[:,None] * K).T @ U
    return np.rint(out)
for Cn in (16, 32, 64):
    o = chunked(Cn); d = o - o_spec[:,0]; de = o - np.array([float(x) for x in oe.ravel()]).reshape(T, dv)
    print(f"float64 chunk {Cn}: vs spec max {abs(d).max():.0f} LSB, bit-exact {np.mean(d==0):.1%}; vs exact rational max {abs(de).max():.2f}")
# op counts per token per head, dk=dv=32, nonzeros n~0.3 dk
n = int(0.3 * dk)
seq = dict(mul=dk*dv + 2*dv, add=3*n*dv)
for Cn in (16, 32, 64):
    mul = (Cn*Cn*dk/2 + Cn**3/6 + Cn*Cn*dv/2*2 + dk*dv) / Cn   # (KK^T trit: adds), solve C^3/6, U solve rhs C^2 dv/2, QK@U C^2 dv/2, decay
    print(f"chunk {Cn}: ~{(Cn**3/6 + Cn*Cn*dv)/Cn + dk*dv/Cn:.0f} mults + ~{(Cn*Cn*dk + 3*Cn*n*dv)/Cn:.0f} trit adds per token vs sequential {seq}")
