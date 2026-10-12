# Triadic memory: binary SDRs (1-bit cube, reference) vs sparse ternary (+/-1) hypervectors.
import numpy as np, sys, time
n, p = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(0)
Mmax = int(sys.argv[3]); checkpoints = [int(c) for c in sys.argv[4].split(',')]
Q = 300  # queries per checkpoint

def rand_idx(m):  # m sparse index sets, p distinct sorted positions each
    return np.sort(np.argsort(rng.random((m, n)), axis=1)[:, :p], axis=1)

X, Y, Z = rand_idx(Mmax), rand_idx(Mmax), rand_idx(Mmax)
SX, SY, SZ = (rng.choice([-1, 1], (Mmax, p)).astype(np.int8) for _ in range(3))

B = np.zeros(n**3, bool)            # binary 1-bit cube
C = np.zeros(n**3, np.int32)        # ternary, signed counters (tensor product)
P = np.zeros(n**3, bool); N = np.zeros(n**3, bool)  # ternary, trit cell = (p,n) bit pair; (1,1)=conflict -> 0

def cells(a, b):
    f = (X[a:b, :, None, None]*n*n + Y[a:b, None, :, None]*n + Z[a:b, None, None, :]).ravel()
    s = (SX[a:b, :, None, None]*SY[a:b, None, :, None]*SZ[a:b, None, None, :]).ravel()
    return f, s

def topp(r):  # C reference binarize(): threshold at p-th largest, keep ties, threshold >= 1
    t = np.maximum(np.sort(r)[-p], 1)
    return np.nonzero(r >= t)[0]

def query(i, noise):
    x, y, sx, sy = X[i].copy(), Y[i].copy(), SX[i].copy(), SY[i].copy()
    if noise:  # replace `noise` active positions of x with random ones (random signs)
        x[:noise] = rng.choice(np.setdiff1d(np.arange(n), x), noise, replace=False)
        sx[:noise] = rng.choice([-1, 1], noise)
    rows = (x[:, None]*n*n + y[None, :]*n).ravel()[:, None] + np.arange(n)
    w = (sx[:, None]*sy[None, :]).ravel()[:, None]
    rb = B[rows].sum(0)
    rc = (w*C[rows]).sum(0)
    rt = (w*(P[rows].astype(np.int8) - N[rows])).sum(0)
    out = []
    zb = topp(rb); out.append(len(zb) == p and np.array_equal(zb, Z[i]))
    for r in (rc, rt):
        z = topp(np.abs(r))
        out.append(len(z) == p and np.array_equal(z, Z[i]) and np.array_equal(np.sign(r[z]), SZ[i]))
    return out

print(f"n={n} p={p} (n/p)^3={(n//p)**3}  memory: binary {n**3/8e6:.1f}MB, trit cube {2*n**3/8e6:.1f}MB, counters int8 {n**3/1e6:.1f}MB")
print(f"{'M':>8} {'noise':>5} | exact recall: binary  tern-counter  tern-trit | conflict cells")
done = 0
for M in checkpoints:
    for a in range(done, M, 20000):
        b = min(a+20000, M); f, s = cells(a, b)
        B[f] = True
        C += np.bincount(f, weights=s, minlength=n**3).astype(np.int32)
        P[f[s > 0]] = True; N[f[s < 0]] = True
    done = M
    for noise in (0, 2):
        idx = rng.choice(M, Q, replace=False)
        acc = np.mean([query(i, noise) for i in idx], 0)
        print(f"{M:>8} {noise:>5} | {acc[0]:21.3f} {acc[1]:13.3f} {acc[2]:10.3f} | {np.mean(P&N):.4f}", flush=True)
