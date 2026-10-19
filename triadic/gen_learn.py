"""Learned context codes for the pixel generator (triadic/README.md section 60; numpy): can SAM (sam/ref.py's rule,
docs/sam.md) or backprop learn better codes for examples/tri_gen_digits.tern's contexts than random chunks, and do
more training examples (shifted copies) help?

Context features: label, row, column and k causal neighbours' values (one-hot); an encoder MLP (rule bp or sam for its
hidden layer, Adam) maps them to two top-p signed codes x, y (n = 300, p = 10). The memory is the cube's content per
value, G_v = sum over pixels of value v of x y^T, read S_v = x^T G_v y / p^2 (counts). Trained to predict each training
pixel's value from the others (leave-one-out, cross-entropy on smoothed counts, gradients by reverse reads; the
memory is refreshed from 20k sampled pixels every 20 steps). Generation as tri_gen_digits.tern's full mode with
lam: a product of experts with the (label, position) memory. Mode chunk: random chunk codes (the tern program's).

    uv run --with scikit-learn python -m triadic.gen_learn MODE K SHIFTS STEPS
        MODE chunk | bp | sam; K 3 | 5 neighbours; SHIFTS: +-SHIFTS-pixel shifted copies of every training digit
"""
import sys

import numpy as np

from triadic.gen_digits import load

n, p = 300, 10
NB = {3: [(0, -1), (-1, 0), (-1, -1)], 5: [(0, -1), (0, -2), (-1, 0), (-1, -1), (-1, 1)]}

def augment(q, y, shifts):
    out, oy = [], []
    for dy in range(-shifts, shifts + 1):
        for dx in range(-shifts, shifts + 1):
            g = np.zeros((len(q), 8, 8), np.int64)
            src = q.reshape(-1, 8, 8)
            ys, yd = (slice(0, 8 - dy), slice(dy, 8)) if dy >= 0 else (slice(-dy, 8), slice(0, 8 + dy))
            xs, xd = (slice(0, 8 - dx), slice(dx, 8)) if dx >= 0 else (slice(-dx, 8), slice(0, 8 + dx))
            g[:, yd, xd] = src[:, ys, xs]
            out.append(g.reshape(len(q), 64)); oy.append(y)
    return np.concatenate(out), np.concatenate(oy)

def contexts(q, y, nb):
    """per pixel: [label, row, col, nb values...] and value"""
    N = len(q); g = q.reshape(N, 8, 8)
    rows = []
    for r in range(8):
        for c in range(8):
            f = [y, np.full(N, r), np.full(N, c)]
            for dr, dc in nb:
                rr, cc = r + dr, c + dc
                f.append(g[:, rr, cc] if 0 <= rr < 8 and 0 <= cc < 8 else np.full(N, 3))
            rows.append((np.stack(f, 1), g[:, r, c]))
    F = np.concatenate([a for a, _ in rows]); v = np.concatenate([b for _, b in rows])
    return F, v

def onehot(F, k):
    parts = [np.eye(10)[F[:, 0]], np.eye(8)[F[:, 1]], np.eye(8)[F[:, 2]]] + [np.eye(4)[F[:, 3 + j]] for j in range(k)]
    return np.concatenate(parts, 1)

def topp(u):
    out = np.zeros_like(u); idx = np.argsort(-np.abs(u), 1)[:, :p]; r = np.arange(len(u))[:, None]
    out[r, idx] = np.sign(u[r, idx]); return out

class Enc:
    def __init__(self, rule, din, seed, H=256, lr=1e-3):
        rng = np.random.default_rng(seed); g = lambda *s: rng.normal(0, 1/np.sqrt(s[-1]), s)
        self.rule, self.lr, self.t = rule, lr, 0
        self.P = {"W1": g(H, din), "W2": g(2 * n, H)}
        if rule == "sam": self.P.update(Wb=g(H, 2 * n), V=g(H, H), Vb=g(H, H))
        self.m = {k: 0 for k in self.P}; self.v = {k: 0 for k in self.P}
    def fwd(self, f):
        h = f @ self.P["W1"].T; a = np.maximum(h, 0); return h, a, a @ self.P["W2"].T
    def codes(self, f, chunk=20000):
        xs, ys = [], []
        for a in range(0, len(f), chunk):
            u = self.fwd(f[a:a + chunk])[2]; xs.append(topp(u[:, :n]).astype(np.int8)); ys.append(topp(u[:, n:]).astype(np.int8))
        return np.concatenate(xs).astype(float), np.concatenate(ys).astype(float)
    def step(self, f, e_u):
        h, a, _ = self.fwd(f); P = self.P; d = {"W2": e_u.T @ a}; gate = (h > 0)
        if self.rule == "bp": e_a = gate * (e_u @ P["W2"])
        else:
            ab = e_u @ P["Wb"].T; e_a = gate * (ab @ P["Vb"].T)
            d["Wb"] = (a @ P["V"].T).T @ e_u; d["V"] = ab.T @ a; d["Vb"] = a.T @ ab
        d["W1"] = e_a.T @ f; self.t += 1
        for k, D in d.items():
            g = -D; self.m[k] = 0.9*self.m[k] + 0.1*g; self.v[k] = 0.999*self.v[k] + 0.001*g*g
            self.P[k] -= self.lr * (self.m[k]/(1-0.9**self.t)) / (np.sqrt(self.v[k]/(1-0.999**self.t)) + 1e-8)

def memory(XY, v):
    X, Y = XY
    return np.stack([(X[v == k].T @ Y[v == k]) for k in range(3)])   # G_v = sum count x (x) y  (3, n, n)

def heldout_ll(code_fn, G, qt, yt, nb, alpha=0.1):
    """mean -log p(value) per pixel of held-out digits, with p from the memory's counts (+ alpha smoothing)."""
    Ft, vt = contexts(qt, yt, nb)
    S = np.maximum(read(G, code_fn(Ft)), 0) + alpha
    return float(-np.log(S[np.arange(len(vt)), vt] / S.sum(1)).mean())

def read(G, XY):
    X, Y = XY
    return np.einsum("bi,vij,bj->bv", X, G, Y) / p**2               # in counts

def train(rule, Fo, v, k, steps, seed, sub=20000, Q=512, alpha=0.1):
    rng = np.random.default_rng(seed); enc = Enc(rule, Fo.shape[1], seed)
    for s in range(steps):
        if s % 20 == 0:                                              # refresh the memory from a sample of pixels
            m = rng.choice(len(Fo), min(sub, len(Fo)), replace=False)
            G = memory(enc.codes(Fo[m]), v[m]) * (len(Fo) / len(m))
        q = rng.choice(len(Fo), Q); Xq, Yq = enc.codes(Fo[q])
        S = np.einsum("bi,vij,bj->bv", Xq, G, Yq) / p**2
        S[np.arange(Q), v[q]] -= 1.0 * (len(Fo) / len(m)) * (np.isin(q, m))   # leave the pixel itself out (if sampled)
        S = np.maximum(S, 0) + alpha
        # dL/dS for L = -log p_true
        dS = 1.0 / S.sum(1, keepdims=True) - (np.arange(3)[None] == v[q][:, None]) / S[np.arange(Q), v[q]][:, None]
        gX = np.einsum("bv,vij,bj->bi", dS, G, Yq) / p**2           # reverse reads of the memory
        gY = np.einsum("bv,vij,bi->bj", dS, G, Xq) / p**2
        enc.step(Fo[q], -np.concatenate([gX, gY], 1) / Q)
    return enc

def generate(code_fn, G, nb, k, G0=None, B_per=20, sharp=2.0, seed=1, mix=0.0, lp=None, lam=0.0):
    rng = np.random.default_rng(seed); lab = np.repeat(np.arange(10), B_per); B = len(lab)
    img = np.zeros((B, 8, 8), np.int64)
    for r in range(8):
        for c in range(8):
            f = [lab, np.full(B, r), np.full(B, c)]
            for dr, dc in nb:
                rr, cc = r + dr, c + dc
                f.append(img[:, rr, cc] if 0 <= rr < 8 and 0 <= cc < 8 else np.full(B, 3))
            X = code_fn(np.stack(f, 1))
            S = np.maximum(read(G, X), 0) + 0.1
            P = S / S.sum(1, keepdims=True)
            if lp is not None and lam > 0:                       # product of experts: x (label, position) memory
                G0, code0 = lp
                S0 = np.maximum(read(G0, code0(np.stack(f, 1))), 0) + 0.1
                P = P * (S0 / S0.sum(1, keepdims=True)) ** lam
            P = P ** sharp; P /= P.sum(1, keepdims=True)
            img[:, r, c] = (rng.random(B)[:, None] > np.cumsum(P, 1)).sum(1).clip(0, 2)
    return img.reshape(B, 64), lab

def score(g, gl, q, y):
    from sklearn.linear_model import LogisticRegression
    oh = lambda a: np.eye(3)[a].reshape(len(a), -1)
    clf = LogisticRegression(max_iter=2000).fit(oh(q), y)
    acc = (clf.predict(oh(g)) == gl).mean()
    near = (g[:, None] != q[None]).sum(-1).min(1).mean()
    div = np.mean([((g[gl == l][:, None] != g[gl == l][None]).sum(-1))[np.triu_indices(20, 1)].mean() for l in range(10)])
    return acc, near, div

if __name__ == "__main__":
    mode, k, shifts, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    q, y = load(); qa, ya = augment(q, y, shifts)
    from sklearn.datasets import load_digits
    Xa, yall = load_digits(return_X_y=True)
    te = np.random.default_rng(0).permutation(len(Xa))[: int(len(Xa) * 0.33)]
    qt, yt = np.digitize(Xa[te], [4.5, 10.5]).astype(np.int64), yall[te].astype(np.int64)
    Fr, v = contexts(qa, ya, NB[k]); Fo = onehot(Fr, k)
    if mode == "chunk":
        # chunk codes (exact lookup): x per (label, row, col), y per neighbourhood
        rng = np.random.default_rng(5)
        XC = topp(rng.normal(0, 1, (640, n))); YC = topp(rng.normal(0, 1, (4 ** k, n)))
        nbi = lambda F: sum(F[:, 3 + j] * 4 ** j for j in range(k))
        cf = lambda F: (XC[F[:, 0] * 64 + F[:, 1] * 8 + F[:, 2]], YC[nbi(F)])
        G = memory(cf(Fr), v)
    else:
        enc = train(mode, Fo, v, k, steps, 0)
        cf = lambda F: enc.codes(onehot(F, k)); G = memory(cf(Fr), v)
    print(f"{mode} nb{k} shifts{shifts} steps{steps}: held-out -log p per pixel {heldout_ll(cf, G, qt, yt, NB[k]):.4f}", flush=True)
    rng0 = np.random.default_rng(6)                               # the (label, position) memory: chunk x, a fixed y
    XL = topp(rng0.normal(0, 1, (640, n))); YL = topp(rng0.normal(0, 1, (640, n)))   # two chunk codes per (label, position)
    c0 = lambda F: (XL[F[:, 0] * 64 + F[:, 1] * 8 + F[:, 2]], YL[F[:, 0] * 64 + F[:, 1] * 8 + F[:, 2]])
    G0 = memory(c0(Fr), v)
    for lam in (0.0, 1.0):
        for sharp in (1.0,):
            g, gl = generate(cf, G, NB[k], k, sharp=sharp, lp=(G0, c0), lam=lam)
            acc, near, div = score(g, gl, q, y)
            print(f"{mode} nb{k} steps{steps} lambda{lam} sharp{sharp}: acc {acc:.3f} nearest {near:.1f} spread {div:.1f}", flush=True)
