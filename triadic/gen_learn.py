"""Learned context codes for the pixel generator (triadic/README.md section 60; numpy): can SAM (sam/ref.py's rule,
docs/sam.md) or backprop learn better codes for examples/tri_gen_digits.tern's contexts than random chunks, and do
more training examples (shifted copies) help?

Context features: label, row, column and k causal neighbours' values (one-hot); an encoder MLP (rule bp or sam for its
hidden layer, Adam) maps them to two top-p signed codes x, y (n = 300, p = 10). The memory is the cube's content per
value, G_v = sum over pixels of value v of x y^T, read S_v = x^T G_v y / p^2 (counts). Trained to predict each training
pixel's value from the others (leave-one-out, cross-entropy on smoothed counts, gradients by reverse reads; the
memory is refreshed from 20k sampled pixels every 20 steps). Generation as tri_gen_digits.tern's full mode with
lam: a product of experts with the (label, position) memory. Mode chunk: random chunk codes (the tern program's).

Mode pmi (README section 61; after RePR, Baade et al., arXiv:2610.20533): codes not trained on prediction but to
factorize PMI. Two views of a pixel, its (label, position) and its neighbourhood, each mapped by its own encoder MLP
(one-hot of label, row, column / of the k neighbours) to a real vector; trained so that their inner product equals
the views' PMI, log p(lp, nb) - log p(lp) - log p(nb), from the training counts with add-k smoothing over the whole
(640 x 4^k) table (the target fixed: stop-gradient), squared error over every cell. Then x = top-p(R(lp)),
y = top-p(R(nb)) in the memory, exactly as the other modes.

    uv run --with scikit-learn python -m triadic.gen_learn MODE K SHIFTS STEPS [SEED] [PMI_K]
        MODE chunk | bp | sam | pmi; K 3 | 5 neighbours; SHIFTS: +-SHIFTS-pixel shifted copies of every training digit;
        SEED: the encoder's initialization, the random codes and the samples; PMI_K: pmi's add-k (default 0.5)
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

def lp_index(F):
    return F[:, 0] * 64 + F[:, 1] * 8 + F[:, 2]


def nb_index(F, k):
    return sum(F[:, 3 + j] * 4 ** j for j in range(k))


def pmi_target(Fr, k, ks):
    """(640, 4^k) PMI of (label, position) and neighbourhood from the counts, add-ks smoothed; and the counts"""
    cnt = np.bincount(lp_index(Fr) * 4 ** k + nb_index(Fr, k), minlength=640 * 4 ** k).reshape(640, 4 ** k)
    P = (cnt + ks) / (cnt.sum() + ks * cnt.size)
    return np.log(P) - np.log(P.sum(1, keepdims=True)) - np.log(P.sum(0, keepdims=True)), cnt


class PMIEnc:
    """two encoder MLPs, one per view, to R^n; Adam on (<R(lp), R(nb)> - PMI)^2"""
    def __init__(self, k, seed, H=256, lr=1e-3):
        rng = np.random.default_rng(seed)
        g = lambda *s: rng.normal(0, 1 / np.sqrt(s[-1]), s)
        self.k, self.lr, self.t = k, lr, 0
        self.P = {"A1": g(H, 26), "A2": g(n, H) * 0.3, "B1": g(H, 4 * k), "B2": g(n, H) * 0.3}
        self.m = {q: 0 for q in self.P}
        self.v = {q: 0 for q in self.P}
        lab, r, c = np.meshgrid(np.arange(10), np.arange(8), np.arange(8), indexing="ij")
        self.flp = np.concatenate([np.eye(10)[lab.ravel()], np.eye(8)[r.ravel()], np.eye(8)[c.ravel()]], 1)  # (640, 26)
        nbv = (np.arange(4 ** k)[:, None] // 4 ** np.arange(k)[None]) % 4
        self.fnb = np.concatenate([np.eye(4)[nbv[:, j]] for j in range(k)], 1)                          # (4^k, 4k)

    def views(self):
        h1 = self.flp @ self.P["A1"].T
        h2 = self.fnb @ self.P["B1"].T
        a1, a2 = np.maximum(h1, 0), np.maximum(h2, 0)
        return (h1, a1, a1 @ self.P["A2"].T), (h2, a2, a2 @ self.P["B2"].T)

    def step(self, li, ni, tgt):
        (h1, a1, U), (h2, a2, V) = self.views()
        e = (U[li] * V[ni]).sum(1) - tgt                                # (Q,)
        dU = np.zeros_like(U)
        dV = np.zeros_like(V)
        np.add.at(dU, li, 2 * e[:, None] * V[ni] / len(li))
        np.add.at(dV, ni, 2 * e[:, None] * U[li] / len(li))
        d = {"A2": dU.T @ a1, "B2": dV.T @ a2}
        d["A1"] = ((dU @ self.P["A2"]) * (h1 > 0)).T @ self.flp
        d["B1"] = ((dV @ self.P["B2"]) * (h2 > 0)).T @ self.fnb
        self.t += 1
        for q, D in d.items():
            self.m[q] = 0.9 * self.m[q] + 0.1 * D
            self.v[q] = 0.999 * self.v[q] + 0.001 * D * D
            self.P[q] -= self.lr * (self.m[q] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[q] / (1 - 0.999 ** self.t)) + 1e-8)
        return float((e ** 2).mean())

    def tables(self):
        (_, _, U), (_, _, V) = self.views()
        return U, V


def train_pmi(Fr, k, steps, seed, ks, Q=4096):
    T, cnt = pmi_target(Fr, k, ks)
    hist = np.bincount(np.minimum(cnt.ravel(), 3), minlength=4) / cnt.size
    print(f"pmi: (label, position) x neighbourhood table {cnt.shape[0]} x {cnt.shape[1]}, add-k {ks}; cells with count "
          f"0 / 1 / 2 / 3+: {hist[0]:.3f} / {hist[1]:.3f} / {hist[2]:.3f} / {hist[3]:.3f}; target sd {T.std():.2f} "
          f"(seen cells {T[cnt > 0].std():.2f})", flush=True)
    rng = np.random.default_rng(seed)
    enc = PMIEnc(k, seed)
    for s in range(steps):
        li, ni = rng.integers(0, 640, Q), rng.integers(0, 4 ** k, Q)
        loss = enc.step(li, ni, T[li, ni])
    U, V = enc.tables()
    fit = U @ V.T
    seen = cnt > 0
    print(f"pmi: final squared error {loss:.3f} (target variance {T.var():.3f}); correlation of <R, R> with the "
          f"target: all cells {np.corrcoef(fit.ravel(), T.ravel())[0, 1]:.3f}, seen cells "
          f"{np.corrcoef(fit[seen], T[seen])[0, 1]:.3f}", flush=True)
    return topp(U), topp(V)


def score(g, gl, q, y):
    from sklearn.linear_model import LogisticRegression
    oh = lambda a: np.eye(3)[a].reshape(len(a), -1)
    clf = LogisticRegression(max_iter=2000).fit(oh(q), y)
    acc = (clf.predict(oh(g)) == gl).mean()
    near = (g[:, None] != q[None]).sum(-1).min(1).mean()
    div = np.mean([((g[gl == l][:, None] != g[gl == l][None]).sum(-1))[np.triu_indices(20, 1)].mean() for l in range(10)])
    return acc, near, div

if __name__ == "__main__":
    from triadic.gen_digits import classifier, metrics

    mode, k, shifts, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    ks = float(sys.argv[6]) if len(sys.argv) > 6 else 0.5
    q, y = load(); qa, ya = augment(q, y, shifts)
    from sklearn.datasets import load_digits
    Xa, yall = load_digits(return_X_y=True)
    te = np.random.default_rng(0).permutation(len(Xa))[: int(len(Xa) * 0.33)]
    qt, yt = np.digitize(Xa[te], [4.5, 10.5]).astype(np.int64), yall[te].astype(np.int64)
    Fr, v = contexts(qa, ya, NB[k]); Fo = onehot(Fr, k)
    if mode == "chunk":
        # chunk codes (exact lookup): x per (label, row, col), y per neighbourhood
        rng = np.random.default_rng(5 + 100 * seed)
        XC = topp(rng.normal(0, 1, (640, n))); YC = topp(rng.normal(0, 1, (4 ** k, n)))
        cf = lambda F: (XC[lp_index(F)], YC[nb_index(F, k)])
        G = memory(cf(Fr), v)
    elif mode == "pmi":
        XC, YC = train_pmi(Fr, k, steps, seed, ks)
        cf = lambda F: (XC[lp_index(F)], YC[nb_index(F, k)])
        G = memory(cf(Fr), v)
    else:
        enc = train(mode, Fo, v, k, steps, seed)
        cf = lambda F: enc.codes(onehot(F, k)); G = memory(cf(Fr), v)
    print(f"{mode} nb{k} shifts{shifts} steps{steps} seed{seed}: held-out -log p per pixel {heldout_ll(cf, G, qt, yt, NB[k]):.4f}", flush=True)
    rng0 = np.random.default_rng(6 + 100 * seed)                               # the (label, position) memory: chunk x, a fixed y
    XL = topp(rng0.normal(0, 1, (640, n))); YL = topp(rng0.normal(0, 1, (640, n)))   # two chunk codes per (label, position)
    c0 = lambda F: (XL[F[:, 0] * 64 + F[:, 1] * 8 + F[:, 2]], YL[F[:, 0] * 64 + F[:, 1] * 8 + F[:, 2]])
    G0 = memory(c0(Fr), v)
    clf = classifier(q, y)
    for lam in (0.0, 1.0):
        for sharp in (1.0,):
            g, gl = generate(cf, G, NB[k], k, sharp=sharp, lp=(G0, c0), lam=lam, seed=1 + seed)
            m = metrics(g, gl, q, y, clf)
            print(f"{mode} nb{k} steps{steps} seed{seed} lambda{lam} sharp{sharp}: acc {m['acc']:.3f} nearest "
                  f"{m['nearest']:.1f} spread {m['spread']:.1f} roughness {m['rough']:.3f}", flush=True)
