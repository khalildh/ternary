"""Q6: why trained ternary models don't merge.  Small all-trit MLPs, numpy only.

Model: x (784) -> trit W1 (H x 784) -> RMSNorm -> ReLU -> trit W2 (H x H) -> RMSNorm -> ReLU
-> one float head per task (heads are never merged; only the trit body is).

Optimizers for the body:
  trit   the latent-free trit update of docs/integer_update.md (float form): per tensor,
         ghat = g / rms(g) (EMA, bias-corrected), u = (1 - gamma) A + eta * ghat, flip
         w -> clip(w - sign(u)) when |u| > 2, reset u where the trit moved, A = stochastic
         rounding of u to 2^-F of a level, clipped to [-4, 4 - 2^-F]  (F = frac bits).
  latent BitNet-style QAT: float latent, forward with absmean ternary codes, STE, Adam.
  float  plain float weights, Adam (the non-quantized reference).

The trit update's hidden state (w, A) has a continuous coordinate lam = w - A / 2: a
flip at |u| = 2 followed by the reset leaves lam unchanged, so between decays the update
is SGD on lam with hysteresis rounding (w only moves when lam is a full unit away).
"""

import numpy as np

import os
H = int(os.environ.get("Q6_H", "64"))
EPS = 1e-6


# ----------------------------------------------------------------------------- data

def load_mnist():
    from mlxtend.data import mnist_data  # 5000 MNIST digits bundled with mlxtend
    X, y = mnist_data()
    X = X.astype(np.float32) / 255.0
    rng = np.random.default_rng(0)
    p = rng.permutation(len(y))
    X, y = X[p], y[p].astype(np.int64)
    return (X[:4000], y[:4000]), (X[4000:], y[4000:])


PERM = np.random.default_rng(123).permutation(784)


def transform(X, kind):
    if kind == "up":
        return X
    img = X.reshape(-1, 28, 28)
    if kind == "rot90":
        return np.rot90(img, 1, axes=(1, 2)).reshape(-1, 784).copy()
    if kind == "rot180":
        return np.rot90(img, 2, axes=(1, 2)).reshape(-1, 784).copy()
    if kind == "inv":
        return 1.0 - X
    if kind == "perm":
        return X[:, PERM]
    if kind == "flipud":
        return img[:, ::-1, :].reshape(-1, 784).copy()
    raise ValueError(kind)


def label_fn(y, kind):
    if kind == "digit":
        return y, 10
    if kind == "parity":
        return y % 2, 2
    if kind == "ge5":
        return (y >= 5).astype(np.int64), 2
    if kind == "mod3":
        return y % 3, 3
    raise ValueError(kind)


class Task:
    """A task: input transform + labelling, with its train / test arrays."""

    def __init__(self, name, xform, labels, data):
        (Xtr, ytr), (Xte, yte) = data
        self.name = name
        self.Xtr = transform(Xtr, xform) - 0.13
        self.Xte = transform(Xte, xform) - 0.13
        self.ytr, self.k = label_fn(ytr, labels)
        self.yte, _ = label_fn(yte, labels)


# ----------------------------------------------------------------------------- model

def rms_fwd(h):
    r = np.sqrt((h * h).mean(1, keepdims=True) + EPS)
    return h / r, r


def rms_bwd(dy, y, r):
    return (dy - y * (dy * y).mean(1, keepdims=True)) / r


def forward(Ws, x, cache=False):
    """Ws: list of effective body weight matrices (float arrays). Returns features."""
    acts = []
    h = x
    for W in Ws:
        z = h @ W.T
        n, r = rms_fwd(z)
        a = np.maximum(n, 0)
        acts.append((h, z, n, r, a))
        h = a
    return (h, acts) if cache else h


def backward(Ws, acts, dfeat):
    grads = [None] * len(Ws)
    d = dfeat
    for i in range(len(Ws) - 1, -1, -1):
        h, z, n, r, a = acts[i]
        dn = d * (n > 0)
        dz = rms_bwd(dn, n, r)
        grads[i] = dz.T @ h
        if i:
            d = dz @ Ws[i]
    return grads


def softmax_xent(logits, y):
    m = logits.max(1, keepdims=True)
    e = np.exp(logits - m)
    p = e / e.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    p[np.arange(len(y)), y] -= 1
    return loss, p / len(y)


class Head:
    """Float linear head with Adam."""

    def __init__(self, k, rng, lr=3e-3):
        self.W = (rng.standard_normal((k, H)) * 0.05).astype(np.float64)
        self.b = np.zeros(k)
        self.lr = lr
        self.m = [np.zeros_like(self.W), np.zeros_like(self.b)]
        self.v = [np.zeros_like(self.W), np.zeros_like(self.b)]
        self.t = 0

    def copy(self):
        h = Head.__new__(Head)
        h.W, h.b, h.lr, h.t = self.W.copy(), self.b.copy(), self.lr, self.t
        h.m = [a.copy() for a in self.m]
        h.v = [a.copy() for a in self.v]
        return h

    def logits(self, f):
        return f @ self.W.T + self.b

    def step(self, f, dlog):
        gW, gb = dlog.T @ f, dlog.sum(0)
        df = dlog @ self.W
        if getattr(self, "frozen", False):
            return df
        self.t += 1
        for i, (p, g) in enumerate(((self.W, gW), (self.b, gb))):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh = self.m[i] / (1 - 0.9 ** self.t)
            vh = self.v[i] / (1 - 0.999 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + 1e-8)
        return df


# ----------------------------------------------------------------------------- body optimizers

class TritTensor:
    """One trit tensor with the latent-free trit update's state."""

    def __init__(self, w, frac=0, gamma=3e-3, eta=0.12, seed=0):
        self.w = w.astype(np.int8)
        self.A = np.zeros(w.shape)          # in levels, multiples of 2^-frac
        self.frac, self.gamma, self.eta = frac, gamma, eta
        self.r2, self.c, self.t = 0.0, 0.0, 0
        self.rng = np.random.default_rng(seed)
        self.flips = 0

    def copy(self, seed=None, reset=True):
        n = TritTensor(self.w.copy(), self.frac, self.gamma, self.eta,
                       seed if seed is not None else 0)
        if not reset:
            n.A, n.r2, n.c, n.t = self.A.copy(), self.r2, self.c, self.t
        return n

    def eff(self):
        return self.w.astype(np.float64)

    def lam(self):
        return self.w - self.A / 2.0

    def step(self, g):
        beta = 0.99
        self.t += 1
        self.r2 = beta * self.r2 + (1 - beta) * float((g * g).mean())
        self.c = beta * self.c + (1 - beta)
        rms = np.sqrt(self.r2 / self.c) + 1e-30
        u = (1 - self.gamma) * self.A + self.eta * g / rms
        d = (u > 2).astype(np.int8) - (u < -2).astype(np.int8)
        w2 = np.clip(self.w - d, -1, 1).astype(np.int8)
        moved = w2 != self.w
        u[moved] = 0.0
        self.flips += int(moved.sum())
        self.w = w2
        s = 2.0 ** self.frac
        A = np.floor(u * s + self.rng.random(u.shape)) / s
        self.A = np.clip(A, -4, 4 - (1 / s if self.frac else 0))


class AdamTensor:
    """Float latent with Adam; quant=True uses absmean ternary codes in the forward (STE)."""

    def __init__(self, W, quant, lr=1e-3):
        self.W = W.astype(np.float64)
        self.quant = quant
        self.lr = lr
        self.m = np.zeros_like(self.W)
        self.v = np.zeros_like(self.W)
        self.t = 0

    def copy(self, seed=None, reset=True):
        n = AdamTensor(self.W.copy(), self.quant, self.lr)
        if not reset:
            n.m, n.v, n.t = self.m.copy(), self.v.copy(), self.t
        return n

    def eff(self):
        return codes(self.W) if self.quant else self.W

    def lam(self):
        return self.W

    def step(self, g):
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * g
        self.v = 0.999 * self.v + 0.001 * g * g
        mh = self.m / (1 - 0.9 ** self.t)
        vh = self.v / (1 - 0.999 ** self.t)
        self.W -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def codes(W):
    s = np.abs(W).mean() + 1e-12
    return np.clip(np.round(W / s), -1, 1)


def init_body(kind, rng, frac=0, eta=0.12, gamma=3e-3, lr=1e-3, seed=0):
    shapes = [(H, 784), (H, H)]
    out = []
    for i, sh in enumerate(shapes):
        if kind == "trit":
            w = rng.choice(np.array([-1, 0, 1], np.int8), size=sh, p=[1 / 3, 1 / 3, 1 / 3])
            out.append(TritTensor(w, frac, gamma, eta, seed * 10 + i))
        else:
            W = rng.standard_normal(sh) / np.sqrt(sh[1])
            out.append(AdamTensor(W, quant=(kind == "latent"), lr=lr))
    return out


# ----------------------------------------------------------------------------- training

def train(body, heads, tasks, steps, seed, batch=64, train_body=True):
    """Multi-task: each step one batch per task (shared body, own head)."""
    rng = np.random.default_rng(seed)
    losses = []
    for s in range(steps):
        gsum = None
        for task, head in zip(tasks, heads):
            idx = rng.integers(0, len(task.ytr), batch)
            x, y = task.Xtr[idx], task.ytr[idx]
            Ws = [t.eff() for t in body]
            f, acts = forward(Ws, x, cache=True)
            loss, dlog = softmax_xent(head.logits(f), y)
            df = head.step(f, dlog)
            losses.append(loss)
            if train_body:
                g = backward(Ws, acts, df)
                gsum = g if gsum is None else [a + b for a, b in zip(gsum, g)]
        if train_body:
            for t, g in zip(body, gsum):
                t.step(g)
    return float(np.mean(losses[-50 * len(tasks):]))


def evaluate_eff(Ws, head, task):
    f = forward(Ws, task.Xte)
    lg = head.logits(f)
    loss, _ = softmax_xent(lg, task.yte)
    acc = float((lg.argmax(1) == task.yte).mean())
    return acc, float(loss)


def evaluate(body, head, task):
    return evaluate_eff([t.eff() for t in body], head, task)


def probe(Ws, task, seed, steps=1500):
    """Fit a fresh head on frozen effective weights Ws."""
    rng = np.random.default_rng(seed)
    head = Head(task.k, rng)
    for s in range(steps):
        idx = rng.integers(0, len(task.ytr), 64)
        f = forward(Ws, task.Xtr[idx])
        _, dlog = softmax_xent(head.logits(f), task.ytr[idx])
        head.step(f, dlog)
    return head


# ----------------------------------------------------------------------------- merging

def round_half_away(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def trim(d, density):
    if density >= 1:
        return d
    k = int(round(density * d.size))
    if k <= 0:
        return np.zeros_like(d)
    thr = np.partition(np.abs(d).ravel(), d.size - k)[d.size - k]
    return np.where(np.abs(d) >= thr, d, 0.0)


def ties_delta(deltas, density=1.0):
    ds = [trim(d, density) for d in deltas]
    S = sum(ds)
    sign = np.sign(S)
    agree = [np.where(np.sign(d) == sign, d, 0.0) * (d != 0) for d in ds]
    cnt = sum((a != 0).astype(np.float64) for a in agree)
    return np.where(cnt > 0, sum(agree) / np.maximum(cnt, 1), 0.0)


def merge_arrays(base, forks, method, w=1.0, density=1.0):
    """base, forks: arrays in one space.  Returns the merged array (same space)."""
    deltas = [f - base for f in forks]
    if method == "avg":
        return sum(forks) / len(forks)
    if method == "task":
        return base + w * sum(deltas)
    if method == "ties":
        return base + w * ties_delta(deltas, density)
    raise ValueError(method)


def to_trits(x):
    return np.clip(round_half_away(x), -1, 1)


def requant(kind, x):
    """Effective weights of a merged array in the given space."""
    if kind == "trit-space":
        return to_trits(x)                  # x is a merged trit array
    if kind == "lam":
        return to_trits(x)                  # x is a merged lam = w - A/2 array
    if kind == "latent":
        return codes(x)
    if kind == "float":
        return x
    raise ValueError(kind)


def space_arrays(body, space):
    if space == "trit-space":
        return [t.w.astype(np.float64) for t in body]
    if space in ("lam", "latent", "float"):
        return [t.lam() for t in body]
    raise ValueError(space)


def hyst(w_ref, lam):
    """Trits from a merged lam with the trit update's hysteresis, starting from reference
    trits w_ref: a trit moves only when lam is more than a full unit away from it (as the
    update moves a trit only when |A| = 2 |lam - w| exceeds the threshold 2).  Re-encoding
    one fork (w_ref = its trits, lam = its lam) is exact."""
    e = lam - w_ref
    return np.clip(w_ref + np.sign(e) * np.floor(np.maximum(np.abs(e) - 1e-9, 0)), -1, 1)


def merged_eff(base, forks, space, method, **kw):
    if space == "lamh":   # merge lam; trits by hysteresis from the trit-space merge
        Wt = merged_eff(base, forks, "trit-space", method, **{k: v for k, v in kw.items() if k != "density"})
        L = [merge_arrays(b, [f[i] for f in (space_arrays(x, "lam") for x in forks)], method, **kw)
             for i, b in enumerate(space_arrays(base, "lam"))]
        return [hyst(w, l) for w, l in zip(Wt, L)]
    B = space_arrays(base, space)
    Fs = [space_arrays(f, space) for f in forks]
    return [requant(space, merge_arrays(b, [f[i] for f in Fs], method, **kw)) for i, b in enumerate(B)]


# ----------------------------------------------------------------------------- permutation matching

def weight_match(bodyA_eff, bodyB_eff, iters=10):
    """Git Re-Basin weight matching for the 2-hidden-layer body (no head: heads differ by task).
    Returns permutations (P1, P2) to apply to B's hidden units so B aligns with A."""
    from scipy.optimize import linear_sum_assignment
    W1a, W2a = bodyA_eff
    W1b, W2b = bodyB_eff
    n = W1a.shape[0]
    P1 = np.arange(n)
    P2 = np.arange(n)
    for _ in range(iters):
        # layer 1 units: match on W1 rows and on W2 columns (after P2 on B's rows)
        C = W1a @ W1b.T + W2a.T @ W2b[P2]
        _, P1n = linear_sum_assignment(-C)
        # layer 2 units: match on W2 rows (inputs permuted by P1)
        C2 = W2a @ W2b[:, P1n].T
        _, P2n = linear_sum_assignment(-C2)
        if (P1n == P1).all() and (P2n == P2).all():
            break
        P1, P2 = P1n, P2n
    return P1, P2


def permute_arrays(arrs, P1, P2):
    W1, W2 = arrs
    return [W1[P1], W2[P2][:, P1]]
