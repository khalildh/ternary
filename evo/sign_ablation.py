"""Does the third trit value earn its keep? Sign vs sparsity ablations on a ternary MLP (docs/research_q3_third_trit.md).

The model of evo/ternary_evo.py (784 -> H -> 10, no biases, no scales: each layer's pre-activations are normalized
per sample), with the weight alphabet as the variable:

  tern      {-1, 0, +1}                               (the repo's ternary)
  b01       {0, +1}                                   (binary with zero: sparsity, no sign)
  b01c      {0, +1} minus the column's mean            (b01 plus a per-output-unit negative offset c_j = density_j:
                                                       W x = B x - c_j sum(x), one extra reduction per row)
  pm1       {-1, +1}                                  (sign, no sparsity)
  float     fp32 (STE mode only; reference)

Two trainers:
  lf   the repo's latent-free rule (evo/ternary_evo.py LF, phase0/optim.py): one accumulator per weight, the weight
       steps one notch against the pressure where |a| > tau, clipped to the alphabet (pm1: -1 <-> +1 in one step).
  ste  fp32 latent weights + Adam, the quantized weights in the forward (straight-through); `@d` fixes the density
       (fraction of nonzero weights) per tensor by a top-k: tern@d = sign(w) on the d largest |w|, b01@d = 1 on the d
       largest w, so ternary and binary-with-zero can be compared at exactly the same sparsity.

The normalization is the hidden confound: `--norm ln` (the repo's: subtract the mean over units, divide by the
std) makes a {0,1} layer compute sum_i x_i (B_ij - r_i), r_i the mean of input row i over outputs, i.e. it hands
b01 a signed alphabet for free; `--norm rms` (divide only) does not.

    uv run python evo/sign_ablation.py --data DIR --trainer ste --alpha tern@0.5 --hidden 128 --norm rms --seed 0
    uv run python evo/sign_ablation.py --data DIR --check

DIR holds the four MNIST idx .gz files. One JSON line per run is appended to --out.
"""

import argparse
import gzip
import json
import os
import time

import numpy as np

EPS = 1e-5
TEMP = 4.0
STE_CLIP = 1.5


def load(d):
    def images(n):
        with gzip.open(os.path.join(d, n), "rb") as f:
            return np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784).astype(np.float32) / 255.0

    def labels(n):
        with gzip.open(os.path.join(d, n), "rb") as f:
            return np.frombuffer(f.read(), np.uint8, offset=8).astype(np.int64)

    xtr, ytr = images("train-images-idx3-ubyte.gz"), labels("train-labels-idx1-ubyte.gz")
    xte, yte = images("t10k-images-idx3-ubyte.gz"), labels("t10k-labels-idx1-ubyte.gz")
    return (xtr[:55000], ytr[:55000]), (xtr[55000:], ytr[55000:]), (xte, yte)


# ---------------------------------------------------------------- model

class Net:
    def __init__(self, norm, act, act_t):
        self.norm, self.act_kind, self.act_t = norm, act, act_t

    def nf(self, p):
        c = p - p.mean(-1, keepdims=True) if self.norm == "ln" else p
        sd = np.sqrt((c * c).mean(-1, keepdims=True) + EPS)
        return c / sd, sd

    def nb(self, dy, y, sd):
        if self.norm == "ln":
            return (dy - dy.mean(-1, keepdims=True) - y * (dy * y).mean(-1, keepdims=True)) / sd
        return (dy - y * (dy * y).mean(-1, keepdims=True)) / sd

    def act(self, y):
        t = self.act_t
        if self.act_kind == "trit":
            return (y > t).astype(y.dtype) - (y < -t).astype(y.dtype)
        if self.act_kind == "bin":
            return (y > t).astype(y.dtype)
        return np.maximum(y, 0)

    def act_grad(self, y):
        if self.act_kind == "relu":
            return (y > 0).astype(y.dtype)
        if self.act_kind == "bin":   # straight-through window centred on the threshold
            return (np.abs(y - self.act_t) <= STE_CLIP).astype(y.dtype)
        return (np.abs(y) <= STE_CLIP).astype(y.dtype)

    def logits(self, x, W1, W2, hidden=False):
        h = self.act(self.nf(x @ W1)[0])
        z = TEMP * self.nf(h @ W2)[0]
        return (z, h) if hidden else z

    def fb(self, x, y, W1, W2):
        p1 = x @ W1
        y1, sd1 = self.nf(p1)
        h = self.act(y1)
        y2, sd2 = self.nf(h @ W2)
        z = TEMP * y2
        e = np.exp(z - z.max(-1, keepdims=True))
        prob = e / e.sum(-1, keepdims=True)
        B = len(y)
        loss = float(-np.log(prob[np.arange(B), y] + 1e-30).mean())
        dz = prob
        dz[np.arange(B), y] -= 1
        dz /= B
        dp2 = self.nb(TEMP * dz, y2, sd2)
        gW2 = h.T @ dp2
        dh = dp2 @ W2.T
        dp1 = self.nb(dh * self.act_grad(y1), y1, sd1)
        return loss, x.T @ dp1, gW2

    def acc(self, x, y, W1, W2, bs=5000):
        return sum(int((self.logits(x[i:i + bs], W1, W2).argmax(-1) == y[i:i + bs]).sum())
                   for i in range(0, len(x), bs)) / len(x)


# ---------------------------------------------------------------- alphabets

def parse_alpha(s):
    if "@" in s:
        a, d = s.split("@")
        return a, float(d)
    return s, None


def center(B):
    """b01c: subtract each output unit's (column's) mean over its inputs."""
    return B - B.mean(0, keepdims=True)


def topk_mask(v, d):
    k = max(1, int(round(d * v.size)))
    thr = np.partition(v.ravel(), v.size - k)[v.size - k]
    return v >= thr


def quantize(L, alpha, d):
    """STE forward weights from the latent L (per tensor)."""
    if alpha == "float":
        return L
    if alpha == "pm1":
        return np.where(L >= 0, 1.0, -1.0).astype(np.float32)
    if alpha == "tern":
        if d is None:   # BitNet b1.58 absmean
            return np.clip(np.round(L / (np.abs(L).mean() + 1e-8)), -1, 1).astype(np.float32)
        return (np.sign(L) * topk_mask(np.abs(L), d)).astype(np.float32)
    if alpha in ("b01", "b01c"):
        B = topk_mask(L, d if d is not None else 0.5).astype(np.float32)
        return center(B) if alpha == "b01c" else B
    raise ValueError(alpha)


def effective(T, alpha):
    """LF: the integer state -> the weights used in the forward."""
    T = T.astype(np.float32)
    return center(T) if alpha == "b01c" else T


def init_state(rng, shape, alpha):
    if alpha == "tern":
        t = rng.choice(np.array([-1, 1], np.int8), size=shape)
        return np.where(rng.random(shape) < 2 / 3, t, 0).astype(np.int8)
    if alpha in ("b01", "b01c"):
        return (rng.random(shape) < 0.5).astype(np.int8)
    if alpha == "pm1":
        return rng.choice(np.array([-1, 1], np.int8), size=shape)
    raise ValueError(alpha)


def lo_hi_step(alpha):
    return {"tern": (-1, 1, 1), "b01": (0, 1, 1), "b01c": (0, 1, 1), "pm1": (-1, 1, 2)}[alpha]


class LF:
    """evo/ternary_evo.py's latent-free rule, with the clip range and notch of the alphabet."""

    def __init__(self, shape, alpha, tau, beta=0.99):
        self.a = np.zeros(shape, np.float32)
        self.g2, self.t, self.tau, self.beta = 0.0, 0, tau, beta
        self.lo, self.hi, self.notch = lo_hi_step(alpha)

    def step(self, T, g, gamma):
        self.t += 1
        self.g2 = self.beta * self.g2 + (1 - self.beta) * float(np.mean(np.square(g, dtype=np.float64)))
        gn = g / (np.sqrt(self.g2 / (1 - self.beta ** self.t)) + 1e-12)
        a = (1 - gamma) * self.a + gamma * gn
        want = np.abs(a) > self.tau
        new = np.clip(T - self.notch * np.where(want, np.sign(a), 0), self.lo, self.hi).astype(np.int8)
        moved = new != T
        self.a = np.where(moved, 0, a).astype(np.float32)
        return new, int(moved.sum())


def cosine(peak, frac, final=0.1):
    return peak * (final + (1 - final) * 0.5 * (1 + np.cos(np.pi * min(frac, 1.0))))


# ---------------------------------------------------------------- sign statistics

def sign_stats(W):
    """W: integer {-1,0,1} (inputs x outputs). Per output unit (column) and per input (row): the minor sign's share
    of the nonzeros. 'one-sided' = minor share < 5% (the SAE criterion of docs/sae_interp.md)."""
    out = {"density": float((W != 0).mean()), "plus_share": float((W > 0).sum() / max((W != 0).sum(), 1))}
    for name, ax in (("col", 0), ("row", 1)):
        p, m = (W > 0).sum(ax), (W < 0).sum(ax)
        nz = p + m
        ok = nz >= 10
        share = np.minimum(p, m)[ok] / nz[ok]
        out[name] = dict(n=int(ok.sum()), minor_median=float(np.median(share)) if ok.any() else None,
                         one_sided=float((share < 0.05).mean()) if ok.any() else None)
    return out


def knockouts(net, data, W1, W2, rng):
    """Post-hoc: does the trained network use its -1s? Test accuracy after
       drop_minor: zero each output unit's minority-sign weights (both layers)
       drop_rand:  zero the same number of random nonzero weights in each unit
       neg_to_0:   every -1 -> 0 (the b01 projection)
       neg_to_0c:  every -1 -> 0, then centre the columns (the b01c projection)."""
    x, y = data

    def per_col(W, minor):
        W = W.copy()
        for j in range(W.shape[1]):
            c = W[:, j]
            p, m = np.flatnonzero(c > 0), np.flatnonzero(c < 0)
            k = min(len(p), len(m))
            if minor:
                c[m if len(m) <= len(p) else p] = 0
            else:
                nz = np.flatnonzero(c != 0)
                c[rng.choice(nz, k, replace=False)] = 0
        return W

    f = lambda A: A.astype(np.float32)
    res = {"base": net.acc(x, y, f(W1), f(W2))}
    res["drop_minor"] = net.acc(x, y, f(per_col(W1, True)), f(per_col(W2, True)))
    res["drop_rand"] = net.acc(x, y, f(per_col(W1, False)), f(per_col(W2, False)))
    P1, P2 = f(np.maximum(W1, 0)), f(np.maximum(W2, 0))
    res["neg_to_0"] = net.acc(x, y, P1, P2)
    res["neg_to_0c"] = net.acc(x, y, center(P1), center(P2))
    return res


def code_stats(net, x, W1, W2):
    """Hidden activation codes (trit activation): per unit, the minor sign's share of its nonzero activations."""
    _, h = net.logits(x, W1, W2, hidden=True)
    p, m = (h > 0).sum(0), (h < 0).sum(0)
    nz = p + m
    ok = nz >= 50
    share = np.minimum(p, m)[ok] / nz[ok]
    return dict(density=float((h != 0).mean()), units=int(ok.sum()), minor_median=float(np.median(share)),
                one_sided=float((share < 0.05).mean()))


# ---------------------------------------------------------------- training

def run(args):
    rng = np.random.default_rng(args.seed)
    tr, va, te = load(args.data)
    net = Net(args.norm, args.act, args.act_t)
    alpha, d = parse_alpha(args.alpha)
    H = args.hidden
    shapes = [(784, H), (H, 10)]
    xtr, ytr = tr
    t0 = time.time()
    if args.trainer == "lf":
        T = [init_state(rng, s, alpha) for s in shapes]
        opt = [LF(s, alpha, args.tau) for s in shapes]
        used = lambda: [effective(t, alpha) for t in T]
    else:
        L = [rng.normal(0, 1, s).astype(np.float32) for s in shapes]
        m = [np.zeros_like(w) for w in L]
        v = [np.zeros_like(w) for w in L]
        used = lambda: [quantize(w, alpha, d) for w in L]
    for k in range(args.steps):
        i = rng.integers(0, len(xtr), args.batch)
        _, g1, g2 = net.fb(xtr[i], ytr[i], *used())
        frac = k / args.steps
        if args.trainer == "lf":
            gam = cosine(args.gamma, frac)
            for j, g in enumerate((g1, g2)):
                T[j], _ = opt[j].step(T[j], g, gam)
        else:
            lr = cosine(args.lr, frac)
            for j, g in enumerate((g1, g2)):
                m[j] = 0.9 * m[j] + 0.1 * g
                v[j] = 0.999 * v[j] + 0.001 * g * g
                L[j] -= (lr * (m[j] / (1 - 0.9 ** (k + 1))) / (np.sqrt(v[j] / (1 - 0.999 ** (k + 1))) + 1e-8)).astype(np.float32)
    W1, W2 = used()
    res = dict(trainer=args.trainer, alpha=args.alpha, hidden=H, norm=args.norm, act=args.act, act_t=args.act_t,
               seed=args.seed, steps=args.steps, tau=args.tau, tag=args.tag,
               val=net.acc(*va, W1, W2), test=net.acc(*te, W1, W2), seconds=round(time.time() - t0, 1))
    if args.trainer == "lf":
        I1, I2 = T
    else:
        I1, I2 = (np.rint(quantize(w, alpha, d)).astype(np.int8) if alpha in ("tern", "pm1") else None for w in L)
        if alpha in ("b01", "b01c"):
            I1, I2 = (topk_mask(w, d if d is not None else 0.5).astype(np.int8) for w in L)
    if I1 is not None:
        res["density"] = [float((I1 != 0).mean()), float((I2 != 0).mean())]
    if alpha == "tern" and I1 is not None:
        res["sign_w1"], res["sign_w2"] = sign_stats(I1), sign_stats(I2)
        res["knock"] = knockouts(net, te, I1, I2, np.random.default_rng(1000 + args.seed))
    if args.act == "trit":
        res["codes"] = code_stats(net, te[0], W1, W2)
    line = json.dumps(res)
    print(line, flush=True)
    if args.out:
        with open(args.out, "a") as f:
            f.write(line + "\n")


def check():
    """Finite-difference check of both normalizations' backward."""
    rng = np.random.default_rng(0)
    x = rng.random((7, 784))
    y = rng.integers(0, 10, 7)
    for norm in ("ln", "rms"):
        net = Net(norm, "relu", 0.0)
        W1, W2 = rng.normal(0, 1, (784, 16)), rng.normal(0, 1, (16, 10))
        _, g1, g2 = net.fb(x, y, W1, W2)
        worst = 0.0
        for W, g in ((W1, g1), (W2, g2)):
            for _ in range(20):
                i = tuple(rng.integers(0, s) for s in W.shape)
                o = W[i]
                W[i] = o + 1e-5
                lp = net.fb(x, y, W1, W2)[0]
                W[i] = o - 1e-5
                lm = net.fb(x, y, W1, W2)[0]
                W[i] = o
                worst = max(worst, abs((lp - lm) / 2e-5 - g[i]) / (abs(g[i]) + 1e-6))
        print(norm, "worst relative error", worst)
        assert worst < 1e-3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--trainer", choices=["lf", "ste"], default="lf")
    ap.add_argument("--alpha", default="tern")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--norm", choices=["ln", "rms"], default="ln")
    ap.add_argument("--act", choices=["relu", "trit", "bin"], default="relu")
    ap.add_argument("--act-t", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--gamma", type=float, default=1e-2)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check()
    run(a)


if __name__ == "__main__":
    main()
