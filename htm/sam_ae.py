"""Online autoencoder detectors on the HTM benchmark (docs/htm.md "Autoencoders trained by SAM"), trained by the
Self-Assembling Motif (docs/sam.md) or, in the same code, by backprop, feedback alignment or Kolen-Pollack.

The detector is htm/run.py's `ae_scores` loop (windows of 48 values, score then learn from the unflagged ones, a
2048-window replay, 2 updates of 64 per 16 steps) around a numpy autoencoder 48-128-8-128-48 with ReLU after the
first layer of the encoder and of the decoder (anomaly/model.py's shape), so it runs without MLX. Every rule is SAM
SI Algorithm 2 with the error -dF/dx_hat of the mean squared error entering the downstream at the output:

    sam   W, Wb, V, Vb all plastic, random at the start, the backward nonlinearity the identity
    bp    Wb = W^T, V = Vb = I, the ReLU gate on the backward pass (the drive on W is the gradient)
    fa    Wb fixed random, V = Vb = I, the gate on
    kp    Wb learned by W's rule, V = Vb = I, the gate on

The drive on each matrix goes to Adam (AdamW, decoupled decay 1e-4 on W and Wb, 1e-3 on V and Vb) or to SGD with
momentum 0.9 (the paper's optimizer; the same decays as L2 terms). xscale scales the rates of Wb, V and Vb
(SAM only). trits: W is ternary and trained by the latent-free trit update (tern/intref_update.py) from the drive,
with a forward scale per layer; the other matrices stay float.

    uv run python -m htm.sam_ae sweep       # learning rates on a tuning series (seed 10)
    uv run python -m htm.sam_ae eval        # the chosen rates on the benchmark's seeds 0, 1, 2
"""

import argparse
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tern.intref_update import TrainState, apply_update

from .run import evaluate, table
from .series import make_series

RUNS = Path(__file__).resolve().parent.parent / "runs" / "htm"
RULES = ("bp", "fa", "kp", "sam")
LRS = {"adam": (1e-3, 3e-3, 1e-2), "sgd": (3e-3, 1e-2, 3e-2)}
TUNE_SEED = 10
A23 = 2863311531   # 2/3 * 2^32


def rand32(shape, seed, ctr):
    from tern.intref_bwd import prng_key, rnd32

    return rnd32(np.arange(int(np.prod(shape))), prng_key(seed, ctr)).reshape(shape)


def uniform(shape, bound, seed, ctr):
    return (rand32(shape, seed, ctr).astype(np.float64) / 4294967296.0 * 2.0 - 1.0) * bound


def ternary(shape, seed, ctr):
    r = rand32(shape, seed, ctr)
    return (r < A23 // 2).astype(np.float64) * 2.0 - (r < A23).astype(np.float64)


class Net:
    def __init__(self, rule, seed, opt="adam", lr=3e-3, xscale=1.0, trits=False, eta=3000, gamma=100,
                 dims=(48, 128, 8, 128, 48), relu=(1, 3)):
        assert rule in RULES and opt in LRS
        self.rule, self.opt, self.lr, self.xscale, self.trits, self.eta, self.gamma = rule, opt, lr, xscale, trits, eta, gamma
        self.d, self.relu = list(dims), relu
        d, L = self.d, len(dims) - 1
        self.L = L
        self.W = [uniform((d[l + 1], d[l]), math.sqrt(3.0 / d[l]), seed, 10 + l) for l in range(L)]
        if trits:
            self.W = [ternary((d[l + 1], d[l]), seed, 10 + l) for l in range(L)]
        self.Wb = [None] + [uniform((d[l], d[l + 1]), math.sqrt(3.0 / d[l + 1]), seed, 20 + l) for l in range(1, L)]
        if rule == "sam":
            self.V = [None] + [uniform((d[l], d[l]), math.sqrt(3.0 / d[l]), seed, 30 + l) for l in range(1, L)]
            self.Vb = [uniform((d[l + 1], d[l + 1]), math.sqrt(3.0 / d[l + 1]), seed, 40 + l) for l in range(L - 1)]
        else:
            self.V = [None] + [np.eye(d[l]) for l in range(1, L)]
            self.Vb = [np.eye(d[l + 1]) for l in range(L - 1)]
        self.Vb.append(np.eye(d[L]))
        self.m, self.v, self.st, self.t = {}, {}, {}, 0

    def wf(self, l):
        w = self.W[l]
        if not self.trits:
            return w
        dens = max(float((w != 0).mean()), 1e-3)
        return w * math.sqrt((2.0 if l + 1 in self.relu else 1.0) / (self.d[l] * dens))

    def forward(self, x):
        H, A = [None], [x]
        for l in range(self.L):
            h = A[l] @ self.wf(l).T
            H.append(h)
            A.append(np.maximum(h, 0.0) if l + 1 in self.relu else h)
        return H, A

    def gate(self, l, H, m):
        return np.where(H[l] > 0, m, 0.0) if l in self.relu else m

    def score(self, x):
        _, A = self.forward(x)
        return ((A[-1] - x) ** 2).mean(1)

    def drives(self, x):
        L, B = self.L, float(len(x))
        H, A = self.forward(x)
        Ab = [None] * (L + 1)
        Ab[L] = (x - A[L]) * (2.0 / x.shape[1])
        for l in range(L - 1, 0, -1):
            hb = Ab[l + 1] @ (self.W[l] if self.rule == "bp" else self.Wb[l].T)
            Ab[l] = hb if self.rule == "sam" else self.gate(l, H, hb)
        dr = {}
        for l in range(L):
            up = Ab[l + 1] @ self.Vb[l].T
            if l + 1 < L:
                up = self.gate(l + 1, H, up)
            dr[("W", l)] = up.T @ A[l] / B
        if self.rule in ("sam", "kp"):
            for l in range(1, L):
                dn = A[l] @ self.V[l].T
                if self.rule != "sam":
                    dn = self.gate(l, H, dn)
                dr[("Wb", l)] = dn.T @ Ab[l + 1] / B
        if self.rule == "sam":
            for l in range(1, L):
                dr[("V", l)] = Ab[l].T @ A[l] / B
            for l in range(L - 1):
                dr[("Vb", l)] = A[l + 1].T @ Ab[l + 1] / B
        return dr

    def step(self, x):
        self.t += 1
        for key, D in self.drives(x).items():
            kind, l = key
            P = getattr(self, kind)[l]
            if kind == "W" and self.trits:
                if key not in self.st:
                    self.st[key] = TrainState(P.shape[0], P.shape[1], 7000 + l)
                m = np.abs(D).max()
                G = np.zeros(D.shape, np.int64) if m == 0 else -np.round(D / m * 1048576.0).astype(np.int64)
                w8 = P.astype(np.int8)
                apply_update(w8, self.st[key], G, self.eta, self.gamma)
                self.W[l] = w8.astype(np.float64)
                continue
            s = 1.0 if kind == "W" or self.rule == "kp" else 0.8 * self.xscale
            wd = 1e-4 if kind in ("W", "Wb") else 1e-3
            g = -D * s
            if self.opt == "adam":
                m = self.m.get(key, 0.0) * 0.9 + g * 0.1
                v = self.v.get(key, 0.0) * 0.999 + g * g * 0.001
                self.m[key], self.v[key] = m, v
                P = P * (1 - self.lr * wd) - self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)
            else:
                b = self.m.get(key, 0.0) * 0.9 + g + P * wd
                self.m[key] = b
                P = P - b * self.lr
            getattr(self, kind)[l] = P


class Replay:
    def __init__(self, size, dim):
        self.x = np.zeros((size, dim))
        self.n = self.i = 0

    def add(self, x):
        for row in x:
            self.x[self.i] = row
            self.i = (self.i + 1) % len(self.x)
            self.n = min(self.n + 1, len(self.x))

    def sample(self, rng, k):
        return self.x[rng.integers(0, self.n, min(k, self.n))]


def ae_scores(x, seed, L=48, batch=16, updates=2, flag_rate=0.02, replay=2048, **cfg):
    """htm/run.py's ae_scores loop with Net(**cfg)."""
    rng = np.random.default_rng(seed)
    net = Net(seed=seed + 1, **cfg)
    buf = Replay(replay, L)
    xs = (x - 0.5) * 2
    out = np.zeros(len(x))
    recent = []
    with np.errstate(all="ignore"):
        for t0 in range(L, len(x), batch):
            idx = np.arange(t0, min(t0 + batch, len(x)))
            win = np.stack([xs[t - L + 1 : t + 1] for t in idx])
            s = np.nan_to_num(net.score(win), nan=1e9, posinf=1e9)
            out[idx] = s
            thr = np.quantile(recent[-1000:], 1 - flag_rate) if len(recent) >= 100 else np.inf
            recent.extend(s.tolist())
            buf.add(win[s <= thr])
            if buf.n:
                for _ in range(updates):
                    net.step(buf.sample(rng, 64))
    return out


def name(cfg):
    n = f"{cfg['rule']}-{cfg['opt']}-lr{cfg['lr']:g}"
    if cfg.get("xscale", 1.0) != 1.0:
        n += f"-x{cfg['xscale']:g}"
    if cfg.get("trits"):
        n += "-trit"
    return n


def job(a):
    cfg, seed, cache = a
    s = make_series(seed, n=20000, burn_in=3000, change_at=12000, noise=0.02)
    key = hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    f = Path(cache) / f"{key}_{seed}.npy"
    if f.exists():
        sc = np.load(f)
    else:
        sc = ae_scores(s.x, seed, **cfg)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, sc)
    return dict(detector=name(cfg), seed=seed, cfg=cfg, **evaluate(sc, s, 3000))


def run(cfgs, seeds, workers, cache):
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(job, [(c, s, cache) for c in cfgs for s in seeds]):
            print(f"{r['detector']:32s} seed {r['seed']}: AUROC {r['auroc']:.3f}", flush=True)
            rows.append(r)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["sweep", "eval"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cache", default=str(RUNS / "sam_ae_scores"))
    a = p.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    sweep_file = RUNS / "sam_ae_sweep.json"
    if a.what == "sweep":
        cfgs = [dict(rule=r, opt=o, lr=lr) for r in RULES for o in LRS for lr in LRS[o]]
        rows = run(cfgs, [TUNE_SEED], a.workers, a.cache)
        sweep_file.write_text(json.dumps(rows, indent=1, default=float))
        print(table(rows))
        return
    rows = json.loads(sweep_file.read_text())
    best = {}
    for r in rows:   # the best rate per rule and optimizer on the tuning series
        k = (r["cfg"]["rule"], r["cfg"]["opt"])
        if k not in best or r["auroc"] > best[k]["auroc"]:
            best[k] = r
    cfgs = [best[(r, o)]["cfg"] for r in RULES for o in LRS]
    for o in LRS:   # trit W with each rule's chosen rate (SAM also with the slow circuit)
        cfgs.append(dict(best[("bp", o)]["cfg"], trits=True))
        cfgs.append(dict(best[("sam", o)]["cfg"], trits=True))
        cfgs.append(dict(best[("sam", o)]["cfg"], trits=True, xscale=0.05))
    rows = run(cfgs, [0, 1, 2], a.workers, a.cache)
    (RUNS / "sam_ae_eval.json").write_text(json.dumps(rows, indent=1, default=float))
    print(table(rows))


if __name__ == "__main__":
    sys.exit(main())
