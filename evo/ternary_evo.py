"""Gradient-free (evolutionary) training of ternary-weight networks vs gradient baselines.

A ternary MLP on MNIST (784 -> H -> 10, both weight matrices trits, no float parameters at all:
each layer's pre-activations are standardized per sample, which makes a per-layer scale
unnecessary) is trained by:

  float-adam   float weights, backprop + Adam                    (reference, not ternary)
  ste-adam     fp32 latent weights + Adam, ternary forward (STE)  (BitNet-style)
  lf           latent-free trits + accumulator, backprop          (phase0/optim.py LatentFree rule)
  es-lowrank   EGGROLL-style low-rank float perturbations around the trit point; the ES gradient
               estimate feeds the same latent-free accumulator    (no backward pass)
  es-trit      perturbations ARE sparse trit steps (the evaluated nets are always ternary);
               rank-weighted votes feed the latent-free accumulator (no backward pass, no floats
               in any evaluated network)
  es-block     block (neuron-wise) trit-ES: each generation probes the trits of a few hidden units; the
               members' changes form small dense matrices, so a generation is about twice as cheap
  es-shard     es-block on N experts of H / N units with independent losses (SOMA, arXiv:2609.37899):
               one forward pass per member probes every expert; --loss sum / ens are the shared-loss controls
  hybrid       latent-free backprop with block-ES votes added to the gradient (--lam, --es_every)
  ga           deep-GA: truncation selection + elitism, mutation = random trit steps
               (individuals are representable as seed lists: no per-parameter state at all);
               --units / --cross add neuron-block mutation and whole-neuron crossover

Every method gets the same wall-clock budget on one thread. Reported: test accuracy, forward /
backward passes, bytes of training state per weight (beyond the packed trits themselves).

    OMP_NUM_THREADS=1 uv run python evo/ternary_evo.py --method es-trit --seconds 180 --seed 0
    uv run python evo/ternary_evo.py --check     # finite-difference check of the backward pass

Results go to runs/evo/<method>_s<seed>.json (git-ignored); evo/analyze.py makes the tables.
"""

import argparse
import gzip
import sys
import json
import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # the repo (run as a script)
from ternary.paths import RUNS  # noqa: E402
DATA = os.path.join(ROOT, "data", "mnist")   # --dataset fashion: data/fashion (Fashion-MNIST, same format)
OUT = os.path.join(RUNS, "evo")
EPS = 1e-5
TEMP = 4.0  # logits = TEMP * standardized output pre-activations


# ---------------------------------------------------------------- data

def load_mnist(dataset="mnist"):
    d = os.path.join(ROOT, "data", dataset)

    def images(name):
        with gzip.open(os.path.join(d, name), "rb") as f:
            return np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 784).astype(np.float32) / 255.0

    def labels(name):
        with gzip.open(os.path.join(d, name), "rb") as f:
            return np.frombuffer(f.read(), np.uint8, offset=8).astype(np.int64)

    xtr, ytr = images("train-images-idx3-ubyte.gz"), labels("train-labels-idx1-ubyte.gz")
    xte, yte = images("t10k-images-idx3-ubyte.gz"), labels("t10k-labels-idx1-ubyte.gz")
    # last 5k training images are the validation split (used for tuning; test only for the final table)
    return (xtr[:55000], ytr[:55000]), (xtr[55000:], ytr[55000:]), (xte, yte)


# ---------------------------------------------------------------- model

def standardize(p):
    mu = p.mean(-1, keepdims=True)
    sd = np.sqrt(p.var(-1, keepdims=True) + EPS)
    return (p - mu) / sd, sd


def std_backward(dy, y, sd):
    return (dy - dy.mean(-1, keepdims=True) - y * (dy * y).mean(-1, keepdims=True)) / sd


ACT = "relu"        # --act trit: hidden activations in {-1, 0, +1} (a fully ternary network)
ACT_T = 0.5         # trit threshold on the standardized pre-activations
STE_CLIP = 1.5      # straight-through window: the trit quantizer's gradient is 1 where |y| <= this


def act(y):
    if ACT == "trit":
        return ((y > ACT_T).astype(y.dtype) - (y < -ACT_T).astype(y.dtype))
    return np.maximum(y, 0)


def act_grad(y):
    if ACT == "trit":   # straight-through estimator (clipped identity), as BitNet does for activations
        return (np.abs(y) <= STE_CLIP).astype(y.dtype)
    return (y > 0).astype(y.dtype)


def head(p1, W2):
    """p1: (..., B, H) layer-1 pre-activations -> logits (..., B, 10)."""
    h = act(standardize(p1)[0])
    return TEMP * standardize(h @ W2)[0]


def forward_backward(x, y, W1, W2):
    """Loss and gradients with respect to the weights actually used in the forward pass."""
    p1 = x @ W1
    y1, sd1 = standardize(p1)
    h = act(y1)
    p2 = h @ W2
    y2, sd2 = standardize(p2)
    z = TEMP * y2
    m = z.max(-1, keepdims=True)
    e = np.exp(z - m)
    prob = e / e.sum(-1, keepdims=True)
    B = len(y)
    loss = float(-np.log(prob[np.arange(B), y] + 1e-30).mean())
    dz = prob
    dz[np.arange(B), y] -= 1
    dz /= B
    dp2 = std_backward(TEMP * dz, y2, sd2)
    gW2 = h.T @ dp2
    dh = dp2 @ W2.T
    dp1 = std_backward(dh * act_grad(y1), y1, sd1)
    gW1 = x.T @ dp1
    return loss, gW1, gW2


def accuracy(x, y, W1, W2, bs=5000):
    hit = 0
    for i in range(0, len(x), bs):
        hit += int((head(x[i:i + bs] @ W1, W2).argmax(-1) == y[i:i + bs]).sum())
    return hit / len(x)


def init_trits(rng, shape, density=2 / 3):
    t = rng.choice(np.array([-1, 1], np.int8), size=shape)
    return np.where(rng.random(shape) < density, t, 0).astype(np.int8)


# ---------------------------------------------------------------- latent-free accumulator (phase0/optim.py rule)

class LF:
    """Trit + one accumulator per weight; per tensor an EMA of mean g^2 normalizes the pressure.
    a = (1 - gamma) a + gamma g_n; step the trit one notch against sign(a) where |a| > tau; a = 0 there."""

    def __init__(self, shape, gamma, tau, beta=0.99):
        self.a = np.zeros(shape, np.float32)
        self.g2, self.t, self.gamma, self.tau, self.beta = 0.0, 0, gamma, tau, beta

    def step(self, T, g, gamma):
        self.t += 1
        self.g2 = self.beta * self.g2 + (1 - self.beta) * float(np.mean(np.square(g, dtype=np.float64)))
        gn = g / (np.sqrt(self.g2 / (1 - self.beta ** self.t)) + 1e-12)
        a = (1 - gamma) * self.a + gamma * gn
        want = np.abs(a) > self.tau
        new = np.clip(T - np.where(want, np.sign(a), 0), -1, 1).astype(np.int8)
        moved = new != T
        self.a = np.where(moved, 0, a).astype(np.float32)
        return new, int(moved.sum())


def cosine(peak, frac, final=0.1):
    return peak * (final + (1 - final) * 0.5 * (1 + np.cos(np.pi * min(frac, 1.0))))


def centered_ranks(f):
    """Fitness shaping: ranks mapped to [-0.5, 0.5] (higher fitness -> larger weight)."""
    r = np.empty(len(f))
    r[np.argsort(f, kind="stable")] = np.arange(len(f))
    return r / (len(f) - 1) - 0.5


# ---------------------------------------------------------------- methods

class Run:
    def __init__(self, args, data):
        self.args, self.rng = args, np.random.default_rng(args.seed)
        (self.xtr, self.ytr), self.val, self.test = data
        self.H = args.hidden
        self.fwd = 0       # forward passes of one example through the whole net
        self.bwd = 0       # backward passes of one example
        self.flips = 0
        self.curve = []

    def batch(self, B):
        i = self.rng.integers(0, len(self.xtr), B)
        return self.xtr[i], self.ytr[i]

    def trits(self):
        raise NotImplementedError

    def log(self, t0):
        W1, W2 = self.trits()
        acc = accuracy(*self.val, W1.astype(np.float32), W2.astype(np.float32))
        self.curve.append(dict(t=round(time.time() - t0, 2), val=acc, fwd=self.fwd, bwd=self.bwd, flips=self.flips))
        print(f"  t={self.curve[-1]['t']:7.1f}s  val={acc:.4f}  fwd={self.fwd:.3g}  bwd={self.bwd:.3g}  flips={self.flips}", flush=True)


class Grad(Run):
    """float-adam / ste-adam / lf: minibatch backprop."""

    def __init__(self, args, data):
        super().__init__(args, data)
        m = args.method
        if m == "lf":
            self.T = [init_trits(self.rng, (784, self.H)), init_trits(self.rng, (self.H, 10))]
            self.opt = [LF(t.shape, args.gamma, args.tau) for t in self.T]
        else:
            self.W = [self.rng.normal(0, 1, (784, self.H)).astype(np.float32),
                      self.rng.normal(0, 1, (self.H, 10)).astype(np.float32)]
            self.m = [np.zeros_like(w) for w in self.W]
            self.v = [np.zeros_like(w) for w in self.W]
            self.k = 0

    def used(self):
        if self.args.method == "float-adam":
            return self.W
        if self.args.method == "ste-adam":
            return [ternarize(w).astype(np.float32) for w in self.W]
        return [t.astype(np.float32) for t in self.T]

    def trits(self):
        if self.args.method == "lf":
            return self.T
        if self.args.method == "ste-adam":
            return [ternarize(w) for w in self.W]
        return self.W  # float reference: evaluated as is

    def step(self, frac):
        a = self.args
        x, y = self.batch(a.batch)
        _, g1, g2 = forward_backward(x, y, *self.used())
        self.fwd += a.batch
        self.bwd += a.batch
        if a.method == "lf":
            gam = cosine(a.gamma, frac)
            for i, g in enumerate((g1, g2)):
                self.T[i], n = self.opt[i].step(self.T[i], g, gam)
                self.flips += n
            return
        self.k += 1
        lr = cosine(a.lr, frac)
        b1, b2 = 0.9, 0.999
        for i, g in enumerate((g1, g2)):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            mh = self.m[i] / (1 - b1 ** self.k)
            vh = self.v[i] / (1 - b2 ** self.k)
            self.W[i] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)


def ternarize(w):
    """BitNet b1.58 absmean quantizer: round(w / mean|w|) clipped to [-1, 1]."""
    return np.clip(np.round(w / (np.abs(w).mean() + 1e-8)), -1, 1).astype(np.int8)


class ESLowRank(Run):
    """EGGROLL-style: member i evaluates W + sigma * A_i B_i^T (rank r, antithetic pairs) around the
    trit point; g_hat = -(1 / (P sigma)) sum_i f_i A_i B_i^T feeds the latent-free accumulator.
    Perturbations are regenerated from the generation's seed: nothing per member is stored."""

    def __init__(self, args, data):
        super().__init__(args, data)
        self.T = [init_trits(self.rng, (784, self.H)), init_trits(self.rng, (self.H, 10))]
        self.opt = [LF(t.shape, args.gamma, args.tau) for t in self.T]

    def trits(self):
        return self.T

    def step(self, frac):
        a = self.args
        P, r, s = a.pop, a.rank, a.sigma
        x, y = self.batch(a.batch)
        W1, W2 = (t.astype(np.float32) for t in self.T)
        half = P // 2
        A1 = self.rng.standard_normal((half, 784, r)).astype(np.float32)
        B1 = self.rng.standard_normal((half, self.H, r)).astype(np.float32)
        A2 = self.rng.standard_normal((half, self.H, r)).astype(np.float32)
        B2 = self.rng.standard_normal((half, 10, r)).astype(np.float32)
        sign = np.concatenate([np.ones(half), -np.ones(half)]).astype(np.float32)
        A1, B1, A2, B2 = (np.concatenate([m, m]) for m in (A1, B1, A2, B2))
        sc = s / np.sqrt(r)
        base = x @ W1                                                  # (B, H), once
        xa = np.einsum("bi,pir->pbr", x, A1)                           # (P, B, r)
        p1 = base[None] + sc * sign[:, None, None] * np.einsum("pbr,phr->pbh", xa, B1)
        h = act(standardize(p1)[0])                                    # (P, B, H)
        W2p = W2[None] + sc * sign[:, None, None] * np.einsum("phr,por->pho", A2, B2)
        z = TEMP * standardize(np.matmul(h, W2p))[0]
        f = -ce_batched(z, y)                                          # fitness = -loss
        self.fwd += P * a.batch
        w = centered_ranks(f) * sign                                   # antithetic: sign folds in
        g1 = -np.einsum("p,pir,phr->ih", w, A1, B1) * sc / (P * s * s)
        g2 = -np.einsum("p,pir,por->io", w, A2, B2) * sc / (P * s * s)
        gam = cosine(a.gamma, frac)
        for i, g in enumerate((g1, g2)):
            self.T[i], n = self.opt[i].step(self.T[i], g.astype(np.float32), gam)
            self.flips += n


def ce_batched(z, y):
    m = z.max(-1, keepdims=True)
    lse = m[..., 0] + np.log(np.exp(z - m).sum(-1))
    picked = np.take_along_axis(z, np.broadcast_to(y[None, :, None], z.shape[:-1] + (1,)), -1)[..., 0]
    return (lse - picked).mean(-1)


def fitness(z, y, kind):
    """Per-member fitness of logits z (P, B, 10). ce: -cross-entropy (differentiable); acc: batch accuracy;
    wins: pairwise wins of the true class (the integer ES's objective). acc and wins have no useful gradient."""
    if kind == "ce":
        return -ce_batched(z, y)
    zy = np.take_along_axis(z, np.broadcast_to(y[None, :, None], z.shape[:-1] + (1,)), -1)
    if kind == "acc":
        return (z.argmax(-1) == y[None]).mean(-1)
    return (2 * (zy > z) + (zy == z)).sum((-1, -2)) - z.shape[1]


def sparse_steps(rng, T, k):
    """k random positions of T and a proposed step of +-1 each. Returns flat indices, the proposed
    steps, and the actual change (0 where the step would leave the trits; it is clipped away)."""
    idx = np.unique(rng.integers(0, T.size, k))          # distinct positions: the result stays a trit
    step = rng.choice(np.array([-1, 1], np.int8), len(idx))
    old = T.reshape(-1)[idx]
    return idx, step, (np.clip(old + step, -1, 1) - old).astype(np.int8)


def changes(T, idx, step):
    old = T.reshape(-1)[idx]
    return (np.clip(old + step, -1, 1) - old).astype(np.int8)


def add_sparse(p, x, flat_idx, change, H):
    """p (B, H) += x @ D with D (784, H) zero except D.flat[flat_idx] += change (repeats add up).
    Sort-and-reduceat instead of np.add.at, which is several times slower."""
    nz = change != 0
    if not nz.any():
        return
    rows, cols = np.divmod(flat_idx[nz], H)
    o = np.argsort(cols, kind="stable")
    rows, cols, c = rows[o], cols[o], change[nz][o].astype(np.float32)
    contrib = x[:, rows] * c                                     # (B, k)
    starts = np.flatnonzero(np.r_[True, cols[1:] != cols[:-1]])
    p[:, cols[starts]] += np.add.reduceat(contrib, starts, axis=1)


def votes(size, idxs, weights, chs):
    return np.bincount(np.concatenate(idxs), np.concatenate([w * c for w, c in zip(weights, chs)]),
                       minlength=size).astype(np.float32)


class ESTrit(Run):
    """Member i = the current trits with k1 / k2 random trit steps (antithetic: member i + P/2 takes the
    opposite steps). Every evaluated network is ternary. Vote v = sum_i rank_i * change_i; -v is the
    pressure fed to the latent-free accumulator. Evaluation is incremental: base pre-activations once,
    then each member adds x[:, row] * change into its columns (sparse)."""

    def __init__(self, args, data):
        super().__init__(args, data)
        self.T = [init_trits(self.rng, (784, self.H)), init_trits(self.rng, (self.H, 10))]
        self.opt = [LF(t.shape, args.gamma, args.tau) for t in self.T]
        self.acc = [np.zeros(t.shape, np.float32) for t in self.T]   # --local 1

    def trits(self):
        return self.T

    def step(self, frac):
        a = self.args
        P, half = a.pop, a.pop // 2
        k1, k2 = a.k1, a.k2
        x, y = self.batch(a.batch)
        T1, T2 = self.T
        W2 = T2.astype(np.float32)
        base = x @ T1.astype(np.float32)
        H = self.H
        # members 0..half-1 take random steps, member i + half the opposite steps (antithetic)
        idx1, st1, idx2, st2 = [], [], [], []
        for _ in range(half):
            i1, s1, _ = sparse_steps(self.rng, T1, k1)
            i2, s2, _ = sparse_steps(self.rng, T2, k2)
            idx1.append(i1); st1.append(s1); idx2.append(i2); st2.append(s2)
        idx1 += idx1; idx2 += idx2
        st1 += [-s for s in st1]; st2 += [-s for s in st2]
        ch1 = [changes(T1, i, s) for i, s in zip(idx1, st1)]
        ch2 = [changes(T2, i, s) for i, s in zip(idx2, st2)]
        p1 = np.repeat(base[None], P, 0)
        for i in range(P):
            add_sparse(p1[i], x, idx1[i], ch1[i], H)
        h = act(standardize(p1)[0])
        W2p = np.repeat(W2[None], P, 0)
        for i in range(P):
            np.add.at(W2p[i].reshape(-1), idx2[i], ch2[i].astype(np.float32))
        z = TEMP * standardize(np.matmul(h, W2p))[0]
        f = -ce_batched(z, y)
        self.fwd += P * a.batch
        w = centered_ranks(f)
        v1 = votes(T1.size, idx1, w, ch1)
        v2 = votes(T2.size, idx2, w, ch2)
        gam = cosine(a.gamma, frac)
        if a.local:
            # accumulators move only where a trit was probed this generation (no decay of unobserved pressure)
            for j, (v, idxs) in enumerate(((v1, idx1), (v2, idx2))):
                obs = np.unique(np.concatenate(idxs))
                vo = v[obs]
                vn = vo / (np.sqrt(np.mean(vo * vo)) + 1e-12)
                acc = self.acc[j].reshape(-1)
                t = self.T[j].reshape(-1)
                na = (1 - gam) * acc[obs] + gam * vn
                new = np.clip(t[obs] + (na > a.tau) - (na < -a.tau), -1, 1).astype(np.int8)
                moved = new != t[obs]
                acc[obs] = np.where(moved, 0, na)
                t[obs] = new
                self.flips += int(moved.sum())
            return
        for j, v in enumerate((v1, v2)):
            self.T[j], n = self.opt[j].step(self.T[j], -v.reshape(self.T[j].shape), gam)
            self.flips += n


class ESBlock(Run):
    """Block (neuron-wise) trit-ES. es-trit spreads ~13k probed trits over 64 members, so each trit's vote
    comes from about ONE member's fitness, swamped by the other 199 steps of that member. Here each
    generation probes only the trits of `units` hidden units (their 784 incoming and 10 outgoing weights),
    and every member steps each of those trits with probability q: each probed trit is seen by about q P
    members, a much better estimate per trit for the same number of trits probed. The units cycle through
    a random permutation, so every unit is visited once per H / units generations.

    The block's votes are normalized by their RMS and fed to an accumulator restricted to the block
    (a = (1 - gamma) a + gamma v_n there only; untouched trits keep their pressure), flip at tau, reset."""

    def __init__(self, args, data):
        super().__init__(args, data)
        self.T = [init_trits(self.rng, (784, self.H)), init_trits(self.rng, (self.H, 10))]
        self.acc = [np.zeros((784, self.H), np.float32), np.zeros((self.H, 10), np.float32)]
        self.order, self.pos = self.rng.permutation(self.H), 0

    def trits(self):
        return self.T

    def units(self, u):
        if self.pos + u > self.H:
            self.order, self.pos = self.rng.permutation(self.H), 0
        s = self.order[self.pos:self.pos + u]
        self.pos += u
        return s

    def votes(self, x, y, cols):
        """One block generation on the trits of hidden units `cols`: returns the rank-weighted votes
        (784, U) and (U, 10), positive where stepping a trit up helped."""
        a = self.args
        P, half, U, q = a.pop, a.pop // 2, len(cols), a.q
        T1, T2 = self.T
        B1, B2 = T1[:, cols].astype(np.int8), T2[cols, :].astype(np.int8)          # (784, U), (U, 10)
        rnd = lambda shape: (self.rng.random(shape) < q) * self.rng.choice(np.array([-1, 1], np.int8), shape)
        s1 = rnd((half, 784, U)).astype(np.int8)
        s2 = rnd((half, U, 10)).astype(np.int8)
        s1, s2 = np.concatenate([s1, -s1]), np.concatenate([s2, -s2])            # antithetic
        d1 = (np.clip(B1[None] + s1, -1, 1) - B1[None]).astype(np.float32)        # actual changes
        d2 = (np.clip(B2[None] + s2, -1, 1) - B2[None]).astype(np.float32)
        base = x @ T1.astype(np.float32)
        p1 = np.repeat(base[None], P, 0)
        p1[:, :, cols] += (x @ d1.transpose(1, 0, 2).reshape(784, P * U)).reshape(-1, P, U).transpose(1, 0, 2)
        h = act(standardize(p1)[0])
        W2p = np.repeat(T2.astype(np.float32)[None], P, 0)
        W2p[:, cols, :] += d2
        z = TEMP * standardize(np.matmul(h, W2p))[0]
        f = fitness(z, y, a.fitness)
        self.fwd += P * len(y)
        if a.shape == "diff":   # antithetic differences, normalized: keeps how much better, not just the order
            dpair = f[:half] - f[half:]
            dpair = dpair / (dpair.std() + 1e-12)
            w = np.concatenate([dpair, -dpair]).astype(np.float32) / 2
        else:
            w = centered_ranks(f).astype(np.float32)
        return (w @ d1.reshape(P, -1)).reshape(784, U), np.einsum("p,puo->uo", w, d2)

    def step(self, frac):
        a = self.args
        x, y = self.batch(a.batch)
        cols = self.units(a.units)
        v1, v2 = self.votes(x, y, cols)
        gam = cosine(a.gamma, frac)
        for j, (v, sl) in enumerate(((v1, (slice(None), cols)), (v2, (cols, slice(None))))):
            vn = v / (np.sqrt(np.mean(v * v)) + 1e-12)
            acc = (1 - gam) * self.acc[j][sl] + gam * vn
            old = self.T[j][sl]
            new = np.clip(old + (acc > a.tau) - (acc < -a.tau), -1, 1).astype(np.int8)
            moved = new != old
            self.acc[j][sl] = np.where(moved, 0, acc)
            self.T[j][sl] = new
            self.flips += int(moved.sum())


class ESShard(Run):
    """Sharded block trit-ES with independent losses (SOMA, Chaubard et al. 2026, arXiv:2609.37899).
    The H hidden units form N experts of H / N units; expert e is the monolith model with H / N hidden units
    (its own standardizations and its own 10 outputs), and the net predicts the mean of the experts'
    probabilities. Each generation probes `units` units in every expert at once (block ES's q-steps,
    antithetic), so one forward pass of a member evaluates N perturbed experts. --loss picks what ranks them:

      indep  each expert's own cross-entropy ranks its own steps (N fitnesses per member: N estimates of a
             block of d_e trits from the same forward passes)
      sum    the sum of the experts' cross-entropies ranks all steps together (same separable objective and
             gradient, but each expert's estimate carries the other N - 1 experts' perturbation noise)
      ens    the cross-entropy of the ensemble prediction (the joint objective; not separable)

    N = 1 with any loss is es-block on a model of H units."""

    def __init__(self, args, data):
        super().__init__(args, data)
        assert self.H % args.experts == 0
        self.N, self.He = args.experts, self.H // args.experts
        self.T = [init_trits(self.rng, (784, self.H)), init_trits(self.rng, (self.H, 10))]
        self.acc = [np.zeros((784, self.H), np.float32), np.zeros((self.H, 10), np.float32)]
        self.order = [self.rng.permutation(self.He) for _ in range(self.N)]
        self.pos = 0

    def trits(self):
        return self.T

    def units(self, u):
        """u units of every expert, expert-major: column j belongs to expert j // u."""
        if self.pos + u > self.He:
            self.order, self.pos = [self.rng.permutation(self.He) for _ in range(self.N)], 0
        s = np.concatenate([e * self.He + o[self.pos:self.pos + u] for e, o in enumerate(self.order)])
        self.pos += u
        return s

    def expert_logits(self, p1, W2):
        """p1 (..., B, H), W2 (..., H, 10) -> per-expert logits (..., B, N, 10)."""
        N, He = self.N, self.He
        h = act(standardize(p1.reshape(p1.shape[:-1] + (N, He)))[0])
        z = np.matmul(np.swapaxes(h, -3, -2), W2.reshape(W2.shape[:-2] + (N, He, 10)))   # (..., N, B, 10)
        return TEMP * standardize(np.swapaxes(z, -3, -2))[0]

    def predict(self, x, W1, W2):
        """Ensemble log-probabilities (B, 10): log of the mean of the experts' probabilities."""
        z = self.expert_logits(x @ W1, W2)
        lp = z - z.max(-1, keepdims=True)
        lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
        m = lp.max(-2, keepdims=True)
        return (m + np.log(np.exp(lp - m).mean(-2, keepdims=True)))[..., 0, :]

    def fitnesses(self, z, y):
        """z (P, B, N, 10) -> fitness (P, N): one column per expert, the same column repeated unless indep."""
        P, B, N, _ = z.shape
        lse = z.max(-1) + np.log(np.exp(z - z.max(-1, keepdims=True)).sum(-1))           # (P, B, N)
        lp_y = np.take_along_axis(z, np.broadcast_to(y[None, :, None, None], (P, B, N, 1)), -1)[..., 0] - lse
        loss = self.args.loss
        if loss == "indep":
            return lp_y.mean(1)
        if loss == "sum":
            f = lp_y.mean(1).sum(1)
        else:
            m = lp_y.max(-1, keepdims=True)
            f = (m[..., 0] + np.log(np.exp(lp_y - m).mean(-1))).mean(1)
        return np.repeat(f[:, None], N, 1)

    def votes(self, x, y, cols):
        a = self.args
        P, half, C, q = a.pop, a.pop // 2, len(cols), a.q
        T1, T2 = self.T
        B1, B2 = T1[:, cols].astype(np.int8), T2[cols, :].astype(np.int8)
        rnd = lambda shape: (self.rng.random(shape) < q) * self.rng.choice(np.array([-1, 1], np.int8), shape)
        s1 = rnd((half, 784, C)).astype(np.int8)
        s2 = rnd((half, C, 10)).astype(np.int8)
        s1, s2 = np.concatenate([s1, -s1]), np.concatenate([s2, -s2])
        d1 = (np.clip(B1[None] + s1, -1, 1) - B1[None]).astype(np.float32)
        d2 = (np.clip(B2[None] + s2, -1, 1) - B2[None]).astype(np.float32)
        base = x @ T1.astype(np.float32)
        p1 = np.repeat(base[None], P, 0)
        p1[:, :, cols] += (x @ d1.transpose(1, 0, 2).reshape(784, P * C)).reshape(-1, P, C).transpose(1, 0, 2)
        W2p = np.repeat(T2.astype(np.float32)[None], P, 0)
        W2p[:, cols, :] += d2
        f = self.fitnesses(self.expert_logits(p1, W2p), y)                               # (P, N)
        self.fwd += P * len(y)
        w = np.stack([centered_ranks(f[:, e]) for e in range(self.N)], 1).astype(np.float32)
        wc = np.repeat(w, C // self.N, 1)                                                 # (P, C): expert of col
        return np.einsum("pc,pic->ic", wc, d1), np.einsum("pc,pco->co", wc, d2)

    def step(self, frac):
        a = self.args
        x, y = self.batch(a.batch)
        cols = self.units(a.units)
        v1, v2 = self.votes(x, y, cols)
        gam = cosine(a.gamma, frac)
        u = a.units
        for j, (v, sl) in enumerate(((v1, (slice(None), cols)), (v2, (cols, slice(None))))):
            # RMS-normalize each expert's block on its own (for N = 1: es-block's normalization)
            vb = v.reshape(784, self.N, u) if j == 0 else v.reshape(self.N, u, 10)
            ax = (0, 2) if j == 0 else (1, 2)
            vn = (vb / (np.sqrt(np.mean(vb * vb, axis=ax, keepdims=True)) + 1e-12)).reshape(v.shape)
            acc = (1 - gam) * self.acc[j][sl] + gam * vn
            old = self.T[j][sl]
            new = np.clip(old + (acc > a.tau) - (acc < -a.tau), -1, 1).astype(np.int8)
            moved = new != old
            self.acc[j][sl] = np.where(moved, 0, acc)
            self.T[j][sl] = new
            self.flips += int(moved.sum())

    def log(self, t0):
        W1, W2 = (t.astype(np.float32) for t in self.T)
        xv, yv = self.val
        acc = float((self.predict(xv, W1, W2).argmax(-1) == yv).mean())
        self.curve.append(dict(t=round(time.time() - t0, 2), val=acc, fwd=self.fwd, bwd=self.bwd, flips=self.flips))
        print(f"  t={self.curve[-1]['t']:7.1f}s  val={acc:.4f}  fwd={self.fwd:.3g}  flips={self.flips}", flush=True)

    def accuracy(self, x, y):
        W1, W2 = (t.astype(np.float32) for t in self.T)
        return float(np.mean(np.concatenate([self.predict(x[i:i + 5000], W1, W2).argmax(-1) == y[i:i + 5000]
                                             for i in range(0, len(x), 5000)])))


class Hybrid(Grad):
    """Latent-free backprop with ES votes added to the same accumulator. Every `es_every` steps a block-ES
    generation (es-block's votes, on its own batch of es_batch images) adds lam * rms(g) * (-v / rms(v)) to
    the backprop gradient of the block's trits before the latent-free step. lam = 0 is plain lf."""

    def __init__(self, args, data):
        args.method = "lf"
        super().__init__(args, data)
        args.method = "hybrid"
        self.order, self.pos, self.k_es = self.rng.permutation(self.H), 0, 0

    units = ESBlock.units
    votes = ESBlock.votes

    def used(self):
        return [t.astype(np.float32) for t in self.T]

    def trits(self):
        return self.T

    def step(self, frac):
        a = self.args
        x, y = self.batch(a.batch)
        _, g1, g2 = forward_backward(x, y, *self.used())
        self.fwd += a.batch
        self.bwd += a.batch
        self.k_es += 1
        if a.lam > 0 and self.k_es % a.es_every == 0:
            xe, ye = self.batch(a.es_batch)
            cols = self.units(a.units)
            v1, v2 = self.votes(xe, ye, cols)
            for g, v, sl in ((g1, v1, (slice(None), cols)), (g2, v2, (cols, slice(None)))):
                g[sl] -= a.lam * np.sqrt(np.mean(g * g)) * v / (np.sqrt(np.mean(v * v)) + 1e-12)
        gam = cosine(a.gamma, frac)
        for i, g in enumerate((g1, g2)):
            self.T[i], n = self.opt[i].step(self.T[i], g, gam)
            self.flips += n


class GA(Run):
    """Deep-GA (Such et al. 2017) on trits: each generation, the top `parents` of the population (by
    -loss on a fresh batch, the elite re-scored too) breed P - 1 children by k random trit steps; the
    best one survives unchanged. Children are evaluated incrementally from their parent's pre-activations."""

    def __init__(self, args, data):
        super().__init__(args, data)
        self.pop = [[init_trits(self.rng, (784, self.H)), init_trits(self.rng, (self.H, 10))]
                    for _ in range(args.pop)]
        self.best = self.pop[0]

    def trits(self):
        return self.best

    def step(self, frac):
        a = self.args
        x, y = self.batch(a.batch)
        H = self.H
        if not hasattr(self, "fit"):
            self.fit = np.array([-float(ce_batched(head(x @ m[0].astype(np.float32), m[1].astype(np.float32))[None], y)[0])
                                 for m in self.pop])
            self.fwd += len(self.pop) * a.batch
        order = np.argsort(-self.fit, kind="stable")
        parents = [self.pop[i] for i in order[:a.parents]]
        # re-score parents on this batch (removes the lucky-batch bias of the elite)
        pbase = [x @ p[0].astype(np.float32) for p in parents]
        pfit = np.array([-float(ce_batched(head(b, p[1].astype(np.float32))[None], y)[0]) for b, p in zip(pbase, parents)])
        self.fwd += len(parents) * a.batch
        e = int(np.argmax(pfit))
        new, newfit = [parents[e]], [pfit[e]]
        k1, k2 = a.k1, a.k2
        for _ in range(a.pop - 1):
            j = int(self.rng.integers(0, len(parents)))
            P1, P2 = parents[j]
            cb = pbase[j]
            if a.cross > 0 and self.rng.random() < a.cross:
                # neuron crossover: take whole hidden units (incoming + outgoing trits) from a second parent.
                # A unit's layer-1 pre-activation depends only on its own incoming trits: swap columns.
                m = int(self.rng.integers(0, len(parents)))
                swap = self.rng.random(H) < 0.5
                P1 = np.where(swap[None, :], parents[m][0], P1)
                P2 = np.where(swap[:, None], parents[m][1], P2)
                cb = np.where(swap[None, :], pbase[m], pbase[j])
            if a.units > 0:   # block mutation: k1 / k2 steps confined to a few hidden units
                cols = self.rng.choice(H, a.units, replace=False)
                i1, s1, c1 = sparse_steps(self.rng, P1[:, cols], k1)
                i2, s2, c2 = sparse_steps(self.rng, P2[cols, :], k2)
                r1, q1 = np.divmod(i1, a.units)
                i1 = r1 * H + cols[q1]
                r2, q2 = np.divmod(i2, 10)
                i2 = cols[r2] * 10 + q2
            else:
                i1, _, c1 = sparse_steps(self.rng, P1, k1)
                i2, _, c2 = sparse_steps(self.rng, P2, k2)
            C1 = P1.copy().reshape(-1); np.add.at(C1, i1, c1); C1 = np.clip(C1, -1, 1).reshape(P1.shape)
            C2 = P2.copy().reshape(-1); np.add.at(C2, i2, c2); C2 = np.clip(C2, -1, 1).reshape(P2.shape)
            # incremental layer 1: the crossed parent's pre-activations plus the mutated entries
            d = (C1.astype(np.int8) - P1).reshape(-1)
            nz = np.flatnonzero(d)
            p1 = cb.copy()
            add_sparse(p1, x, nz, d[nz], H)
            new.append([C1, C2])
            newfit.append(-float(ce_batched(head(p1, C2.astype(np.float32))[None], y)[0]))
        self.fwd += (a.pop - 1) * a.batch
        self.pop, self.fit = new, np.array(newfit)
        self.best = self.pop[int(np.argmax(self.fit))] if a.report == "best" else self.pop[0]
        self.flips += 0


METHODS = {"float-adam": Grad, "ste-adam": Grad, "lf": Grad, "es-lowrank": ESLowRank, "es-trit": ESTrit, "es-block": ESBlock, "es-shard": ESShard, "hybrid": Hybrid, "ga": GA}

# bytes of per-weight training state beyond the weights themselves (packed trits = 0.2 B/weight,
# 5 trits per byte, are the model, not state). The accumulators can be held in 2 trits
# (docs/rounding.md, the repo's trit2 accumulator), i.e. 0.4 B; float32 here for simplicity.
STATE_BYTES = {"float-adam": "8 (m, v; weights are fp32 too)", "ste-adam": "12 (fp32 latent + m + v)",
               "lf": "4 here; 0.4 with the trit2 accumulator", "es-lowrank": "4 here; 0.4 with trit2",
               "es-trit": "4 here; 0.4 with trit2", "es-block": "4 here; 0.4 with trit2", "es-shard": "4 here; 0.4 with trit2", "hybrid": "4 here; 0.4 with trit2", "ga": "0 (population as seed lists)"}

DEFAULTS = {
    "float-adam": dict(lr=3e-3, batch=128),
    "ste-adam": dict(lr=3e-3, batch=128),
    "lf": dict(gamma=1e-2, tau=0.05, batch=128),
    # gradient-free settings: best of a 60 s validation sweep (docs/neuroevolution.md)
    "es-lowrank": dict(gamma=0.01, tau=0.05, pop=64, rank=1, sigma=0.3, batch=256),
    "es-trit": dict(gamma=0.01, tau=0.05, pop=64, k1=200, k2=6, batch=256, local=0),
    "es-block": dict(gamma=0.3, tau=0.25, pop=64, units=8, q=0.03, batch=256, shape="rank"),
    # es-block's settings; units are per expert (experts x units units probed per generation)
    "es-shard": dict(gamma=0.3, tau=0.25, pop=64, units=1, q=0.03, batch=256, experts=8, loss="indep"),
    "hybrid": dict(gamma=1e-2, tau=0.05, batch=128, lam=0.5, es_every=10, es_batch=256, pop=64, units=8, q=0.03,
                   shape="rank"),
    "ga": dict(pop=64, parents=8, k1=50, k2=2, batch=256, units=0, cross=0.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=METHODS)
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--log-every", type=float, default=15)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--tag", default="")
    ap.add_argument("--dataset", choices=["mnist", "fashion"], default="mnist")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--init", help="start from trits saved by --save (.npz)")
    ap.add_argument("--save", help="save the final trits (and lf accumulators) to this .npz")
    ap.add_argument("--max-steps", type=int, default=0, help="run this many steps instead of --seconds")
    ap.add_argument("--fresh-acc", action="store_true", help="with --init, lf starts with zero accumulators")
    ap.add_argument("--act", choices=["relu", "trit"], default="relu", help="hidden activation")
    ap.add_argument("--fitness", choices=["ce", "acc", "wins"], default="ce", help="es-block objective")
    ap.add_argument("--report", default="best")
    ap.add_argument("--shape", choices=["rank", "diff"])
    ap.add_argument("--loss", choices=["indep", "sum", "ens"], help="es-shard: what ranks each expert's steps")
    for k in ("lr", "gamma", "tau", "sigma", "q", "cross", "lam"):
        ap.add_argument("--" + k, type=float)
    for k in ("batch", "pop", "rank", "k1", "k2", "parents", "units", "local", "es_every", "es_batch", "experts"):
        ap.add_argument("--" + k, type=int)
    args = ap.parse_args()
    global ACT
    ACT = args.act
    if args.check:
        return gradcheck()
    for k, v in DEFAULTS[args.method].items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)
    tr, va, te = load_mnist(args.dataset)
    data = (tr, te if args.split == "test" else va, te)
    run = METHODS[args.method](args, data)
    if args.init:   # start from saved trits (e.g. a latent-free run's --save); lf also restores its accumulators
        ck = np.load(args.init)
        W = [ck["w1"].astype(np.int8), ck["w2"].astype(np.int8)]
        if hasattr(run, "pop"):
            run.pop = [[W[0].copy(), W[1].copy()] for _ in run.pop]
            run.best = run.pop[0]
        elif hasattr(run, "T"):
            run.T = W
            if args.method in ("lf", "hybrid") and "a1" in ck and not args.fresh_acc:
                for o, k in zip(run.opt, ("1", "2")):
                    o.a, o.g2, o.t = ck["a" + k], float(ck["g2_" + k]), int(ck["t_" + k])
        else:
            sys.exit(f"--init is not supported for {args.method}")
    print(f"{args.method} seed={args.seed} {args.seconds:.0f}s split={args.split} "
          + " ".join(f"{k}={getattr(args, k)}" for k in DEFAULTS[args.method]), flush=True)
    t0 = time.time()
    nxt, steps = 0.0, 0
    while True:
        el = time.time() - t0
        if args.max_steps:   # step budget instead of wall clock: the schedule follows the steps
            if steps % max(1, args.max_steps // 10) == 0:
                run.log(t0)
            if steps >= args.max_steps:
                break
            run.step(steps / args.max_steps)
            steps += 1
            continue
        if el >= nxt:
            run.log(t0)
            nxt += args.log_every
        if el >= args.seconds:
            break
        run.step(el / args.seconds)
        steps += 1
    W1, W2 = run.trits()
    if args.save:
        extra = {}
        if args.method in ("lf", "hybrid"):
            for o, k in zip(run.opt, ("1", "2")):
                extra.update({"a" + k: o.a, "g2_" + k: o.g2, "t_" + k: o.t})
        np.savez(args.save, w1=np.asarray(W1, np.int8), w2=np.asarray(W2, np.int8), **extra)
    final = (run.accuracy(*data[1]) if hasattr(run, "accuracy") else
             accuracy(*data[1], np.asarray(W1, np.float32), np.asarray(W2, np.float32)))
    res = dict(method=args.method, seed=args.seed, seconds=args.seconds, split=args.split, steps=steps,
               final=final, fwd=run.fwd, bwd=run.bwd, flips=run.flips, curve=run.curve,
               settings={k: getattr(args, k) for k in DEFAULTS[args.method]}, hidden=args.hidden,
               state_bytes=STATE_BYTES[args.method], dataset=args.dataset, act=args.act)
    os.makedirs(OUT, exist_ok=True)
    ds = ("" if args.dataset == "mnist" else "_" + args.dataset) + ("" if args.act == "relu" else "_" + args.act)
    name = f"{args.method}{args.tag}{ds}_{args.split}_s{args.seed}.json"
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(res, f)
    print(f"FINAL {args.method}{args.tag} {args.split}={final:.4f} steps={steps} fwd={run.fwd:.3g} -> {name}")


def gradcheck():
    rng = np.random.default_rng(0)
    x = rng.random((7, 784)).astype(np.float64)
    y = rng.integers(0, 10, 7)
    W1, W2 = rng.normal(0, 1, (784, 16)), rng.normal(0, 1, (16, 10))
    _, g1, g2 = forward_backward(x, y, W1, W2)
    worst = 0.0
    for W, g in ((W1, g1), (W2, g2)):
        for _ in range(20):
            i = tuple(rng.integers(0, s) for s in W.shape)
            old = W[i]
            W[i] = old + 1e-5; lp = forward_backward(x, y, W1, W2)[0]
            W[i] = old - 1e-5; lm = forward_backward(x, y, W1, W2)[0]
            W[i] = old
            num = (lp - lm) / 2e-5
            worst = max(worst, abs(num - g[i]) / max(1e-6, abs(num) + abs(g[i])))
    print(f"gradcheck worst relative error {worst:.2e}")
    assert worst < 1e-4
    return 0


if __name__ == "__main__":
    main()
