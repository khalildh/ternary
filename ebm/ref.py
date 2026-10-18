"""numpy reference of tern/std/energy.tern (docs/energy.md): the same integer energies, descent, samplers and
random streams, so tests/test_energy.py can compare the tern library with it state for state.

States are int64 arrays (B, n) of -1 / 0 / +1; couplings int64 arrays."""

import numpy as np

from tern.intref import iexp
from tern.intref_bwd import prng_key, rnd32

I64 = np.int64
BETA_ONE = 65536
E_CAP = 1 << 20


def rand32(shape, seed, ctr):
    n = int(np.prod(shape))
    return rnd32(np.arange(n), prng_key(seed, ctr)).reshape(shape)


def descend(x, h, d):
    best = (h > d).astype(I64) - (h < -d).astype(I64)
    return np.where(best * best * d - h * best < x * x * d - h * x, best, x)


def sample(h, d, beta, seed, ctr):
    h = np.asarray(h, I64)
    m = np.minimum(d - np.abs(h), 0)
    w = [iexp(-(np.clip(e - m, 0, E_CAP) * beta)) for e in (d - h, d + h, 0)]
    pp, pm, p0 = w
    r = ((rand32(h.shape, seed, ctr) // 4) * (pp + pm + p0)) // (1 << 30)
    return (r < pp).astype(I64) * 2 - (r < pp + pm).astype(I64)


def random_trits(R, C, density, seed, ctr):
    q = rand32((R, C), seed, ctr) * 200 // (1 << 32)
    return (q < density).astype(I64) * 2 - (q < 2 * density).astype(I64)


def corrupt(X, pct, erase, seed, ctr):
    hit = rand32(X.shape, seed, ctr) * 100 // (1 << 32) < pct
    if erase:
        return np.where(hit, 0, X)
    flip = (rand32(X.shape, seed, ctr + 1) < (1 << 31)).astype(I64) * 2 - 1
    return np.where(hit, flip, X)


# ------------------------------------------------------------------ Ising

def hebb(P):
    C = P.T.astype(I64) @ P.astype(I64)
    np.fill_diagonal(C, 0)
    return C


def clip(C, th):
    return (C > th).astype(I64) - (C < -th).astype(I64)


def energy(W, b, d, X):
    return -((X * (X @ W)).sum(1) // 2) - X @ b + d * (X * X).sum(1)


def settle(W, b, d, X, free, max_sweeps):
    X = X.copy()
    s = 0
    while s < max_sweeps:
        s += 1
        moved = 0
        for i in range(X.shape[1]):
            if free[i]:
                nc = descend(X[:, i], X @ W[i] + b[i], d)
                moved += int((nc != X[:, i]).sum())
                X[:, i] = nc
        if moved == 0:
            break
    return X, s


def gibbs(W, b, d, X, free, beta, sweeps, seed, ctr):
    X = X.copy()
    for _ in range(sweeps):
        for i in range(X.shape[1]):
            if free[i]:
                X[:, i] = sample((X @ W[i] + b[i])[:, None], d, beta, seed, ctr)[:, 0]
                ctr += 1
    return X, ctr


# ------------------------------------------------------------------ Chain

def order(L):
    return list(range(1, L, 2)) + list(range(0, L, 2))


def chain_fields(Ws, bs, xs, l):
    h = np.zeros_like(xs[l]) + bs[l]
    if l > 0:
        h = h + xs[l - 1] @ Ws[l - 1].T
    if l + 1 < len(xs):
        h = h + xs[l + 1] @ Ws[l]
    return h


def _dl(d, l):
    """Layer l's crystal fields: d is one int for every unit, or a list of per-layer (n_l) arrays."""
    return d[l] if isinstance(d, list) else d


def chain_energy(Ws, bs, d, xs):
    e = np.zeros(xs[0].shape[0], I64)
    for l, x in enumerate(xs):
        e += (_dl(d, l) * x * x).sum(1) - x @ bs[l]
        if l + 1 < len(xs):
            e -= (xs[l + 1] * (x @ Ws[l].T)).sum(1)
    return e


def chain_settle(Ws, bs, d, xs, clamp, ext, max_sweeps):
    xs = [x.copy() for x in xs]
    s = 0
    while s < max_sweeps:
        s += 1
        moved = 0
        for l in order(len(xs)):
            if not clamp[l]:
                h = chain_fields(Ws, bs, xs, l)
                if l == len(xs) - 1:
                    h = h + ext
                nx = descend(xs[l], h, _dl(d, l))
                moved += int((nx != xs[l]).sum())
                xs[l] = nx
        if moved == 0:
            break
    return xs, s


def chain_gibbs(Ws, bs, d, xs, clamp, ext, beta, seed, ctr):
    xs = [x.copy() for x in xs]
    for l in order(len(xs)):
        if not clamp[l]:
            h = chain_fields(Ws, bs, xs, l)
            if l == len(xs) - 1:
                h = h + ext
            xs[l] = sample(h, _dl(d, l), beta, seed, ctr)
            ctr += 1
    return xs, ctr


def chain_grads(free, nudged):
    return [free[l + 1].T @ free[l] - nudged[l + 1].T @ nudged[l] for l in range(len(free) - 1)]
