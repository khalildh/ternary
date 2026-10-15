"""Synthetic sparse data with a known dictionary, for checking that the SAEs recover it (tests/test_sae.py)."""

import numpy as np

from .train import Rows


def dictionary(M, d, rng):
    D = rng.normal(size=(M, d))
    return D / np.linalg.norm(D, axis=1, keepdims=True)


def sparse_data(n, d, M, k, signed=False, noise=0.01, seed=0):
    """n rows x = c D + noise: k of the M unit atoms of D per row. signed=False: non-negative coefficients
    (uniform 0.5..1.5); signed: a ternary code (random signs) times one per-row scale (uniform 0.5..2), the data a
    ternary SAE models exactly. Returns (Rows, D)."""
    rng = np.random.default_rng(seed)
    D = dictionary(M, d, rng)
    idx = np.argsort(rng.random((n, M)), axis=1)[:, :k]
    c = np.zeros((n, M))
    if signed:
        v = rng.choice([-1.0, 1.0], (n, k)) * rng.uniform(0.5, 2.0, (n, 1))
    else:
        v = rng.uniform(0.5, 1.5, (n, k))
    np.put_along_axis(c, idx, v, axis=1)
    x = c @ D + noise * rng.normal(size=(n, d))
    return Rows(x.astype(np.float32), tok=idx[:, 0].astype(np.int32)), D


def recovered(D, W_dec, thr=0.9):
    """The fraction of the true atoms (rows of D) with a decoder row of |cosine| > thr."""
    W = np.asarray(W_dec, np.float64)
    W = W / np.linalg.norm(W, axis=1, keepdims=True)
    return float(np.mean(np.abs(D @ W.T).max(axis=1) > thr))
