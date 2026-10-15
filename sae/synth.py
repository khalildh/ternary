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


def planted_polarity(n=24000, d=48, n_src=12, n_coh=30, n_unrel=30, doc_len=200, rate=0.01, seed=0):
    """Rows with planted ternary latents for the sign-coherence metric (sae/interp.py coherence; tests/test_sae.py).
    Each document (doc_len rows) has a source; a row is its source's topic vector plus its token's vector plus noise,
    plus the decoder directions of its active latents. Latents 0..n_coh-1 are **coherent bipolar**: both polarities
    fire (each on `rate` of the rows) in documents of the same source; the next n_unrel are **two unrelated
    features**: + in one source, - in another; then 4 one-sided topic latents per source (30% of its rows) and 8
    background latents (5% of all rows). Returns (EvalSet, Codes, params, Config, truth: 1 coherent / 0 unrelated per
    planted bipolar latent)."""
    from . import interp as IP
    from . import model as SM
    rng = np.random.default_rng(seed)
    doc = np.arange(n) // doc_len
    src_of_doc = rng.integers(0, n_src, doc.max() + 1)
    src = src_of_doc[doc]
    tok = src * 100 + rng.integers(0, 100, n)
    m = n_coh + n_unrel + 4 * n_src + 8
    D = dictionary(m, d, rng)
    T = rng.normal(size=(n_src, d))
    Etok = rng.normal(size=(100 * n_src, d)) * 0.5
    R, L, V = [], [], []

    def fire(lat, rows, val):
        R.append(rows)
        L.append(np.full(len(rows), lat))
        V.append(np.full(len(rows), val, np.float32))

    for j in range(n_coh + n_unrel):
        s1 = int(rng.integers(0, n_src))
        s2 = s1 if j < n_coh else (s1 + int(rng.integers(1, n_src))) % n_src
        rows1 = np.nonzero(src == s1)[0]
        rows2 = np.setdiff1d(np.nonzero(src == s2)[0], rows1) if s2 != s1 else rows1
        both = rng.permutation(rows1)[:2 * int(rate * n)] if s1 == s2 else None
        a = both[:len(both) // 2] if s1 == s2 else rng.choice(rows1, int(rate * n), replace=False)
        b = both[len(both) // 2:] if s1 == s2 else rng.choice(rows2, int(rate * n), replace=False)
        fire(j, a, 1.0)
        fire(j, b, -1.0)
    for s in range(n_src):
        rows = np.nonzero(src == s)[0]
        for t in range(4):
            fire(n_coh + n_unrel + 4 * s + t, rng.choice(rows, int(0.3 * len(rows)), replace=False), 1.0)
    for t in range(8):
        fire(m - 8 + t, rng.choice(n, int(0.05 * n), replace=False), 1.0)
    r, lat, v = np.concatenate(R), np.concatenate(L), np.concatenate(V)
    x = T[src] + Etok[tok] + 0.3 * rng.normal(size=(n, d))
    np.add.at(x, r, v[:, None] * D[lat])
    split = (doc % 4) == 3
    es = IP.EvalSet.from_arrays(x, tok, src, doc, np.arange(n) % doc_len, split, [f"s{i}" for i in range(n_src)])
    codes = IP.Codes.from_coo(r, lat, v, n, m)
    cfg = SM.Config(d=d, m=m, k=4, kind="trit")
    p = {"W_dec": D.astype(np.float32), "W_enc": D.T.astype(np.float32).copy()}
    truth = np.r_[np.ones(n_coh, bool), np.zeros(n_unrel, bool)]
    return es, codes, p, cfg, truth


def planted_bilinear(n_rows, d, n, k, code="binary", noise=0.01, seed=0):
    """Rows (h, y) of a planted sparse bilinear map, the form of a sparse triadic FFN (sae/transcoder.py kind sparse,
    r = 0): per row two codes x, y with k of n entries each ({0, 1}, or for code="trit" random signs), the input h =
    x A + y B + noise (A, B: n unit atoms each, so a linear encoder can read the codes back) and the target
    y_out = sum over the k^2 active pairs of x_a y_b C[a, b] (C (n, n, d) Gaussian / k). Returns (transcoder.Pairs,
    truth dict A, B, C, ix, iy)."""
    from .transcoder import Pairs
    rng = np.random.default_rng(seed + 1000)
    A, B = dictionary(n, d, rng), dictionary(n, d, rng)
    C = rng.normal(size=(n, n, d)) / k
    ix = np.argsort(rng.random((n_rows, n)), axis=1)[:, :k]
    iy = np.argsort(rng.random((n_rows, n)), axis=1)[:, :k]
    vx = rng.choice([-1.0, 1.0], ix.shape) if code == "trit" else np.ones(ix.shape)
    vy = rng.choice([-1.0, 1.0], iy.shape) if code == "trit" else np.ones(iy.shape)
    h = (vx[..., None] * A[ix]).sum(1) + (vy[..., None] * B[iy]).sum(1) + noise * rng.normal(size=(n_rows, d))
    y = (C[ix[:, :, None], iy[:, None, :]] * (vx[:, :, None] * vy[:, None, :])[..., None]).sum(axis=(1, 2))
    y = y + noise * rng.normal(size=y.shape)
    return Pairs(h.astype(np.float32), y.astype(np.float32)), dict(A=A, B=B, C=C, ix=ix, iy=iy)
