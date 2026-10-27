"""The float reference of one integer-hybrid block for encrypted inference (docs/fhe_block.md).

The real-valued block that the integer one (tern/intref_hybrid.py Trainer.forward) approximates, with every int8
rounding dropped, in the form the encrypted circuit computes (fhe/ckks_block.py):

    h  = x / rms(x)                         (rms over D0, eps 1e-5; the gain ga folded into Wqkv's columns)
    q, k, v = Wqkv h                        (RoPE folded into the q and k rows: the position is public)
    K / V   = raw (kvq=0) or quantized per head vector as the model trained them (kvq=KVQ)
    o  = softmax(q k^T / sqrt(dh)) V        (per head, over the cached positions and this one)
    xm = x + Wo o
    p  = Wxy (gm . xm)                      (the mlp RMSNorm drops out: the codes normalize each half)
    y  = sqrt(D0) C (p_x / |p_x|  (x)  p_y / |p_y|)       (|p| with the codes' eps 1e-6)
    x' = xm + y

check() compares it with the integer forward on a real window; block() is what the encrypted step reproduces.
"""

import math

import numpy as np

from tern import intref_hybrid as H
from tern import intref_hybrid_decode as HD


def load(step_dir):
    cfg, par = HD.load_params(step_dir)
    return cfg, par


def mats(cfg, par, l):
    """Block l's real matrices and gains (float64)."""
    D = cfg.D
    g = lambda n: par[f"{l}.{n}"] / 65536.0       # noqa: E731
    return dict(qkv=H.real_mat(par, f"{l}.qkv"), o=H.real_mat(par, f"{l}.o"), xy=H.real_mat(par, f"{l}.xy"),
                C=H.real_mat(par, f"{l}.C"), ga=g("ga"), gm=g("gm"), D=D, D0=cfg.D0, H=cfg.H, F=cfg.F,
                KVQ=cfg.KVQ)


def rope_mat(cfg, pos):
    """(D, D) real RoPE at position pos (the halves of every head, H.rope's Q14 table as reals)."""
    D, DH = cfg.D, cfg.DH
    hd = DH // 2
    tb = H.rope_table(pos + 1, DH)[pos] / 16384.0
    R = np.zeros((D, D))
    for h in range(cfg.H):
        b = h * DH
        for j in range(hd):
            c, s = tb[j]
            R[b + j, b + j], R[b + j, b + hd + j] = c, -s
            R[b + hd + j, b + j], R[b + hd + j, b + hd + j] = s, c
    return R


def kv_levels(z, H_, L):
    """z (T, D) quantized per head vector as the model does (real-valued: no rounding of the scale)."""
    T, D = z.shape
    v = z.reshape(T, H_, D // H_)
    if L == 1:
        S1 = np.abs(v).sum(-1, keepdims=True)
        return (np.sign(v) * (2 * v.shape[-1] * np.abs(v) > S1) * S1 / v.shape[-1]).reshape(T, D)
    M = np.abs(v).max(-1, keepdims=True)
    n = np.floor((2 * L * np.abs(v) + M) / np.maximum(2 * M, 1e-30))
    return (np.sign(v) * n * M / L).reshape(T, D)


def qkv_rows(cfg, W, x, pos):
    """q, k, v (real) of the residual rows x (T, D) at positions pos (T)."""
    D = cfg.D
    h = x / np.sqrt((x * x).sum(-1, keepdims=True) / W["D0"] + 1e-5) * W["ga"]
    a = h @ W["qkv"].T
    q, k, v = a[:, :D].copy(), a[:, D:2 * D].copy(), a[:, 2 * D:].copy()
    for i, p in enumerate(pos):
        R = rope_mat(cfg, p)
        q[i], k[i] = R @ q[i], R @ k[i]
    return q, k, v


def block(cfg, W, x, kvq=0):
    """The block on the rows x (T, D) (real units), causal: x' (T, D)."""
    T, D = x.shape
    q, k, v = qkv_rows(cfg, W, x, range(T))
    if kvq:
        k, v = kv_levels(k, cfg.H, kvq), kv_levels(v, cfg.H, kvq)
    dh = cfg.DH
    o = np.zeros((T, D))
    for h in range(cfg.H):
        s = slice(h * dh, (h + 1) * dh)
        S = q[:, s] @ k[:, s].T / math.sqrt(dh)
        S = np.where(np.tril(np.ones((T, T), bool)), S, -np.inf)
        P = np.exp(S - S.max(-1, keepdims=True))
        P /= P.sum(-1, keepdims=True)
        o[:, s] = P @ v[:, s]
    xm = x + o @ W["o"].T
    p = (W["gm"] * xm) @ W["xy"].T
    F = cfg.F
    cx = p[:, :F] / np.sqrt((p[:, :F] ** 2).sum(-1, keepdims=True) + 1e-6)
    cy = p[:, F:] / np.sqrt((p[:, F:] ** 2).sum(-1, keepdims=True) + 1e-6)
    xy = (cx[:, :, None] * cy[:, None, :]).reshape(T, F * F)
    return xm + math.sqrt(W["D0"]) * xy @ W["C"].T


def integer_block0(cfg, par, tok):
    """The integer forward's residual before and after block 0 (real units) on the window tok."""
    c = H.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, len(tok), cfg.CQ, D0=cfg.D0)
    f = H.Trainer(c, par).forward(np.asarray(tok, np.int64), np.zeros(len(tok), np.int64))
    return f["layers"][0]["x"] / 65536.0, f["layers"][1]["x"] / 65536.0


def check(step_dir, tok):
    cfg, par = load(step_dir)
    x0, x1 = integer_block0(cfg, par, tok)
    W = mats(cfg, par, 0)
    dq = block(cfg, W, x0, kvq=cfg.KVQ)
    dr = block(cfg, W, x0, kvq=0)
    rel = lambda a: np.linalg.norm(a - x1, axis=-1) / np.linalg.norm(x1 - x0, axis=-1)   # noqa: E731
    return dict(x0=x0, x1=x1, quant=dq, raw=dr, rel_quant=rel(dq), rel_raw=rel(dr))


if __name__ == "__main__":
    import sys
    tok = np.fromfile(sys.argv[2] if len(sys.argv) > 2 else "data/valid.bin", np.uint16)[:8].astype(np.int64)
    r = check(sys.argv[1], tok)
    print("tokens", tok.tolist())
    print("block update |x1 - x0| per row:", np.round(np.linalg.norm(r["x1"] - r["x0"], axis=-1), 3).tolist())
    print("float (quantized K / V) vs integer, relative to the update:", np.round(r["rel_quant"], 4).tolist())
    print("float (raw K / V) vs integer, relative to the update:      ", np.round(r["rel_raw"], 4).tolist())
