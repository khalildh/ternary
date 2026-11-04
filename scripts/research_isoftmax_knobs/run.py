"""Learnable knobs of the integer softmax: do they help? A one-layer attention proxy on associative recall, numpy.

The forward runs the integer softmax of tern/intref.py (iexp's range reduction and Horner cubic, the rounded Q_f
division) on Q16 scores; the backward is straight-through (the float softmax Jacobian at the integer p). Variants:

  fixed      scores x 1/sqrt(d), the hybrid's isq                               (the baseline)
  temp       x tau / sqrt(d), tau learned (log-parametrized)
  ssmax      x s log(n) / (sqrt(d) log(n_train)), s learned (Scalable-Softmax, Nakanishi 2025)
  fixedlog   x log(n) / (sqrt(d) log(n_train)), nothing learned (= fixed at n_train; the control for ssmax)
  poly       the four cubic coefficients learned (straight-through on de/dc; iexp with the learned Q30 integers)
  bits=F     the output at F fraction bits (the exact-zero gap is ~(F + 1) ln 2): 8, 11, 15, 20, 24
  bitsauto   F = 15 + ceil(log2(n / n_train)) at inference (the decoders' pbits=auto rule)
  float      trained on the float softmax, then evaluated on the integer one (train soft, run exact)

Task: n (key, value) pairs, keys from KV keys (no repeats in a sequence), values from VV, then a query key; predict
its value. Trained at n = 32, tested at 32, 128, 512. Accuracy over held-out sequences, mean and spread over seeds.

usage: python scripts/research_isoftmax_knobs/run.py [--seeds 5] [--steps 3000] [--variants fixed,temp,...]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tern.intref import EXP_COEFFS, LN2_S  # noqa: E402

Q = 1 << 16
KV, VV, D = 1024, 64, 32
N_TRAIN = 32
C0 = np.array(EXP_COEFFS, np.float64) / 2**30          # the pinned cubic, highest power first


# ------------------------------------------------------------------ the integer softmax, parametrized

def iexp_c(d, c30):
    """iexp of tern/intref.py with Q30 coefficients c30 (4 ints)."""
    z = (-d) // LN2_S
    r = d + z * LN2_S
    y = np.full(d.shape, c30[0], np.int64)
    for c in c30[1:]:
        y = ((y * r + (1 << 15)) >> 16) + c
    y = np.maximum(y, 0)
    zc = np.minimum(z, 40)
    half = np.where(zc > 0, np.left_shift(np.int64(1), np.maximum(zc - 1, 0)), 0)
    return np.where(z > 40, 0, (y + half) >> zc)


def isoftmax_f(sc, c30, f):
    """Float scores (B, n) -> integer probabilities at f fraction bits, returned as floats in [0, 1]."""
    s = np.round(sc * Q).astype(np.int64)
    s = s - s.max(-1, keepdims=True)
    e = iexp_c(s, c30)
    S = e.sum(-1, keepdims=True)
    return (((e << f) + (S >> 1)) // S) / float(1 << f)


def poly_parts(sc, c):
    """Float range-reduced exp with coefficients c: e, de/ds, de/dc (B, n, 4)."""
    d = sc - sc.max(-1, keepdims=True)
    z = np.floor(-d / math.log(2))
    r = d + z * math.log(2)
    pw = 2.0 ** -z
    P = ((c[0] * r + c[1]) * r + c[2]) * r + c[3]
    dP = (3 * c[0] * r + 2 * c[1]) * r + c[2]
    rk = np.stack([r**3, r**2, r, np.ones_like(r)], -1)
    return pw * P, pw * dP, pw[..., None] * rk


# ------------------------------------------------------------------ data, model

def batch(rng, B, n):
    keys = np.argsort(rng.random((B, KV)), axis=1)[:, :n]
    vals = rng.integers(0, VV, (B, n))
    j = rng.integers(0, n, B)
    return keys, vals, keys[np.arange(B), j], vals[np.arange(B), j]


def init(rng):
    g = lambda *s: rng.normal(0, 1, s) / math.sqrt(s[-1])  # noqa: E731
    return {"Ek": rng.normal(0, 1, (KV, D)), "Ev": rng.normal(0, 1, (VV, D)), "Wq": g(D, D), "Wk": g(D, D),
            "Wv": g(D, D), "Wo": g(VV, D), "lt": np.zeros(1), "c": C0.copy()}


def scale(P, v, n):
    base = 1 / math.sqrt(D)
    if v == "temp":
        return base * math.exp(P["lt"][0])
    if v == "ssmax":
        return base * math.exp(P["lt"][0]) * math.log(n) / math.log(N_TRAIN)
    if v == "fixedlog":                    # SSMax's log n with nothing learned: the fixed model, rescaled by length
        return base * math.log(n) / math.log(N_TRAIN)
    return base


def bits_of(v, n):
    if v.startswith("bits="):
        return int(v[5:])
    if v == "bitsauto":
        return min(15 + max(0, math.ceil(math.log2(n / N_TRAIN))), 24)
    return 15


def forward(P, v, keys, vals, qk, n, integer=True):
    xq = P["Ek"][qk]                       # (B, D)
    xk = P["Ek"][keys]                     # (B, n, D)
    q, k = xq @ P["Wq"].T, xk @ P["Wk"].T
    a = scale(P, v, n)
    raw = np.einsum("bd,bnd->bn", q, k)
    sc = raw * a
    c = P["c"] if v == "poly" else C0
    if integer:
        c30 = np.round(c * 2**30).astype(np.int64)
        p = isoftmax_f(sc, c30, bits_of(v, n))
    else:
        e = np.exp(sc - sc.max(-1, keepdims=True))
        p = e / e.sum(-1, keepdims=True)
    xv = P["Ev"][vals]
    vv = xv @ P["Wv"].T                    # (B, n, D)
    o = np.einsum("bn,bnd->bd", p, vv)
    logits = o @ P["Wo"].T
    return dict(xq=xq, xk=xk, q=q, k=k, a=a, raw=raw, sc=sc, c=c, p=p, xv=xv, vv=vv, o=o, logits=logits)


def loss_grad(P, v, keys, vals, qk, qv, n, integer):
    f = forward(P, v, keys, vals, qk, n, integer)
    B = len(qk)
    lg = f["logits"] - f["logits"].max(-1, keepdims=True)
    pr = np.exp(lg)
    pr /= pr.sum(-1, keepdims=True)
    loss = -np.log(pr[np.arange(B), qv] + 1e-12).mean()
    dl = pr.copy()
    dl[np.arange(B), qv] -= 1
    dl /= B
    G = {kk: np.zeros_like(vv) for kk, vv in P.items()}
    G["Wo"] = dl.T @ f["o"]
    do = dl @ P["Wo"]
    p = f["p"]
    dvv = p[:, :, None] * do[:, None, :]
    G["Wv"] = np.einsum("bnd,bne->de", dvv, f["xv"])
    np.add.at(G["Ev"], vals, dvv @ P["Wv"])
    dp = np.einsum("bnd,bd->bn", f["vv"], do)
    if v == "poly":
        e, de_ds, de_dc = poly_parts(f["sc"], f["c"])
        S = e.sum(-1, keepdims=True)
        de = (dp - (p * dp).sum(-1, keepdims=True)) / S        # dL/de_j at p (straight-through)
        dsc = de * de_ds
        G["c"] = np.einsum("bn,bnk->k", de, de_dc)
    else:
        dsc = p * (dp - (p * dp).sum(-1, keepdims=True))
    if v in ("temp", "ssmax"):
        G["lt"][0] = (dsc * f["sc"]).sum()
    draw = dsc * f["a"]
    dq = np.einsum("bn,bnd->bd", draw, f["k"])
    dk = draw[:, :, None] * f["q"][:, None, :]
    G["Wq"] = dq.T @ f["xq"]
    G["Wk"] = np.einsum("bnd,bne->de", dk, f["xk"])
    np.add.at(G["Ek"], qk, dq @ P["Wq"])
    np.add.at(G["Ek"], keys, dk @ P["Wk"])
    return loss, G


def accuracy(P, v, rng, n, N=2000, B=250):
    hit = 0
    for _ in range(N // B):
        keys, vals, qk, qv = batch(rng, B, n)
        f = forward(P, "fixed" if v == "float" else v, keys, vals, qk, n, integer=True)
        hit += int((f["logits"].argmax(-1) == qv).sum())
    return hit / N


def train(v, seed, steps, B=64, lr=3e-3):
    rng = np.random.default_rng(seed)
    P = init(rng)
    m = {k: np.zeros_like(x) for k, x in P.items()}
    s2 = {k: np.zeros_like(x) for k, x in P.items()}
    for t in range(1, steps + 1):
        keys, vals, qk, qv = batch(rng, B, N_TRAIN)
        loss, G = loss_grad(P, v, keys, vals, qk, qv, N_TRAIN, integer=(v != "float"))
        lrt = lr * min(1.0, t / 200) * (0.5 * (1 + math.cos(math.pi * t / steps)) * 0.9 + 0.1)
        for k in P:
            if k == "c" and v != "poly" or k == "lt" and v not in ("temp", "ssmax"):
                continue
            m[k] = 0.9 * m[k] + 0.1 * G[k]
            s2[k] = 0.999 * s2[k] + 0.001 * G[k] ** 2
            mh, sh = m[k] / (1 - 0.9**t), s2[k] / (1 - 0.999**t)
            step = lrt * (0.1 if k == "c" else 1.0) * mh / (np.sqrt(sh) + 1e-8)
            P[k] -= step
    return P, loss


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=0, help="first seed")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--variants", default="fixed,temp,ssmax,poly,bits=8,bits=11,bits=20,bits=24,bitsauto,float")
    ap.add_argument("--lengths", default="32,128,512")
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--keys", type=int, default=1024)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    globals().update(D=a.dim, KV=a.keys)
    lengths = [int(x) for x in a.lengths.split(",")]
    rows = []
    for v in a.variants.split(","):
        for seed in range(a.seed0, a.seed0 + a.seeds):
            t0 = time.time()
            P, loss = train(v, seed, a.steps)
            acc = {n: accuracy(P, v, np.random.default_rng(10_000 + seed), n) for n in lengths}
            extra = {"tau": float(math.exp(P["lt"][0]))} if v in ("temp", "ssmax") else {}
            if v == "poly":
                extra["dc"] = [float(x) for x in P["c"] - C0]
            row = dict(variant=v, seed=seed, loss=float(loss), acc=acc, secs=round(time.time() - t0, 1), **extra)
            rows.append(row)
            print(json.dumps(row), flush=True)
    print()
    print(f"{'variant':10s} " + " ".join(f"{'n=' + str(n):>15s}" for n in lengths))
    for v in a.variants.split(","):
        rs = [r for r in rows if r["variant"] == v]
        cells = []
        for n in lengths:
            x = np.array([r["acc"][n] for r in rs])
            cells.append(f"{x.mean():.3f} ± {x.std():.3f}")
        print(f"{v:10s} " + " ".join(f"{c:>15s}" for c in cells))
    if a.out:
        Path(a.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")


if __name__ == "__main__":
    main()
