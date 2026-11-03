"""Real operands of next6-l8's integer products (the reference decoder on validation text), and how often each
split scheme's ANE pieces would come out exact: a piece is exact iff its integer output fits the ANE's fp16 output,
|y| <= 2047 (docs/ane.md "Arithmetic": the int8 path accumulates exactly, the output rounds to fp16).

  uv run python scripts/research/ane/acts.py [CKPT] [TOKENS]
"""
import sys
import numpy as np

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])
from tern import intref_hybrid as H
from tern import intref_hybrid_decode as HD
from ternary import corpus

CK = sys.argv[1] if len(sys.argv) > 1 else "/Volumes/PRO-G40/Code/ternary/runs/next6-l8/step_03973"
NT = int(sys.argv[2]) if len(sys.argv) > 2 else 256
LIM = 2047


def digits(v, base, n):
    """n digits of v (int64), least significant first: n - 1 balanced base-`base` digits (-base/2 .. base/2 - 1) and
    the rest on top (|v| <= 127, base 16: the top digit is -8 .. 8; |v| <= 2025, base 64, n 2: -32 .. 32)."""
    out, v = [], np.asarray(v, np.int64)
    for _ in range(n - 1):
        lo = (v + base // 2) % base - base // 2
        out.append(lo)
        v = (v - lo) // base
    return out + [v]


def schemes(X, W, name, xbase, wbase):
    """Fraction of exact piece outputs for X (M, K) @ W^T (K from W (N, K)) under splits of X and / or W."""
    rows = []
    xs = {"x whole": [X], f"x base {xbase}": digits(X, xbase, 2)}
    ws = {"W whole": [W], f"W base {wbase}": digits(W, wbase, 2)}
    if xbase == 64:
        xs["x base 8"] = digits(X, 8, 4)
        ws["W base 8"] = digits(W, 8, 3)
    for xn, xd in xs.items():
        for wn, wd in ws.items():
            ok = n = 0
            worst = 0
            for a in xd:
                for b in wd:
                    y = a @ b.T
                    ok += int((np.abs(y) <= LIM).sum())
                    n += y.size
                    worst = max(worst, int(np.abs(y).max()))
            # elements of the full product with every piece exact (no fallback needed)
            allok = np.ones((X.shape[0], W.shape[0]), bool)
            for a in xd:
                for b in wd:
                    allok &= np.abs(a @ b.T) <= LIM
            bound = max(int(np.abs(a).max()) for a in xd) * max(int(np.abs(b).max()) for b in wd) * X.shape[1]
            rows.append((name, xn, wn, len(xd) * len(wd), ok / n, allok.mean(), worst, bound))
    return rows


def main():
    cfg, par = HD.load_params(CK)
    toks = corpus.read_tokens("/Volumes/PRO-G40/Code/ternary/data/next-pile-val32k/valid.bin")[1000:1000 + NT]
    toks = np.asarray(toks, np.int64)
    rec = []
    lin0, cube0 = H.lin, H.cube

    def lin(q8, a, W8, e, s2, lim, res=None):
        rec.append(("lin", np.asarray(q8, np.int64), np.asarray(W8, np.int64)))
        return lin0(q8, a, W8, e, s2, lim, res)

    def cube(xy, axy, C8, eC, xm, cfg_, thr=None):
        rec.append(("cube", np.asarray(xy, np.int64), np.asarray(C8, np.int64)))
        return cube0(xy, axy, C8, eC, xm, cfg_, thr)

    H.lin, H.cube = lin, cube
    dec = HD.Decoder(cfg, par, tmax=NT + 8, qlevels=cfg.qlevels, window=cfg.window)
    dec.prefill(toks[:, None], chunk=NT)
    H.lin, H.cube = lin0, cube0
    names = {2304: "qkv", 768: "o", 160: "xy"}
    out = []
    for i, (kind, X, W) in enumerate(rec):
        if X.shape[0] < NT:
            continue                    # the head (last row only)
        l = sum(1 for k, _, _ in rec[:i] if k == "cube")
        name = f"L{l} " + ("cube" if kind == "cube" else names.get(W.shape[0], str(W.shape)))
        if l not in (0, 5, 11):
            continue
        print(f"{name}: X {X.shape} |x| max {np.abs(X).max()} mean {np.abs(X).mean():.1f}; "
              f"W {W.shape} |w| max {np.abs(W).max()} mean {np.abs(W).mean():.1f}; "
              f"|y| max {np.abs(X @ W.T).max()} mean {np.abs(X @ W.T).mean():.0f}", flush=True)
        out += schemes(X, W, name, 64 if kind == "cube" else 16, 16)
    print("\n| product | x | W | pieces | pieces exact | elements all-exact | max piece |y| | worst-case bound |")
    print("|---|---|---|---:|---:|---:|---:|---:|")
    for r in out:
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:.4f} | {r[5]:.4f} | {r[6]} | {r[7]} |")


if __name__ == "__main__":
    main()
