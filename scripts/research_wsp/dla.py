"""Which int8 output columns help or hurt the next token, by direct logit attribution on the tune set
(docs/weight_space_edit.md "Edits for nats"): forward only, on the exact integer forward (wsp.py).

At each scored position t the two-level head's log p(y_t) moves, for a small change of the final norm's input x, along
r_t = gf * d_t / rms(x_t), d_t = G_g(y) - sum_g p_g G_g + E_y - sum_{v in g(y)} p(v | g(y)) E_v (rows times their
scales). A writer's direct effect is its write into the residual dotted with r_t, summed over t: each FFN pair k of
layer l (its column C[:, k] times the pair's value), each attention head (its slice of o). Negative = on average the
writer pushes the right token down along the direct path (later layers do not see the edit's indirect effects; the
exact eval decides).

    uv run python scripts/research_wsp/dla.py --windows 8 --len 1024 --out runs/wsp/nats/dla.npz

Python, not tern: analysis on the numpy reference forward (wsp.py).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp  # noqa: E402
from tern import intref_hybrid as IH  # noqa: E402
from tern import intref_train as RT  # noqa: E402

NATS = wsp.ROOT / "runs" / "wsp" / "nats"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--len", type=int, default=1024)
    ap.add_argument("--split", default="tune")
    ap.add_argument("--out", default=str(NATS / "dla.npz"))
    a = ap.parse_args()
    M = wsp.Model()
    cfg = M.cfg
    groups = np.asarray(cfg.groups, np.int64)
    NG = int(groups.max()) + 1
    members = [np.flatnonzero(groups == g) for g in range(NG)]
    Gs = M.W["grp"].astype(np.float64) * M.e["grp"][:, None].astype(np.float64)
    Es_e = M.e["E"].astype(np.float64)
    E8 = M.W["E"]
    gf = M.g["gf"].astype(np.float64)
    toks = np.fromfile(NATS / f"{a.split}.bin", np.uint32).astype(np.int64)
    mask = np.fromfile(NATS / f"{a.split}.mask.bin", np.uint8)
    NL, F2 = cfg.NL, cfg.F * cfg.F
    ffn = np.zeros((NL, F2))
    heads = np.zeros((NL, cfg.H))
    ffn_abs = np.zeros((NL, F2))
    stash = []
    pair0 = IH.pair

    def pair(c8, ac, c):
        xy, axy = pair0(c8, ac, c)
        stash.append((xy, axy))
        return xy, axy

    IH.pair = pair
    seg = len(toks) // a.windows
    npos = 0
    for w in range(a.windows):
        ids = toks[w * seg: w * seg + a.len + 1]
        stash.clear()
        rec = M.forward(ids[:-1], keep_probs=False)["rec"]
        x = rec[f"{NL - 1}.resid"]
        fq, fa, rms = RT.inorm(x, M.g["gf"], cfg.D0)
        hd = M.head(fq, fa)
        gl, flat = hd["gl"].astype(np.float64) / 65536, hd["flat"].astype(np.float64) / 65536
        y = ids[1:]
        keep = mask[w * seg + 1: w * seg + a.len + 1] > 0
        pg = np.exp(gl - gl.max(1, keepdims=True))
        pg /= pg.sum(1, keepdims=True)
        d = Gs[groups[y]] - pg @ Gs
        for t in range(len(y)):
            mem = members[groups[y[t]]]
            s = flat[t, mem]
            p = np.exp(s - s.max())
            p /= p.sum()
            Em = E8[mem].astype(np.float64) * Es_e[mem, None]
            d[t] += E8[y[t]] * Es_e[y[t]] - p @ Em
        r = d * gf[None, :] / rms.astype(np.float64)[:, None]
        r[~keep] = 0
        for l in range(NL):
            xy, axy = stash[l]
            a2 = IH.rshr(axy * IH.sqd(cfg.D0), 14).astype(np.float64)
            C8 = M.W[f"{l}.C"].astype(np.float64)
            eC = M.e[f"{l}.C"].astype(np.float64)
            Q = (xy.astype(np.float64) * a2[:, None]).T @ r              # (F2, D)
            ffn[l] += np.einsum("rk,r,kr->k", C8, eC, Q)
            ffn_abs[l] += np.einsum("rk,r,kr->k", np.abs(C8), eC, np.abs(Q))
            heads[l] += np.einsum("thd,td->h", rec["headout"][l].astype(np.float64), r)
        npos += int(keep.sum())
        print(f"window {w}: {keep.sum()} positions", flush=True)
    IH.pair = pair0
    np.savez(a.out, ffn=ffn, ffn_abs=ffn_abs, heads=heads, npos=npos)
    for l in range(NL):
        f = ffn[l]
        neg = np.sort(f)[:64]
        print(f"layer {l}: pairs with negative direct effect {int((f < 0).sum())}/{F2}, "
              f"sum of the 64 worst {neg.sum():.3g} vs total positive {f[f > 0].sum():.3g}; "
              f"heads {np.round(heads[l] / max(1e-30, np.abs(heads[l]).max()), 2).tolist()}")


if __name__ == "__main__":
    main()
