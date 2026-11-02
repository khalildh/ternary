"""Integer weight edits of an integer hybrid checkpoint, written as a decodable checkpoint (docs/weight_space_edit.md).

Edit specs (comma-separated):
    oh:L.H*A        scale head H of layer L's output: o's input columns H DH .. (H + 1) DH of the int16 master by A
                    (round half away from zero), i.e. the head's OV circuit (its value -> residual map) times A
    proj:FILE       project the unit directions of FILE (a .npz written by direction.py: key "u" (D,) float, "cols"
                    {name: column indices}) out of those columns' residual writes: w_k -= u (u . w_k) per column k of
                    the named matrix (rows = residual dims, each row's scale e_r taken into account, the result
                    re-rounded to the int16 master in the row's own units)

    uv run python scripts/research_wsp/edits.py --spec "oh:9.4*0.5,oh:9.5*0.5" --out runs/wsp/ckpt/NAME

Prints the number of int16 entries changed. Python: numpy array edits of .npy files (glue around the analysis).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp  # noqa: E402

DH = 96
SEG = str(wsp.ROOT / "runs" / "wsp" / "res" / "seg_{l}.npz")      # segment.py --hq: the role direction per layer


def rnd(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def load(name, base=wsp.CK, cache={}):
    if name not in cache:
        cache[name] = np.load(Path(base) / f"{name}.npy").astype(np.int64)
    return cache[name].copy()


def apply(spec, base=wsp.CK, ov=None):
    ov = {} if ov is None else ov
    for s in [x for x in spec.split(",") if x]:
        kind, arg = s.split(":", 1)
        if kind == "oh":
            lh, a = arg.split("*")
            l, h = (int(v) for v in lh.split("."))
            n = f"{l}.o"
            P = ov.get(n, load(n, base))
            P[:, h * DH:(h + 1) * DH] = rnd(P[:, h * DH:(h + 1) * DH] * float(a))
            ov[n] = P
        elif kind == "proj":
            z = np.load(arg, allow_pickle=True)
            u = z["u"].astype(np.float64)
            u /= np.linalg.norm(u)
            cols = z["cols"].item()
            for n, idx in cols.items():
                P = ov.get(n, load(n, base))
                e = load(n + ".e", base).astype(np.float64)
                Wr = P[:, idx].astype(np.float64) * e[:, None]          # real units (up to one global scale)
                Wr -= np.outer(u, u @ Wr)
                P[:, idx] = np.clip(rnd(Wr / e[:, None]), -32768, 32767)
                ov[n] = P
        elif kind == "rank1":
            # rank1:FILE*A@L0-L1  the article's edit: W' = W - A u (u^T W) on every column of the attention output o
            # and the FFN cube C (the matrices writing the residual) of layers L0 .. L1, u from article.py's FILE
            f, rest = arg.split("*")
            al, lr = rest.split("@")
            l0, l1 = (int(v) for v in lr.split("-"))
            u = np.load(f)["u"].astype(np.float64)
            u /= np.linalg.norm(u)
            for l in range(l0, l1 + 1):
                for n in (f"{l}.o", f"{l}.C"):
                    P = ov.get(n, load(n, base))
                    e = load(n + ".e", base).astype(np.float64)
                    Wr = P.astype(np.float64) * e[:, None]
                    Wr -= float(al) * np.outer(u, u @ Wr)
                    P = np.clip(rnd(Wr / e[:, None]), -32768, 32767).astype(np.int64)
                    ov[n] = P
        elif kind == "seg":
            # seg:L.H:CQ:CK[:F[:DIM]]  a role gate on head H's keys: the query and key rows of dimension DIM (default 47,
            # the slowest RoPE pair, nearly unrotated over a conversation) replaced: q_DIM reads the near-constant
            # input coordinate CONST (CQ in int8 units), k_DIM = -CK times the "assistant reply" score of the key's
            # input (segment.py's mean difference in the layer's normed input, centered on the user tokens' mean):
            # keys in assistant replies score lower, user-message keys stay
            parts = arg.split(":")
            l, h = (int(v) for v in parts[0].split("."))
            cq, ck = float(parts[1]), float(parts[2])
            f = float(parts[3]) if len(parts) > 3 else 0.0          # the centre: mu_u + f (mu_a - mu_u)
            dim = int(parts[4]) if len(parts) > 4 else 47
            z = np.load(SEG.format(l=l))
            r, mu_u, cmean, const = z["d"], float(z["mu_u"]), float(z["cmean"]), int(z["const"])
            rh = r / np.linalg.norm(r)
            n = f"{l}.qkv"
            P = ov.get(n, load(n, base))
            qrow, krow = h * DH + dim, 768 + h * DH + dim
            wq = np.zeros(P.shape[1])
            wq[const] = cq
            wk = -ck * rh * 127 / np.abs(rh).max()
            wk[const] += ck * 127 / np.abs(rh).max() * (mu_u + f * (float(z["mu_a"]) - mu_u)) / cmean   # k ~ 0 at the centre
            wk = np.clip(wk, -127, 127)
            P[qrow] = rnd(wq) * 256
            P[krow] = rnd(wk) * 256
            ov[n] = P
        else:
            raise ValueError(s)
    return ov


def changed(ov, base=wsp.CK):
    """int16 entries changed and int8 forward weights (rshr(P, 8)) changed."""
    n16 = n8 = 0
    for n, P in ov.items():
        P0 = load(n, base)
        n16 += int((P != P0).sum())
        n8 += int((((P + 128) >> 8) != ((P0 + 128) >> 8)).sum())
    return n16, n8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ov = apply(a.spec)
    n16, n8 = changed(ov)
    step = wsp.save_ckpt(a.out, ov)
    print(f"{step}: {n16} int16 entries changed, {n8} int8 forward weights changed")


if __name__ == "__main__":
    main()
