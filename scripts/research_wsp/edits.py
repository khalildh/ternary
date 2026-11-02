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
