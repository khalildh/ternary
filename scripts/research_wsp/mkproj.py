"""Choose the columns to project a direction out of (for edits.py proj:FILE).

    uv run python scripts/research_wsp/mkproj.py --site 5.resid --cols 4.C:64,5.C:64,3.o:h2 --out runs/wsp/res/p1.npz

u: the direction.py mean difference at the residual site. Columns: M.C:K the K columns of layer M's cube (each pair's
write into the residual) with the largest |u . w_k| in real units (e_r W8[r, k]); M.C:all every column; M.o:hH the 96
columns of head H in o (the head's whole write).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(wsp.ROOT / "runs" / "wsp" / "res" / "dir.npz"))
    ap.add_argument("--site", default="5.resid")
    ap.add_argument("--cols", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(a.dir)
    d = z["dir_" + a.site] if "dir_" + a.site in z else z[a.site]
    u = d / np.linalg.norm(d)
    cols = {}
    for s in a.cols.split(","):
        n, k = s.split(":")
        if k.startswith("h"):
            h = int(k[1:])
            cols[n] = list(range(h * 96, (h + 1) * 96)) + cols.get(n, [])
            continue
        P = np.load(wsp.CK / f"{n}.npy").astype(np.float64)
        e = np.load(wsp.CK / f"{n}.e.npy").astype(np.float64)
        Wr = ((P + 128) // 256) * e[:, None]
        s_ = np.abs(u @ Wr)
        idx = np.arange(P.shape[1]) if k == "all" else np.argsort(-s_)[:int(k)]
        frac = (s_[idx] ** 2).sum() / (s_ ** 2).sum()
        print(n, len(idx), f"share of |u . w|^2 in these columns {frac:.3f}")
        cols[n] = sorted(int(i) for i in idx)
    np.savez(a.out, u=u, cols=np.array(cols, dtype=object))


if __name__ == "__main__":
    main()
