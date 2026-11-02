"""Read copying from the weights: each head's OV circuit on token embeddings (docs/weight_space_edit.md).

M_h = E_S diag(g_f) W_O,h W_V,h diag(g_a) E_S^T over a sample S of tokens (real units: int8 rows times their scales;
the embeddings RMS-normalized as the layer norms would): row t is what head h writes to the logits of the tokens in S
when it attends to a key that is token t (the direct path, intermediate layers skipped). Copy score: the share of t
whose own logit is the row's largest; also the mean rank of t (0 = top) and the diagonal's z-score.

    uv run python scripts/research_wsp/ovcopy.py [--n 2000]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp  # noqa: E402


def real(M, n):
    W = M.W[n].astype(np.float64)
    return W * M.e[n].astype(np.float64)[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    M = wsp.Model()
    S = np.arange(300, 300 + a.n)
    E = M.W["E"][S].astype(np.float64)
    En = E / np.sqrt((E * E).mean(1, keepdims=True))
    gf = M.g["gf"].astype(np.float64)
    out = {}
    for l in range(12):
        ga = M.g[f"{l}.ga"].astype(np.float64)
        Wqkv = real(M, f"{l}.qkv")
        Wo = real(M, f"{l}.o")
        row = []
        for h in range(8):
            Wv = Wqkv[2 * 768 + h * 96: 2 * 768 + (h + 1) * 96]          # (96, D)
            Woh = Wo[:, h * 96:(h + 1) * 96]                              # (D, 96)
            X = (En * ga) @ Wv.T @ Woh.T                                  # (n, D) the head's write per key token
            L = X @ (E * gf).T                                            # (n, n) logits of S
            diag = np.diag(L)
            top = (L.argmax(1) == np.arange(len(S))).mean()
            rank = ((L > diag[:, None]).sum(1)).mean()
            z = ((diag - L.mean(1)) / (L.std(1) + 1e-9)).mean()
            row.append({"top1": round(float(top), 3), "rank": round(float(rank), 1), "z": round(float(z), 2)})
        out[l] = row
        print(l, " ".join(f"h{h}:{r['top1']:.2f}/{r['z']:+.1f}" for h, r in enumerate(row)), flush=True)
    json.dump(out, open(wsp.ROOT / "runs" / "wsp" / "res" / "ovcopy.json", "w"))


if __name__ == "__main__":
    main()
