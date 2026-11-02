"""The "copy the previous reply" direction: a mean difference of residuals between copying and fresh text.

Contrast per conversation (dev split, the base model's own turn-1 reply a1): A = [u1, a1, u2] then the reply a1 again
(a copy of the earlier turn), B = [u1, a', u2] then the same reply a1, where a' is another conversation's turn-1 reply
(so a1 is not a copy). Same tokens at the measured positions (the turn-2 <|assistant|> and the first K reply tokens),
only whether they repeat the earlier turn differs. Per layer: the mean of RMS-normalized residuals A - B; and per
writer (each head's output, each FFN output, at the same positions) the mean of its write A - B projected on the
direction (what writes it).

    uv run python scripts/research_wsp/direction.py [--k 12] [--out runs/wsp/res/dir.npz]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp  # noqa: E402
from ternary.tokens import build_prompt  # noqa: E402


def rmsn(x):
    x = x.astype(np.float64)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-9)


def collect(M, tok, convs, k, others):
    """Per condition: {site: (n, D)} at the measured positions; writers: (n, NL, H + 1, D) raw float."""
    out = {"A": {}, "B": {}}
    W = {"A": [], "B": []}
    for i, c in enumerate(convs):
        a1 = c["replies"][0]
        rep = tok.encode(a1)[:k]
        for cond, prev in (("A", a1), ("B", others[i])):
            msgs = [{"role": "user", "content": c["turns"][0]}, {"role": "assistant", "content": prev},
                    {"role": "user", "content": c["turns"][1]}]
            p = build_prompt(tok, msgs)[0]
            ids = p + rep
            pos = list(range(len(p) - 1, len(ids)))
            rec = M.forward(ids, keep_probs=False)["rec"]
            for l in range(12):
                for s in ("mid", "resid"):
                    out[cond].setdefault(f"{l}.{s}", []).append(rmsn(rec[f"{l}.{s}"][pos]))
            w = np.zeros((len(pos), 12, 9, 768))
            for l in range(12):
                # writers normalized by the RMS of the residual they write into (what the next norm sees)
                r = np.sqrt((rec[f"{l}.resid"][pos].astype(np.float64) ** 2).mean(-1, keepdims=True))
                w[:, l, :8] = rec["headout"][l][pos] / r[:, None]
                w[:, l, 8] = rec[f"{l}.ffn"][pos] / r
            W[cond].append(w)
    for cond in out:
        out[cond] = {s: np.concatenate(v) for s, v in out[cond].items()}
        W[cond] = np.concatenate(W[cond])
    return out, W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--res", default=str(wsp.ROOT / "runs" / "wsp" / "res" / "base_dev.json"))
    ap.add_argument("--out", default=str(wsp.ROOT / "runs" / "wsp" / "res" / "dir.npz"))
    a = ap.parse_args()
    res = json.load(open(a.res))["results"]
    convs = [r for r in res if len(r["turns"]) == 2]
    others = [convs[(i + 7) % len(convs)]["replies"][0] for i in range(len(convs))]
    M = wsp.Model()
    tok = wsp.tokenizer()
    out, W = collect(M, tok, convs, a.k, others)
    dirs, stats = {}, {}
    for s in out["A"]:
        d = out["A"][s].mean(0) - out["B"][s].mean(0)
        dirs[s] = d
        u = d / np.linalg.norm(d)
        pa, pb = out["A"][s] @ u, out["B"][s] @ u
        stats[s] = {"norm": float(np.linalg.norm(d)), "sep": float((pa.mean() - pb.mean()) / (pa.std() + pb.std() + 1e-9) * 2),
                    "acc": float(((pa > (pa.mean() + pb.mean()) / 2).mean() + (pb <= (pa.mean() + pb.mean()) / 2).mean()) / 2)}
        print(s, {k: round(v, 3) for k, v in stats[s].items()})
    dw = W["A"].mean(0) - W["B"].mean(0)              # (NL, 9, D)
    np.savez(a.out, **{f"dir_{s}": v for s, v in dirs.items()}, dw=dw,
             WA=W["A"].mean(0), WB=W["B"].mean(0))
    json.dump(stats, open(a.out.replace(".npz", ".json"), "w"), indent=1)


if __name__ == "__main__":
    main()
