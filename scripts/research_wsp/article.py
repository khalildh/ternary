"""The article's protocol for the repeat direction (docs/weight_space_edit.md "The article's protocol"): Takehi's Qwen
loop repair (github.com/RikiyaT/lm_understand-logs, exp8_math/runs/p10c/explanations.md) on next6-l8.

1. The matched-content direction u0 at a residual site (direction.py: the same reply tokens as a copy of the earlier
   turn vs. not a copy).
2. Protection: u0 made orthogonal to the mean residual of ordinary activity at the site (next-pile valid text, user
   turns, first-turn replies, the <|assistant|> marker), so the edit leaves those states' mean alone. Reports how much
   of u0 survives and how far repeats move along u compared with the spread of u over ordinary text (the article: 6-8x).
3. Natural failures: the base model's own dev transcripts; the projection on u at turn 2's <|assistant|> marker and its
   first K reply tokens, AUC repeat vs. not.
Writes u (D,) to OUT for edits.py's rank1: edit (W' = W - a u u^T W on whole output matrices).

    uv run python scripts/research_wsp/article.py --site 8.mid --out runs/wsp/res/u_8mid.npz

Python, not tern: analysis on the numpy reference forward (wsp.py, lens/patching.py).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsp  # noqa: E402
from ternary.tokens import build_prompt  # noqa: E402

RES = wsp.ROOT / "runs" / "wsp" / "res"


def rmsn(x):
    x = x.astype(np.float64)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-9)


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="8.mid")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--text", type=int, default=3, help="next-pile valid windows for the ordinary-text mean")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    M, tok = wsp.Model(), wsp.tokenizer()
    z = np.load(RES / "dir.npz")
    u0 = z["dir_" + a.site].astype(np.float64)
    u0 /= np.linalg.norm(u0)
    res = json.load(open(RES / "base_dev.json"))["results"]

    # ordinary activity at the site
    text = []
    for f in sorted((RES / "valwin").glob("valid_512_*.npy"))[:a.text]:
        ids = np.load(f)[:384]
        text.append(rmsn(M.forward(ids, keep_probs=False)["rec"][a.site]))
    text = np.concatenate(text)
    user, a1s, marks, nat = [], [], [], []
    for r in res:
        msgs = []
        for u_, rep in zip(r["turns"], r["replies"]):
            msgs += [{"role": "user", "content": u_}, {"role": "assistant", "content": rep}]
        ids = build_prompt(tok, msgs[:3])[0]                       # u1 a1 u2 <|assistant|>
        p1 = build_prompt(tok, msgs[:1])[0]                        # u1 <|assistant|>
        a2 = tok.encode(r["replies"][1])[:a.k]
        x = rmsn(M.forward(list(ids) + a2, keep_probs=False)["rec"][a.site])
        n1 = len(p1)
        e1 = n1 + len(tok.encode(r["replies"][0]))
        user.append(x[1:n1 - 1])
        a1s.append(x[n1:e1])
        marks.append(x[[n1 - 1, len(ids) - 1]])
        nat.append((r["repeat_t2"], x[len(ids) - 1], x[len(ids):]))
    means = {"text": text.mean(0), "user": np.concatenate(user).mean(0), "reply1": np.concatenate(a1s).mean(0),
             "marker": np.concatenate(marks).mean(0)}
    B = []
    for v in means.values():                                      # Gram-Schmidt basis of the protected means
        v = v.copy()
        for b in B:
            v -= b * (b @ v)
        B.append(v / np.linalg.norm(v))
    u = u0.copy()
    for b in B:
        u -= b * (b @ u)
    kept = float(np.linalg.norm(u))
    u /= np.linalg.norm(u)
    print(f"site {a.site}: |u after protection| = {kept:.3f} of u0; cos with each protected mean:",
          {k: round(float(u0 @ v / np.linalg.norm(v)), 3) for k, v in means.items()})

    dA = z["dir_" + a.site]                                       # mean (copy - not copy) at the site
    shift = float(dA @ u)
    spread = float((text @ u).std())
    print(f"repeat shift along u {shift:.3f} vs ordinary-text std {spread:.3f}: ratio {shift / spread:.2f}")

    rep = [n for n in nat if n[0]]
    fresh = [n for n in nat if not n[0]]
    for name, f in (("marker", lambda n: n[1] @ u), ("reply", lambda n: (n[2] @ u).mean() if len(n[2]) else 0.0),
                    ("marker_u0", lambda n: n[1] @ u0), ("reply_u0", lambda n: (n[2] @ u0).mean() if len(n[2]) else 0.0)):
        print(f"natural failures, {name}: AUC repeat vs fresh = {auc([f(n) for n in rep], [f(n) for n in fresh]):.3f}"
              f" ({len(rep)} vs {len(fresh)})")
    np.savez(a.out, u=u, u0=u0, site=a.site, kept=kept, ratio=shift / spread)


if __name__ == "__main__":
    main()
