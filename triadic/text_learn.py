"""Word codes learned from the prediction error, in Overmann's online trit predictor (triadic/README.md section 63).

The triadic FFN of the hybrid model (docs/bilinear.md) is a triadic memory whose two codes are learned projections:
it generalizes because training places similar contexts on similar codes. Section 50's predictor has the same cube
(the two context words' codes block-joined into pair rows, trit cells with 2-trit accumulators written with the
prediction error, soft decode) but fixed random codes, so it only memorizes. Here each word has a real score vector
U_w (n); its code is the top-p entries with their signs (ternary), the same code in both context blocks. After every
prediction the cross-entropy of the soft-decode scores (softmax over tau times the read's per-row mean against the
target codes, which stay fixed) is pushed back to the two context words' U: through a reverse read of the cube (the
cells every candidate position would pair with the active ones), straight through the top-p and the signs. The cube
itself is still written by the trit rule, online. lr 0: the random-code memory of section 50.

Online, the stream of triadic/text_trit.py: the first 120k Wikipedia tokens, the held-out Wikipedia text (validation
half, test half), the news; top-1 on known targets, split by whether the two-word context occurred before.

    uv run python -m triadic.text_learn --text runs/text [--lr 0,0.03,0.1] [--tau 30]
"""

import argparse
import time
from pathlib import Path

import numpy as np

from triadic.creating_text import Mem
from triadic.text_chain import ids, tokens, vocab


def run(seq, part, V, n, p, lr, tau, seed, eta=0.5, freeze=False):
    g = np.random.default_rng(seed)
    U = g.normal(0, 1, (V, n)).astype(np.float32)
    tgt = np.zeros((V, n), np.float32)
    for v in range(V):
        tgt[v, g.choice(n, p, replace=False)] = g.choice([-1, 1], p)
    Mem.soft = True
    N2 = 2 * n
    mem = Mem(N2 * (N2 - 1) // 2, n, p, tgt, np.random.default_rng(1000 + seed))
    cand = np.arange(N2)
    hit, new = np.zeros(len(seq), bool), np.zeros(len(seq), bool)
    seen = set()
    ntr = int((part == 0).sum())
    # freeze: learn the codes on the training text, then a fresh memory written under the frozen codes (the training
    # text again, then the held-out text online)
    sched = [(t, True) for t in range(2, ntr)] + [(t, False) for t in range(2, len(seq))] if freeze \
        else [(t, True) for t in range(2, len(seq))]
    fresh = freeze
    for t, learn in sched:
        if not learn and fresh:
            mem = Mem(N2 * (N2 - 1) // 2, n, p, tgt, np.random.default_rng(1000 + seed))
            seen.clear()
            fresh = False
        ctx = (int(seq[t - 2]), int(seq[t - 1]))
        P, S = [], []
        for k, w in enumerate(ctx):
            top = np.argsort(-np.abs(U[w]))[:p]
            P.append(top + k * n)
            S.append(np.sign(U[w, top]))
        P, S = np.concatenate(P), np.concatenate(S).astype(np.float32)
        o = np.argsort(P)
        P, S = P[o], S[o]
        i, j = np.triu_indices(len(P), 1)
        rows, w = P[i] + P[j] * (P[j] - 1) // 2, S[i] * S[j]
        pred, est = mem.read(rows, w)
        y = int(seq[t])
        hit[t] = pred == y and y != V - 1
        new[t] = ctx not in seen
        seen.add(ctx)
        if lr > 0 and learn:
            sc = tau * (tgt[:-1] @ est)                                   # soft-decode scores (never UNK)
            pr = np.exp(sc - sc.max())
            pr /= pr.sum()
            d = tgt[:-1].T @ pr - tgt[y] * (y != V - 1)                     # dL/d est (n), up to tau / rows
            d *= tau / len(rows)
            # dL/d code_c for every candidate position c: sum_b s_b C[row(c, b)] . d over the active b != c
            lo, hi = np.minimum(cand[:, None], P[None, :]), np.maximum(cand[:, None], P[None, :])
            same = cand[:, None] == P[None, :]
            R = np.where(same, 0, hi * (hi - 1) // 2 + lo)                  # (2n, 2p); a position with itself: no row
            G = (mem.C[R].astype(np.float32) @ d) * S[None, :]
            G[same] = 0
            gc = G.sum(1)
            for k, wd in enumerate(ctx):
                U[wd] -= lr * gc[k * n:(k + 1) * n]
        mem.write(rows, w, y, est, eta)
    return hit, new


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", default="runs/text")
    ap.add_argument("--vocab", type=int, default=2000)
    ap.add_argument("--train", type=int, default=120000)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--p", type=int, default=10)
    ap.add_argument("--lr", default="0,0.03,0.1")
    ap.add_argument("--tau", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--freeze", action="store_true", help="learn codes on the training text, then freeze them and "
                    "rewrite a fresh memory")
    a = ap.parse_args()
    wiki, news = tokens(Path(a.text) / "wiki.txt"), tokens(Path(a.text) / "news.txt")
    V = a.vocab
    voc = vocab(wiki[: a.train], V)
    xtr, xte, xnw = ids(wiki[: a.train], voc, V), ids(wiki[400000:], voc, V), ids(news, voc, V)
    seq = np.concatenate([xtr, xte, xnw])
    part = np.r_[np.zeros(len(xtr), int), np.ones(len(xte), int), np.full(len(xnw), 2)]
    part[len(xtr) + len(xte) // 2: len(xtr) + len(xte)] = 3
    if a.limit:
        seq, part = seq[: a.limit], part[: a.limit]
    known = seq != V - 1
    for lr in [float(x) for x in a.lr.split(",")]:
        t0 = time.time()
        hit, new = run(seq, part, V, a.n, a.p, lr, a.tau, a.seed, freeze=a.freeze)
        cells = []
        for pt, nm in ((0, "training stream"), (1, "wiki val"), (3, "wiki test"), (2, "news")):
            m = (part == pt) & known
            if m.any():
                cells.append(f"{nm} {hit[m].mean():.3f} / {hit[m & ~new].mean():.3f} / {hit[m & new].mean():.3f}")
        print(f"| lr {lr} tau {a.tau}{' freeze' if a.freeze else ''} | " + " | ".join(cells) + f" | ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
