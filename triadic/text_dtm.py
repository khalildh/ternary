"""Overmann's Deep Temporal Memory with ternary memories, and two of them as a product of experts (README section 63).

His deep temporal memory (deeptemporalmemory.c; triadic/deep_temporal.py ports it with binary SDRs and counter
cells) collapses on text: 0.009 top-1 on held-out Wikipedia, where frequent contexts' cells fill up. Here its parts
are ternary:

    chunks     his chain of bigram encoders gives a new random code to each new pair at each level, so level k codes the
               last k + 1 words; with exact lookup (no crosstalk) that is a code per n-gram: here a random signed
               ternary code (p of n positions) per n-gram, t1 (2 words) ... t7 (8 words)
    predictor  section 50's trit memory (trit cells with 2-trit accumulators written with the prediction error, eta
               0.5, soft decode against the lexicon), addressed as his predictor: rows x_i * n + y_j over the bits of
               x = t1 | t4 and y = t2 | t7 (bundles: signed sums, sign), weights the products of the bits' signs
    shortcut   (`dtm+w`) the current word's own code added to x and y, the book's readout shortcut: the last word
               alone is evidence too

The dual arrangement of the digit generator (section 60: a specific memory multiplied with a general one, `lam`):
the deep memory (specific: long contexts, mostly unseen) and section 50's two-word predictor (general: always has
evidence), combined as argmax_w s_deep(w) + lam s_short(w), s the soft-decode score (the read's mean per row against
the word's code): a log-linear product of experts. lam chosen on the first half of the held-out Wikipedia text.

Online, every token predicted then learned; the stream as triadic/text_trit.py (the first 120k Wikipedia tokens, the
held-out Wikipedia text from token 400k, the news), top-1 on known targets, split by whether the two-word context
occurred before.

    uv run python -m triadic.text_dtm --text runs/text [--vocab 2000] [--n 300] [--p 10]
"""

import argparse
import time
from pathlib import Path

import numpy as np

from triadic.creating_text import Mem
from triadic.text_chain import ids, tokens, vocab
from triadic.text_trit import counts

LAMS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)


def counts_long(seq, V, K=8):
    """online counts over the longest context (up to K words) seen before, its most frequent successor"""
    from collections import Counter, defaultdict
    succ = [defaultdict(Counter) for _ in range(K + 1)]
    hit = np.zeros(len(seq), bool)
    for t in range(1, len(seq)):
        for k in range(K, 0, -1):
            c = succ[k].get(tuple(seq[max(t - k, 0): t].tolist())) if t - k >= 0 else None
            if c:
                mc = [w for w, _ in c.most_common(2) if w != V - 1]
                if mc:
                    hit[t] = mc[0] == seq[t]
                    break
        for k in range(1, K + 1):
            if t - k >= 0:
                succ[k][tuple(seq[t - k: t].tolist())][int(seq[t])] += 1
    return hit


class Chunks:
    """a random signed code per n-gram, made on first sight"""
    def __init__(self, n, p, seed):
        self.n, self.p, self.g = n, p, np.random.default_rng(seed)
        self.table = {}

    def __call__(self, key):
        c = self.table.get(key)
        if c is None:
            v = np.zeros(self.n, np.int8)
            v[self.g.choice(self.n, self.p, replace=False)] = self.g.choice([-1, 1], self.p)
            self.table[key] = c = v
        return c


def bundle(vs):
    s = np.sign(np.sum(vs, 0))
    pos = np.flatnonzero(s)
    return pos, s[pos].astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", default="runs/text")
    ap.add_argument("--vocab", type=int, default=2000)
    ap.add_argument("--train", type=int, default=120000)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--p", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    n, p, V = a.n, a.p, a.vocab
    wiki, news = tokens(Path(a.text) / "wiki.txt"), tokens(Path(a.text) / "news.txt")
    voc = vocab(wiki[: a.train], V)
    xtr, xte, xnw = ids(wiki[: a.train], voc, V), ids(wiki[400000:], voc, V), ids(news, voc, V)
    seq = np.concatenate([xtr, xte, xnw])
    part = np.r_[np.zeros(len(xtr), int), np.ones(len(xte), int), np.full(len(xnw), 2)]
    part[len(xtr) + len(xte) // 2: len(xtr) + len(xte)] = 3                 # 1: validation half, 3: test half
    if a.limit:
        seq, part = seq[: a.limit], part[: a.limit]
    g = np.random.default_rng(a.seed)
    wcode = np.zeros((V, n), np.int8)
    for v in range(V):
        wcode[v, g.choice(n, p, replace=False)] = g.choice([-1, 1], p)
    lex = wcode.astype(np.float32)
    chunks = Chunks(n, p, a.seed + 1)
    Mem.soft = True
    mems = {k: Mem(n * n, n, p, lex, np.random.default_rng(100 + i)) for i, k in enumerate(("dtm", "dtm+w"))}
    short = Mem(2 * n * (2 * n - 1) // 2, n, p, lex, np.random.default_rng(99))
    wpos = [np.flatnonzero(wcode[v]) for v in range(V)]

    def short_rows(a_, b_):
        P = np.r_[wpos[a_], wpos[b_] + n]
        W = np.r_[wcode[a_, wpos[a_]], wcode[b_, wpos[b_]]].astype(np.float32)
        i, j = np.triu_indices(len(P), 1)
        return P[i] + P[j] * (P[j] - 1) // 2, W[i] * W[j]

    def pair_rows(x, y):
        (px, sx), (py, sy) = x, y
        return (px[:, None] * n + py[None, :]).ravel(), (sx[:, None] * sy[None, :]).ravel()

    T = len(seq)
    hit = {k: np.zeros(T, bool) for k in ("dtm", "dtm+w", "short") + tuple(f"dual {lam}" for lam in LAMS)}
    new = np.zeros(T, bool)
    seen = set()
    t0 = time.time()
    for t in range(8, T):
        y = int(seq[t])
        hist = tuple(int(v) for v in seq[t - 8: t])                          # the last 8 words, newest last
        lv = {k: chunks(hist[-(k + 1):]) for k in (1, 2, 4, 7)}             # t1, t2, t4, t7
        w = wcode[hist[-1]]
        X, Y = bundle([lv[1], lv[4]]), bundle([lv[2], lv[7]])
        Xw, Yw = bundle([lv[1], lv[4], w]), bundle([lv[2], lv[7], w])
        reads = {}
        for k, (x_, y_) in (("dtm", (X, Y)), ("dtm+w", (Xw, Yw))):
            rows, wt = pair_rows(x_, y_)
            pred, est = mems[k].read(rows, wt)
            reads[k] = (rows, wt, est)
            hit[k][t] = pred == y
        rows_s, wt_s = short_rows(hist[-2], hist[-1])
        pred_s, est_s = short.read(rows_s, wt_s)
        hit["short"][t] = pred_s == y
        s_deep, s_short = lex[:-1] @ reads["dtm+w"][2], lex[:-1] @ est_s
        for lam in LAMS:
            hit[f"dual {lam}"][t] = int(np.argmax(s_deep + lam * s_short)) == y
        known = y != V - 1
        for v in hit.values():
            v[t] &= known
        new[t] = hist[-2:] not in seen
        seen.add(hist[-2:])
        for k in ("dtm", "dtm+w"):
            rows, wt, est = reads[k]
            mems[k].write(rows, wt, y, est, 0.5)
        short.write(rows_s, wt_s, y, est_s, 0.5)
        if t % 50000 == 0:
            print(f"  {t} tokens, {time.time() - t0:.0f} s", flush=True)
    hit["counts"] = counts(seq, part, V)
    hit["counts, up to 8 words"] = counts_long(seq, V)
    known = seq != V - 1
    val = (part == 1) & known
    best = max(LAMS, key=lambda lam: hit[f"dual {lam}"][val].mean())
    print(f"vocabulary {V}, n {n}, p {p}; online top-1 on known targets (all / seen / new two-word context); "
          f"lam chosen on the Wikipedia validation half: {best}")
    for k in ("counts", "counts, up to 8 words", "short", "dtm", "dtm+w") + tuple(f"dual {lam}" for lam in LAMS):
        cells = []
        for pt, nm in ((1, "wiki val"), (3, "wiki test"), (2, "news")):
            m = (part == pt) & known
            cells.append(f"{nm} {hit[k][m].mean():.3f} / {hit[k][m & ~new].mean():.3f} / {hit[k][m & new].mean():.3f}")
        mark = " <- chosen" if k == f"dual {best}" else ""
        print(f"| {k}{mark} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
