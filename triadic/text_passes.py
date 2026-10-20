"""Several training passes, then a frozen test: do the ternary memories generalize? (triadic/README.md section 63)

triadic/text_dtm.py scores online, one pass (every word predicted, then learned, the held-out text included). Here
the memories learn the training text in P passes (predict, then write, every word), and are then FROZEN: the held-out
Wikipedia text and the news are only read. What they get right there comes from the training text alone, on text
they never saw; the last training pass's accuracy (each word predicted before its P-th write) shows what they
memorized. The same for counts: counted on the training text, then frozen.

Models as text_dtm.py: `short` (section 50's two-word trit predictor), `deep` (the ternary deep temporal memory with
the current word's code in x and y), `dual` (argmax of s_deep + lam s_short), lam chosen on the Wikipedia validation
half.

    uv run python -m triadic.text_passes --text runs/text [--passes 3]
"""

import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from triadic.creating_text import Mem
from triadic.text_chain import ids, tokens, vocab
from triadic.text_dtm import LAMS, Chunks, bundle


def frozen_counts(train, test, V, K):
    """counts over the training text, frozen: the longest context up to K words with a count of at least `need`
    (K = 2: two words if seen twice, else one word, section 50's backoff), its most frequent successor"""
    succ = [defaultdict(Counter) for _ in range(K + 1)]
    for t in range(1, len(train)):
        for k in range(1, K + 1):
            if t - k >= 0:
                succ[k][tuple(train[t - k: t].tolist())][int(train[t])] += 1
    hit = np.zeros(len(test), bool)
    top = int(np.bincount(train[train != V - 1], minlength=V).argmax())   # nothing known: the most frequent word
    for t in range(1, len(test)):
        hit[t] = test[t] == top
        for k in range(K, 0, -1):
            if t - k < 0:
                continue
            c = succ[k].get(tuple(test[t - k: t].tolist()))
            if c and (K != 2 or k == 1 or sum(c.values()) >= 2):
                mc = [w for w, _ in c.most_common(2) if w != V - 1]
                if mc:
                    hit[t] = mc[0] == test[t]
                    break
    return hit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", default="runs/text")
    ap.add_argument("--vocab", type=int, default=2000)
    ap.add_argument("--train", type=int, default=120000)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--p", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    n, p, V = a.n, a.p, a.vocab
    wiki, news = tokens(Path(a.text) / "wiki.txt"), tokens(Path(a.text) / "news.txt")
    voc = vocab(wiki[: a.train], V)
    xtr, xte, xnw = ids(wiki[: a.train], voc, V), ids(wiki[400000:], voc, V), ids(news, voc, V)
    half = len(xte) // 2
    tests = {"wiki val": xte[:half], "wiki test": xte[half:], "news": xnw}
    g = np.random.default_rng(a.seed)
    wcode = np.zeros((V, n), np.int8)
    for v in range(V):
        wcode[v, g.choice(n, p, replace=False)] = g.choice([-1, 1], p)
    lex = wcode.astype(np.float32)
    wpos = [np.flatnonzero(wcode[v]) for v in range(V)]
    chunks = Chunks(n, p, a.seed + 1)
    Mem.soft = True
    deep = Mem(n * n, n, p, lex, np.random.default_rng(101))
    short = Mem(2 * n * (2 * n - 1) // 2, n, p, lex, np.random.default_rng(99))

    def step(seq, t, learn):
        """predictions for seq[t] (deep, short, dual per lam); writes when learn"""
        y = int(seq[t])
        hist = tuple(int(v) for v in seq[t - 8: t])
        lv = {k: chunks(hist[-(k + 1):]) for k in (1, 2, 4, 7)}
        w = wcode[hist[-1]]
        (px, sx), (py, sy) = bundle([lv[1], lv[4], w]), bundle([lv[2], lv[7], w])
        rows_d, wt_d = (px[:, None] * n + py[None, :]).ravel(), (sx[:, None] * sy[None, :]).ravel()
        pd, est_d = deep.read(rows_d, wt_d)
        P = np.r_[wpos[hist[-2]], wpos[hist[-1]] + n]
        W = np.r_[wcode[hist[-2], wpos[hist[-2]]], wcode[hist[-1], wpos[hist[-1]]]].astype(np.float32)
        i, j = np.triu_indices(len(P), 1)
        rows_s, wt_s = P[i] + P[j] * (P[j] - 1) // 2, W[i] * W[j]
        ps, est_s = short.read(rows_s, wt_s)
        sd, ss = lex[:-1] @ est_d, lex[:-1] @ est_s
        out = {"deep": pd, "short": ps, **{f"dual {lam}": int(np.argmax(sd + lam * ss)) for lam in LAMS}}
        if learn:
            deep.write(rows_d, wt_d, y, est_d, 0.5)
            short.write(rows_s, wt_s, y, est_s, 0.5)
        return out

    names = ["deep", "short"] + [f"dual {lam}" for lam in LAMS]
    t0 = time.time()
    train_acc = []
    for ps_ in range(a.passes):
        hits = {k: [] for k in names}
        for t in range(8, len(xtr)):
            out = step(xtr, t, True)
            if xtr[t] != V - 1:
                for k in names:
                    hits[k].append(out[k] == xtr[t])
        train_acc.append({k: float(np.mean(v)) for k, v in hits.items()})
        print(f"  pass {ps_ + 1}: training text, predicted before this pass's write: "
              + ", ".join(f"{k} {train_acc[-1][k]:.3f}" for k in ("short", "deep", "dual 0.5")) + f" ({time.time() - t0:.0f} s)",
              flush=True)
    seen = set(zip(xtr[:-1].tolist(), xtr[1:].tolist()))
    res = {}
    for nm, x in tests.items():
        hits = {k: np.zeros(len(x), bool) for k in names}
        for t in range(8, len(x)):
            out = step(x, t, False)
            for k in names:
                hits[k][t] = out[k] == x[t]
        hits["counts (2 words, backing off to 1)"] = frozen_counts(xtr, x, V, 2)
        hits["counts (longest context, up to 8)"] = frozen_counts(xtr, x, V, 8)
        known = x != V - 1
        known[:8] = False
        new = np.ones(len(x), bool)
        new[2:] = [(int(x[t - 2]), int(x[t - 1])) not in seen for t in range(2, len(x))]
        res[nm] = {k: (h[known].mean(), h[known & ~new].mean(), h[known & new].mean(), new[known].mean())
                   for k, h in hits.items()}
    best = max(LAMS, key=lambda lam: res["wiki val"][f"dual {lam}"][0])
    print(f"\nvocabulary {V}, n {n}, p {p}; {a.passes} training passes over {len(xtr)} tokens, then frozen; top-1 on known "
          f"targets (all / seen / new two-word context); lam chosen on wiki val: {best}; new contexts: "
          + ", ".join(f"{nm} {res[nm]['short'][3]:.2f}" for nm in tests))
    print("| model | training text, last pass | " + " | ".join(tests) + " |")
    print("|---|---|" + "---|" * len(tests))
    for k in ["counts (2 words, backing off to 1)", "counts (longest context, up to 8)"] + names:
        tr = f"{train_acc[-1][k]:.3f}" if k in train_acc[-1] else "-"
        mark = " (chosen)" if k == f"dual {best}" else ""
        print(f"| {k}{mark} | {tr} | " + " | ".join(
            f"{res[nm][k][0]:.3f} / {res[nm][k][1]:.3f} / {res[nm][k][2]:.3f}" for nm in tests) + " |", flush=True)


if __name__ == "__main__":
    main()
