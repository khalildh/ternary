"""Chained memories for text that generalizes (triadic/README.md section 63): word memories for the exact sequences,
class memories for what generalizes, chained by back-off.

Section 50's predictor reaches exact two-word counts (0.20 top-1 on Wikipedia) and no further: it can only predict
from contexts it has seen. Section 62 found that generalization comes from groups recovered from the stored facts,
a default memory per group, and an exact memory for the specifics. For text the groups are word classes: words with
similar successors and predecessors, recovered from the bigram memory's own rows (k-means on each word's successor
and predecessor distributions, Hellinger-transformed). Every level below is a memory context -> next word, read
as counts (what section 50's soft read gives); the levels, most specific first:

    w2     (w[t-1], w[t])          exact word trigram
    c2     (c[t-1], c[t])          the class context: generalizes over word pairs never seen
    w1c    (c[t-1], w[t])          the previous word by its class, the current word exact
    w1     (w[t])                  word bigram
    c1     (c[t])                  class bigram
    w0                             unigram

A prediction backs off through the chain (Witten-Bell): P_k = lam_k ML_k + (1 - lam_k) P_k+1, lam_k = N / (N + T) with
N the context's count and T its distinct successors, both read from the memory itself. Chains: `words` (w2, w1, w0:
section 50's backoff), `classes` (all of them). Scored on held-out text: nats per token and top-1 accuracy, split by
whether the position's two-word context was seen in training (seen) or not (new).

    uv run python -m triadic.text_chain --text runs/text [--classes 32,128,512] [--vocab 2000]
"""

import argparse
import re
import time
from pathlib import Path

import numpy as np

LEVELS = {"w2": ("w", "w"), "c2": ("c", "c"), "w1c": ("c", "w"), "w1": (None, "w"), "c1": (None, "c"), "w0": (None, None)}
CHAINS = {"words": ["w2", "w1", "w0"], "classes": ["w2", "c2", "w1c", "w1", "c1", "w0"],
          "class memory": ["c2", "w1c", "c1", "w0"]}


def tokens(path):
    return re.findall(r"[a-z]+|[.,;:!?()]", Path(path).read_text(encoding="utf8", errors="replace").lower())


def vocab(train, V):
    w, c = np.unique(train, return_counts=True)
    keep = w[np.argsort(-c, kind="stable")[: V - 1]]
    return {t: i for i, t in enumerate(keep)}           # id V - 1: UNK


def ids(toks, voc, V):
    return np.array([voc.get(t, V - 1) for t in toks], np.int64)


def word_classes(x, V, K, seed=0, iters=30):
    """k-means over each word's successor and predecessor distributions (from the bigram counts): the classes are
    groups recovered from the stored facts, as section 62's countries"""
    B = np.zeros((V, V), np.float32)
    np.add.at(B, (x[:-1], x[1:]), 1.0)
    prof = np.concatenate([B / np.maximum(B.sum(1, keepdims=True), 1), B.T / np.maximum(B.T.sum(1, keepdims=True), 1)], 1)
    prof = np.sqrt(prof)                                   # Hellinger: Euclidean distance between distributions
    freq = np.bincount(x, minlength=V).astype(float)
    rng = np.random.default_rng(seed)
    C = prof[rng.choice(V, K, replace=False, p=freq / freq.sum())]
    for _ in range(iters):
        d = (prof ** 2).sum(1)[:, None] - 2 * prof @ C.T + (C ** 2).sum(1)[None]
        a = d.argmin(1)
        for k in range(K):
            m = a == k
            C[k] = (prof[m] * freq[m, None]).sum(0) / freq[m].sum() if m.any() else prof[rng.integers(V)]
    return a


class Level:
    """one memory: context id -> next-word counts (sorted keys ctx * V + w), with each context's N and T"""
    def __init__(self, ctx, nxt, V):
        self.V = V
        key, cnt = np.unique(ctx * V + nxt, return_counts=True)
        self.key, self.cnt = key, cnt.astype(np.float64)
        c = key // V
        self.cid, start = np.unique(c, return_index=True)
        self.start = np.r_[start, len(key)]
        self.N = np.add.reduceat(self.cnt, start)
        self.T = np.diff(self.start).astype(np.float64)

    def stats(self, ctx):
        j = np.searchsorted(self.cid, ctx)
        j = np.minimum(j, len(self.cid) - 1)
        ok = self.cid[j] == ctx
        return np.where(ok, self.N[j], 0.0), np.where(ok, self.T[j], 0.0), j, ok

    def count(self, ctx, w):
        k = ctx * self.V + w
        j = np.minimum(np.searchsorted(self.key, k), len(self.key) - 1)
        return np.where(self.key[j] == k, self.cnt[j], 0.0)

    def row(self, j):
        s, e = self.start[j], self.start[j + 1]
        return self.key[s:e] % self.V, self.cnt[s:e]


def contexts(name, x, cls, t):
    """the context ids of level `name` for predicting x[t + 1] at positions t (t >= 1)"""
    a, b = LEVELS[name]
    seq = {"w": x, "c": cls[x], None: None}
    V = len(cls)
    prev, cur = seq[a], seq[b]
    if a is None and b is None:
        return np.zeros(len(t), np.int64)
    if a is None:
        return cur[t]
    return prev[t - 1] * V + cur[t]


def build(x, cls, names):
    t = np.arange(1, len(x) - 1)
    return {nm: Level(contexts(nm, x, cls, t), x[t + 1], len(cls)) for nm in names}


def target_probs(levels, chain, x, cls):
    """P(x[t + 1]) under the back-off chain at every position t (contexts from x itself)"""
    t = np.arange(1, len(x) - 1)
    y = x[t + 1]
    p = np.full(len(t), 1.0 / len(cls))
    for nm in reversed(chain):                                       # P_k = lam ML_k + (1 - lam) P_k+1
        lv = levels[nm]
        ctx = contexts(nm, x, cls, t)
        N, T, _, _ = lv.stats(ctx)
        lam = np.where(N > 0, N / np.maximum(N + T, 1e-12), 0.0)
        ml = np.where(N > 0, lv.count(ctx, y) / np.maximum(N, 1e-12), 0.0)
        p = lam * ml + (1 - lam) * p
    return p


def dists(levels, chain, x, cls, m):
    """the chain's full next-word distributions at the first m positions, (m, V)"""
    t = np.arange(1, m + 1)
    V = len(cls)
    out = np.empty((m, V))
    ctxs = {nm: contexts(nm, x, cls, t) for nm in chain}
    for i in range(m):
        P = np.full(V, 1.0 / V)
        for nm in reversed(chain):
            lv = levels[nm]
            N, T, j, _ = lv.stats(ctxs[nm][i:i + 1])
            if N[0] > 0:
                lam = N[0] / (N[0] + T[0])
                w, c = lv.row(j[0])
                P = (1 - lam) * P
                P[w] += lam * c / N[0]
        out[i] = P
    return out


class Topic:
    """a memory word -> the words within W tokens after it (Overmann's reservoir: a fading bag of the recent words),
    read as the mean of the last W words' normalized rows"""
    def __init__(self, x, V, W):
        self.V, self.W = V, W
        key = np.concatenate([x[:-d] * V + x[d:] for d in range(1, W + 1)])
        C = np.bincount(key, minlength=V * V).astype(np.float32).reshape(V, V)
        C[:, V - 1] = 0                                                  # the topic says nothing about UNK
        self.R = C / np.maximum(C.sum(1, keepdims=True), 1)

    def window(self, x, t):
        return np.stack([x[np.maximum(t - d, 0)] for d in range(self.W)], 1)   # (len(t), W), t - 0 = the current word

    def target_probs(self, x):
        t = np.arange(1, len(x) - 1)
        win = self.window(x, t)
        return self.R[win, x[t + 1][:, None]].mean(1) + 1e-6

    def dists(self, x, m):
        t = np.arange(1, m + 1)
        win = self.window(x, t)
        out = np.empty((m, self.V), np.float32)
        for a in range(0, m, 500):
            out[a:a + 500] = self.R[win[a:a + 500]].mean(1)
        return out


def metrics(p, hit, y, seen2, V):
    nll = -np.log(p)
    m = len(hit)
    known = y[:m] != V - 1
    return {"nll": float(nll.mean()), "nll_seen": float(nll[seen2].mean()), "nll_new": float(nll[~seen2].mean()),
            "acc": float(hit[known].mean()), "acc_seen": float(hit[known & seen2[:m]].mean()),
            "acc_new": float(hit[known & ~seen2[:m]].mean()), "new_frac": float(1 - seen2.mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", default="runs/text")
    ap.add_argument("--vocab", type=int, default=2000)
    ap.add_argument("--train", type=int, default=400000)
    ap.add_argument("--classes", default="32,128,512")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=50, help="the topic memory's window")
    ap.add_argument("--acc", type=int, default=15000, help="positions scored for top-1 (full distributions)")
    a = ap.parse_args()
    wiki = tokens(Path(a.text) / "wiki.txt")
    news = tokens(Path(a.text) / "news.txt")
    V = a.vocab
    voc = vocab(wiki[: a.train], V)
    xtr, xte, xnw = ids(wiki[: a.train], voc, V), ids(wiki[a.train:], voc, V), ids(news, voc, V)
    half = len(xte) // 2
    sets = {"wiki-val": xte[:half], "wiki": xte[half:], "news": xnw}   # beta chosen on wiki-val
    print(f"train {len(xtr)} tokens; validation {half}, test {len(xte) - half} (Wikipedia) + {len(xnw)} (news); "
          f"vocabulary {V} (UNK: {np.mean(xtr == V - 1):.3f} / {np.mean(xte == V - 1):.3f} / {np.mean(xnw == V - 1):.3f})",
          flush=True)
    pairs = set((xtr[:-1] * V + xtr[1:]).tolist())
    seen = {nm: np.array([k in pairs for k in (x[:-2] * V + x[1:-1]).tolist()]) for nm, x in sets.items()}
    print(f"new two-word contexts: wiki {1 - seen['wiki'].mean():.3f}, news {1 - seen['news'].mean():.3f}")
    print("| model | classes | test | nats/token (all / seen / new context) | top-1 (all / seen / new) |")
    print("|---|---|---|---|---|")
    m = a.acc
    ident = np.arange(V)
    words = build(xtr, ident, ["w2", "w1", "w0"])
    base = {nm: (target_probs(words, CHAINS["words"], x, ident), dists(words, CHAINS["words"], x, ident, m))
            for nm, x in sets.items()}

    def report(label, K, nm, p, D):
        y = sets[nm][2:]
        r = metrics(p, D[:, :-1].argmax(1) == y[:m], y, seen[nm], V)
        print(f"| {label} | {K} | {nm} | {r['nll']:.3f} / {r['nll_seen']:.3f} / {r['nll_new']:.3f} | "
              f"{r['acc']:.3f} / {r['acc_seen']:.3f} / {r['acc_new']:.3f} |", flush=True)
    for nm in ("wiki", "news"):
        report("words (w2, w1, w0)", "-", nm, *base[nm])
    topic = Topic(xtr, V, a.window)
    tp = {nm: topic.target_probs(x) for nm, x in sets.items()}
    for nm in ("wiki", "news"):
        report(f"topic memory alone (window {a.window})", "-", nm, tp[nm], topic.dists(sets[nm], m))
    for K in [int(k) for k in a.classes.split(",")]:
        t0 = time.time()
        cls = word_classes(xtr, V, K, a.seed)
        levels = build(xtr, cls, LEVELS)
        pv = target_probs(levels, CHAINS["class memory"], sets["wiki-val"], cls)
        betas = np.linspace(0, 0.9, 19)
        beta = betas[int(np.argmin([-np.log((1 - b_) * base["wiki-val"][0] + b_ * pv).mean() for b_ in betas]))]
        for nm in ("wiki", "news"):
            x = sets[nm]
            pc, Dc = target_probs(levels, CHAINS["class memory"], x, cls), dists(levels, CHAINS["class memory"], x, cls, m)
            pw, Dw = base[nm]
            report("class memory alone (c2, w1c, c1, w0)", K, nm, pc, Dc)
            report(f"words + class memory, beta {beta:.2f}", K, nm, (1 - beta) * pw + beta * pc, (1 - beta) * Dw + beta * Dc)
        # the three: weights on wiki-val
        grid = [(b_, g_) for b_ in np.linspace(0, 0.6, 13) for g_ in np.linspace(0, 0.6, 13) if b_ + g_ < 0.95]
        pv_w = base["wiki-val"][0]
        b3, g3 = grid[int(np.argmin([-np.log((1 - b_ - g_) * pv_w + b_ * pv + g_ * tp["wiki-val"]).mean()
                                      for b_, g_ in grid]))]
        for nm in ("wiki", "news"):
            x = sets[nm]
            pc, Dc = target_probs(levels, CHAINS["class memory"], x, cls), dists(levels, CHAINS["class memory"], x, cls, m)
            pw, Dw = base[nm]
            report(f"words + class + topic, {b3:.2f} / {g3:.2f}", K, nm, (1 - b3 - g3) * pw + b3 * pc + g3 * tp[nm],
                   (1 - b3 - g3) * Dw + b3 * Dc + g3 * topic.dists(x, m))
        print(f"  ({time.time() - t0:.0f} s)", flush=True)

if __name__ == "__main__":
    main()
