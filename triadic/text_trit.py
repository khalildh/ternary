"""Ternary codes that carry word similarity, in Overmann's predictor on text (triadic/README.md section 63).

Section 50's predictor (trit cells with 2-trit accumulators written with the prediction error, eta 0.5, soft decode,
a two-word context block-joined into pair rows) reaches exact two-word counts and no further: with a random code per
word, a context it never saw reads nothing. Sections 2 and 57 generalized because similar items shared signed code
positions. Here each word's code takes s of its p signed positions from its class's code (the classes recovered
from the training text's bigram rows, triadic/text_chain.py) and p - s of its own: a read of a new context then
partly matches what was written for the same-class words' contexts, and the error-driven trit writes let a word's
own positions correct the pooled guess. Context codes and target codes can be structured separately (`--ctx-s`,
`--tgt-s`).

Online, as section 50: every token predicted, then learned. The stream: the first --train Wikipedia tokens (the
classes and vocabulary come from them), then the held-out Wikipedia text (from token 400k) and the news; scored on
the held-out parts, top-1 on known targets, split by whether the two-word context occurred before in the stream.

    uv run python -m triadic.text_trit --text runs/text [--ctx-s 0,3,5] [--tgt-s 0] [--classes 64]
"""

import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from triadic.creating_text import Mem
from triadic.text_chain import ids, tokens, vocab, word_classes


def codes(V, n, p, s, cls, K, seed):
    """signed sparse codes (pos (V, p), sign (V, p)): s positions and signs from the word's class code, p - s its own"""
    g = np.random.default_rng(seed)
    cpos = np.argsort(g.random((K, n)), 1)[:, :p]
    csg = g.choice([-1, 1], (K, p))
    pos, sg = np.zeros((V, p), np.int64), np.zeros((V, p), np.int64)
    for v in range(V):
        k = cls[v]
        own = g.permutation(np.setdiff1d(np.arange(n), cpos[k, :s]))[: p - s]
        pos[v] = np.r_[cpos[k, :s], own]
        sg[v] = np.r_[csg[k, :s], g.choice([-1, 1], p - s)]
    o = np.argsort(pos, 1)
    return np.take_along_axis(pos, o, 1), np.take_along_axis(sg, o, 1)


def run(seq, part, V, n, p, cs, ts, cls, K, seed, eta=0.5):
    cpos, csg = codes(V, n, p, cs, cls, K, seed)
    tpos, tsg = codes(V, n, p, ts, cls, K, seed + 7)
    lex = np.zeros((V, n), np.float32)
    lex[np.arange(V)[:, None], tpos] = tsg
    nin = 2 * n

    def rows_of(ctx):
        P = np.concatenate([cpos[s] + k * n for k, s in enumerate(ctx)])
        W = np.concatenate([csg[s] for s in ctx]).astype(np.float32)
        o = np.argsort(P)
        P, W = P[o], W[o]
        i, j = np.triu_indices(len(P), 1)
        return P[i] + P[j] * (P[j] - 1) // 2, W[i] * W[j]

    Mem.soft = True
    mem = Mem(nin * (nin - 1) // 2, n, p, lex, np.random.default_rng(1000 + seed))
    cache = {}
    seen = set()
    hit, new = np.zeros(len(seq), bool), np.zeros(len(seq), bool)
    for t in range(2, len(seq)):
        ctx = (int(seq[t - 2]), int(seq[t - 1]))
        if ctx not in cache:
            cache[ctx] = rows_of(ctx)
        rows, w = cache[ctx]
        pred, est = mem.read(rows, w)
        hit[t] = pred == seq[t] and seq[t] != V - 1
        new[t] = ctx not in seen
        seen.add(ctx)
        mem.write(rows, w, int(seq[t]), est, eta)
    return hit, new


def counts(seq, part, V):
    """online two-word counts backing off to one word when the pair was seen fewer than twice (section 50's best)"""
    c1, c2 = defaultdict(Counter), defaultdict(Counter)
    hit = np.zeros(len(seq), bool)
    for t in range(2, len(seq)):
        k2, k1 = (int(seq[t - 2]), int(seq[t - 1])), int(seq[t - 1])
        c = c2[k2] if sum(c2[k2].values()) >= 2 else c1[k1]
        mc = [w for w, _ in c.most_common(2) if w != V - 1]
        hit[t] = (mc[0] if mc else 0) == seq[t]                         # nothing known: word 0, the most frequent
        c1[k1][int(seq[t])] += 1
        c2[k2][int(seq[t])] += 1
    return hit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", default="runs/text")
    ap.add_argument("--vocab", type=int, default=2000)
    ap.add_argument("--train", type=int, default=120000)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--p", type=int, default=10)
    ap.add_argument("--classes", type=int, default=64)
    ap.add_argument("--ctx-s", default="0,3,5")
    ap.add_argument("--tgt-s", default="0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    wiki, news = tokens(Path(a.text) / "wiki.txt"), tokens(Path(a.text) / "news.txt")
    V = a.vocab
    voc = vocab(wiki[: a.train], V)
    xtr, xte, xnw = ids(wiki[: a.train], voc, V), ids(wiki[400000:], voc, V), ids(news, voc, V)
    seq = np.concatenate([xtr, xte, xnw])
    part = np.r_[np.zeros(len(xtr), int), np.ones(len(xte), int), np.full(len(xnw), 2)]
    cls = word_classes(xtr, V, a.classes, a.seed)
    known = seq != V - 1
    print(f"stream: {len(xtr)} training + {len(xte)} held-out Wikipedia + {len(xnw)} news tokens; vocabulary {V}, "
          f"{a.classes} classes, n {a.n}, p {a.p}; online top-1 on known targets (all / seen / new two-word context)")

    def show(name, hit, new):
        cells = []
        for pt, nm in ((1, "wiki held-out"), (2, "news")):
            m = (part == pt) & known
            cells.append(f"{nm} {hit[m].mean():.3f} / {hit[m & ~new].mean():.3f} / {hit[m & new].mean():.3f}")
        print(f"| {name} | " + " | ".join(cells) + " |", flush=True)
    t0 = time.time()
    hit_c = counts(seq, part, V)
    new_any = None
    for cs in [int(s) for s in a.ctx_s.split(",")]:
        for ts in [int(s) for s in a.tgt_s.split(",")]:
            hit, new = run(seq, part, V, a.n, a.p, cs, ts, cls, a.classes, a.seed)
            if new_any is None:
                show("counts, two words backing off to one", hit_c, new)
                new_any = new
            show(f"trit memory, context codes s {cs}, target codes s {ts}", hit, new)
            print(f"  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
