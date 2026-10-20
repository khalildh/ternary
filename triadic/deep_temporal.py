"""Overmann's Deep Temporal Memory on text, alone and chained with a word-class memory (triadic/README.md section 63).

A port of deeptemporalmemory.c (Peter Overmann, 2022-2024, MIT licence; github.com/PeterOvermann/TriadicMemory) to
numpy, kept close to the C:

    triadic memory   n^3 counters; write adds 1 at every (x_i, y_j, z_k); read_z sums C[x_i, y_j, :] over the bits
                     of x and y, read_x sums C[:, y_j, z_k]; binarize as his: every position at least the p-th
                     largest sum (ties included), none if that sum is 0
    bigram encoder   state x, y, z: x = y | z (the previous input and the previous output), y = the input; z =
                     read_z(x, y); if read_x(y, z) overlaps x in fewer than p bits the pair is new: z = a new random
                     SDR, written (x, y, z). Its output is a code for the input's recent pair
    deep memory      seven encoders chained (t1 a 2-gram code ... t7 an 8-gram code); the predictor M writes
                     (x, y, input) when its last prediction was not the input, then x = t1 | t4, y = t2 | t7 and
                     predicts z = read_z(x, y)

Text: every token (lowercase word or punctuation; the 8000 most frequent training words, the rest one UNK) a random
SDR of p of n bits; a prediction decodes to the token whose SDR overlaps it most (none if empty). Online, as his tool:
every token is predicted, then learned. The stream: 400k Wikipedia training tokens, then the held-out Wikipedia text
and the news (section 50's corpora, triadic/creating_text.py prep), learning throughout; scored on the held-out
parts, split by whether the two-word context occurred earlier in the stream.

Chained with classes (`--classes K`): a second deep memory runs on the stream of word classes (k-means on the
training text's successor / predecessor distributions, triadic/text_chain.py), each class a random SDR. Its
prediction is a class; chained: the word memory's prediction when it agrees with the predicted class (or there is
no class prediction), else the predicted class's most frequent training word (the class's default, a frame).

    uv run python -m triadic.deep_temporal --text runs/text [--n 500] [--p 5] [--classes 32]
"""

import argparse
import time
from pathlib import Path

import numpy as np

from triadic.text_chain import ids, tokens, vocab, word_classes


class Triadic:
    def __init__(self, n, p):
        self.n, self.p = n, p
        self.C = np.zeros((n, n, n), np.uint8)

    def write(self, x, y, z):
        ix = np.ix_(x, y, z)
        self.C[ix] = np.minimum(self.C[ix].astype(np.int16) + 1, 255).astype(np.uint8)

    def binarize(self, v):
        if not v.any():
            return np.zeros(0, np.int64)
        k = min(self.p, len(v))
        th = np.partition(v, len(v) - k)[len(v) - k]
        th = max(th, 1)
        return np.flatnonzero(v >= th)

    def read_z(self, x, y):
        if len(x) == 0 or len(y) == 0:
            return np.zeros(0, np.int64)
        return self.binarize(self.C[np.ix_(x, y)].sum((0, 1), dtype=np.int64))

    def read_x(self, y, z):
        if len(y) == 0 or len(z) == 0:
            return np.zeros(0, np.int64)
        return self.binarize(self.C[:, y[:, None], z[None, :]].sum((1, 2), dtype=np.int64))


def union(a, b):
    return np.union1d(a, b)


class BigramEncoder:
    def __init__(self, n, p, rng):
        self.T, self.rng = Triadic(n, p), rng
        self.x = self.y = self.z = np.zeros(0, np.int64)

    def __call__(self, inp):
        if len(inp) == 0:
            self.x = self.y = self.z = np.zeros(0, np.int64)
            return self.z
        self.x = union(self.y, self.z)
        self.y = inp
        if len(self.x) == 0:
            return self.z
        self.z = self.T.read_z(self.x, self.y)
        u = self.T.read_x(self.y, self.z)
        if len(np.intersect1d(self.x, u)) < self.T.p:
            self.z = np.sort(self.rng.choice(self.T.n, self.T.p, replace=False))
            self.T.write(self.x, self.y, self.z)
        return self.z


class DeepTemporal:
    def __init__(self, n, p, seed):
        rng = np.random.default_rng(seed)
        self.M = Triadic(n, p)
        self.R = [BigramEncoder(n, p, rng) for _ in range(7)]
        self.x = self.y = self.z = np.zeros(0, np.int64)

    def __call__(self, inp):
        if not np.array_equal(self.z, inp) and len(self.x) and len(self.y):
            self.M.write(self.x, self.y, inp)
        t = []
        s = inp
        for R in self.R:
            s = R(s)
            t.append(s)
        self.x, self.y = union(t[0], t[3]), union(t[1], t[6])
        self.z = self.M.read_z(self.x, self.y)
        return self.z


def sdr_table(m, n, p, seed):
    rng = np.random.default_rng(seed)
    return [np.sort(rng.choice(n, p, replace=False)) for _ in range(m)]


def decoder(codes, n):
    """the token whose SDR overlaps a prediction most (-1 when the prediction is empty)"""
    M = np.zeros((len(codes), n), np.int16)
    for i, c in enumerate(codes):
        M[i, c] = 1
    def dec(z):
        if len(z) == 0:
            return -1
        s = M[:, z].sum(1)
        return int(np.argmax(s)) if s.max() > 0 else -1
    return dec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", default="runs/text")
    ap.add_argument("--vocab", type=int, default=8000)
    ap.add_argument("--train", type=int, default=400000)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--p", type=int, default=5)
    ap.add_argument("--classes", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="stream only this many tokens (a quick run)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    wiki, news = tokens(Path(a.text) / "wiki.txt"), tokens(Path(a.text) / "news.txt")
    V = a.vocab
    voc = vocab(wiki[: a.train], V)
    xtr, xte, xnw = ids(wiki[: a.train], voc, V), ids(wiki[a.train:], voc, V), ids(news, voc, V)
    stream = np.concatenate([xtr, xte, xnw])
    part = np.r_[np.zeros(len(xtr), int), np.ones(len(xte), int), np.full(len(xnw), 2)]
    if a.limit:
        stream, part = stream[: a.limit], part[: a.limit]
    codes = sdr_table(V, a.n, a.p, a.seed + 1)
    dec = decoder(codes, a.n)
    D = DeepTemporal(a.n, a.p, a.seed)
    cls = word_classes(xtr, V, a.classes, a.seed) if a.classes else None
    if cls is not None:
        ccodes = sdr_table(a.classes, a.n, a.p, a.seed + 2)
        cdec = decoder(ccodes, a.n)
        DC = DeepTemporal(a.n, a.p, a.seed + 3)
        freq = np.bincount(xtr, minlength=V).astype(float)
        freq[V - 1] = -1                                                    # never predict UNK
        best_of = np.array([int(np.argmax(np.where(cls == k, freq, -2))) for k in range(a.classes)])
    # n-gram baseline on the same stream, online: the longest context (up to 8 words) seen before, its most
    # frequent successor
    from collections import Counter, defaultdict
    succ = [defaultdict(Counter) for _ in range(9)]
    pred_w = pred_c = pred_n = chain_pred = -1
    seen_pairs = set()
    res = {k: [] for k in ("part", "new", "dtm", "ngram", "chain", "cls_hit")}
    t0 = time.time()
    for i, w in enumerate(stream):
        if i >= 2:
            res["part"].append(part[i])
            res["new"].append((int(stream[i - 2]), int(stream[i - 1])) not in seen_pairs)
            ok = w != V - 1
            res["dtm"].append(ok and pred_w == w)
            res["ngram"].append(ok and pred_n == w)
            if cls is not None:
                res["chain"].append(ok and chain_pred == w)
                res["cls_hit"].append(pred_c == cls[w])
            seen_pairs.add((int(stream[i - 2]), int(stream[i - 1])))
        # learn this token, predict the next
        pred_w = dec(D(codes[w]))
        if cls is not None:
            pred_c = cdec(DC(ccodes[cls[w]]))
            if pred_w >= 0 and (pred_c < 0 or cls[pred_w] == pred_c):
                chain_pred = pred_w
            elif pred_c >= 0:
                chain_pred = int(best_of[pred_c])
            else:
                chain_pred = pred_w
        # n-gram update for the token just seen (contexts ending at i - 1), then its prediction for i + 1
        for k in range(1, 9):
            if i - k < 0:
                break
            succ[k][tuple(stream[i - k: i])][int(w)] += 1
        pred_n = -1
        for k in range(8, 0, -1):
            if i - k + 1 < 0:
                continue
            c = succ[k].get(tuple(stream[i - k + 1: i + 1]))
            if c:
                mc = [t for t, _ in c.most_common(2) if t != V - 1]
                if mc:
                    pred_n = mc[0]
                    break
        if i % 50000 == 0 and i:
            print(f"  {i} tokens, {time.time() - t0:.0f} s", flush=True)
    P = np.array(res["part"])
    NEW = np.array(res["new"])
    print(f"n {a.n}, p {a.p}, classes {a.classes or '-'}; online top-1 (all / seen / new two-word context)")
    for k in [k for k in ("dtm", "ngram", "chain", "cls_hit") if res[k]]:
        h = np.array(res[k])
        cells = []
        for pt, name in ((1, "wiki held-out"), (2, "news")):
            m = P == pt
            if m.any():
                cells.append(f"{name} {h[m].mean():.3f} / {h[m & ~NEW].mean():.3f} / {h[m & NEW].mean():.3f}")
        print(f"{k:8s} " + "   ".join(cells))


if __name__ == "__main__":
    main()
