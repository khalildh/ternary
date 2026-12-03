"""Neuron-ID fingerprints vs dense vectors vs BM25, on pooled activations from encode.py."""
import math, re
from collections import Counter
import numpy as np

UNITS = dict(code=160, pair=6400, resid=768)


def raw(z, key, layers):
    return z[key][:, layers, :].astype(np.float64)


class Fingerprinter:
    """Top-N / bottom-N neuron IDs per selected layer.

    pool: mean -> top and bottom of the z-scored token mean; max -> top of the z-scored per-neuron max over tokens,
          bottom of the z-scored min; last -> the prefill's last token.
    norm: bank -> z-score memories and queries with the memory bank's per-neuron mean / std;
          side -> each side with its own stats (queries with a pool of queries: removes the prompt-vs-memory shift);
          none -> raw activations."""

    def __init__(self, space, layers, n, pool="mean", norm="bank"):
        self.space, self.layers, self.n, self.pool, self.norm = space, list(layers), n, pool, norm

    def _pair(self, z):
        s = self.space
        if self.pool == "mean":
            a = raw(z, s, self.layers)
            return a, a
        if self.pool == "max":
            return raw(z, s + "_max", self.layers), raw(z, s + "_min", self.layers)
        a = raw(z, s + "_last", self.layers)
        return a, a

    def fit(self, bank, queries=None):
        hi, lo = self._pair(bank)
        self.st = {"m": (hi.mean(0), hi.std(0) + 1e-6, lo.mean(0), lo.std(0) + 1e-6)}
        if queries is not None:
            hi, lo = self._pair(queries)
            self.st["q"] = (hi.mean(0), hi.std(0) + 1e-6, lo.mean(0), lo.std(0) + 1e-6)
        return self

    def ids(self, z, side="m"):
        hi, lo = self._pair(z)
        if self.norm != "none":
            mh, sh, ml, sl = self.st[side if self.norm == "side" else "m"]
            hi, lo = (hi - mh) / sh, (lo - ml) / sl
        U = hi.shape[2]
        off = (np.arange(len(self.layers)) * U)[None, :, None]
        top = np.argsort(-hi, axis=2, kind="stable")[:, :, :self.n] + off
        bot = np.argsort(lo, axis=2, kind="stable")[:, :, :self.n] + off
        return top, bot

    def bytes(self):
        return 2 * 2 * self.n * len(self.layers)        # uint16 IDs

    def matrix(self, z, side="m"):
        top, bot = self.ids(z, side)
        U = UNITS[self.space] * len(self.layers)
        n = top.shape[0]
        T, B = np.zeros((n, U), np.float32), np.zeros((n, U), np.float32)
        r = np.arange(n)[:, None]
        T[r, top.reshape(n, -1)] = 1
        B[r, bot.reshape(n, -1)] = 1
        return T, B


def fp_scores(fpr, bank, queries, idf=True):
    Tm, Bm = fpr.matrix(bank, "m")
    Tq, Bq = fpr.matrix(queries, "q")
    N = Tm.shape[0]
    if idf:   # an inverted index over neuron IDs with a BM25-style idf: rare IDs count more
        wt = np.log((N + 1) / (Tm.sum(0) + 0.5)).astype(np.float32)
        wb = np.log((N + 1) / (Bm.sum(0) + 0.5)).astype(np.float32)
    else:
        wt = wb = np.ones(Tm.shape[1], np.float32)
    return (Tq * wt) @ Tm.T + (Bq * wb) @ Bm.T


def dense_scores(bank, queries, key, layers, norm="bank"):
    X, Q = raw(bank, key, layers), raw(queries, key, layers)
    if norm == "bank":
        mu, sd = X.mean(0), X.std(0) + 1e-6
        X, Q = (X - mu) / sd, (Q - mu) / sd
    elif norm == "side":
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        Q = (Q - Q.mean(0)) / (Q.std(0) + 1e-6)
    X, Q = X.reshape(len(X), -1), Q.reshape(len(Q), -1)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    return Q @ X.T


def words(s):
    return re.findall(r"[a-z']+", s.lower())


def bm25_scores(bank_texts, query_texts, k1=1.2, b=0.75):
    docs = [Counter(words(t)) for t in bank_texts]
    N = len(docs)
    df = Counter(w for d in docs for w in d)
    lens = [sum(d.values()) for d in docs]
    avg = sum(lens) / N
    idf = {w: math.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
    S = np.zeros((len(query_texts), N))
    for i, q in enumerate(query_texts):
        for w in set(words(q)):
            if w in idf:
                for j, d in enumerate(docs):
                    f = d.get(w, 0)
                    if f:
                        S[i, j] += idf[w] * f * (k1 + 1) / (f + k1 * (1 - b + b * lens[j] / avg))
    return S


def metrics(S):
    """R@1, R@5, MRR with query i's gold memory i (ties count against the gold: pessimistic)."""
    n = S.shape[0]
    g = S[np.arange(n), np.arange(n)][:, None]
    rank = (S > g).sum(1) + (S == g).sum(1)
    return dict(r1=float((rank == 1).mean()), r5=float((rank <= 5).mean()), mrr=float((1 / rank).mean()))


def sub(z, idx):
    return {k: v[idx] for k, v in z.items()}
