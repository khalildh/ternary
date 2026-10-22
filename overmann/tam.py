"""Overmann's Topological Associative Memory, hetero-associative, sparse storage (docs/overmann_experiments.md).

A write A -> B ORs B into the row of every pair of A's elements; a read sums the query's pair rows, keeps the PB
largest (kWTA, cutoff T(T-1)/2) and drops the query elements that do not support the result until the rest agree
("Creating Intelligence", pp. 36-37). This is a port of his Python backend (creating_intelligence/memory_python.py,
package 0.1.0a7: `retrieve`) with 0-based elements, numpy rows and the threshold as an argument; `check` compares
the two. Only written pairs have a row (a dict), so the key dimension can be large (NA = 2048 here: a dense table
would be NA(NA-1)/2 x NB bits).

`FlyHash` is his SDR encoder for real vectors: a fixed sparse random binary projection of the centred input, then
the P largest units (kWTA).

    uv run python -m overmann.tam check PATH/memory_python.py
"""

import math
import sys
from itertools import combinations

import numpy as np


def default_threshold(NA, PA, NB, PB):
    """His default pattern-matching threshold (false positives below 1 at the nominal capacity)."""
    if NA == NB and PA == PB:
        cap = round(math.log(2.0) * NA * (NA - 1) * (NA - 2) / (PA * (PA - 1) * (PA - 2)))
    else:
        cap = round(math.log(2.0) * NA * (NA - 1) * NB / (PA * (PA - 1) * PB))
    T = 1
    while T < PA and cap ** 2 * math.comb(PA, T) * math.comb(NA - PA, PA - T) / math.comb(NA, PA) >= 1:
        T += 1
    return max(2, T)


class TAM:
    """Hetero-associative topological memory: keys are subsets of range(NA), values subsets of range(NB)."""

    def __init__(self, NA, PA, NB, PB, T=None):
        self.NA, self.PA, self.NB, self.PB = NA, PA, NB, PB
        self.T = default_threshold(NA, PA, NB, PB) if T is None else max(2, int(T))
        self.rows = {}                       # pair index a * NA + b (a < b) -> uint8 (NB,)

    def write(self, A, B):
        A = np.unique(np.asarray(A, np.int64))
        B = np.asarray(B, np.int64)
        if len(A) < 2 or not len(B):
            return
        i, j = np.triu_indices(len(A), 1)
        for key in (A[i] * self.NA + A[j]).tolist():
            r = self.rows.get(key)
            if r is None:
                r = self.rows[key] = np.zeros(self.NB, np.uint8)
            r[B] = 1

    def bits(self):
        return int(sum(int(r.sum()) for r in self.rows.values()))

    def _Ri(self, X):
        P = len(X)
        i, j = np.triu_indices(P, 1)
        keys = (X[i] * self.NA + X[j]).tolist()
        Ri = np.zeros((P, self.NB), np.int32)
        for a, b, k in zip(i.tolist(), j.tolist(), keys):
            r = self.rows.get(k)
            if r is not None:
                Ri[a] += r
                Ri[b] += r
        return Ri

    def read(self, A, T=None):
        """His retrieve: the unique best match, or an empty array (unknown input, or a tie)."""
        Tq = self.T if T is None else max(2, int(T))
        X = np.unique(np.asarray(A, np.int64))
        while True:
            P = len(X)
            if P < Tq:
                return np.zeros(0, np.int64)
            Ri = self._Ri(X)
            R = Ri.sum(0) // 2
            sR = np.sort(R)
            t = max(1, int(sR[-self.PB] if self.PB <= len(sR) else sR[0]))
            if t < Tq * (Tq - 1) / 2:
                return np.zeros(0, np.int64)
            Y = np.nonzero(R >= t)[0]
            w = Ri[:, Y].sum(1)
            ws = np.sort(w)
            h = P
            while h > 0 and ws[-h] < len(Y) * (h - 1):
                h -= 1
            if h < Tq:
                return np.zeros(0, np.int64)
            newX = X[w >= ws[-h]]
            if h == Tq and h < len(newX):
                return np.zeros(0, np.int64)
            if len(newX) == P:
                return Y
            X = newX


class FlyHash:
    """SDR encoder: centred input (mean, scale from fit data), a fixed sparse binary projection (each of N units sums
    a random `frac` of the D inputs), the P largest units."""

    def __init__(self, D, N, P, frac=0.1, seed=0):
        rng = np.random.default_rng(seed)
        self.W = (rng.random((N, D)) < frac).astype(np.float32)
        self.P, self.mu, self.sd = P, np.zeros(D, np.float32), np.ones(D, np.float32)

    def fit(self, H):
        H = np.asarray(H, np.float32)
        self.mu = H.mean(0)
        self.sd = H.std(0) + 1e-6
        return self

    def __call__(self, H, centre=True):
        """(rows, P) sorted unit indices of the rows of H (D,) or (rows, D)."""
        H = np.atleast_2d(np.asarray(H, np.float32))
        if centre:
            H = (H - self.mu) / self.sd
        a = H @ self.W.T
        return np.sort(np.argpartition(-a, self.P - 1, axis=1)[:, :self.P], axis=1)


def random_sets(m, n, p, rng):
    return np.sort(np.argsort(rng.random((m, n)), axis=1)[:, :p], axis=1)


def check(path):
    """The port equals his Python backend on random hetero-associations (clean, noisy and unknown queries)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("memory_python", path)
    mp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mp)
    rng = np.random.default_rng(0)
    for (NA, PA, NB, PB, m) in ((200, 10, 120, 6, 4000), (300, 12, 300, 12, 3000)):
        ref = mp.Memory({"A_parameters": (NA, PA), "B_parameters": (NB, PB)})
        ours = TAM(NA, PA, NB, PB)
        assert ref["T"] == ours.T, (ref["T"], ours.T)
        A, B = random_sets(m, NA, PA, rng), random_sets(m, NB, PB, rng)
        for a, b in zip(A, B):
            ref["store"]([int(x) + 1 for x in a], [int(x) + 1 for x in b])
            ours.write(a, b)
        same = nonempty = 0
        for q in range(300):
            x = A[q % m].copy()
            k = q % 4                                    # 0-2 replaced elements, or (3) an unknown query
            if k == 3:
                x = random_sets(1, NA, PA, rng)[0]
            elif k:
                x[:k] = rng.choice(np.setdiff1d(np.arange(NA), x), k, replace=False)
            r = [y - 1 for y in ref["retrieve"]([int(v) + 1 for v in sorted(x)])]
            o = ours.read(x).tolist()
            same += r == o
            nonempty += bool(o)
        print(f"NA {NA} PA {PA} NB {NB} PB {PB}: {m} writes, T {ours.T}: {same}/300 reads identical, "
              f"{nonempty} non-empty")
        assert same == 300


if __name__ == "__main__":
    if sys.argv[1:2] == ["check"]:
        check(sys.argv[2])
