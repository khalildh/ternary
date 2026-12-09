"""Lossy fixed-weight SDR encodings; no claim of an inverse or named concepts."""
import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def topk(x, k):
    x = np.asarray(x)
    if x.ndim != 2 or not 0 < k <= x.shape[1] or not np.isfinite(x).all():
        raise ValueError('finite matrix and 0 < k <= width required')
    # Stable tie handling is independent of row/candidate identity.
    idx = np.argsort(-x, axis=1, kind='stable')[:, :k]
    bits = np.zeros(x.shape, bool)
    np.put_along_axis(bits, idx, True, axis=1)
    return bits


class Encoder:
    def __init__(self, width=128, bits=2048, k=40, seed=41):
        self.width, self.bits, self.k = width, bits, k
        self.projection = (np.eye(width, dtype=np.float32) if width == bits else
                           np.random.default_rng(seed).standard_normal((width,bits)).astype(np.float32) / np.sqrt(width))

    def encode(self, x):
        return topk(np.asarray(x) @ self.projection, self.k)

    def backproject(self, bits):
        """Heuristic direction, not an inverse: sum active projection columns."""
        return unit(bits.astype(np.float32) @ self.projection.T)


def overlap(a, b, batch=64):
    """Exact popcount(AND), including widths not divisible by eight."""
    a, b = np.packbits(a, axis=1), np.packbits(b, axis=1)
    lut = np.array([i.bit_count() for i in range(256)], np.uint8)
    out = np.empty((len(a),len(b)), np.int32)
    for c in range(0,len(a),batch):
        out[c:c+batch] = lut[a[c:c+batch,None,:] & b[None,:,:]].sum(-1)
    return out


def ranking(scores, truth=None):
    """Expected top-1 under uniform tie breaking, plus strict accuracy and ties."""
    truth = np.arange(len(scores)) if truth is None else np.asarray(truth)
    maximum = scores.max(1)
    correct = scores[np.arange(len(scores)),truth] == maximum
    ties = (scores == maximum[:,None]).sum(1)
    return dict(top1=float(np.mean(correct/ties)), strict_top1=float(np.mean(correct & (ties==1))),
                tied_queries=float(np.mean(ties>1)), n=len(scores), candidates=scores.shape[1])


def permuted_and(a,b,c,seed=1):
    rng = np.random.default_rng(seed)
    return a[:,rng.permutation(a.shape[1])] & b[:,rng.permutation(b.shape[1])] & c[:,rng.permutation(c.shape[1])]


class TriadicMemory:
    """Explicit sparse associative tensor, with three indexes. Not invertible AND.

    Stores a counter for each active triple. Query any two roles by summing
    their incident counters. Storage grows with the number of associations.
    """
    def __init__(self, width):
        self.width = width
        self.tables = [{},{},{}]

    def write(self, x,y,z):
        active = [np.flatnonzero(v) for v in (x,y,z)]
        for missing in range(3):
            known = [i for i in range(3) if i != missing]
            table = self.tables[missing]
            for a in active[known[0]]:
                for b in active[known[1]]:
                    key = (int(a),int(b))
                    row = table.setdefault(key,{})
                    for c in active[missing]: row[int(c)] = row.get(int(c),0)+1

    def read(self, a,b,missing):
        scores = np.zeros(self.width, np.int64)
        for i in np.flatnonzero(a):
            for j in np.flatnonzero(b):
                for k,v in self.tables[missing].get((int(i),int(j)),{}).items(): scores[k] += v
        return scores
