"""Overmann's triadic memory with fixed sparse binary codes, exact integers (docs/trimem.md).

A memory over n-bit codes with p active bits. write(x, y, z) adds 1 to the p^3 cells (i, j, k), i in x, j in y,
k in z. read(x, y) sums the p^2 rows C[i, j, :] into r (n,) integers; Overmann's read keeps the p largest entries
of r (the stored z when (x, y) was written once). Here r also gives counts: for a candidate z,
min_k r[k] over z's bits, floor-divided by p^2, is a count-min estimate of how many times (x, y, z) was written:
never below the true count, and equal to it unless other triples add to every one of z's cells.

Codes are fixed: code(id) = the p smallest of n splitmix64 hashes of (seed, id, bit) (a deterministic random
p-subset of n), so token ids, or 64-bit hashes of token tuples (longer keys), need no table.

Storage: `dense` (a uint16 n^3 cube: n = 300 is 54 MB; exact while fewer than 65536 triples are written, asserted)
or `sparse` (a dict per (i, j) pair of {k: count}: memory proportional to the cells written, any n).
"""

import numpy as np

U64 = np.uint64
M64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15


def splitmix64(x):
    """splitmix64's finalizer on uint64 arrays (wrapping)."""
    x = np.asarray(x, U64)
    with np.errstate(over="ignore"):
        x = x + U64(GOLDEN)
        x = (x ^ (x >> U64(30))) * U64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> U64(27))) * U64(0x94D049BB133111EB)
        return x ^ (x >> U64(31))


def hash_rows(a, salt=0):
    """A 64-bit hash of each row of a 2-D array of non-negative ints (a longer key: the context (t-2, t-1) as one
    id). Returns uint64 (rows,)."""
    a = np.atleast_2d(np.asarray(a, np.int64)).astype(U64)
    with np.errstate(over="ignore"):
        h = splitmix64(np.full(a.shape[0], U64(salt & M64)))
        for c in range(a.shape[1]):
            h = splitmix64(h ^ splitmix64(a[:, c] + U64(c + 1)))
    return h


class Codes:
    """Fixed sparse binary codes: code(id) = sorted p-subset of range(n), from hashes (deterministic, cached)."""

    def __init__(self, n, p, seed=0):
        assert 0 < p <= n
        self.n, self.p, self.seed = n, p, seed
        self._cache = {}
        with np.errstate(over="ignore"):
            self._bits = np.arange(n, dtype=U64) * U64(GOLDEN)

    def code(self, i):
        i = int(i) & M64
        c = self._cache.get(i)
        if c is None:
            with np.errstate(over="ignore"):
                base = splitmix64(np.array([i ^ ((self.seed * 0x632BE59BD9B4E019) & M64)], U64))[0]
                h = splitmix64(base + self._bits)
            c = np.sort(np.argpartition(h, self.p - 1)[:self.p]).astype(np.int64)
            self._cache[i] = c
        return c

    def table(self, ids):
        """(len(ids), p) codes of many ids."""
        return np.stack([self.code(i) for i in ids]) if len(ids) else np.zeros((0, self.p), np.int64)


class TriadicMemory:
    """Triadic memory over codes of n bits, p active. x, y, z: arrays of p distinct bit indices."""

    def __init__(self, n, p, storage="dense"):
        self.n, self.p, self.storage = n, p, storage
        self.writes = 0
        if storage == "dense":
            assert n <= 600, "dense cube: n^3 uint16 cells (n = 600: 432 MB); use storage='sparse'"
            self.C = np.zeros(n * n * n, np.uint16)
        elif storage == "sparse":
            self.S = {}
        else:
            raise ValueError(storage)

    def nbytes(self):
        """Bytes held: the cube, or (sparse) 4 bytes per nonzero cell (k: 2 bytes, count: 2 bytes) plus 8 per
        (i, j) row: a packed layout's size (Python's dicts take several times more)."""
        if self.storage == "dense":
            return self.C.nbytes
        return sum(4 * len(d) + 8 for d in self.S.values())

    def cells(self):
        return int(np.count_nonzero(self.C)) if self.storage == "dense" else sum(len(d) for d in self.S.values())

    def write(self, x, y, z, count=1):
        """C[i, j, k] += count for i in x, j in y, k in z (count < 0 deletes triples written before: exact)."""
        x, y, z = (np.asarray(v, np.int64) for v in (x, y, z))
        n = self.n
        self.writes += abs(count)
        if self.storage == "dense":
            assert self.writes < 65536, "dense cube cells are uint16: at most 65535 writes"
            idx = ((x[:, None, None] * n + y[None, :, None]) * n + z[None, None, :]).reshape(-1)
            if count >= 0:
                self.C[idx] += np.uint16(count)        # the p^3 cells are distinct: no repeated index
            else:
                assert (self.C[idx] >= -count).all(), "delete of a triple that was not written"
                self.C[idx] -= np.uint16(-count)
            return
        zl = z.tolist()
        for i in x.tolist():
            for j in y.tolist():
                d = self.S.setdefault(i * n + j, {})
                for k in zl:
                    v = d.get(k, 0) + count
                    assert v >= 0, "delete of a triple that was not written"
                    if v:
                        d[k] = v
                    else:
                        del d[k]

    def read_sums(self, x, y):
        """r (n,) int64: the sum over i in x, j in y of C[i, j, :]."""
        x, y = np.asarray(x, np.int64), np.asarray(y, np.int64)
        n = self.n
        if self.storage == "dense":
            rows = (x[:, None] * n + y[None, :]).reshape(-1)
            return self.C.reshape(n * n, n)[rows].sum(axis=0, dtype=np.int64)
        r = np.zeros(n, np.int64)
        for i in x.tolist():
            for j in y.tolist():
                d = self.S.get(i * n + j)
                if d:
                    np.add.at(r, np.fromiter(d.keys(), np.int64, len(d)), np.fromiter(d.values(), np.int64, len(d)))
        return r

    def read(self, x, y):
        """Overmann's read: the p bits of largest r (ties to the lower index; only r > 0), sorted."""
        r = self.read_sums(x, y)
        top = np.argsort(-r, kind="stable")[:self.p]
        return np.sort(top[r[top] > 0])

    def count(self, x, y, z, r=None):
        """The count-min estimate of the times (x, y, z) was written."""
        r = self.read_sums(x, y) if r is None else r
        return int(r[np.asarray(z, np.int64)].min()) // (self.p * self.p)


def decode(r, table, p):
    """Count-min estimates for every row of a code table (V, p) from read sums r: (V,) int64."""
    return r[table].min(axis=1) // (p * p)


def capacity(n, p, counts, queries=300, seed=0, storage="dense"):
    """Exact-recall rate (Overmann's read == the stored z) after writing N random triples (random x, y, z codes),
    for each N in counts (increasing; one memory filled incrementally): [(N, recall, cells, bytes)]."""
    rng = np.random.default_rng(seed)
    m = TriadicMemory(n, p, storage)
    xs, ys, zs = [], [], []
    out = []
    for N in counts:
        k = N - len(xs)
        if k > 0:
            # random p-subsets: the p smallest of n uniform keys per row
            for arr in (xs, ys, zs):
                arr.extend(np.sort(np.argpartition(rng.random((k, n)), p - 1, axis=1)[:, :p], axis=1))
            for x, y, z in zip(xs[-k:], ys[-k:], zs[-k:]):
                m.write(x, y, z)
        q = rng.choice(N, min(queries, N), replace=False)
        ok = sum(np.array_equal(m.read(xs[i], ys[i]), zs[i]) for i in q)
        out.append((N, ok / len(q), m.cells(), m.nbytes()))
    return out
