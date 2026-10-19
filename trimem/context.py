"""An exact in-context next-token memory from triadic memories (docs/trimem.md).

While a sequence is read, every position s writes, for each order o, the triple

    x = code(context of the o - 1 tokens before s)     (o = 2: tok[s-1]; o >= 3: a hash of tok[s-o+1 .. s-1])
    y = code(tok[s])
    z = code(tok[s+1])

into order o's triadic memory, as soon as tok[s+1] is known: an n-gram -> next-token memory over the whole context,
at any distance (an exact induction lookup). At position t (predicting tok[t+1]) the memory is read with t's own
context; the highest order whose read is non-empty answers (backoff), with count-min estimates of how often each
candidate followed that context. Candidates are the tokens written so far (the memory only ever stores those):
decoding against the whole vocabulary would add false positives from crosstalk only.

`ExactContext` is the same thing with Python dicts (the oracle the triadic version is measured against).
"""

import numpy as np

from trimem.memory import Codes, TriadicMemory, hash_rows

TOKEN_SEED = 1          # the token codes (y and z)
CONTEXT_SEED = 100      # + order: the context codes (x) of each order


class Prediction:
    """What the memory says at one position: the order that answered (0: none), the candidates and their counts."""

    __slots__ = ("order", "ids", "counts")

    def __init__(self, order=0, ids=(), counts=()):
        self.order = order
        ids, counts = np.asarray(ids, np.int64), np.asarray(counts, np.int64)
        o = np.argsort(ids, kind="stable")          # candidates sorted by id
        self.ids, self.counts = ids[o], counts[o]

    @property
    def total(self):
        return int(self.counts.sum())

    def top(self):
        """(token, count) of the most frequent candidate (ties: the lowest id), or (-1, 0)."""
        if not len(self.ids):
            return -1, 0
        i = int(np.lexsort((self.ids, -self.counts))[0])
        return int(self.ids[i]), int(self.counts[i])

    def dist(self):
        """{token: probability} of the candidates (counts normalized)."""
        t = self.total
        return {int(i): c / t for i, c in zip(self.ids, self.counts)} if t else {}


def context_ids(ids, s, o):
    """The id of the o - 1 tokens before position s (None when s < o - 1)."""
    if s < o - 1:
        return None
    if o == 2:
        return int(ids[s - 1])
    return int(hash_rows(np.asarray(ids[s - o + 1:s], np.int64)[None, :], salt=o)[0])


class TriadicContext:
    """The triadic in-context memory: per order, one TriadicMemory per chunk of `chunk` positions (a new set of cubes
    every chunk tokens; a read adds the chunks' count estimates, so crosstalk stays at one chunk's load and the
    memory grows linearly with the context)."""

    def __init__(self, n=300, p=6, orders=(2, 3, 4), storage="dense", seed=0, key="hashed", chunk=16384):
        """key: "split" (x = code(the tokens before s), y = code(tok[s]): Overmann's natural form; every triple whose
        current token is the same shares y, so frequent tokens pile crosstalk onto each other's successors) or
        "hashed" (x and y two independent codes of a hash of the whole key: random triples, the capacity regime
        of capacity()). chunk: positions per set of cubes (0: one set, unbounded)."""
        assert key in ("split", "hashed")
        self.storage, self.chunk = storage, chunk
        self.n, self.p, self.orders, self.key = n, p, tuple(sorted(orders)), key
        self.tok = Codes(n, p, seed * 1000 + TOKEN_SEED)
        self.ctx = {o: Codes(n, p, seed * 1000 + CONTEXT_SEED + o) for o in self.orders}
        self.ctx2 = {o: Codes(n, p, seed * 1000 + 2 * CONTEXT_SEED + o) for o in self.orders}
        self.mem = {o: [TriadicMemory(n, p, storage)] for o in self.orders}
        self.written = 0
        self.seen = {}          # token id -> row of the candidates' code table
        self._tab = np.zeros((0, p), np.int64)
        self._ids = []

    def nbytes(self):
        return sum(m.nbytes() for ms in self.mem.values() for m in ms)

    def key_codes(self, ids, s, o):
        """(x, y) of position s's key of order o, or None (s < o - 1)."""
        c = context_ids(ids, s, o)
        if c is None:
            return None
        if self.key == "split":
            return self.ctx[o].code(c), self.tok.code(ids[s])
        k = int(hash_rows(np.array([[c & 0x7FFFFFFFFFFFFFFF, int(ids[s])]], np.int64), salt=o)[0])
        return self.ctx[o].code(k), self.ctx2[o].code(k)

    def write(self, ids, s):
        """Write position s's triples (needs tok[s+1])."""
        nxt = int(ids[s + 1])
        if nxt not in self.seen:
            self.seen[nxt] = len(self._ids)
            self._ids.append(nxt)
            self._tab = np.concatenate([self._tab, self.tok.code(nxt)[None, :]])
        if self.chunk and self.written and self.written % self.chunk == 0:
            for o in self.orders:
                self.mem[o].append(TriadicMemory(self.n, self.p, self.storage))
        self.written += 1
        z = self.tok.code(nxt)
        for o in self.orders:
            xy = self.key_codes(ids, s, o)
            if xy is not None:
                self.mem[o][-1].write(xy[0], xy[1], z)

    def read(self, ids, t):
        """The prediction for tok[t+1] from the triples written so far (highest order with a non-empty read)."""
        if not self._ids:
            return Prediction()
        pp = self.p * self.p
        for o in reversed(self.orders):
            xy = self.key_codes(ids, t, o)
            if xy is None:
                continue
            cnt = None
            for m in self.mem[o]:
                r = m.read_sums(*xy)
                if r.max() < pp:        # no candidate can reach a count of 1 in this chunk
                    continue
                c = r[self._tab].min(axis=1) // pp
                cnt = c if cnt is None else cnt + c
            if cnt is None:
                continue
            k = np.nonzero(cnt)[0]
            if len(k):
                return Prediction(o, np.asarray(self._ids)[k], cnt[k])
        return Prediction()

    def run(self, ids):
        """Predictions at every position t of ids (for tok[t+1]), causally: before reading at t, the triples of
        positions < t (whose next token is <= t) are written."""
        out = []
        for t in range(len(ids)):
            if t >= 1:
                self.write(ids, t - 1)
            out.append(self.read(ids, t))
        return out


class ExactContext:
    """The same memory with exact dicts: {(order, context id, token): {next: count}}."""

    def __init__(self, orders=(2, 3, 4)):
        self.orders = tuple(sorted(orders))
        self.d = {}

    def write(self, ids, s):
        nxt = int(ids[s + 1])
        for o in self.orders:
            c = context_ids(ids, s, o)
            if c is not None:
                e = self.d.setdefault((o, c, int(ids[s])), {})
                e[nxt] = e.get(nxt, 0) + 1

    def read(self, ids, t):
        for o in reversed(self.orders):
            c = context_ids(ids, t, o)
            e = self.d.get((o, c, int(ids[t]))) if c is not None else None
            if e:
                k = sorted(e)
                return Prediction(o, k, [e[i] for i in k])
        return Prediction()

    def run(self, ids):
        out = []
        for t in range(len(ids)):
            if t >= 1:
                self.write(ids, t - 1)
            out.append(self.read(ids, t))
        return out


def agreement(a, b):
    """Positions where two prediction lists agree exactly (order, candidates, counts), and where their top-1 agree."""
    same = top = 0
    for p, q in zip(a, b):
        same += p.order == q.order and np.array_equal(p.ids, q.ids) and np.array_equal(p.counts, q.counts)
        top += p.top() == q.top()
    return same / len(a), top / len(a)
