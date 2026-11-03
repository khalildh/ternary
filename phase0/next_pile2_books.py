"""The pre-1929 books without the works that Gutenberg also has (phase0/next_pile2.py text): the same works in other
scans. A book's 8-word sequences are hashed (next_pile2_io.gram_hashes) and 1 in 32 kept (hash % 32 == 0, so two
copies keep the same ones); a pre-1929 book whose kept sequences are >= THRESH in Gutenberg's (every book of data/mix's
two shards, next-pile's and this corpus's), or in an earlier pre-1929 book's, is a duplicate. OCR errors break some
sequences, which a share threshold tolerates; unrelated books share ~1 % (measured, docs/web_data.md "next-pile2").
"""

import numpy as np

from .next_pile2 import RAW
from .next_pile2_io import fast_word_ids, gram_hashes

N, KEEP, THRESH = 8, 32, 0.25


def sample(text):
    g = gram_hashes(fast_word_ids(text), N)
    return np.unique(g[g % np.uint64(KEEP) == 0])


def gutenberg_sample():
    """The sorted kept sequences of every Gutenberg book of data/mix/raw/gutenberg (cached in raw/books1929)."""
    from .next_pile2_text import gutenberg
    p = RAW / "books1929" / f"gutenberg_{N}gram_{KEEP}.npy"
    if p.exists():
        return np.load(p)
    hs = [sample(t) for t in gutenberg() if t]
    g = np.unique(np.concatenate(hs))
    np.save(p, g)
    return g


def share_in(sorted_ref, s):
    if not len(s) or not len(sorted_ref):
        return 0.0
    i = np.searchsorted(sorted_ref, s)
    i[i == len(sorted_ref)] = 0
    return float((sorted_ref[i] == s).mean())


class BookDedup:
    """Callable on a book's text: False for a duplicate (of Gutenberg or of an earlier book); keeps the shares."""

    def __init__(self, ref=None):
        self.gut = gutenberg_sample() if ref is None else ref
        self.own = np.zeros(0, np.uint64)
        self.pending = []
        self.shares, self.dups = [], 0

    def __call__(self, text):
        s = sample(text)
        if self.pending:
            self.own = np.unique(np.concatenate([self.own, *self.pending]))
            self.pending = []
        sh = max(share_in(self.gut, s), share_in(self.own, s))
        self.shares.append(round(sh, 4))
        if sh >= THRESH:
            self.dups += 1
            return False
        self.pending.append(s)
        return True
