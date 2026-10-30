"""data/next-pile2's text stage helpers (phase0/next_pile2.py): readers of the raw formats, the exclusion of documents
already in data/mix / data/next text (exact text hash), the evaluation filter (13-word sequences of data/tasks, as
bench/tasks.py's Decontaminator), and the writer that holds out a valid part.
"""

import gzip
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from ternary.corpus import DATA_DIR, EOT
from . import mix_data as M

TASKS = DATA_DIR / "tasks"
EOT_B = EOT.encode()
WORD = re.compile(r"[a-z0-9]+")


def hkey(text):
    return hashlib.blake2b(text.encode(), digest_size=12).digest()


def text_hashes(paths):
    """The hashes of every document of <|endoftext|>-separated text files (missing files skipped)."""
    out = set()
    for p in paths:
        if Path(p).exists():
            for d in M.text_docs(p):
                if d:
                    out.add(hkey(d))
    return out


def parquet_texts(path, column, batch=1024):
    import pyarrow.parquet as pq
    for b in pq.ParquetFile(path).iter_batches(batch_size=batch, columns=[column]):
        yield from b.column(0).to_pylist()


def jsonl_rows(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


# ---------------------------------------------------------------- 13-word sequences of the evaluations

MASK = (1 << 64) - 1
_B = np.uint64(1_000_003)


def gram_hashes(ids, n=13):
    """A 64-bit hash of every n-word window: sum of ids[i + j] * B^(n - 1 - j), mod 2^64."""
    if len(ids) < n:
        return np.zeros(0, np.uint64)
    with np.errstate(over="ignore"):
        h = np.zeros(len(ids) - n + 1, np.uint64)
        for j in range(n):
            h = h * _B + ids[j:len(ids) - n + 1 + j]
    return h


_WCACHE = {}


def fast_word_ids(text):
    """The normalized words of a text (bench/tasks.py norm_words) as 63-bit ids (blake2b of the word), with a
    per-process cache of the words' ids (the words repeat; blake2b per word is the cost)."""
    ws = WORD.findall(text.lower())
    c = _WCACHE
    out = np.empty(len(ws), np.uint64)
    for i, w in enumerate(ws):
        v = c.get(w)
        if v is None:
            v = c[w] = int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), "little") >> 1
            if len(c) > 2_000_000:
                c.clear()
        out[i] = v
    return out


def eval_grams(tasks=TASKS):
    """Every evaluation item of data/tasks/*.jsonl (not data/tasks/train): its texts' 13-word hashes, as (sorted
    hashes, the item of each, every item's number of distinct hashes)."""
    from bench.tasks import item_texts
    hs, its = [], []
    for p in sorted(Path(tasks).glob("*.jsonl")):
        for it in jsonl_rows(p):
            h = np.unique(np.concatenate([gram_hashes(fast_word_ids(t)) for t in item_texts(it)] or
                                         [np.zeros(0, np.uint64)]))
            hs.append(h)
            its.append(np.full(len(h), len(its), np.int32))
    if not hs:
        return np.zeros(0, np.uint64), np.zeros(0, np.int32), np.zeros(0, np.int64)
    sizes = np.array([len(h) for h in hs], np.int64)
    g, first = np.unique(np.concatenate(hs), return_index=True)
    return g, np.concatenate(its)[first], sizes


GRAMS_CACHE = DATA_DIR / "next-pile2" / "tmp" / "eval_grams.npz"


def cached_eval_grams():
    """eval_grams(), cached in data/next-pile2/tmp (delete it to recompute)."""
    if GRAMS_CACHE.exists():
        z = np.load(GRAMS_CACHE)
        return z["grams"], z["items"], z["sizes"]
    g, it, sz = eval_grams()
    GRAMS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = GRAMS_CACHE.with_name(f"eval_grams.{os.getpid()}.npz")
    np.savez(tmp, grams=g, items=it, sizes=sz)
    os.replace(tmp, GRAMS_CACHE)
    return g, it, sz


# a document overlaps an evaluation item when it holds >= COVER of the item's 13-word sequences, or >= MAX_GRAMS of
# them (a long item: a recall evaluation's filler document copied whole). A single sequence is not enough: license
# notes, Bible verses and publishers' lists recur across books and web pages (measured: docs/web_data.md "next-pile2")
COVER, MAX_GRAMS = 0.5, 200


def overlaps(ev, g):
    """Whether hashes g cover an evaluation item (ev = eval_grams())."""
    grams, items, sizes = ev
    if not len(g) or not len(grams):
        return False
    g = np.unique(g)
    i = np.searchsorted(grams, g)
    i[i == len(grams)] = 0
    hit = items[i[grams[i] == g]]
    if not len(hit):
        return False
    u, c = np.unique(hit, return_counts=True)
    return bool(((c >= np.ceil(COVER * sizes[u])) | (c >= MAX_GRAMS)).any())


class Filter:
    """Drops a document whose text hash is excluded (already in data/mix / data/next / earlier in this source) or that
    overlaps an evaluation item (overlaps()); counts why."""

    def __init__(self, exclude=(), grams=None):
        self.seen = set(exclude)
        self.ev = cached_eval_grams() if grams is None else grams
        self.stats = dict(kept=0, excluded=0, eval_overlap=0)

    def __call__(self, d):
        k = hkey(d)
        if k in self.seen:
            self.stats["excluded"] += 1
            return False
        self.seen.add(k)
        if overlaps(self.ev, gram_hashes(fast_word_ids(d))):
            self.stats["eval_overlap"] += 1
            return False
        self.stats["kept"] += 1
        return True


def clean(t, min_chars=50):
    """A document with the special tokens' spellings removed (mix_data.doc), None when short."""
    return M.doc(t, dict(min_chars=min_chars))


def write_split(docs, train_path, valid_path, train_bytes, valid_bytes, keep):
    """The first documents passing keep() into valid_path until valid_bytes, the next into train_path until
    train_bytes; returns dict(train_bytes, train_docs, valid_bytes, valid_docs)."""
    st = dict(train_bytes=0, train_docs=0, valid_bytes=0, valid_docs=0)
    Path(train_path).parent.mkdir(parents=True, exist_ok=True)
    with open(f"{train_path}.part", "wb") as ft, open(f"{valid_path}.part", "wb") as fv:
        for d in docs:
            if d is None:
                continue
            d = d.replace(EOT, " ").strip()
            if not d or not keep(d):
                continue
            b = d.encode()
            split = "valid" if st["valid_bytes"] < valid_bytes else "train"
            (fv if split == "valid" else ft).write(b + EOT_B)
            st[f"{split}_bytes"] += len(b)
            st[f"{split}_docs"] += 1
            if st["train_bytes"] >= train_bytes:
                break
    Path(f"{train_path}.part").replace(train_path)
    Path(f"{valid_path}.part").replace(valid_path)
    return st
