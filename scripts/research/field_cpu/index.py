"""Build a searchable next6 archive, or append new documents in input order."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from .pilot import encode, tokenizer

MAGIC = b"TERNIDX1"
VOCAB = 177147
BATCH = 1 << 22
MAX = 2**31 - 1


def segments(path):
    """Yield read-only token arrays. Old segments never need re-tokenization."""
    raw = np.memmap(path, dtype="<u4", mode="r")
    if raw[:2].tobytes() != MAGIC or len(raw) == 2:
        raise ValueError("invalid archive")
    p = 2
    while p < len(raw):
        n = int(raw[p])
        end = p + 2 + 2 * n + VOCAB
        if not n or end > len(raw) or raw[p+1+n] or raw[p+1+n+VOCAB] != n:
            raise ValueError("invalid segment")
        yield raw[p+1:p+1+n]
        p = end


def build(path, batches, append=False):
    """Publish atomically. One writer per archive. Postings are stable within each segment."""
    if not append and path.exists():
        raise FileExistsError(path)
    total = sum(map(len, segments(path))) if append else 0
    before = total
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as dst:
        tmp = Path(dst.name)
    try:
        with tmp.open("wb") as f:
            if append:
                with path.open("rb") as old:
                    shutil.copyfileobj(old, f)
            else:
                f.write(MAGIC)
            for ids in batches:
                ids = np.asarray(ids)
                if not ids.size:
                    continue
                if (ids.ndim != 1 or ids.dtype.kind not in "iu" or ids.min() < 0
                        or ids.max() >= VOCAB or total + len(ids) > MAX):
                    raise ValueError("invalid token batch or stream too long")
                total += len(ids)
                ids = ids.astype("<u4", copy=False)
                offsets = np.bincount(ids, minlength=VOCAB).cumsum(dtype="<u4")
                f.write(len(ids).to_bytes(4, "little"))
                ids.tofile(f)
                f.write(bytes(4))
                offsets.tofile(f)
                np.argsort(ids, kind="stable").astype("<u4").tofile(f)
            if total == before:
                raise ValueError("no new tokens")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return total


def batches(paths, model, workers):
    if model is None:
        for path in paths:
            if path.stat().st_size % 4:
                raise ValueError("partial int32")
            with path.open("rb") as f:
                while (ids := np.fromfile(f, "<i4", count=BATCH)).size:
                    yield ids
        return
    tok = tokenizer(model)

    def document(path):
        return encode(tok, path.read_text(encoding="utf8") + "\n\n")

    paths = iter(paths)
    pending = []
    with ThreadPoolExecutor(workers) as pool:
        while group := list(islice(paths, workers)):
            for ids in pool.map(document, group):
                pending.extend(ids)
                while len(pending) >= BATCH:
                    yield pending[:BATCH]
                    del pending[:BATCH]
    if pending:
        yield pending


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+", help="raw little-endian int32 files, or UTF-8 with --model")
    parser.add_argument("--model", type=Path, help="pinned next6 tokenizer directory for text")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    count = build(args.index, batches(args.inputs, args.model, args.workers), args.append)
    print(f"{count} searchable tokens, {args.index.stat().st_size} bytes, {time.monotonic()-start:.3f}s")
