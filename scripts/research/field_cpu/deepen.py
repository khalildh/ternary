"""Advance a recurrent checkpoint over complete blocks in an append-only token index."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .index import segments
from .pilot import Stream, atomic, ptr


def advance(stream, index, folder):
    """One writer. Publish a manifest last, so interruption leaves a usable checkpoint."""
    folder.mkdir(parents=True, exist_ok=True)
    latest = folder / "latest.json"
    block = stream.lib.stream_block()
    previous = json.loads(latest.read_text()) if latest.exists() else None
    start = previous["seen"] if previous else 0
    slot = previous["slot"] if previous else 0
    if slot not in (0, 1):
        raise ValueError("invalid checkpoint slot")
    if previous:
        checkpoint = folder / f"field-{slot}.state"
        if (previous["block"] != block or
                hashlib.sha256(checkpoint.read_bytes()).hexdigest() != previous["state"]):
            raise ValueError("checkpoint format or digest mismatch")
        stream.load(checkpoint)
    if stream.lib.stream_seen() != start:
        raise ValueError("unexpected stream position")
    digest = hashlib.sha256()
    pos = 0
    tail = np.empty(0, "<u4")
    for chunk in segments(index):
        old = min(len(chunk), max(0, start - pos))
        digest.update(chunk[:old])
        pos += old
        if pos < start:
            continue
        if previous and pos == start and digest.hexdigest() != previous["tokens"]:
            raise ValueError("indexed prefix changed")
        # Carry partial blocks across segment boundaries. At most one
        # complete block is copied for this join.
        chunk = chunk[old:]
        while len(chunk):
            if len(tail):
                take = min(len(chunk), block - len(tail))
                batch = np.concatenate((tail, chunk[:take]))
            else:
                take = min(32768, len(chunk))
                if take >= block:
                    take -= take % block
                batch = chunk[:take]
            chunk = chunk[take:]
            if len(batch) < block:
                tail = batch.copy()
                break
            tail = tail[:0]
            if stream.lib.stream_ingest(ptr(batch.view("<i4")), len(batch)):
                raise ValueError("stream ingest failed")
            digest.update(batch)
            pos += len(batch)
            if stream.lib.stream_seen() != pos:
                raise ValueError("stream length mismatch")
            snapshot = stream.snapshot()
            slot = 1 - slot
            atomic(folder / f"field-{slot}.state", snapshot)
            info = dict(slot=slot, block=block, seen=pos, tokens=digest.hexdigest(),
                        state=hashlib.sha256(snapshot).hexdigest())
            atomic(latest, json.dumps(info).encode())
    if pos < start:
        raise ValueError("index shorter than checkpoint")
    return dict(checkpoint=f"field-{slot}.state" if pos else None, seen=pos, ingested=pos-start, pending=len(tail))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("index", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    stream = Stream(args.model, args.library)
    t0 = time.monotonic()
    print(advance(stream, args.index, args.folder), time.monotonic()-t0)
