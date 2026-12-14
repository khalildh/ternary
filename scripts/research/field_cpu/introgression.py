"""Pack a frozen field plus selectively retained token spans into the original byte budget."""
import argparse
import hashlib
import heapq
from pathlib import Path

import numpy as np

from .audit import STATE, validate_state

# Each layer frees 8 * 1536 * 2 bytes. Keep the original layer stride.
SLOTS = 170
LAYERS = 12
CAPACITY = SLOTS * LAYERS
SPAN = 32
SLOT = np.dtype([("pos", "<u4"), ("ids", "<i4", SPAN)])
TAG = b"TRNPRO01"
PACKED = 8 * 1536 * 6
MAX_SEEN = 1 << 26


def candidates(ids, chunk=65536):
    """Emit a match once, when the second occurrence ends. Overlap is bounded."""
    for start in range(0, len(ids), chunk):
        base = max(0, start - 64)
        block = ids[base:start+chunk]
        for d in range(9, SPAN):
            if len(block) <= d:
                break
            same = block[:-d] == block[d:]
            runs = np.flatnonzero(np.diff(np.r_[False, same, False])).reshape(-1, 2)
            for a, b in runs[runs[:, 1] - runs[:, 0] >= 8]:
                # Ignore overlapping loops and immediately adjacent duplicates.
                size = int(b - a)
                end = base + int(b) + d
                if size >= d or size + d > SPAN or end < start or end < SPAN:
                    continue
                if end == start + chunk and end < len(ids):
                    continue  # handled with the next chunk's overlap
                distinct = len(set(block[a:b]))
                if distinct >= 5:
                    yield (distinct + size, end - SPAN)


def select(ids, capacity=CAPACITY, chunk=65536):
    """Prefer longer, diverse repeats. Recency breaks ties. Bound the heap."""
    heap = []
    retained = set()
    for item in candidates(ids, chunk):
        if item in retained:
            continue
        if len(heap) == capacity:
            if item <= heap[0]:
                continue
            retained.remove(heapq.heappop(heap))
        heapq.heappush(heap, item)
        retained.add(item)
    return sorted({pos for _, pos in heap})


def pack(data, ids, starts):
    """Negative count distinguishes this format from the ordinary decoder."""
    seen = len(ids)
    if seen > MAX_SEEN or len(starts) > CAPACITY:
        raise ValueError("field capacity exceeded")
    layers = validate_state(data, seen)
    result = bytearray(data)
    out = np.frombuffer(result, STATE)[0]
    out["seen"] = -seen
    for l, layer in enumerate(out["layers"]):
        # 26 bits of mass times a signed 21-bit activation fit signed 48 bits.
        raw = layer["sums"].view("u1").reshape(-1)
        raw[:PACKED] = layers[l]["sums"].view("u1").reshape(-1, 8)[:, :6].flatten()
        raw[PACKED:] = 0
        raw[PACKED:PACKED+8] = np.frombuffer(TAG, "u1")
        slots = np.frombuffer(raw, SLOT, count=SLOTS, offset=PACKED+8)
        for slot, pos in zip(slots, starts[l*SLOTS:(l+1)*SLOTS]):
            if not 0 <= pos <= seen - SPAN:
                raise ValueError("span outside checkpoint")
            slot["pos"] = pos + 1
            slot["ids"] = ids[pos:pos+SPAN]
    return bytes(result)


def unpack(data):
    """Recover the original resumable state without rounding any centroid."""
    result = bytearray(data)
    out = np.frombuffer(result, STATE)[0]
    out["seen"] = -int(out["seen"])
    for layer in out["layers"]:
        raw = layer["sums"].view("u1").reshape(-1)
        if raw[PACKED:PACKED+8].tobytes() != TAG:
            raise ValueError("bad packed field")
        words = raw[:PACKED].reshape(-1, 6).copy()
        full = raw.reshape(-1, 8)
        full[:, :6] = words
        full[:, 6:] = np.where(words[:, 5:6] >= 128, 255, 0)
    validate_state(result, int(out["seen"]))
    return bytes(result)


def build(state, tokens, dest, random=False):
    data = state.read_bytes()
    seen = int.from_bytes(data[:8], "little", signed=True)
    if not SPAN <= seen <= MAX_SEEN:
        raise ValueError("bad checkpoint length")
    ids = np.memmap(tokens, mode="r", dtype="<i4", shape=(seen,))
    starts = select(ids)
    if random:
        starts = sorted(np.random.default_rng(20261214).choice(seen-SPAN+1, len(starts), replace=False))
    packed = pack(data, ids, starts)
    if unpack(packed) != data:
        raise RuntimeError("checkpoint round trip failed")
    with dest.open("xb") as f:
        f.write(packed)
    print(seen, len(starts), len(packed), hashlib.sha256(packed).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("state", "tokens", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--random", action="store_true")
    build(**vars(p.parse_args()))
