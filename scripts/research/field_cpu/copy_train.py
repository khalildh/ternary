"""Train a causal integer copy gate on sparse next-token targets across the stream."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path

import numpy as np

from .pilot import Stream, ptr

WIDTH = 16
GAP = 1024


def probes(ids, positions):
    """Build a sparse offline index. Only completed, distant donors may vote."""
    a = ids.astype(np.int64)
    keys = (a[:-3] << 36) | (a[1:-2] << 18) | a[2:-1]
    wanted = keys[positions-3]
    hits = np.flatnonzero(np.isin(keys, np.unique(wanted), kind="sort"))
    buckets = {}
    for i in hits:
        if i+3 >= WIDTH:
            buckets.setdefault(keys[i], []).append(int(i+3))
    for pos, key in zip(positions, wanted):
        bucket = buckets.get(key, [])
        count = bisect_right(bucket, pos-GAP)
        if not count:
            yield None
            continue
        # Compare the oldest and most recent examples, even across millions of tokens.
        candidates = [bucket[0], bucket[count-1]]

        def score(end):
            size = 3
            while size < WIDTH and ids[end-size-1] == ids[pos-size-1]:
                size += 1
            return size

        size, end = max((score(i), i) for i in candidates)
        agree = count > 1 and ids[candidates[0]] == ids[candidates[1]]
        yield int(ids[end]), size, int(pos-end), count, int(agree)


def features(probe, base):
    copy, size, distance, count, agree = probe
    return np.array([1, agree, count == 1, count >= 8, distance >= 131072,
                     distance >= 1048576, copy == base] +
                    [size >= n for n in (4, 5, 6, 8, 12, 16)], dtype=np.int64)


def train(rows):
    """Pairwise perceptron, with averaged weights. Ignore uninformative ties."""
    w = np.zeros(13, dtype=np.int64)
    total = np.zeros_like(w)
    updates = 0
    for base, target, probe in rows:
        if probe:
            label = int(probe[0] == target) - int(base == target)
            x = features(probe, base)
            if label and label * (w @ x) <= 0:
                w += label*x
                updates += 1
        total += w
    return total, updates


def evaluate(rows, weights):
    exact = dict(base=0, copy=0, threshold8=0, learned=0)
    distances = []
    choices = 0
    for base, target, probe in rows:
        copy = probe[0] if probe else base
        choose = probe is not None and weights @ features(probe, base) > 0
        if probe:
            distances.append(probe[2])
        choices += int(choose and copy != base)
        for name, prediction in zip(exact, (base, copy, copy if probe and probe[1] >= 8 else base,
                                            copy if choose else base)):
            exact[name] += int(prediction == target)
    return dict(samples=len(rows), hits=len(distances), overrides=choices,
                max_distance=max(distances, default=0), exact=exact)


def run(model, library, source, out):
    ids = np.fromfile(source, "<i4")
    if len(ids) < 8192 or ids.min() < 0 or ids.max() >= 177147:
        raise ValueError("invalid input")
    positions = np.arange(2047, len(ids), 2048)
    stream = Stream(model, library)
    rows = []
    for pos, probe in zip(positions, probes(ids, positions), strict=True):
        base = stream.lib.stream_next(ptr(ids[pos-WIDTH:pos]), WIDTH)
        if base < 0:
            raise RuntimeError("prediction failed")
        rows.append((base, int(ids[pos]), probe))
    split = len(rows)*3//4
    weights, updates = train(rows[:split])
    full, all_updates = train(rows)
    report = dict(tokens=len(ids), train_samples=split, updates=updates,
                  weights=weights.tolist(), test=evaluate(rows[split:], weights),
                  refit_updates=all_updates, refit_weights=full.tolist())
    out.write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "library", "source", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
