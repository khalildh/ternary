"""Write aligned causal retrieval examples for hybrid_int_train.tern."""
import argparse
import json
from pathlib import Path

import numpy as np

from .copy_train import probes, WIDTH


def build(source, out):
    ids = np.fromfile(source, "<i4")
    if len(ids) < 8192 or len(ids) % 256 or ids.min() < 0 or ids.max() >= 177147:
        raise ValueError("expected whole 256-token groups of next6 IDs")
    out.mkdir(exist_ok=False)
    positions = np.arange(64, len(ids), 64)
    distances = np.zeros(len(positions), dtype=np.int64)
    for i, probe in enumerate(probes(ids, positions)):
        if probe:
            distances[i] = probe[2]
    split = len(ids)*3//4
    meta = dict(dtype="uint32", vocab_size=177147, split=split, window=128)
    for name, subset in (("train", positions < split), ("valid", positions >= split)):
        pos = positions[subset]
        dist = distances[subset]
        # The donor consists of 16 matched-context tokens and 32 historical
        # continuation tokens. Fall back to the preceding local text on misses.
        start = np.where(dist, pos-dist-WIDTH, pos-64)
        if np.any(start < 0) or np.any(start+48 > pos-WIDTH):
            raise ValueError("invalid donor")
        rows = np.empty((len(pos), 128), dtype="<u4")
        rows[:, :48] = ids[start[:, None] + np.arange(48)]
        rows[:, 48:] = ids[pos[:, None] + np.arange(-WIDTH, 64)]
        mask = np.zeros_like(rows, dtype="u1")
        mask[:, 64:] = 1
        # Tern reads T+1 IDs. The extra target is masked even for the last row.
        np.append(rows, np.uint32(0)).tofile(out / f"{name}.bin")
        np.append(mask, np.uint8(0)).tofile(out / f"{name}.mask.bin")
        np.save(out / f"{name}.starts.npy", np.arange(len(pos), dtype="<i8")*128)
        np.save(out / f"{name}.distance.npy", dist)
        meta[name] = dict(rows=len(pos), targets=int(mask.sum()), retrieved=int(np.count_nonzero(dist)),
                          max_distance=int(dist.max()), over_million=int((dist >= 1000000).sum()))
    (out / "meta.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    build(**vars(p.parse_args()))
