"""Check the selected native backend against the pinned unbatched integer decoder."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from .pilot import Stream, ptr


def check(model, library):
    stream = Stream(model, library)
    lib = stream.lib
    block = lib.stream_block()
    ids = np.random.default_rng(47).integers(0, 177147, block * 2, dtype=np.int32)
    for offset in (0, block):
        for n in (1, 15, 16, 17, block):
            mismatch = lib.stream_check(ptr(ids[offset:]), n)
            if mismatch:
                raise ValueError(f"residual mismatch at {offset}+{mismatch} of {n}")
        if lib.stream_ingest(ptr(ids[offset:]), block):
            raise RuntimeError("ingestion failed")
    print(f"block={block} residual checks passed, snapshot {hashlib.sha256(stream.snapshot()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    check(args.model, args.library)
