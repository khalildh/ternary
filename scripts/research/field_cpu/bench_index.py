"""Compare the scan and index at every checkpoint using existing pilot queries."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
from statistics import median
import time

from .pilot import MILESTONES


def bench(lib, run, index, repeats=3):
    lib.field_restore.restype = lib.field_search.restype = ct.c_int64
    lib.field_index_open.restype = lib.field_lookup.restype = ct.c_int64
    if lib.field_open(os.fsencode(run / "model.bin")):
        raise RuntimeError("model load failed")
    archive = os.fsencode(run / "archive.i32")
    report = []
    for n in MILESTONES:
        if (lib.field_restore(os.fsencode(run / f"{n}.state")) != n or
                lib.field_index_open(os.fsencode(index), ct.c_int64(n)) != n):
            raise RuntimeError("checkpoint or archive load failed")
        for tag in ("", ".short", ".short.weighted"):
            path = run / f"{n}{tag}.queries"
            if not path.exists():
                if tag and n < 4000000:
                    continue
                raise FileNotFoundError(path)
            prompts = [list(map(int, row.split(","))) for row in path.read_text().splitlines()]
            weighted = int(tag.endswith("weighted"))

            def measure(indexed):
                t = time.perf_counter()
                positions = []
                for query in prompts:
                    lib.field_reset_query()
                    for token in query:
                        if lib.field_add(token):
                            raise ValueError("bad query")
                    at = lib.field_lookup(weighted) if indexed else lib.field_search(archive, weighted)
                    if at < -1:
                        raise RuntimeError("search failed")
                    positions.append(at)
                return positions, (time.perf_counter() - t) * 1000

            scan, lookup = [], []
            for _ in range(repeats):
                expected, a = measure(False)
                actual, b = measure(True)
                if expected != actual:
                    raise ValueError(f"position mismatch at {path}")
                scan.append(a)
                lookup.append(b)
            report.append(dict(tokens=n, variant=tag or "standard", questions=len(prompts),
                               scan_ms=round(median(scan), 3), index_ms=round(median(lookup), 3)))
    lib.field_index_close()
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("index", type=Path)
    args = p.parse_args()
    print(json.dumps(bench(ct.CDLL(str(args.library.resolve())), args.run, args.index), indent=2))
