"""Verify the archive, compressed field and scored questions at a benchmark milestone."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .pilot import MILESTONES

# LP64 layout in stream.c, little endian. Metadata and sums use 64 bits.
LAYER = np.dtype([("raw", "<i4", (41, 1536)), ("sums", "<i8", (8, 1536)), ("mass", "<i8", (8,))])
STATE = np.dtype([("seen", "<i8"), ("layers", LAYER, (12,))])


def validate_state(data, seen):
    if len(data) != STATE.itemsize:
        raise ValueError("unexpected state size")
    field = np.frombuffer(data, dtype=STATE)[0]
    if int(field["seen"]) != seen or not 128 <= seen <= 2147483647 or seen % 128:
        raise ValueError("unexpected field length")
    layers = field["layers"]
    mass = layers["mass"]
    if np.any(mass < 0) or np.any(mass > seen) or np.any(mass.sum(axis=1) != seen - 33):
        raise ValueError("lost or duplicated positions")
    sums = layers["sums"]
    if np.any(np.abs(layers["raw"].astype(np.int64)) >= 2**20):
        raise ValueError("invalid pre-rotation activations")
    count = mass[..., None]
    bound = count * (2**20 - 1)
    if np.any(sums > bound) or np.any(sums < -bound):
        raise ValueError("invalid centroid sums")
    means = np.sign(sums) * ((np.abs(sums) + count // 2) // np.maximum(1, count))
    if np.any((count > 0) & (means != layers["raw"][:, 1:9])):
        raise ValueError("inconsistent centroids")
    return layers


def audit(out, seen, short=False, weighted=False):
    state = (out / f"{seen}.state").read_bytes()
    layers = validate_state(state, seen)
    digest = hashlib.sha256()
    with (out / "input.i32").open("rb") as src, (out / "archive.i32").open("rb") as archive:
        for i in range(0, seen, 65536):
            size = min(65536, seen-i)*4
            raw = src.read(size)
            if len(raw) != size or raw != archive.read(size):
                raise ValueError("token mismatch")
            digest.update(raw)
    tag = f"{seen}.short" if short else str(seen)
    if weighted:
        tag += ".weighted"
    scores = json.loads((out / f"{tag}.json").read_text())
    if (scores["seen"] != seen or scores["state_sha256"] != hashlib.sha256(state).hexdigest()
            or scores["state_bytes"] != len(state) or scores["archive_bytes"] != seen*4):
        raise ValueError("score provenance mismatch")
    cases = [case for case in json.loads((out / "cases.json").read_text())
             if case["position"] + case["length"] <= seen]
    if len(cases) != scores["cases"] or set(scores["modes"]) != {"auto", "none", "wrong", "archive"}:
        raise ValueError("missing questions or controls")
    for run in scores["modes"].values():
        for case, row in zip(cases, run["rows"], strict=True):
            pos = case["position"]
            if (row["expected"] != case["answer"] or row["position"] != pos
                    or row["correct"] != (row["predicted"] == case["answer"])
                    or row["retrieved"] != (pos <= row["match"] < pos + case["length"])):
                raise ValueError("invalid row")
        if (sum(r["retrieved"] for r in run["rows"]) != run["matched"]
                or sum(r["correct"] for r in run["rows"]) != run["exact"]):
            raise ValueError("invalid totals")
    return dict(seen=seen, input_sha256=digest.hexdigest(), field_sha256=scores["state_sha256"],
                compressed_per_layer=int(layers["mass"][0].sum()), bytes=len(state),
                archive_bytes=seen*4, cases=len(cases),
                matched=scores["modes"]["auto"]["matched"],
                exact={k: v["exact"] for k, v in scores["modes"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("seen", type=int, choices=MILESTONES, nargs="?")
    args = p.parse_args()
    for n in ([args.seen] if args.seen else MILESTONES):
        print(json.dumps(audit(args.out, n)))
