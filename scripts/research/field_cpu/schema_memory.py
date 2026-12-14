"""Keep named action models beside numeric observations in the packed field."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tfs.relational_world import compile_task, fit, solve
from .world_snapshot import LENGTH, tails

MAGIC = b"TRNSCH01"


def regions(data):
    skip = LENGTH
    for tail in tails(data):
        if skip < len(tail):
            yield tail[skip:]
        skip = max(0, skip-len(tail))


def load(data):
    record = b"".join(part.tobytes() for part in regions(data))
    if not any(record):
        return {}
    if not record.startswith(MAGIC) or hashlib.sha256(record[:-32]).digest() != record[-32:]:
        raise ValueError("damaged schema memory")
    models = json.loads(record[len(MAGIC):-32].rstrip(b"\0"))
    if not isinstance(models, dict):
        raise ValueError("invalid schema memory")
    return models


def store(data, name, model):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("expected a world name")
    models = load(data)
    models[name] = model
    out = bytearray(data)
    parts = list(regions(out))
    size = sum(map(len, parts))-32
    payload = MAGIC + json.dumps(models, sort_keys=True, separators=(",", ":")).encode()
    if len(payload) > size:
        raise ValueError("schema memory full")
    payload = payload.ljust(size, b"\0")
    record = np.frombuffer(payload + hashlib.sha256(payload).digest(), "u1")
    for part in parts:
        part[:] = record[:len(part)]
        record = record[len(part):]
    return bytes(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("name")
    cmd = p.add_subparsers(dest="command", required=True)
    learn = cmd.add_parser("learn")
    learn.add_argument("observations", type=Path)
    learn.add_argument("out", type=Path)
    plan = cmd.add_parser("plan")
    plan.add_argument("task", type=Path)
    args = p.parse_args()
    data = args.snapshot.read_bytes()
    if args.command == "learn":
        updated = store(data, args.name, fit(json.loads(args.observations.read_text())))
        with args.out.open("xb") as f:
            f.write(updated)
    else:
        task = json.loads(args.task.read_text())
        print(json.dumps(solve(compile_task(load(data)[args.name], task))))
