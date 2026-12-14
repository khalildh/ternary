"""Run a learned actor episode with durable observations in a packed field."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import introgression as field, world_memory
from .goal_actor import Graph, solve

MAGIC = b"TRNWLD01"
OFFSET = field.PACKED + len(field.TAG) + field.SLOTS * field.SLOT.itemsize
LENGTH = len(MAGIC) + 64 + world_memory.SIZE


def tails(data):
    if len(data) != field.STATE.itemsize:
        raise ValueError("bad snapshot length")
    field.unpack(data)
    for layer in np.frombuffer(data, field.STATE)[0]["layers"]:
        yield layer["sums"].view("u1").reshape(-1)[OFFSET:]


def read(data, world):
    record = b"".join(t.tobytes() for t in tails(data))[:LENGTH]
    if record == bytes(LENGTH):
        return np.full(world_memory.SIZE, world_memory.UNKNOWN, np.int8)
    if (not record.startswith(MAGIC + bytes.fromhex(world))
            or hashlib.sha256(record[:-32]).digest() != record[-32:]):
        raise ValueError("incompatible or damaged world memory")
    memory = np.frombuffer(record, np.int8, world_memory.SIZE, len(MAGIC)+32).copy()
    world_memory.validate(memory)
    return memory


def write(data, world, memory):
    read(data, world)
    world_memory.validate(memory)
    payload = MAGIC + bytes.fromhex(world) + memory.tobytes()
    record = np.frombuffer(payload + hashlib.sha256(payload).digest(), "u1")
    out = bytearray(data)
    for tail in tails(out):
        chunk = record[:len(tail)]
        tail[:len(chunk)] = chunk
        record = record[len(chunk):]
        if not record.size:
            return bytes(out)
    raise ValueError("insufficient snapshot space")


def episode(graph, data, task):
    world = graph.meta["world"]
    state = world_memory.initial(graph, memory=read(data, world), **task)
    row, memory = solve(graph, state, return_memory=True)
    return row, write(data, world, memory)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("graph", "snapshot", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("task", type=json.loads)
    args = p.parse_args()
    row, updated = episode(Graph.load(args.graph), args.snapshot.read_bytes(), args.task)
    with args.out.open("xb") as f:
        f.write(updated)
    print(json.dumps(row))
