"""Offline conversion of actor wire exports to the shared native circuit format.

No actor behavior runs here. This reads serialized graph operands, preserves each
trit, and packages them for the Tern/Metal execution engine.
"""
from pathlib import Path

import numpy as np

from .native import write_artifact


def normalize(source, output, capacity=1):
    source = Path(source)
    read = lambda name: np.load(source / (name + ".npy"))
    meta = read("meta")
    if len(meta) < 5 or int(meta[0]) != 1:
        raise ValueError("actor controller export: unsupported metadata")
    ow, od = read("op_w"), read("op_d")
    left, gate = [[] for _ in ow], [[] for _ in ow]
    for r, w, a in read("op_l").reshape(-1, 3):
        left[int(r)].append((int(w), int(a)))
    for r, w, a in read("op_g").reshape(-1, 3):
        gate[int(r)].append((int(w), int(a)))
    return write_artifact(output, wires=int(meta[1]),
                          constants=list(zip(read("const_w"), read("const_v"))),
                          operations=[(int(d), int(w), l, g) for d, w, l, g in zip(od, ow, left, gate)],
                          inputs=read("input_w"), outputs=read("output_w"), capacity=capacity,
                          kind="actor-control")
