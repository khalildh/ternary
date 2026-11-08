"""Offline conversion of actor wire exports to the shared native circuit format.

No actor behavior runs here. This reads serialized graph operands, preserves each
trit, and packages them for the Tern/Metal execution engine.
"""
from pathlib import Path

import numpy as np

from .native import write_artifact


class WireGraph:
    """Offline exact graph evaluator for trace certification/data capture.

    This knows only integer sparse ReGLU operands. Production execution uses the
    shared Tern/Metal runner; no actor transition is implemented in this class.
    """
    def __init__(self, directory):
        directory = Path(directory)
        read = lambda name: np.load(directory / (name + ".npy"))
        meta = read("meta")
        self.wires, self.inputs, self.outputs = int(meta[1]), read("input_w"), read("output_w")
        self.cw, self.cv = read("const_w"), read("const_v")
        ow, od = read("op_w"), read("op_d")
        left, gate = read("op_l").reshape(-1, 3), read("op_g").reshape(-1, 3)
        self.layers = []
        for depth in range(1, int(meta[4]) + 1):
            ops = np.flatnonzero(od == depth)
            local = np.full(len(ow), -1, np.int64)
            local[ops] = np.arange(len(ops))
            terms = []
            for table in (left, gate):
                selected = table[local[table[:, 0]] >= 0]
                terms.append((local[selected[:, 0]], selected[:, 1], selected[:, 2]))
            self.layers.append((ow[ops], *terms))

    def step(self, inputs):
        inputs = np.asarray(inputs, np.int64)
        if inputs.shape != (len(self.inputs),):
            raise ValueError("wire graph input map differs")
        values = np.zeros(self.wires, np.int64)
        values[self.cw], values[self.inputs] = self.cv, inputs
        for output, left, gate in self.layers:
            a, b = np.zeros(len(output), np.int64), np.zeros(len(output), np.int64)
            np.add.at(a, left[0], left[2] * values[left[1]])
            np.add.at(b, gate[0], gate[2] * values[gate[1]])
            values[output] = a * np.maximum(b, 0)
        return values[self.outputs]


def normalize(source, output, capacity=1, *, feature_wires=(), features=None, token_input=None):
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
                          feature_wires=feature_wires, features=features, token_input=token_input,
                          kind="actor-control")
