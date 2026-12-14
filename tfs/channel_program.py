"""Induce byte permutations with optional per-output inversion, then compose them."""
import numpy as np

from .tensor_frontier import compile_search, solve_compiled
from .tensor_recurrence import Graph


def decoder(width, *, goal=None):
    """Identify each output's unique source and polarity from two calibration rows."""
    if not 1 <= width <= 128:
        raise ValueError("expected 1 to 128 calibration bytes")
    ids = np.arange(width, dtype=np.int64)
    probes = np.stack((ids, (73*ids+131) % 256))
    g = Graph()
    g.meta["probes"] = probes.tolist()
    op, c = g.op, g.const
    zero, one = c(0), c(1)
    replies = g.state("replies", np.zeros_like(probes))
    g.outputs["replies"] = replies

    def equal(a, b):
        return op("sub", one, op("sign", op("abs", op("sub", a, b))))

    def match(signature):
        same = equal(op("expand", replies, axis=2), c(signature[:, None, :]))
        return equal(op("sum", same, axis=0), c(len(probes)))

    direct, inverse = match(probes), match(255-probes)
    links = op("add", direct, inverse)
    counts = op("pack", op("sum", links, axis=0), op("sum", links, axis=1))
    valid = equal(op("sum", equal(counts, one), axis=0), c(2*width))
    # Invalid tools act as identity during search and add no new states.
    source = op("where", valid, op("matmul", links, c(ids)), c(ids))
    invert = op("where", valid, op("sum", inverse, axis=1), zero)
    g.observers.update(valid=valid, source=source, invert=invert)
    if goal is not None:
        if not goal["valid"].item() or len(goal["source"]) != width:
            raise ValueError("invalid verification goal")
        same = op("mul", equal(source, c(goal["source"])), equal(invert, c(goal["invert"])))
        g.observers["verified"] = op("mul", valid, equal(op("sum", same, axis=0), c(width)))
    return g


def identify(graph, read):
    rows = []
    for probe in graph.meta["probes"]:
        reply = read(bytes(probe))
        if not isinstance(reply, bytes) or len(reply) != len(probe):
            raise ValueError("unexpected reply size")
        rows.append(np.frombuffer(reply, np.uint8))
    return graph(dict(replies=np.array(rows, np.int64)))[1]


def compile_program(rules, goal, capacity=128):
    """Search over complete signed index maps instead of sample byte values."""
    if not rules or not goal["valid"].item():
        raise ValueError("missing tools or unsupported goal")
    width = len(goal["source"])
    if any(len(r["source"]) != width for r in rules):
        raise ValueError("inconsistent calibration widths")
    g = compile_search(len(rules), capacity, width)
    g.initial["table"][0] = np.arange(width)
    g.initial["goal"][:] = np.where(goal["invert"], 255-goal["source"], goal["source"])
    op, c = g.op, g.const
    action = g.observers["action"]
    issued = op("sign", op("add", action, c(1)))
    indices = op("take", c(np.stack([r["source"] for r in rules])), action)
    flips = op("take", c(np.stack([r["invert"] for r in rules])), action)
    values = op("take", op("pack", g.observers["request"]), indices)
    result = op("where", flips, op("sub", c(255), values), values)
    packed = op("cast", op("pack", result), dtype="int16")
    g.outputs["result"] = op("where", issued, packed, g.outputs["result"])
    g.outputs["valid"] = op("maximum", issued, g.outputs["valid"])
    return g


def solve(graph):
    return solve_compiled(graph, "channel")
