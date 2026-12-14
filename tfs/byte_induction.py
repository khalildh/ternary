"""Induce a one-byte-context transducer from opaque prefix observations."""
import numpy as np

from .tensor_recurrence import Graph


def discovery(symbols, width):
    """Derive the emission for each (previous, current) pair in one graph."""
    if not 1 <= symbols <= 256 or not 1 <= width <= 256:
        raise ValueError("invalid observation dimensions")
    g = Graph()
    op, c = g.op, g.const
    # Probe order is empty, singles, then pairs in row-major order.
    replies = g.state("replies", np.zeros((1+symbols+symbols**2, width), np.int64))
    g.outputs["replies"] = replies
    prefix = op("take", replies, c(np.repeat(np.arange(symbols+1), symbols)))
    extended = op("take", replies, c(np.arange(1, 1+symbols+symbols**2)))
    length = op("sum", op("sign", prefix), axis=1, keepdims=True)
    mismatch = op("mul", op("sign", prefix), op("abs", op("sub", prefix, extended)))
    offsets = op("add", length, c(np.arange(width)))
    valid = op("maximum", c(0), op("sign", op("sub", c(width), offsets)))
    indices = op("add", c(np.arange(symbols*(symbols+1))[:, None]*width),
                 op("mul", valid, offsets))
    tail = op("take", op("reshape", extended, shape=[-1]), indices)
    g.observers.update(emissions=op("mul", valid, tail),
                       invalid=op("max", op("max", mismatch, axis=1), axis=0))
    return g


def validate(alphabet, width):
    if not isinstance(alphabet, bytes) or not alphabet or len(set(alphabet)) != len(alphabet):
        raise ValueError("expected unique byte alphabet")
    if type(width) is not int or not 1 <= width <= 256:
        raise ValueError("invalid emission width")


def compile_filter(alphabet, responses, width=8):
    validate(alphabet, width)
    n = len(alphabet)
    learn = discovery(n, width)
    state = learn.fresh()
    if len(responses) != len(state["replies"]) or responses[0] != b"":
        raise ValueError("expected complete observations and empty initial output")
    for row, data in zip(state["replies"], responses):
        if not isinstance(data, bytes) or len(data) > width:
            raise ValueError("invalid observation or output too wide")
        row[:len(data)] = np.frombuffer(data, np.uint8).astype(np.int64)+1
    obs = learn(state)[1]
    if obs["invalid"].item():
        raise ValueError("tool rewrites a prior prefix")

    g = Graph()
    op, c = g.op, g.const
    lookup = np.full(256, -1, np.int64)
    lookup[list(alphabet)] = np.arange(n)
    x = g.state("input", np.zeros(1, np.int64))
    g.outputs["input"] = x
    ids = op("take", c(lookup), x)
    # The first symbol uses the start row. Remaining symbols use their left neighbor.
    previous = op("pack", c([0]), op("add", c(1), ids))
    position = op("pack", ids, c([0]))
    safe = op("maximum", c(0), position)
    index = op("add", op("mul", previous, c(n)), safe)
    g.observers.update(output=op("take", c(obs["emissions"]), index),
                       unknown=op("max", op("sign", op("maximum", c(0), op("sub", c(0), position))), axis=0))
    return g


def infer(alphabet, invoke, checks=(), width=8):
    validate(alphabet, width)
    singles = [bytes([i]) for i in alphabet]
    probes = [b"", *singles, *(x+y for x in singles for y in singles)]
    graph = compile_filter(alphabet, [invoke(x) for x in probes], width)
    for data in checks:
        if apply(graph, data) != invoke(data):
            raise ValueError("longer input contradicts learned transitions")
    return graph


def apply(graph, data):
    _, obs = graph(dict(input=np.frombuffer(data, np.uint8).astype(np.int64)))
    if obs["unknown"].item():
        raise ValueError("unseen byte")
    # Discard the extra terminal lookup used to align previous and current.
    output = obs["output"][:-1]
    return (output[output > 0]-1).astype(np.uint8).tobytes()
