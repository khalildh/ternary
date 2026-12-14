"""Infer an integer affine edit from observations and apply it to fresh values."""
import numpy as np

from .tensor_recurrence import Graph


def train(pairs):
    """Fit y = m*x + b for integer m in [0, 16], allowing negative offsets."""
    if not pairs or any(len(pair) != 2 for pair in pairs) or any(
            type(n) is not int or not 0 <= n <= 999999
            for pair in pairs for n in pair):
        raise ValueError("expected bounded numeric observations")
    x, y = zip(*pairs)
    g = Graph()
    op, c = g.op, g.const
    current = g.state("current", np.zeros(1, np.int64))
    g.outputs["current"] = current
    slopes = c(np.arange(17, dtype=np.int64))
    offsets = op("sub", c(np.array(y)[:, None]), op("mul", c(np.array(x)[:, None]), slopes))
    bias = op("take", offsets, c(0))
    deviation = op("max", op("abs", op("sub", offsets, bias)), axis=0)
    hits = op("sub", c(1), op("sign", deviation))
    predictions = op("add", op("mul", current, slopes), bias)
    g.observers.update(count=op("sum", hits, axis=0),
                       value=op("matmul", hits, predictions))
    count = g(g.fresh())[1]["count"].item()
    if count != 1:
        raise ValueError("need a distinct input" if count else "inconsistent numeric edits")
    return g


def predict(graph, value):
    if type(value) is not int or not 0 <= value <= 999999:
        raise ValueError("invalid current value")
    obs = graph(dict(current=np.array([value], np.int64)))[1]
    result = obs["value"].item()
    if obs["count"].item() != 1 or not 0 <= result <= 999999:
        raise ValueError("no unique in-range result")
    return result
