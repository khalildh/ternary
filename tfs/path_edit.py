"""Infer a contiguous range of path components from input/output examples."""
import re

import numpy as np

from .tensor_recurrence import Graph

WIDTH = 12


def components(path):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)*", path):
        raise ValueError("expected a simple relative path")
    parts = path.split("/")
    if len(parts) > WIDTH:
        raise ValueError("too many path components")
    return parts


def _encode(path, vocab):
    parts = components(path)
    return [vocab.setdefault(p, len(vocab)+1) for p in parts] + [0]*(WIDTH-len(parts))


def train(pairs):
    """Consider all nonempty spans anchored independently to either end."""
    if not pairs:
        raise ValueError("missing path examples")
    vocab = {}
    source = [_encode(x, vocab) for x, _ in pairs]
    target = [_encode(y, vocab) for _, y in pairs]
    g = Graph()
    g.meta["kind"] = "path"
    op, c = g.op, g.const
    zero, one = c(0), c(1)

    def positive(x):
        return op("maximum", zero, op("sign", x))

    query = g.state("query", np.zeros((1, WIDTH), np.int64))
    g.outputs["query"] = query
    rows = op("concat", c(source), query, axis=0)
    lengths = op("sum", op("sign", rows), axis=1, keepdims=True)
    # Negative indices count from the right. Both endpoints are inclusive.
    anchors = np.arange(-WIDTH, WIDTH)
    start, stop = np.repeat(anchors, len(anchors)), np.tile(anchors, len(anchors))

    def resolve(indices):
        return op("add", c(indices), op("mul", lengths, c((indices < 0).astype(np.int64))))

    lo, hi = resolve(start), resolve(stop)
    span = op("add", op("sub", hi, lo), one)
    valid = op("mul", positive(op("add", lo, one)), positive(op("sub", lengths, hi)))
    valid = op("mul", valid, positive(span))
    offsets = c(np.arange(WIDTH))
    indices = op("add", op("expand", lo, axis=2), offsets)
    inside = positive(op("sub", op("expand", span, axis=2), offsets))
    mask = op("mul", op("expand", valid, axis=2), inside)
    absolute = op("add", indices, c(np.arange(len(source)+1)[:, None, None]*WIDTH))
    safe = op("where", mask, absolute, zero)
    outputs = op("where", mask, op("take", op("pack", rows), safe), zero)
    examples = op("take", outputs, c(np.arange(len(source))))
    errors = op("abs", op("sub", examples, c(np.array(target)[:, None, :])))
    worst = op("max", op("max", errors, axis=2), axis=0)
    hits = op("sub", one, op("sign", worst))
    count = op("sum", hits, axis=0)
    candidates = op("take", outputs, c(len(source)))
    # Require every surviving rule to emit the same nonempty sequence.
    selected = op("mul", candidates, op("expand", hits, axis=1))
    result = op("max", selected, axis=0)
    mismatch = op("sub", op("mul", count, result), op("sum", selected, axis=0))
    g.observers.update(count=count, result=result, disagreement=op("max", mismatch, axis=0))
    if not g(g.fresh())[1]["count"].item():
        raise ValueError("inconsistent path examples")
    return g


def predict(graph, path):
    vocab = {}
    row = _encode(path, vocab)
    obs = graph(dict(query=np.array([row], np.int64)))[1]
    if obs["disagreement"].item() or not obs["result"][0]:
        raise ValueError("ambiguous or undefined path transformation")
    words = list(vocab)
    return "/".join(words[i-1] for i in obs["result"] if i)
