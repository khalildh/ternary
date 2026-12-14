"""Discover stable sort keys from opaque tool output, then predict row order."""
import re

import numpy as np

from .pipeline_monitor import encode_trace
from .tensor_recurrence import Graph


def encode_keys(data, columns, observed=None):
    """Frame a bounded TSV of signed integer strings without parsing their values."""
    if not data.endswith(b"\n"):
        raise ValueError("expected LF-terminated rows")
    records = data[:-1].split(b"\n")
    if len(records) > 128 or not 1 <= columns <= 8:
        raise ValueError("table exceeds graph bounds")
    keys = np.zeros((columns, len(records), 11), np.int64)
    for i, row in enumerate(records):
        cells = row.split(b"\t")
        if len(cells) != columns:
            raise ValueError("ragged table")
        for j, cell in enumerate(cells):
            if not re.fullmatch(rb"-?[0-9]{1,10}", cell):
                raise ValueError("expected up to ten digits per field")
            keys[j, i, :len(cell)] = np.frombuffer(cell, np.uint8)
    if observed is not None and observed.count(b"\n") != len(records):
        raise ValueError("sort changed row count")
    ids = encode_trace([data, data if observed is None else observed], len(records))
    return dict(keys=keys, source=ids[0], observed=ids[1])


def key_graph(columns, rows):
    """Each candidate ranks every row by key and original position for ties."""
    if not 1 <= columns <= 8 or not 1 <= rows <= 128:
        raise ValueError("invalid graph dimensions")
    g = Graph()
    op, c = g.op, g.const
    g.meta["rules"] = [[mode, column, direction] for mode in ("bytes", "integer")
                       for direction in ("asc", "desc") for column in range(columns)]
    keys = g.state("keys", np.zeros((columns, rows, 11), np.int64))
    source = g.state("source", np.zeros(rows, np.int64))
    observed = g.state("observed", np.zeros(rows, np.int64))
    alive = g.state("alive", np.ones(4*columns, np.int64))

    def equal(x, y):
        return op("sub", c(1), op("sign", op("abs", op("sub", x, y))))

    def pairwise(x):
        return op("sub", op("expand", x, axis=2), op("expand", x, axis=1))

    # Earlier differing bytes have higher priority. Zero padding orders prefixes first.
    delta = op("sign", pairwise(keys))
    weights = c(np.arange(11, 0, -1))
    priority = op("max", op("mul", op("abs", delta), weights), axis=3, keepdims=True)
    lexical = op("sum", op("mul", delta, equal(priority, weights)), axis=3)

    first = op("take", keys, c(0), axis=2)
    negative = equal(first, c(45))
    value = c(0)
    for j in range(11):
        byte = op("take", keys, c(j), axis=2)
        digit = op("maximum", c(0), op("sub", byte, c(48)))
        value = op("where", byte, op("add", op("mul", value, c(10)), digit), value)
    value = op("where", negative, op("sub", c(0), value), value)
    numeric = op("sign", pairwise(value))
    comparisons = op("concat", lexical, op("sub", c(0), lexical),
                     numeric, op("sub", c(0), numeric), axis=0)
    earlier = c(np.tril(np.ones((rows, rows), np.int64), -1))
    precedes = op("where", comparisons, op("maximum", c(0), comparisons), earlier)
    ranks = op("sum", precedes, axis=2)
    positions = equal(op("expand", ranks, axis=2), c(np.arange(rows)))
    predictions = op("sum", op("mul", positions, op("expand", source, axis=1)), axis=1)
    fits = equal(op("sum", equal(predictions, observed), axis=1), c(rows))
    remaining = op("mul", alive, fits)
    count = op("sum", alive, axis=0)
    chosen = op("sum", op("mul", predictions, op("expand", alive, axis=1)), axis=0)
    g.outputs.update(keys=keys, source=source, observed=observed, alive=remaining)
    # Count ordered pairs of live rules producing distinct probe outputs.
    distinct = op("sign", op("sum", op("abs", op("sub", op("expand", predictions, axis=0),
                                                        op("expand", predictions, axis=1))), axis=2))
    score = op("sum", op("mul", alive, op("matmul", distinct, alive)), axis=0)
    g.observers.update(score=score, count=op("sum", remaining, axis=0),
                       prediction=op("where", equal(count, c(1)), chosen, c(0)))
    return g


def predict(data, columns, alive):
    """Emit original row bytes only when a single rule remains."""
    inputs = encode_keys(data, columns)
    g = key_graph(columns, len(inputs["source"]))
    mask = np.asarray(alive)
    if mask.shape != (4*columns,) or not np.isin(mask, [0, 1]).all():
        raise ValueError("invalid candidate mask")
    _, obs = g(dict(inputs, alive=mask.astype(np.int64)))
    if not obs["prediction"].all():
        raise ValueError("no unique sort rule")
    records = data[:-1].split(b"\n")
    by_id = dict(zip(inputs["source"], records))
    return b"".join(by_id[i]+b"\n" for i in obs["prediction"])


def probe_selector(count):
    """Pick the first maximum separation score, abstaining on zero gain."""
    if count < 1:
        raise ValueError("expected probe candidates")
    g = Graph()
    op, c = g.op, g.const
    scores = g.state("scores", np.zeros(count, np.int64))
    best = op("max", scores, axis=0)
    winners = op("sub", c(1), op("sign", op("sub", best, scores)))
    priority = op("max", op("mul", winners, c(np.arange(count, 0, -1))), axis=0)
    g.outputs.update(scores=scores)
    g.observers.update(choice=op("where", best, op("sub", c(count), priority), c(-1)))
    return g
