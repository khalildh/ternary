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


def probe_graph(pairs, pool):
    """Tolerate one bad reply. Choose the input separating the most live rule pairs."""
    if not 2 <= len(pairs) <= 4 or not 1 <= len(pool) <= 64:
        raise ValueError("expected 2-4 replies and 1-64 probes")
    if any(type(v) is not int or not 0 <= v <= 999999
           for v in [*pool, *(n for pair in pairs for n in pair)]):
        raise ValueError("invalid probe or reply")
    x, y = map(np.array, zip(*pairs))
    if len(set(x)) != len(x):
        raise ValueError("expected distinct observations")
    g = Graph()
    op, c = g.op, g.const
    current = g.state("current", np.zeros(1, np.int64))
    g.outputs["current"] = current
    one, zero = c(1), c(0)

    def different(a, b):
        return op("sign", op("abs", op("sub", a, b)))

    # At least one of the first two observations is clean. Each yields
    # exactly one possible intercept per slope. Count shared lines once.
    slopes = c(np.arange(17))
    intercepts = op("sub", c(y[:2, None]), op("mul", c(x[:2, None]), slopes))
    first, second = (op("take", intercepts, c(i)) for i in range(2))
    unique = op("pack", c(np.ones(17, np.int64)), different(first, second))

    def evaluate(inputs):
        raw = op("add", op("mul", inputs, slopes), intercepts)
        return op("reshape", raw, shape=[-1, 34])

    errors = different(evaluate(c(x[:, None, None])), c(y[:, None]))
    misses = op("sum", errors, axis=0)
    excess = op("maximum", zero, op("sub", misses, one))
    live = op("mul", unique, op("sub", one, op("sign", excess)))
    value = op("matmul", evaluate(current), live)

    probes = np.array(pool)
    predictions = evaluate(c(probes[:, None, None]))
    left, right = np.triu_indices(34, k=1)
    split = different(op("take", predictions, c(left), axis=1),
                      op("take", predictions, c(right), axis=1))
    weights = op("mul", op("take", live, c(left)), op("take", live, c(right)))
    score = op("matmul", split, weights)
    unused = op("sub", one, op("max", op("sub", one, different(
        c(probes[:, None]), c(x))), axis=1))
    # Break ties in pool order and reserve zero for an exhausted pool.
    n = len(pool)
    priority = op("add", op("mul", score, c(n)), c(np.arange(n, 0, -1)))
    best = op("max", op("mul", priority, unused), axis=0)
    winner = op("mul", unused, op("sub", one, different(priority, best)))
    g.observers.update(count=op("sum", live, axis=0), value=value,
                       rejected=op("matmul", live, misses),
                       available=op("sign", best), probe=op("matmul", winner, c(probes)))
    return g


def discover(pool, observe, *, assume_affine=False):
    """Require three supporting points unless the affine family is guaranteed."""
    pool = tuple(dict.fromkeys(pool))
    if not 3 <= len(pool) <= 64 or any(type(x) is not int or not 0 <= x <= 999999 for x in pool):
        raise ValueError("expected 3-64 distinct bounded inputs")
    pairs = [(x, observe(x)) for x in pool[:2]]
    while True:
        graph = probe_graph(pairs, pool)
        obs = graph(graph.fresh())[1]
        count = obs["count"].item()
        if count == 1 and (assume_affine or len(pairs)-obs["rejected"].item() >= 3):
            return graph, pairs
        if not count or not obs["available"].item() or len(pairs) == 4:
            raise ValueError("no unique rule within probe budget")
        x = obs["probe"].item()
        pairs.append((x, observe(x)))
