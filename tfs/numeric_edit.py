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
    current = g.state("current", np.zeros(1, np.int64))
    g.outputs["current"] = current
    g.observers.update(_score(g, g.const(x), g.const(y), pool, current))
    return g


def _score(g, x, y, pool, current):
    """Score either a full batch or recurrent history padded with -1 inputs."""
    op, c = g.op, g.const
    one, zero = c(1), c(0)

    def different(a, b):
        return op("sign", op("abs", op("sub", a, b)))

    # At least one of the first two observations is clean. Each yields
    # exactly one possible intercept per slope. Count shared lines once.
    slopes = c(np.arange(17))

    def anchors(values):
        return op("reshape", op("take", values, c([0, 1])), shape=[2, 1])

    intercepts = op("sub", anchors(y), op("mul", anchors(x), slopes))
    first, second = (op("take", intercepts, c(i)) for i in range(2))
    unique = op("pack", c(np.ones(17, np.int64)), different(first, second))

    def evaluate(inputs):
        raw = op("add", op("mul", inputs, slopes), intercepts)
        return op("reshape", raw, shape=[-1, 34])

    valid = different(x, c(-1))
    errors = different(evaluate(op("reshape", x, shape=[-1, 1, 1])),
                       op("reshape", y, shape=[-1, 1]))
    errors = op("mul", errors, op("reshape", valid, shape=[-1, 1]))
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
        c(probes[:, None]), x)), axis=1))
    # Break ties in pool order and reserve zero for an exhausted pool.
    n = len(pool)
    priority = op("add", op("mul", score, c(n)), c(np.arange(n, 0, -1)))
    best = op("max", op("mul", priority, unused), axis=0)
    winner = op("mul", unused, op("sub", one, different(priority, best)))
    return dict(count=op("sum", live, axis=0), value=value,
                rejected=op("matmul", live, misses),
                slope=op("matmul", live, c(np.tile(np.arange(17), 2))),
                bias=op("matmul", live, op("pack", intercepts)),
                available=op("sign", best), probe=op("matmul", winner, c(probes)))


def discovery_graph(pool, *, assume_affine=False):
    """Consume one reply per tick and emit the next query or a terminal status."""
    pool = tuple(dict.fromkeys(pool))
    if not 3 <= len(pool) <= 64 or any(type(x) is not int or not 0 <= x <= 999999 for x in pool):
        raise ValueError("expected 3-64 distinct bounded inputs")
    g = Graph()
    op, c = g.op, g.const
    zero, one = c(0), c(1)

    def equal(a, b):
        return op("sub", one, op("sign", op("abs", op("sub", a, b))))

    def positive(a):
        return op("maximum", zero, op("sign", a))

    x = g.state("x", np.full(4, -1, np.int64))
    y = g.state("y", np.zeros(4, np.int64))
    reply = g.state("reply", 0)
    probe = g.state("probe", pool[0])
    used = g.state("used", 0)
    status = g.state("status", 0)
    running = equal(status, zero)
    write = op("mul", running, equal(c(np.arange(4)), used))
    x = op("where", write, probe, x)
    y = op("where", write, reply, y)
    used = op("add", used, running)
    scores = _score(g, x, y, pool, zero)

    # Both anchors must exist before scores can drive the next action.
    first = equal(used, one)
    unique = equal(scores["count"], one)
    support = op("sub", used, scores["rejected"])
    enough = one if assume_affine else positive(op("sub", support, c(2)))
    solved = op("mul", unique, enough)
    more = op("mul", scores["available"], positive(scores["count"]))
    more = op("mul", more, positive(op("sub", c(4), used)))
    outcome = op("where", solved, one, op("where", more, zero, c(-1)))
    outcome = op("where", first, zero, outcome)
    status = op("where", running, outcome, status)
    choice = op("where", first, c(pool[1]), scores["probe"])
    probe = op("where", status, c(-1), choice)
    g.outputs.update(x=x, y=y, reply=zero, used=used, status=status, probe=probe)
    accepted = equal(status, one)
    g.observers.update(slope=op("mul", accepted, scores["slope"]),
                       bias=op("mul", accepted, scores["bias"]))
    return g


def export_predictor(coefficients):
    """Export the graph-selected line without retaining the search workspace."""
    g = Graph()
    current = g.state("current", np.zeros(1, np.int64))
    g.outputs["current"] = current
    scaled = g.op("mul", current, g.const(coefficients["slope"]))
    g.observers.update(count=g.const(1), value=g.op("add", scaled, g.const(coefficients["bias"])))
    return g


def discover(pool, observe, *, assume_affine=False):
    """Dispatch requested probes until the graph accepts or exhausts its budget."""
    graph = discovery_graph(pool, assume_affine=assume_affine)
    state = graph.fresh()
    while state["status"].item() == 0:
        reply = observe(state["probe"].item())
        if type(reply) is not int or not 0 <= reply <= 999999:
            raise ValueError("invalid probe or reply")
        state["reply"] = np.asarray(reply)
        state, coefficients = graph(state)
    if state["status"].item() < 0:
        raise ValueError("no unique rule within probe budget")
    n = state["used"].item()
    return export_predictor(coefficients), list(zip(state["x"][:n].tolist(), state["y"][:n].tolist()))
