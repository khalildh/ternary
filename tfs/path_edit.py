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


def _spans(g, rows, size):
    op, c = g.op, g.const
    zero, one = c(0), c(1)

    def positive(x):
        return op("maximum", zero, op("sign", x))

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
    absolute = op("add", indices, c(np.arange(size)[:, None, None]*WIDTH))
    safe = op("where", mask, absolute, zero)
    return op("where", mask, op("take", op("pack", rows), safe), zero)


def _consensus(g, hits, candidates):
    op = g.op
    count = op("sum", hits, axis=0)
    # Require every surviving rule to emit the same nonempty sequence.
    selected = op("mul", candidates, op("expand", hits, axis=1))
    result = op("max", selected, axis=0)
    mismatch = op("sub", op("mul", count, result), op("sum", selected, axis=0))
    g.observers.update(hits=hits, count=count, result=result, disagreement=op("max", mismatch, axis=0))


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
    one = c(1)
    query = g.state("query", np.zeros((1, WIDTH), np.int64))
    g.outputs["query"] = query
    rows = op("concat", c(source), query, axis=0)
    outputs = _spans(g, rows, len(source)+1)
    examples = op("take", outputs, c(np.arange(len(source))))
    errors = op("abs", op("sub", examples, c(np.array(target)[:, None, :])))
    worst = op("max", op("max", errors, axis=2), axis=0)
    hits = op("sub", one, op("sign", worst))
    candidates = op("take", outputs, c(len(source)))
    _consensus(g, hits, candidates)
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


def export_rule(hits):
    """Package a learned span mask for ordinary path prediction."""
    g = Graph()
    g.meta["kind"] = "path"
    query = g.state("query", np.zeros((1, WIDTH), np.int64))
    g.outputs["query"] = query
    candidates = g.op("take", _spans(g, query, 1), g.const(0))
    _consensus(g, g.const(hits), candidates)
    return g


def _partitions(rows):
    """Group span IDs by identical output on each known probe, including undefined."""
    table = Graph()
    table.observers["outputs"] = _spans(table, table.const(rows), len(rows))
    outputs = table({})[1]["outputs"]
    groups = [np.unique(row, axis=0, return_inverse=True)[1].reshape(-1) for row in outputs]
    labels = np.arange(max(ids.max() for ids in groups)+1)
    return (np.array(groups)[:, None, :] == labels[None, :, None]).astype(np.int8)


def _choose(g, rows, survivors, unused, adaptive):
    """Minimize the worst remaining group, breaking ties by input order."""
    op, c = g.op, g.const
    n = len(rows)
    rank = c(np.arange(n, 0, -1))
    if adaptive:
        counts = op("matmul", c(_partitions(rows)), survivors)
        worst = op("max", counts, axis=1)
        gain = op("sub", op("sum", survivors, axis=0), worst)
        rank = op("add", rank, op("mul", c(n), gain))
    scores = op("mul", unused, rank)
    best = op("max", scores, axis=0)
    winner = op("sub", c(1), op("sign", op("sub", best, scores)))
    return op("matmul", op("mul", winner, unused), c(np.arange(1, n+1)))


def _depth_choice(g, hits, unused):
    """Score synthetic paths with distinct components, longest depth first."""
    op, c = g.op, g.const
    # Each valid output [a,b] has four possible left/right anchor encodings.
    # Gather those four live bits instead of storing any probe strings.
    depth = np.arange(WIDTH, 1, -1)[:, None]
    a, b = np.triu_indices(WIDTH)
    encodings = np.stack([(a+WIDTH-i*depth)*(2*WIDTH) + b+WIDTH-j*depth
                          for i in (0, 1) for j in (0, 1)], axis=2)
    groups = op("sum", op("take", hits, c(encodings)), axis=2)
    groups = op("mul", groups, c((b < depth).astype(np.int64)))
    covered = op("sum", groups, axis=1)
    undefined = op("sub", op("sum", hits, axis=0), covered)
    largest = op("maximum", undefined, op("max", groups, axis=1))
    gain = op("sub", op("sum", hits, axis=0), largest)
    # Prefer greater coverage, then shorter paths when separation ties.
    rank = op("add", op("mul", gain, c((2*WIDTH)**2+1)), covered)
    indices = c(np.arange(1, WIDTH))
    scores = op("mul", unused, op("add", op("mul", rank, c(WIDTH)), indices))
    best = op("max", scores, axis=0)
    winner = op("sub", c(1), op("sign", op("sub", best, scores)))
    return op("matmul", op("mul", winner, unused), indices)


def _alphabet(vocab):
    """Reserve fresh token names disjoint from the task path."""
    prefix = "probe"
    while any(name.startswith(prefix) for name in vocab):
        prefix += "_"
    start = len(vocab)+1
    for i in range(WIDTH):
        vocab[f"{prefix}{i}"] = start+i
    return np.arange(start, start+WIDTH)


def recovery(rule, path, probes=None, attempts=3, *, adaptive=True):
    """Index zero verifies the task. Positive indices request independent probes.

    Without a rule, start discovery immediately. Without a probe list, generate
    distinct-token paths at depths WIDTH through two. The adaptive selector
    scores unused depths after each reply.
    """
    if type(attempts) is not int or attempts < 1:
        raise ValueError("invalid attempt budget")
    generate = probes is None
    if not generate and (len(probes) < 2 or len(set((path, *probes))) != len(probes)+1):
        raise ValueError("need distinct independent probes")
    n = WIDTH-1 if generate else len(probes)
    cold = rule is None
    initial = np.ones((2*WIDTH)**2, np.int64) if cold else rule(rule.fresh())[1]["hits"]
    vocab = {}
    inputs = [path] if generate else [path, *probes]
    rows = [_encode(p, vocab) for p in inputs]
    g = Graph()
    g.meta.update(inputs=inputs, vocab=vocab)
    op, c = g.op, g.const
    zero, one = c(0), c(1)

    def equal(a, b):
        return op("sub", one, op("sign", op("abs", op("sub", a, b))))

    index = g.state("index", int(cold))
    status = g.state("status", 0)
    left = g.state("left", attempts)
    hits = g.state("hits", initial)
    reply = g.state("reply", np.zeros(WIDTH, np.int64))
    running = equal(status, zero)
    verify = equal(index, zero)
    checking = op("mul", running, verify)
    learning = op("sub", running, checking)
    if generate:
        alphabet = _alphabet(vocab)
        row = g.state("query", alphabet if cold else rows[0])
    else:
        row = op("take", c(rows), index)
    candidates = op("take", _spans(g, op("expand", row, axis=0), 1), zero)
    matches = op("max", op("abs", op("sub", candidates, reply)), axis=1)
    survivors = op("mul", hits, equal(matches, zero))
    count = op("sum", survivors, axis=0)
    # Verification cannot teach a rule from the evaluation target.
    confirmed = op("mul", op("sign", count), equal(count, op("sum", hits, axis=0)))
    remaining = op("sub", left, checking)
    exhausted = equal(remaining, zero)
    verified = op("where", confirmed, one, op("where", exhausted, c(-1), zero))
    restart = op("mul", checking, equal(verified, zero))
    # Seed each search with the first path. Subsequent probes depend on
    # the surviving rules, so index no longer measures evidence or budget.
    seen = g.state("seen", np.zeros(n, np.int64))
    visited = equal(c(np.arange(1, n+1)), index)
    seen = op("maximum", seen, op("mul", learning, visited))
    seen = op("where", restart, c(np.zeros(n, np.int64)), seen)
    unused = op("sub", one, seen)
    if generate:
        choice = (_depth_choice(g, survivors, unused) if adaptive else
                  _choose(g, range(n), survivors, unused, False))
    else:
        choice = _choose(g, rows[1:], survivors, unused, adaptive and (cold or attempts > 1))
    enough = op("maximum", zero, op("sign", op("sub", op("sum", seen, axis=0), one)))
    ready = op("mul", learning, op("mul", equal(count, one), enough))
    failed = op("maximum", equal(count, zero), equal(choice, zero))
    learned = op("where", ready, zero, op("sub", zero, failed))
    outcome = op("where", verify, verified, learned)
    status = op("where", running, outcome, status)
    advance = op("where", ready, zero, op("where", restart, one, choice))
    next_index = op("where", status, index, advance)
    update = op("where", restart, c(np.ones_like(initial)), survivors)
    g.outputs.update(index=next_index, left=remaining, status=status, seen=seen,
                     hits=op("where", op("add", restart, learning), update, hits),
                     reply=c(np.zeros(WIDTH, np.int64)))
    if generate:
        depth = op("sub", c(WIDTH+1), next_index)
        mask = op("maximum", zero, op("sign", op("sub", depth, c(np.arange(WIDTH)))))
        g.outputs["query"] = op("where", next_index, op("mul", mask, c(alphabet)), c(rows[0]))
    g.observers.update(replan=ready)
    return g


def observe(graph, state, read):
    if "query" in state:
        names = {i: name for name, i in graph.meta["vocab"].items()}
        path = "/".join(names[i] for i in state["query"] if i)
    else:
        path = graph.meta["inputs"][state["index"].item()]
    reply = _encode(read(path), graph.meta["vocab"].copy())
    return graph(dict(state, reply=np.array(reply, np.int64)))
