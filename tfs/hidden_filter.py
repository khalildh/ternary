"""Counterexample-guided learning of resettable, prefix-preserving byte filters."""
from functools import lru_cache

import numpy as np

from .byte_induction import validate
from .tensor_recurrence import Graph


def closure(states, symbols, tests, width):
    """Compare residual outputs, assign transitions and select an unrepresented state."""
    if min(states, symbols, width) < 1 or tests < symbols:
        raise ValueError("invalid observation table")
    graph = Graph()
    op, c = graph.op, graph.const
    edges = states*symbols
    rows = states+edges
    prefix = graph.state("prefix", np.zeros((rows, 1, width), np.int64))
    full = graph.state("full", np.zeros((rows, tests, width), np.int64))
    graph.outputs.update(prefix=prefix, full=full)

    def maximum(x):
        return op("max", op("reshape", x, shape=[-1]), axis=0)

    def equal(x, y):
        return op("sub", c(1), op("sign", op("abs", op("sub", x, y))))

    invalid = maximum(op("mul", op("sign", prefix), op("abs", op("sub", full, prefix))))
    size = op("sum", op("sign", prefix), axis=2, keepdims=True)
    offset = op("add", size, c(np.arange(width)))
    valid = op("maximum", c(0), op("sign", op("sub", c(width), offset)))
    bases = c((np.arange(rows*tests)*width).reshape(rows, tests, 1))
    index = op("add", bases, op("mul", valid, offset))
    residual = op("mul", valid, op("take", op("reshape", full, shape=[-1]), index))
    known = op("take", residual, c(np.arange(states)))
    extensions = op("take", residual, c(np.arange(states, rows)))
    diff = op("abs", op("sub", op("expand", extensions, axis=1), op("expand", known, axis=0)))
    matches = equal(op("max", op("max", diff, axis=3), axis=2), c(0))
    missing = equal(op("sum", matches, axis=1), c(0))
    priority = maximum(op("mul", missing, c(np.arange(edges, 0, -1))))
    choice = op("where", priority, op("sub", c(edges), priority), c(-1))
    labels = op("sum", op("mul", matches, c(np.arange(states))), axis=1)
    emissions = op("take", known, c(np.arange(symbols)), axis=1)
    graph.observers.update(invalid=invalid, choice=choice, transitions=labels,
                           emissions=op("reshape", emissions, shape=[edges, width]))
    return graph


def machine(alphabet, obs):
    g = Graph()
    op, c = g.op, g.const
    lookup = np.full(256, -1, np.int64)
    lookup[list(alphabet)] = np.arange(len(alphabet))
    byte = g.state("byte", np.zeros(1, np.int64))
    state = g.state("state", np.zeros(1, np.int64))
    symbol = op("take", c(lookup), byte)
    index = op("add", op("mul", state, c(len(alphabet))), op("maximum", c(0), symbol))
    g.outputs.update(byte=byte, state=op("take", c(obs["transitions"]), index))
    g.observers.update(output=op("take", c(obs["emissions"]), index),
                       unknown=op("maximum", c(0), op("sub", c(0), symbol)))
    return g


def apply(graph, data):
    state = graph.fresh()
    result = bytearray()
    for byte in data:
        state["byte"][0] = byte
        state, obs = graph(state)
        if obs["unknown"].item():
            raise ValueError("unseen byte")
        row = obs["output"]
        result.extend((row[row > 0]-1).astype(np.uint8).tobytes())
    return bytes(result)


def infer(alphabet, invoke, checks, *, width=64, limit=16, budget=2000, suffixes=()):
    """Maintain one access word per distinct signature. Refine with failed check suffixes."""
    validate(alphabet, width)
    symbols = [bytes([x]) for x in alphabet]
    checks = tuple(checks)
    if not checks or any(set(word)-set(alphabet) for word in checks):
        raise ValueError("expected validation strings over the alphabet")
    representatives = [b""]
    tests = list(dict.fromkeys([*symbols, *suffixes]))
    if any(not isinstance(word, bytes) or not word or set(word)-set(alphabet) for word in tests):
        raise ValueError("expected nonempty probe suffixes over the alphabet")
    queries = 0

    @lru_cache(maxsize=None)
    def observe(word):
        nonlocal queries
        if queries >= budget:
            raise ValueError("probe budget exhausted")
        queries += 1
        reply = invoke(word)
        if not isinstance(reply, bytes) or len(reply) > width:
            raise ValueError("invalid or oversized observation")
        return np.frombuffer(reply, np.uint8).astype(np.int64)+1

    if observe(b"").size:
        raise ValueError("nonempty initial response")
    refinements = 0
    while True:
        n = len(representatives)
        if n > limit or n*n*len(symbols)*len(tests)*width > 4_000_000:
            raise ValueError("state or observation capacity exceeded")
        words = representatives+[p+x for p in representatives for x in symbols]
        graph = closure(n, len(symbols), len(tests), width)
        table = graph.fresh()
        for i, word in enumerate(words):
            prefix = observe(word)
            table["prefix"][i, 0, :len(prefix)] = prefix
            for j, suffix in enumerate(tests):
                output = observe(word+suffix)
                table["full"][i, j, :len(output)] = output
        obs = graph(table)[1]
        if obs["invalid"].item():
            raise ValueError("tool rewrites a prior prefix")
        edge = obs["choice"].item()
        if edge >= 0:
            representatives.append(words[n+edge])
            continue
        model = machine(alphabet, obs)
        for word in checks:
            if apply(model, word) != (observe(word)-1).astype(np.uint8).tobytes():
                extra = [word[i:] for i in range(len(word)) if word[i:] not in tests]
                if not extra:
                    raise ValueError("inconsistent observations")
                tests.extend(extra)
                refinements += 1
                break
        else:
            model.meta.update(states=n, probes=queries, refinements=refinements)
            return model
