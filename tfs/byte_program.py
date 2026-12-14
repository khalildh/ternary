"""Discover a permutation followed by arbitrary per-position byte functions."""
import numpy as np

from .tensor_frontier import compile_search, solve_compiled
from .tensor_recurrence import Graph


def decoder(width):
    if type(width) is not int or not 1 <= width <= 256:
        raise ValueError("expected 1 to 256 bytes")
    ids = np.arange(width)
    bits = np.arange(max(1, (width-1).bit_length()))
    tags = ((ids >> bits[:, None]) & 1) * 255
    uniform = np.repeat(np.arange(256)[:, None], width, axis=1)
    checks = np.stack([(ids*73+31) % 256, (ids*19+113) % 256])
    probes = np.vstack([uniform, tags, checks])
    g = Graph()
    g.meta["probes"] = probes.tolist()
    op, c = g.op, g.const
    replies = g.state("replies", np.zeros_like(probes))
    g.outputs["replies"] = replies

    def equal(x, y):
        return op("sub", c(1), op("sign", op("abs", op("sub", x, y))))

    # Uniform rows give the output lookup independently of the unknown source.
    lut = op("transpose", op("take", replies, c(np.arange(256))), axes=[1, 0])
    tagged = op("take", replies, c(256+bits))
    low = equal(tagged, op("take", replies, c([0])))
    high = equal(tagged, op("take", replies, c([255])))
    matches = op("where", c(tags[:, None, :]), op("expand", high, axis=2),
                 op("expand", low, axis=2))
    links = equal(op("sum", matches, axis=0), c(len(bits)))
    counts = op("pack", op("add", low, high), op("sum", links, axis=0),
                op("sum", links, axis=1))
    valid = equal(op("max", op("abs", op("sub", counts, c(1))), axis=0), c(0))
    source = op("where", valid, op("matmul", links, c(ids)), c(ids))
    predicted = _apply(g, c(checks), source, lut, width)
    observed = op("take", replies, c(np.arange(len(probes)-len(checks), len(probes))))
    agrees = equal(op("sum", op("pack", equal(predicted, observed)), axis=0), c(checks.size))
    g.observers.update(valid=op("mul", valid, agrees), source=source, lut=lut)
    return g


def _apply(g, rows, source, lut, width):
    values = g.op("take", rows, source, axis=1)
    offsets = g.op("add", values, g.const(256*np.arange(width)))
    return g.op("take", g.op("pack", lut), offsets)


def compile_program(rules, examples, capacity=128):
    """Simulate each candidate on all demonstrated input/output pairs."""
    if not rules or not examples:
        raise ValueError("missing rules or examples")
    width = len(rules[0]["source"])
    if any(r["source"].shape != (width,) or r["lut"].shape != (width, 256) for r in rules):
        raise ValueError("inconsistent calibration widths")
    if any(not isinstance(x, bytes) or len(x) != width for a, b in examples for x in (a, b)):
        raise ValueError("wrong example size")
    g = compile_search(len(rules), capacity, width*len(examples))
    inputs, targets = zip(*examples)
    g.initial["table"][0] = np.frombuffer(b"".join(inputs), np.uint8)
    g.initial["goal"][:] = np.frombuffer(b"".join(targets), np.uint8)
    op, c = g.op, g.const
    action = g.observers["action"]

    def select(name):
        return op("take", c(np.stack([r[name] for r in rules])), action)

    rows = op("reshape", g.observers["request"], shape=[len(examples), width])
    result = _apply(g, rows, op("pack", select("source")), select("lut"), width)
    candidate = op("where", select("valid"), op("pack", result), op("pack", rows))
    issued = op("sign", op("add", action, c(1)))
    g.outputs["result"] = op("where", issued, op("cast", candidate, dtype="int16"),
                             g.outputs["result"])
    g.outputs["valid"] = op("maximum", issued, g.outputs["valid"])
    return g


def solve(graph):
    return solve_compiled(graph, "byte")
