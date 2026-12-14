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


def compile_refinement(rules, examples, capacity=512):
    """Search, replay on live tools and activate failing examples in one DAG.

    After a nonnegative tool ID, the caller supplies the byte reply on the
    next tick. All search actions run internally against inferred lookups.
    """
    g = compile_program(rules, examples, capacity)
    op, c = g.op, g.const
    n, width = len(examples), len(examples[0][0])
    zero, one = c(0), c(1)
    ids = np.arange(n)
    inputs = g.initial["table"][0].copy().reshape(n, width)
    goals = g.initial["goal"].copy().reshape(n, width)
    g.initial["table"][0, width:] = 0
    g.initial["goal"][width:] = 0
    active = g.state("active", (ids == 0).astype(np.int64))
    row = g.state("row", np.zeros(1, np.int64))
    step = g.state("step", np.zeros(1, np.int64))
    reply = g.state("reply", np.zeros(width, np.int16))

    def inv(x):
        return op("sub", one, x)

    def equal(a, b):
        return inv(op("sign", op("abs", op("sub", a, b))))

    # Ignore inactive examples even when a tool maps zero to a nonzero byte.
    def masked(values, mask):
        return op("pack", op("where", op("expand", mask, axis=1), values, c(np.int16(0))))

    result = op("reshape", g.outputs["result"], shape=[n, width])
    g.outputs["result"] = masked(result, active)
    replay = g.observers["done"]
    remaining = op("sub", "s:length", step)
    issue = op("mul", replay, op("sign", remaining))
    check = op("mul", replay, inv(issue))
    index = op("maximum", zero, op("sub", remaining, one))
    tool = op("where", issue, op("take", "s:program", index), c(-1))
    original = op("pack", op("take", c(inputs), row))
    data = op("where", op("sign", step), reply, original)
    expected = op("pack", op("take", c(goals), row))
    mismatch = op("max", inv(equal(data, expected)), axis=0)
    failed = op("mul", check, mismatch)
    stale = op("mul", failed, op("take", active, row))
    restart = op("mul", failed, inv(stale))
    passed = op("mul", check, inv(mismatch))
    done = op("mul", passed, equal(row, c(n-1)))
    advance = op("mul", passed, inv(done))
    selected = op("mul", restart, equal(c(ids), row))
    updated = op("maximum", active, selected)

    # Reset the FIFO and predecessor trace on a new constraint. Rows beyond
    # count are ignored by the frontier until overwritten.
    first = c((np.arange(capacity) == 0)[:, None])
    for name, value in list(g.outputs.items()):
        if name == "table":
            reset = op("where", first, masked(c(inputs), updated), value)
        elif name == "goal":
            reset = masked(c(goals), updated)
        else:
            reset = c(g.initial[name])
        g.outputs[name] = op("where", restart, reset, value)
    g.outputs.update(active=updated, reply=reply,
                     row=op("where", restart, zero, op("add", row, advance)),
                     step=op("where", check, zero, op("add", step, issue)))
    g.observers.update(tool=tool, data=data, done=done, stale=stale,
                       candidate=op("mul", replay, op("mul", equal(row, zero), equal(step, zero))),
                       counterexample=op("where", restart, row, c(-1)))
    return g
