"""Discover a permutation followed by arbitrary per-position byte functions."""
import numpy as np

from .tensor_frontier import compile_search, solve_compiled
from .tensor_recurrence import Graph, inline


def decoder(width, *, packed=False):
    """Optionally infer a shared byte lookup with per-position inversion."""
    if type(width) is not int or not 1 <= width <= 256:
        raise ValueError("expected 1 to 256 bytes")
    ids = np.arange(width)
    bits = np.arange(max(1, (width-1).bit_length()))
    tags = ((ids >> bits[:, None]) & 1) * 255
    uniform = np.repeat(np.arange(256)[:, None], width, axis=1)
    checks = np.stack([(ids*73+31) % 256, (ids*19+113) % 256])
    if packed:
        # Cover every value at two different source positions when width > 1.
        sweep = np.arange(((256+width-1)//width)*width).reshape(-1, width) % 256
        uniform = np.vstack([uniform[[0, 255]], sweep, np.roll(sweep, 1, axis=1)])
    probes = np.vstack([uniform, tags, checks])
    g = Graph()
    g.meta["probes"] = probes.tolist()
    op, c = g.op, g.const
    replies = g.state("replies", np.zeros_like(probes))
    g.outputs["replies"] = replies

    def equal(x, y):
        return op("sub", c(1), op("sign", op("abs", op("sub", x, y))))

    tagged = op("take", replies, c(len(uniform)+bits))
    zeros = op("take", replies, c([0]))
    low = equal(tagged, zeros)
    high = equal(tagged, op("take", replies, c([1 if packed else 255])))
    matches = op("where", c(tags[:, None, :]), op("expand", high, axis=2),
                 op("expand", low, axis=2))
    links = equal(op("sum", matches, axis=0), c(len(bits)))
    counts = op("pack", op("add", low, high), op("sum", links, axis=0),
                op("sum", links, axis=1))
    valid = equal(op("max", op("abs", op("sub", counts, c(1))), axis=0), c(0))
    source = op("where", valid, op("matmul", links, c(ids)), c(ids))
    if packed:
        # Normalize each output against position zero and undo the permutation.
        # The first sweep now enumerates the common lookup in byte order.
        flips = op("sub", c(1), equal(zeros, op("take", zeros, c([0]), axis=1)))
        samples = op("take", replies, c(2+np.arange(len(sweep))))
        normal = op("where", flips, op("sub", c(255), samples), samples)
        ordered = op("pack", op("matmul", normal, links))
        shared = op("take", ordered, c(np.arange(256)))
        inverse = op("transpose", flips, axes=[1, 0])
        lut = op("where", inverse, op("sub", c(255), shared), shared)
        # Replay all observations, including the shifted sweep and mixed checks.
        checks, observed = probes, replies
    else:
        lut = op("transpose", op("take", replies, c(np.arange(256))), axes=[1, 0])
        observed = op("take", replies, c([-2, -1]))
    predicted = _apply(g, c(checks), source, lut, width)
    agrees = equal(op("sum", op("pack", equal(predicted, observed)), axis=0), c(checks.size))
    g.observers.update(valid=op("mul", valid, agrees), source=source, lut=lut)
    if packed:
        g.observers["need_full"] = op("sub", c(1), g.observers["valid"])
    return g


def _apply(g, rows, source, lut, width):
    values = g.op("take", rows, source, axis=1)
    offsets = g.op("add", values, g.const(256*np.arange(width)))
    return g.op("take", g.op("pack", lut), offsets)


def compile_program(rules, examples, capacity=128, *, mutable=False):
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
        values = np.stack([r[name] for r in rules])
        if mutable:
            bank = g.state("model_"+name, values)
            g.outputs["model_"+name] = bank
        else:
            bank = c(values)
        return op("take", bank, action)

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


def compile_refinement(rules, examples, capacity=512, *, repairs=0, recall=False):
    """Search, replay on live tools and activate failing examples in one DAG.

    After a nonnegative tool ID, the caller supplies the byte reply on the
    next tick. All search actions run internally against inferred lookups.
    A positive repairs budget enables per-call checks and bounds the number
    of single-tool recovery attempts across the whole run. With recall,
    try matching the initial rules before completing a calibration sweep.
    """
    if type(repairs) is not int or repairs < 0:
        raise ValueError("expected a nonnegative repair budget")
    g = compile_program(rules, examples, capacity, mutable=bool(repairs))
    frontier = [name for name in g.outputs if not name.startswith("model_")]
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

    if repairs:
        repair = _recover(g, width, repairs, tool, data, reply, recall)
        # A bad intermediate reply invalidates the whole trial, including
        # any apparent counterexample on the same tick.
        updated = op("where", repair, active, updated)
        restart = op("maximum", restart, repair)

    # Reset the FIFO and predecessor trace on a new constraint. Rows beyond
    # count are ignored by the frontier until overwritten.
    first = c((np.arange(capacity) == 0)[:, None])
    for name in frontier:
        value = g.outputs[name]
        if name == "table":
            reset = op("where", first, masked(c(inputs), updated), value)
        elif name == "goal":
            reset = masked(c(goals), updated)
        else:
            reset = c(g.initial[name])
        g.outputs[name] = op("where", restart, reset, value)
    g.outputs.update(active=updated, reply=reply,
                     row=op("where", restart, zero, op("add", row, advance)),
                     step=op("where", op("maximum", check, restart), zero, op("add", step, issue)))
    signals = dict(tool=tool, data=data, done=done, stale=stale,
                   candidate=op("mul", replay, op("mul", equal(row, zero), equal(step, zero))),
                   counterexample=op("where", restart, row, c(-1)))
    if repairs:
        busy = g.observers["repairing"]
        for name in frontier + ["row", "step", "active"]:
            g.outputs[name] = op("where", busy, "s:"+name, g.outputs[name])
        blocked = op("maximum", op("maximum", repair, busy), g.observers["repair_limit"])
        for name in ("done", "stale", "candidate", "counterexample", "tool"):
            signals[name] = op("where", blocked, c(-1 if name in ("counterexample", "tool") else 0),
                               signals[name])
        signals["tool"] = op("where", busy, g.observers["probe_tool"], signals["tool"])
        signals["data"] = op("where", busy, g.observers["probe_data"], data)
        for name in ("unreachable", "full"):
            g.observers[name] = op("where", blocked, zero, g.observers[name])
    g.observers.update(signals)
    return g


def _recover(g, width, budget, tool, data, reply, recall):
    """Check each replay step and replace a single model slot per probe sweep."""
    op, c = g.op, g.const
    zero, one = c(0), c(1)
    count = len(g.initial["model_valid"])
    slots = c(np.arange(count))
    child = decoder(width)
    probes = np.asarray(child.meta["probes"])
    size = len(probes)

    def equal(x, y):
        return op("sub", one, op("sign", op("abs", op("sub", x, y))))

    last = g.state("last", np.array([-1]))
    prediction = g.state("prediction", np.zeros(width, np.int64))
    used = g.state("used", np.zeros(1, np.int64))
    seen = g.state("seen", np.zeros(count, np.int64))
    cursor = g.state("probe_cursor", np.zeros(1, np.int64))
    slot = g.state("slot", np.zeros(1, np.int64))
    responses = g.state("responses", np.zeros_like(probes))
    busy = op("sign", cursor)
    mismatch = op("sign", op("max", op("abs", op("sub", prediction, reply)), axis=0))
    changed = op("mul", mismatch, op("sign", op("add", last, one)))

    # Prioritize slots never refreshed, then revisit older repairs if needed.
    rank = op("sub", c(count), slots)
    if recall:
        refreshed = g.state("refreshed", np.zeros(count, np.int64))
        rank = op("add", rank, op("mul", c(count), op("sub", one, refreshed)))
    priority = op("mul", op("sub", one, seen), rank)
    best = op("max", priority, axis=0)
    fallback = op("mul", g.observers["unreachable"], op("mul", op("sign", used), op("sign", best)))
    needed = op("mul", equal(cursor, zero), op("maximum", changed, fallback))
    limit = op("mul", needed, equal(used, c(budget)))
    start = op("sub", needed, limit)
    peer = op("sum", op("mul", equal(rank, best), slots), axis=0)
    chosen = op("where", changed, last, peer)
    if recall:
        g.outputs["refreshed"] = op("maximum", refreshed, op("mul", start, equal(slots, chosen)))
    g.outputs["slot"] = op("where", start, chosen, slot)
    g.outputs["used"] = op("add", used, start)
    # A later mismatch can invalidate even previously refreshed peers.
    prior = op("where", changed, zero, seen)
    g.outputs["seen"] = op("maximum", prior, op("mul", start, equal(slots, chosen)))

    # Keep replies in decoder order even when the two mixed checks run first.
    order = np.arange(size)
    if recall:
        order = np.roll(order, 2)
    # Cursor 1 issues the first probe. Cursor size+1 consumes the last reply.
    write = equal(c(np.argsort(order)), op("sub", cursor, c(2)))
    filled = op("where", op("expand", write, axis=1), reply, responses)
    g.outputs["responses"] = filled
    finish = equal(cursor, c(size+1))
    if recall:
        hit, cached = _recall(g, probes, filled, data, reply, start, changed, slot, cursor)
        finish = op("maximum", finish, hit)
    send = op("sub", busy, finish)
    index = op("mul", send, op("sub", cursor, one))
    g.outputs["probe_cursor"] = op("where", finish, zero, op("add", cursor, op("add", send, start)))
    _, decoded = inline(g, child, dict(replies=filled))
    for name in ("valid", "source", "lut"):
        key = "model_"+name
        mask = op("mul", finish, equal(slots, slot))
        for _ in range(g.initial[key].ndim-1):
            mask = op("expand", mask, axis=1)
        replacement = decoded[name]
        if recall:
            replacement = op("where", hit, op("take", cached[name], cached["index"]), replacement)
        g.outputs[key] = op("where", mask, replacement, "s:"+key)

    source = op("pack", op("take", "s:model_source", tool))
    lut = op("take", "s:model_lut", tool)
    predicted = _apply(g, op("expand", data, axis=0), source, lut, width)
    g.outputs["prediction"] = op("pack", predicted)
    g.outputs["last"] = op("where", op("maximum", start, busy), c(-1), tool)
    g.observers.update(repairing=busy, repair_limit=limit,
                       repair_slot=op("where", start, chosen, c(-1)),
                       probe_tool=op("where", send, slot, c(-1)),
                       probe_data=op("pack", op("take", c(probes[order]), index)))
    return start


def _recall(g, probes, filled, data, reply, start, changed, slot, cursor):
    """Recognize a unique initial rule from two checks and any failed call."""
    op, c = g.op, g.const
    zero, one = c(0), c(1)
    width = probes.shape[1]
    count = len(g.initial["model_valid"])
    bank = {k: c(g.initial["model_"+k]) for k in ("valid", "source", "lut")}

    def equal(a, b):
        return op("sub", one, op("sign", op("abs", op("sub", a, b))))

    # Save the input that caused the mismatch. A peer scan has no such evidence.
    previous = g.state("previous", np.zeros(width, np.int16))
    g.outputs["previous"] = data
    witness = g.state("witness", np.zeros(width, np.int16))
    observed = g.state("observed", np.zeros(width, np.int16))
    required = g.state("required", np.zeros(1, np.int64))
    g.outputs.update(witness=op("where", start, previous, witness),
                     observed=op("where", start, reply, observed),
                     required=op("where", start, changed, required))

    # Gather all cached predictions in parallel, with one lookup per position.
    offsets = c(256*np.arange(count*width).reshape(count, width))
    lookup = op("pack", bank["lut"])

    def matches(inputs, outputs):
        values = op("take", inputs, bank["source"])
        predicted = op("take", lookup, op("add", offsets, values))
        return equal(op("sum", equal(predicted, outputs), axis=1), c(width))

    supported = matches(witness, observed)
    candidates = op("mul", bank["valid"], op("where", required, supported, one))
    for i in (-2, -1):
        actual = op("take", filled, c([i]))
        candidates = op("mul", candidates, matches(c(probes[i]), actual))
    unique = equal(op("sum", candidates, axis=0), one)
    # Never reuse a speculative match twice for a slot in a single run.
    tried = g.state("recalled", np.zeros(count, np.int64))
    eligible = equal(op("take", tried, slot), zero)
    hit = op("mul", equal(cursor, c(3)), op("mul", eligible, unique))
    ids = c(np.arange(count))
    g.outputs["recalled"] = op("maximum", tried, op("mul", hit, equal(ids, slot)))
    index = op("sum", op("mul", candidates, ids), axis=0)
    bank["index"] = op("where", unique, index, zero)
    g.observers["recalled_from"] = op("where", hit, bank["index"], c(-1))
    return hit, bank
