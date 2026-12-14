"""Bounded execution of a learned pipeline through changing, retryable slots."""
import numpy as np

from .tensor_recurrence import Graph


def compile_execution(rules, program, *, budget, reroute=True, trace_capacity=None):
    """Accept only live replies matching the next learned effect on this input.

    Slots are assumed to expose pure functions. A send tick emits a slot and
    data. On the next tick the caller supplies reply and available (0 on
    missing/malformed output). No target output or slot mapping is supplied.
    Disable rerouting to measure retries of the originally planned slot.
    """
    if not rules or type(budget) is not int or budget < 0:
        raise ValueError("expected rules and a nonnegative call budget")
    count = len(rules)
    width = len(rules[0]["source"])
    if any(r["source"].shape != (width,) or r["lut"].shape != (width, 256) for r in rules):
        raise ValueError("inconsistent rule widths")
    if any(type(i) is not int or not 0 <= i < count or not rules[i]["valid"] for i in program):
        raise ValueError("unsupported action")
    g = Graph()
    op, c = g.op, g.const
    zero, one = c(0), c(1)
    ids = c(np.arange(count))

    def port(name, shape=(1,), fill=0):
        return g.state(name, np.full(shape, fill, np.int64))

    def inv(x):
        return op("sub", one, x)

    def equal(a, b):
        return inv(op("sign", op("abs", op("sub", a, b))))

    data = port("data", (width,))
    reply = port("reply", (width,))
    available = port("available")
    step = port("step")
    calls = port("calls")
    pending = port("pending")
    last = port("last")
    tried = port("tried", (count,))
    possible = g.state("possible", np.eye(count, dtype=np.int64))
    if trace_capacity is None:
        length = c(len(program))
        action = op("take", c([*program, 0]), step)
    else:
        # Internal connection to the frontier's reverse predecessor trace.
        length = port("length")
        trace = port("program", (trace_capacity,))
        index = op("maximum", zero, op("sub", op("sub", length, step), one))
        action = op("maximum", zero, op("take", trace, index))
    done = equal(step, length)
    idle = op("mul", inv(pending), inv(done))
    exhausted = op("mul", idle, equal(calls, c(budget)))
    send = op("sub", idle, exhausted)

    # Prefer slots consistent with this effect. Never repeat a failed slot
    # until all alternatives have been tried on this particular input.
    plausible = op("pack", op("take", possible, action, axis=1))
    rank = op("add", op("mul", plausible, c(count)), op("sub", c(count), ids))
    scores = op("mul", inv(tried), rank)
    winner = equal(scores, op("max", scores, axis=0))
    slot = op("sum", op("mul", winner, ids), axis=0)

    if not reroute:
        slot = action

    # Predict all learned effects for the current buffer. Several can agree
    # on a particular input, so keep every compatible interpretation.
    def model(key):
        values = np.stack([r[key] for r in rules])
        return c(values) if trace_capacity is None else g.state("model_"+key, values)

    source = model("source")
    lookup = op("pack", model("lut"))
    offset = c(256*np.arange(count*width).reshape(count, width))
    predictions = op("take", lookup, op("add", offset, op("take", data, source)))
    same = equal(op("sum", equal(predictions, reply), axis=1), c(width))
    matches = op("mul", same, model("valid"))
    observed = op("mul", pending, available)
    accepted = op("mul", observed, op("take", matches, action))
    rejected = op("sub", pending, accepted)
    selected = equal(ids, last)
    evidence = op("where", op("expand", selected, axis=1), matches, possible)
    # A unique identification rules out that effect at other slots under
    # a permutation. These preferences never prevent trying another slot.
    unique = equal(op("sum", matches, axis=0), one)
    exclude = op("mul", op("expand", inv(selected), axis=1), op("mul", matches, unique))
    revised = op("mul", evidence, inv(exclude))
    failures = op("maximum", tried, op("mul", rejected, selected))
    reset = op("maximum", accepted, equal(op("sum", failures, axis=0), c(count)))
    g.outputs.update(data=op("where", accepted, reply, data), reply=reply,
                     available=op("mul", zero, available), step=op("add", step, accepted),
                     calls=op("add", calls, send), pending=send,
                     last=op("where", send, slot, last), tried=op("where", reset, zero, failures),
                     possible=op("where", observed, revised, possible))
    g.observers.update(tool=op("where", send, slot, c(-1)), data=data, done=done,
                       exhausted=exhausted, accepted=accepted, rejected=rejected)
    return g
