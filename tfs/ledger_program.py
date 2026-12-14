"""Learn bounded additive actions and verify append-only execution by sequence."""
import numpy as np

from .tensor_frontier import compile_search, solve_compiled
from .tensor_recurrence import Graph


def plan(start, goal, observations, capacity=128):
    """Observations have shape [slot, sample, before/after, counter]."""
    pairs = np.asarray(observations)
    if (pairs.ndim != 4 or not len(pairs) or pairs.shape[1] < 2 or pairs.shape[2:] != (2, len(start))
            or not len(start) or len(start) != len(goal)):
        raise ValueError("invalid observations")
    for a in (pairs, np.asarray(start), np.asarray(goal)):
        if a.dtype.kind not in "iu" or a.min() < 0 or a.max() > 255:
            raise ValueError("expected bounded counters")
    g = compile_search(len(pairs), capacity, len(start))
    g.initial["table"][0] = start
    g.initial["goal"][:] = goal
    op, c = g.op, g.const
    samples = c(pairs.astype(np.int64))
    changes = op("sub", op("take", samples, c(1), axis=2), op("take", samples, c(0), axis=2))
    delta = op("take", changes, c(0), axis=1)
    deviation = op("sub", changes, op("expand", delta, axis=1))
    inconsistent = op("max", op("max", op("abs", deviation), axis=2), axis=1)
    action = g.observers["action"]
    issued = op("sign", op("add", action, c(1)))
    current = op("pack", g.observers["request"])
    candidate = op("add", current, op("pack", op("take", delta, action)))
    excess = op("maximum", op("sub", c(0), candidate), op("sub", candidate, c(255)))
    invalid = op("maximum", op("take", inconsistent, action), op("max", excess, axis=0))
    result = op("cast", op("where", invalid, current, candidate), dtype="int16")
    g.outputs["result"] = op("where", issued, result, g.outputs["result"])
    g.outputs["valid"] = op("maximum", issued, g.outputs["valid"])
    g.observers["delta"] = delta
    program = solve_compiled(g, "ledger")
    learned = g(g.fresh())[1]["delta"]
    return [(i, *learned[i].tolist()) for i in program]


def controller(job, program, *, budget=64):
    """Verify a dedicated ledger from sequence zero, including its final tail.

    Each read returns available, present and a record (job, step, slot, deltas).
    A write is a conditional append at the requested sequence. Acknowledgements
    are never sufficient to advance. Restart by replaying the same graph.
    """
    if type(job) is not int or not 0 < job < 2**31 or type(budget) is not int or budget < 0:
        raise ValueError("invalid job or budget")
    if program and any(len(row) != len(program[0]) or len(row) < 2 or
                       any(type(v) is not int or abs(v) > 2**31 for v in row)
                       or row[0] < 0 for row in program):
        raise ValueError("invalid program")
    n = len(program)
    width = len(program[0])+2 if n else 3
    records = [(job, i, *row) for i, row in enumerate(program)]+[(0,)*width]
    g = Graph()
    op, c = g.op, g.const
    zero, one = c(0), c(1)

    def port(name, size=1):
        return g.state(name, np.zeros(size, np.int64))

    def inv(x):
        return op("sub", one, x)

    def equal(x, y):
        return inv(op("sign", op("abs", op("sub", x, y))))

    step, calls, pending = port("step"), port("calls"), port("pending")
    available, present, record = port("available"), port("present"), port("record", width)
    expected = op("pack", op("take", c(records), step))
    same = equal(op("sum", equal(record, expected), axis=0), c(width))
    tail = equal(step, c(n))
    known = op("mul", pending, available)
    exists = op("mul", known, present)
    empty = op("mul", known, inv(present))
    advance = op("mul", exists, op("mul", same, inv(tail)))
    conflict = op("sub", exists, advance)
    done = op("mul", empty, tail)
    active = inv(op("maximum", done, conflict))
    exhausted = op("mul", active, equal(calls, c(budget)))
    issue = op("sub", active, exhausted)
    write = op("mul", issue, empty)
    read = op("sub", issue, write)
    index = op("add", step, advance)
    g.outputs.update(step=index, calls=op("add", calls, issue), pending=read,
                     available=op("mul", zero, available),
                     present=op("mul", zero, present), record=record)
    g.observers.update(read=read, write=write, index=index, expected=expected,
                       done=done, conflict=conflict, exhausted=exhausted)
    return g
