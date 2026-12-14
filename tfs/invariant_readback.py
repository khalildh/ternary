"""Verify additive actions using projections learned from passive snapshots."""
from itertools import product

import numpy as np

from .tensor_recurrence import Graph


def compile_readback(program, passive, samples, initial, *, budget):
    """Passive snapshots contain no local writes. Samples are successful
    [slot, trial, before/after, sensor] observations, possibly with interference.
    A read must return an atomic snapshot after the attempted write has settled.
    """
    idle, pairs, start = map(np.asarray, (passive, samples, initial))
    if (start.ndim != 1 or not 1 <= start.size <= 6 or idle.ndim != 2
            or len(idle) < 2 or idle.shape[1:] != start.shape or pairs.ndim != 4
            or not pairs.shape[0] or pairs.shape[1] < 2 or pairs.shape[2:] != (2, start.size)):
        raise ValueError("invalid calibration dimensions")
    for values in (idle, pairs, start):
        if values.dtype.kind not in "iu" or np.any(values < -10**9) or np.any(values > 10**9):
            raise ValueError("expected bounded integer snapshots")
    if (type(budget) is not int or not 0 <= budget <= 10**6 or
            any(type(i) is not int or not 0 <= i < len(pairs) for i in program)):
        raise ValueError("invalid program or budget")
    g = Graph()
    op, c = g.op, g.const
    zero, one = c(0), c(1)

    def inv(x):
        return op("sub", one, x)

    def equal(a, b):
        return inv(op("sign", op("abs", op("sub", a, b))))

    def port(name, width=1):
        return g.state(name, np.zeros(width, np.int64))

    # Include one sign per nonzero ternary direction. No sensor roles or
    # peer event counts are inputs to the graph.
    directions = np.array(list(product((-1, 0, 1), repeat=start.size)))
    weights = c(directions[len(directions)//2+1:].T)

    def project(values):
        return op("matmul", values, weights)

    observations = project(c(idle.astype(np.int64)))
    reference = op("take", observations, c(0))
    stable = equal(op("max", op("abs", op("sub", observations, reference)), axis=0), zero)
    measured = project(c(pairs.astype(np.int64)))
    changes = op("sub", op("take", measured, c(1), axis=2), op("take", measured, c(0), axis=2))
    effect = op("take", changes, c(0), axis=1)
    error = op("abs", op("sub", changes, op("expand", effect, axis=1)))
    consistent = equal(op("max", error, axis=1), zero)
    # Require all retained projections to make consistent predictions
    # across every used action, including those with zero projected effect.
    used = c(np.array(program, np.int64))
    failures = op("take", inv(consistent), used)
    reliable = op("mul", stable, equal(op("sum", failures, axis=0), zero))
    effects = op("mul", reliable, effect)
    visible = op("sign", op("max", op("abs", effects), axis=1))
    blocked = op("max", op("pack", zero, inv(op("take", visible, used))), axis=0)

    step, calls, waiting = port("step"), port("calls"), port("waiting")
    available, reply = port("available"), port("reply", start.size)
    baseline = g.state("baseline", start.astype(np.int64))
    action = op("take", c([*program, 0]), step)
    expected = op("pack", op("take", effects, action))
    actual = op("mul", reliable, project(op("sub", reply, baseline)))

    def identical(a, b):
        return equal(op("max", op("abs", op("sub", a, b)), axis=0), zero)

    observed = op("mul", waiting, available)
    advance = op("mul", observed, identical(actual, expected))
    absent = op("mul", observed, identical(actual, zero))
    conflict = op("sub", observed, op("maximum", advance, absent))
    done = equal(step, c(len(program)))
    need_write = op("mul", inv(op("maximum", blocked, done)), op("maximum", inv(waiting), absent))
    need_read = op("mul", waiting, inv(available))
    exhausted = op("mul", equal(calls, c(budget)), op("add", need_write, need_read))
    write = op("mul", need_write, inv(exhausted))
    read = op("mul", need_read, inv(exhausted))
    g.outputs.update(step=op("add", step, advance), calls=op("add", calls, op("add", write, read)),
                     baseline=op("where", advance, reply, baseline),
                     waiting=op("maximum", write, op("mul", waiting, inv(advance))),
                     reply=reply, available=op("mul", conflict, available))
    g.observers.update(action=op("where", write, action, c(-1)),
                       sensor=op("where", read, zero, c(-1)), done=done, ambiguous=blocked,
                       conflict=conflict, exhausted=exhausted, reliable=reliable)
    return g
