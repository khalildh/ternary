"""Infer a lost write outcome from changes in independently readable sensors."""
import numpy as np

from .tensor_recurrence import Graph


def compile_outcomes(program, samples, labels, initial, *, budget):
    """Samples are [action, hypothesis, before/after, sensor].

    Each hypothesis is labeled 0 (not applied), 1 (applied), or 2 (conflict).
    Effects must be additive and the external state stable during observation.
    Only a resolved absence permits retry. An unresolved write is terminal
    when no sensor separates the surviving explanations.
    """
    pairs = np.asarray(samples)
    if (pairs.ndim != 4 or min(pairs.shape) < 1 or pairs.shape[2] != 2
            or pairs.dtype.kind not in "iu" or np.any(pairs > 10**6) or np.any(pairs < -10**6)):
        raise ValueError("invalid calibration")
    actions, count, _, width = pairs.shape
    if (len(labels) != count or not {0, 1} <= set(labels) <= {0, 1, 2}
            or any(type(x) is not int for x in labels)):
        raise ValueError("invalid outcome labels")
    if (len(initial) != width or any(type(x) is not int or abs(x) > 10**6 for x in initial)
            or type(budget) is not int or not 0 <= budget <= 10**6
            or any(type(x) is not int or not 0 <= x < actions for x in program)):
        raise ValueError("invalid execution parameters")
    g = Graph()
    op, c = g.op, g.const
    zero, one = c(0), c(1)

    def inv(x):
        return op("sub", one, x)

    def equal(x, y):
        return inv(op("sign", op("abs", op("sub", x, y))))

    def port(name, size=1, fill=0):
        return g.state(name, np.full(size, fill, np.int64))

    step, calls, waiting = port("step"), port("calls"), port("waiting")
    last, available, reply = port("last"), port("available"), port("reply")
    possible = port("possible", count, 1)
    baseline = g.state("baseline", np.array(initial, np.int64))
    observations = c(pairs.astype(np.int64))
    effects = op("sub", op("take", observations, c(1), axis=2),
                 op("take", observations, c(0), axis=2))
    # Before any writes, require at least one recognizable success for
    # every planned action. A constant sensor cannot establish success.
    positive = c(np.flatnonzero(np.array(labels) == 1))
    other = c(np.flatnonzero(np.array(labels) != 1))
    successes = op("expand", op("take", effects, positive, axis=1), axis=2)
    alternatives = op("expand", op("take", effects, other, axis=1), axis=1)
    identical = equal(op("sum", equal(successes, alternatives), axis=3), c(width))
    recognizable = op("max", inv(op("max", identical, axis=2)), axis=1)
    supported = op("take", recognizable, c(np.array(program, np.int64)))
    blocked = op("max", op("pack", zero, inv(supported)), axis=0)
    action = op("take", c([*program, 0]), step)
    predicted = op("add", baseline, op("take", effects, op("pack", action), axis=0))
    predicted = op("reshape", predicted, shape=[count, width])
    match = equal(op("pack", op("take", predicted, last, axis=1)), reply)
    live = op("where", op("mul", waiting, available), op("mul", possible, match), possible)
    total = op("sum", live, axis=0)

    # Maximize the number of surviving pairs separated by a single read.
    left, right = np.triu_indices(count, 1)
    live_pairs = op("mul", op("take", live, c(left)), op("take", live, c(right)))
    split = inv(equal(op("take", predicted, c(left)), op("take", predicted, c(right))))
    scores = op("matmul", live_pairs, split)
    ids = c(np.arange(width))
    rank = op("sub", op("mul", scores, c(width)), ids)
    sensor = op("sum", op("mul", ids, equal(rank, op("max", rank, axis=0))), axis=0)
    separate = op("sign", op("max", scores, axis=0))
    resolved = op("mul", waiting, inv(separate))
    conflict = op("mul", resolved, equal(total, zero))
    unanimous = [equal(op("sum", op("mul", live, c(np.array(labels) == v)), axis=0), total)
                 for v in (0, 1, 2)]
    known = op("mul", resolved, op("sign", total))
    advance = op("mul", known, unanimous[1])
    retry = op("mul", known, unanimous[0])
    adverse = op("mul", known, unanimous[2])
    conflict = op("maximum", conflict, adverse)
    settled = op("add", advance, retry)
    ambiguous = op("maximum", blocked, op("sub", known, op("add", settled, adverse)))
    done = equal(step, c(len(program)))
    want_write = op("mul", inv(blocked), op("mul", inv(done), op("maximum", inv(waiting), retry)))
    want_read = op("mul", waiting, separate)
    exhausted = op("mul", equal(calls, c(budget)), op("add", want_read, want_write))
    write = op("mul", want_write, inv(exhausted))
    read = op("mul", want_read, inv(exhausted))
    # With no separating sensor all surviving predictions are identical.
    next_base = op("div", op("matmul", live, predicted), op("maximum", total, one))
    g.outputs.update(step=op("add", step, advance), calls=op("add", calls, op("add", write, read)),
                     baseline=op("where", settled, next_base, baseline),
                     possible=op("where", settled, one, live), last=op("where", read, sensor, last),
                     waiting=op("maximum", op("maximum", write, read),
                                op("mul", waiting, inv(settled))), reply=reply,
                     available=op("mul", zero, available))
    g.observers.update(action=op("where", write, action, c(-1)),
                       sensor=op("where", read, sensor, c(-1)), done=done,
                       exhausted=exhausted, ambiguous=ambiguous, conflict=conflict)
    return g
