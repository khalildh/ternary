"""Calibrate sets of plausible operations and abstain on ambiguous requests."""
from math import ceil

import numpy as np

from .tensor_recurrence import Graph


def ranking(classes):
    """Ordinal votes keep the two models' unrelated score scales separate."""
    if type(classes) is not int or not 2 <= classes <= 128:
        raise ValueError("expected 2 to 128 classes")
    g = Graph()
    op, c = g.op, g.const

    def ranks(key):
        scores = g.state(key, np.zeros(classes, np.int64))
        g.outputs[key] = scores
        # Count the number of other labels strictly above each candidate.
        delta = op("sub", scores, op("expand", scores, axis=1))
        return op("sum", op("maximum", c(0), op("sign", delta)), axis=1)

    cost = op("add", ranks("lexical"), ranks("neural"))
    g.observers["cost"] = cost
    return g


def calibrate(examples, coverage=0.9):
    """Split-conformal constant cutoff using labeled, held-out score pairs."""
    if not examples or not 0 < coverage < 1:
        raise ValueError("invalid calibration set or coverage")
    size = len(examples[0][0]["lexical"])
    g = ranking(size)
    costs = []
    for state, label in examples:
        if type(label) is not int or not 0 <= label < size:
            raise ValueError("invalid target")
        if any(np.shape(state[k]) != (size,) for k in ("lexical", "neural")):
            raise ValueError("invalid score shape")
        costs.append(g(state)[1]["cost"][label].item())
    order = ceil((len(costs)+1)*coverage)
    cutoff = sorted(costs+[2*(size-1)])[order-1]
    g.meta.update(classes=size, cutoff=cutoff, coverage=coverage, samples=len(costs))
    op, c = g.op, g.const
    gap = op("sub", g.observers["cost"], c(cutoff))
    included = op("sub", c(1), op("maximum", c(0), op("sign", gap)))
    count = op("sum", included, axis=0)
    chosen = op("sum", op("mul", included, c(np.arange(size))), axis=0)
    # -1 asks for clarification, zero is the explicitly unsupported class.
    g.observers.update(included=included,
                       decision=op("where", op("sub", count, c(1)), c(-1), chosen))
    return g
