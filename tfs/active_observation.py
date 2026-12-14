"""Choose read-only observations before committing to a hidden-context action."""
import numpy as np

from .tensor_recurrence import Graph


def compile_policy(observations, successes, *, budget=24, confidence=99, odds=9):
    """Rows are calibration cases. Columns are binary sensors or action outcomes.

    Use a uniform prior and independent sensor errors with odds of 9:1 or 3:1.
    Relative likelihoods are capped at 531441:1 to bound integer products.
    """
    obs, ok = map(np.asarray, (observations, successes))
    if (obs.ndim != 2 or ok.ndim != 2 or len(obs) != len(ok)
            or not 1 <= len(obs) <= 128 or not 1 <= obs.shape[1] <= 256
            or not 1 <= ok.shape[1] <= 256
            or not np.isin(obs, (0, 1)).all() or not np.isin(ok, (0, 1)).all()):
        raise ValueError("expected aligned binary observations and outcomes")
    if type(budget) is not int or not 1 <= budget <= 1024 or type(confidence) is not int or not 51 <= confidence <= 100:
        raise ValueError("invalid policy bounds")
    if type(odds) is not int or odds not in (3, 9):
        raise ValueError("sensor odds must be 3 or 9")
    cap = 6 if odds == 9 else 12
    g = Graph()
    g.meta.update(budget=budget, confidence=confidence, rows=len(obs), odds=odds)
    op, c = g.op, g.const
    one, zero = c(1), c(0)
    sensors, outcomes = c(obs.astype(np.int64)), c(ok.astype(np.int64))
    losses = g.state("losses", np.zeros(len(obs), np.int64))
    visits = g.state("visits", np.zeros(obs.shape[1], np.int64))
    answer = g.state("answer", np.array([-1], np.int64))

    def winner(scores, size):
        ids = c(np.arange(size))
        ranked = op("sub", op("mul", scores, c(size)), ids)
        gap = op("sub", op("max", ranked, axis=0), ranked)
        return op("sum", op("where", gap, zero, ids), axis=0, keepdims=True)

    def positive(x):
        return op("maximum", zero, op("sign", x))

    neg = op("sub", zero, losses)
    gap = op("sub", op("max", neg, axis=0), neg)
    exponent = op("maximum", zero, op("sub", c(cap), gap))
    mass = op("take", c(odds**np.arange(cap+1, dtype=np.int64)), exponent)
    total = op("sum", mass, axis=0)
    benefits = op("matmul", mass, outcomes)
    best = winner(benefits, ok.shape[1])
    margin = op("sub", op("mul", op("max", benefits, axis=0), c(100)),
                op("mul", total, c(confidence)))
    commit = positive(op("add", margin, one))
    unsupported = op("sub", one, op("max", outcomes, axis=1))
    reject_margin = op("sub", op("mul", op("sum", op("mul", mass, unsupported), axis=0), c(100)),
                       op("mul", total, c(confidence)))
    reject = positive(op("add", reject_margin, one))
    # Maximize the smaller predictive partition. This avoids probing a sensor
    # that would return the same answer in every remaining context.
    yes = op("matmul", mass, sensors)
    balance = op("sub", total, op("maximum", yes, op("sub", total, yes)))
    utility = op("sub", op("mul", balance, c(budget+1)), visits)
    probe = winner(utility, obs.shape[1])
    left = positive(op("sub", c(budget), op("sum", visits, axis=0)))
    useful = positive(op("max", balance, axis=0))
    active = op("mul", op("sub", one, op("maximum", commit, reject)), op("mul", left, useful))
    update = op("mul", active, positive(op("add", answer, one)))
    expected = op("reshape", op("take", sensors, probe, axis=1), shape=[len(obs)])
    mismatch = op("abs", op("sub", expected, answer))
    pick = op("sub", one, op("sign", op("abs", op("sub", c(np.arange(obs.shape[1])), probe))))
    g.outputs.update(losses=op("add", losses, op("mul", update, mismatch)),
                     visits=op("add", visits, op("mul", update, pick)), answer=c([-1]))
    g.observers.update(action=op("where", commit, best, c(-1)),
                       probe=op("where", active, probe, c(-1)), mass=mass, total=total, rejected=reject)
    return g


def decide(graph, observe):
    """The graph only receives the selected sensor's answer."""
    state = graph.fresh()
    trace = []
    for _ in range(graph.meta["budget"]+1):
        _, obs = graph(state)
        probe = obs["probe"].item()
        if probe < 0:
            return obs["action"].item(), trace
        value = observe(probe)
        if value not in (0, 1):
            raise ValueError("expected a binary sensor answer")
        trace.append([probe, int(value)])
        state, _ = graph(dict(state, answer=np.array([value], np.int64)))
    raise RuntimeError("policy exceeded observation budget")
