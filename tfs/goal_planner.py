"""Shortest unit-cost plans as pure integer tensor operations.

A domain supplies a deterministic [states, actions] successor table. -1 means
unavailable. The same graph accepts different edges, start states and goal sets.
"""
import numpy as np

from .tensor_recurrence import Graph


def problem(table, start, goals):
    table = np.asarray(table)
    if table.ndim != 2 or not table.size or not np.issubdtype(table.dtype, np.integer):
        raise ValueError("expected a nonempty integer transition matrix")
    n = len(table)
    if table.min() < -1 or table.max() >= n:
        raise ValueError("transition outside state space")
    goals = list(goals)
    if not goals or any(type(i) not in (int, np.int64) or not 0 <= i < n for i in [start, *goals]):
        raise ValueError("invalid start or goals")
    mask = np.zeros(n, np.int64)
    mask[goals] = 1
    return dict(edges=table.astype(np.int64), current=np.array([start], np.int64), goals=mask)


def lower(g, n, m, edges=None, *, penalties=None, max_penalty=0, goals=None, horizon=None):
    """Produce action, successor and distance wires. A distance of -1 is failure."""
    if min(n, m) < 1:
        raise ValueError("empty planning domain")
    op, c = g.op, g.const
    def port(key, shape):
        x = g.state(key, np.zeros(shape, np.int64))
        g.outputs[key] = x
        return x

    if edges is None:
        edges = port("edges", (n, m))
    current = port("current", (1,))
    if goals is None:
        goals = port("goals", (n,))
    one, zero = c(1), c(0)
    # Values are n minus distance. Reserve zero for unreachable, including
    # the sentinel gathered by -1 edges. A simple shortest path has < n edges.
    value = op("mul", goals, c(n))
    if horizon is not None and (type(horizon) is not int or horizon < 0):
        raise ValueError("invalid planning horizon")
    rounds = n-1 if horizon is None else min(n-1, horizon)
    for _ in range(rounds):
        adjacent = op("take", op("pack", value, zero), edges)
        best = op("max", adjacent, axis=1)
        value = op("maximum", value, op("sub", best, one))
    here = op("take", value, current)
    reached = op("take", goals, current)
    active = op("sub", op("sign", here), reached)
    row = op("reshape", op("take", edges, current), shape=[m])
    score = op("take", op("pack", value, zero), row)
    ids = c(np.arange(m, dtype=np.int64))
    if penalties is not None:
        # Prefer more reliable tools only among equally short paths.
        score = op("sub", op("mul", score, c(max_penalty+1)), penalties)
    ranked = op("sub", op("mul", score, c(m)), ids)
    gap = op("sub", op("max", ranked, axis=0), ranked)
    winner = op("sub", one, op("sign", gap))
    action = op("sum", op("mul", winner, ids), axis=0, keepdims=True)
    nxt = op("take", row, action)
    g.observers.update(distance=op("where", here, op("sub", c(n), here), c(-1)),
                       reached=reached, active=active, action=op("where", active, action, c(-1)),
                       successor=op("where", active, nxt, current))
    return action, active, current


def compile_planner(n, m, *, horizon=None):
    graph = Graph()
    lower(graph, n, m, horizon=horizon)
    if horizon is not None:
        graph.meta["horizon"] = horizon
    graph.outputs["current"] = graph.observers["successor"]
    graph.meta.update(states=n, actions=m, format="unit-cost-planner-v1")
    return graph
