"""Lower learned dynamics and recurrent observations into the actor."""
import hashlib

import numpy as np

from .world import ACTIONS, STATES

SIZE = STATES * len(ACTIONS)
UNKNOWN = -2


def lower(g, weights, limit, port):
    op, c = g.op, g.const
    if (weights.shape != (len(ACTIONS), 4) or weights.dtype != np.int64
            or weights.min() < -30 or weights.max() > STATES
            or weights[:, 2:].min() < -1 or (weights[:, 2] > weights[:, 3]).any()):
        raise ValueError("invalid world weights")
    ids = port("action_ids", np.zeros(limit))
    enabled = port("enabled", np.zeros(limit))
    permit = port("permit", np.ones(STATES))
    memory = g.state("memory", np.full(SIZE, UNKNOWN, np.int8))
    options = op("take", c(ACTIONS), ids)
    slope, bias, low, high = [op("take", c(col), ids) for col in weights.T]
    x = c(np.arange(STATES)[:, None])
    raw = op("add", op("mul", x, slope), bias)
    # min(raw, high) = high - max(0, high - raw)
    clipped = op("sub", high, op("maximum", c(0), op("sub", high, raw)))
    y = op("maximum", low, clipped)
    prediction = op("where", op("sub", y, c(STATES)), y, c(-1))
    indices = op("add", op("mul", x, c(len(ACTIONS))), ids)
    recalled = op("cast", op("take", memory, indices), dtype="int64")
    edges = op("where", op("sub", recalled, c(UNKNOWN)), recalled, prediction)
    allowed = op("take", op("pack", permit, c(0)), edges)
    edges = op("where", op("mul", allowed, enabled), edges, c(-1))
    g.meta["world"] = hashlib.sha256(np.asarray(ACTIONS, "<i8").tobytes()
                                     + weights.astype("<i8").tobytes()).hexdigest()
    return edges, options, permit, memory, ids


def initial(graph, start, goals, options, avoid=(), memory=None):
    from tfs.goal_planner import problem

    if not 1 <= len(options) <= graph.meta["max_actions"]:
        raise ValueError("invalid number of actions")
    if any(type(x) is not int or not 0 <= x < STATES for x in avoid) or start in avoid:
        raise ValueError("invalid forbidden states")
    if any(type(x) is not int for pair in options for x in pair):
        raise ValueError("expected integer tool and operand")
    state = graph.fresh()
    task = problem(np.zeros((STATES, 1), np.int64), start, goals)
    state.update(current=task["current"], goals=task["goals"])
    state["permit"][list(avoid)] = 0
    state["action_ids"][:len(options)] = [ACTIONS.index(tuple(pair)) for pair in options]
    state["enabled"][:len(options)] = 1
    if memory is not None:
        validate(memory)
        state["memory"] = memory.copy()
    return state


def validate(memory):
    if (memory.shape != (SIZE,) or memory.dtype != np.int8 or memory.min() < UNKNOWN
            or memory.max() >= STATES):
        raise ValueError("invalid observations")
