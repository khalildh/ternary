"""Close the planning loop inside the lowered numeric actor."""
import argparse
from pathlib import Path

import numpy as np

from tfs import goal_planner, region
from tfs.tensor_recurrence import Graph
from . import world_memory
from .agent_trial import circuit
from .goal_train import transitions
from .lowered_actor import compile_actor, D

LIMIT = 8


def integrate(g, weights=None):
    """Replace the prompt with one planned action and validate each return."""
    original = list(g.initial)
    split = len(g.nodes)
    op, c = g.op, g.const
    def port(name, value):
        wire = g.state(name, np.asarray(value, np.int64))
        g.outputs[name] = wire
        return wire

    def at(x, i):
        return op("take", x, c([i]))

    def eq(x, y):
        return op("sub", c(1), op("sign", op("abs", op("sub", x, y))))

    edges = None
    if weights is None:
        options = port("options", np.zeros((LIMIT, 2)))
    else:
        edges, options, permit, memory, ids = world_memory.lower(g, weights, LIMIT, port)
    action, active, current = goal_planner.lower(g, 31, LIMIT, edges)
    errors = port("rejected", [0])
    steps = port("steps", [0])
    go = op("mul", active, eq(errors, c(0)))
    selected = op("reshape", op("take", options, action), shape=[2])
    token, rhs = at(selected, 0), at(selected, 1)
    left = op("add", current, c(D.NUM))
    right = op("add", rhs, c(D.NUM))
    prefix = op("pack", c([D.BOS, D.CHAIN]), left, token, right, c([D.UNKNOWN]*3+[D.QEND]))
    prompt = op("pack", prefix, c(np.zeros(g.meta["capacity"]-9, np.int64)))
    inputs = {"s:p": prompt, "s:prompt_length": c([9]), "s:budget": c([33])}
    for node in g.nodes[:split]:
        node["inputs"] = [inputs.get(v, v) for v in node["inputs"]]
    g.nodes[:] = g.nodes[split:] + g.nodes[:split]

    # After exactly one delegation, expect the root's published answer,
    # child return and actual compiled result to agree with the transition.
    t = g.outputs["t"]
    result = op("sub", at(t, 31), c(D.NUM))
    expected = op("add", g.observers["successor"], c(D.NUM))
    if weights is not None:
        # The child skill supplies the observation independently of the forecast.
        observed = port("observed", [-1])
        skill = g.observers["skill"]
        live = op("mul", g.observers["finish"], at(skill, 0))
        observation = op("where", live, at(skill, 1), observed)
        expected = op("add", observation, c(D.NUM))
    leaf = op("pack", c([D.BOS, D.BOOK_RAW]), left, token, right, c([D.EQ]))
    trace = op("pack", prefix, c([D.ASK]), leaf, c([D.GO]), leaf, expected,
               c([D.PUBLISH]), expected, c([D.RET, D.RESULT]), expected,
               c([D.DONE, D.PUBLISH]), expected, c([D.RET]))
    match = eq(op("take", t, c(np.arange(33))), trace)
    valid = eq(op("sum", match, axis=0, keepdims=True), c(33))
    if weights is not None:
        allowed = op("max", op("mul", permit, eq(result, c(np.arange(31)))), axis=0)
        valid = op("mul", valid, allowed)
    halt = at(g.outputs["regs"], region.REGS.index("halt"))
    end = op("maximum", halt, op("maximum", g.outputs["fault"], eq(g.outputs["at"], c(33))))
    commit = op("mul", go, op("mul", halt, op("mul", valid, eq(g.outputs["fault"], c(0)))))
    if weights is not None:
        g.outputs["observed"] = op("where", commit, c(-1), observation)
        key = op("add", op("mul", current, c(len(world_memory.ACTIONS))), op("take", ids, action))
        write = op("mul", commit, eq(c(np.arange(world_memory.SIZE)), key))
        g.outputs["memory"] = op("where", write, op("cast", result, dtype="int8"), memory)
        g.observers["surprise"] = op("mul", commit, op("sub", c(1), eq(result, g.observers["successor"])))
    failed = op("sub", op("mul", go, end), commit)
    # Retire the child and root caches before the next independent request.
    # Use the returned value, never the planned successor, to advance the world.
    for k in original:
        next_value = op("where", commit, c(g.initial[k]), g.outputs[k])
        g.outputs[k] = op("where", go, next_value, "s:"+k)
    g.outputs["current"] = op("where", commit, result, current)
    g.outputs["steps"] = op("add", steps, commit)
    g.outputs["rejected"] = op("maximum", errors, failed)
    g.observers.update(committed=commit, returned=result, failed=failed, selected=selected,
                       stopped=op("sub", c(1), go))
    g.meta.update(planner="verified-unit-cost-v1", max_actions=LIMIT)
    return g


def initial(graph, net, start, goals, options, avoid=()):
    if "world" in graph.meta:
        return world_memory.initial(graph, start, goals, options, avoid)
    if not 1 <= len(options) <= LIMIT:
        raise ValueError("provide 1 to 8 allowed actions")
    if any(type(i) is not int or not 0 <= i <= 30 for i in avoid) or start in avoid:
        raise ValueError("invalid forbidden states")
    if any(type(i) is not int for pair in options for i in pair):
        raise ValueError("expected integer tool and operand")
    table = transitions(net, options)
    table[np.isin(table, list(avoid))] = -1
    edges = np.full((31, LIMIT), -1, np.int64)
    edges[:, :len(options)] = table
    s = graph.fresh()
    s.update(goal_planner.problem(edges, start, goals))
    s["options"][:len(options)] = options
    return s


def solve(graph, state, *, return_memory=False):
    """Host clocks ticks and records evidence only. Graph chooses every action."""
    trace = []
    forecasts = []
    for tick in range(64*33*graph.meta["ticks_per_token"]+1):
        state, obs = graph(state)
        if tick == 0:
            distance = obs["distance"].item()
        if obs["committed"].item():
            forecasts.append(obs["successor"].item())
            trace.append([*obs["selected"].tolist(), obs["returned"].item()])
        if obs["stopped"].item():
            status = "rejected" if state["rejected"].item() else "reached" if obs["reached"].item() else "unreachable"
            break
    else:
        status = "budget"
    row = dict(status=status, distance=distance, final=state["current"].item(), trace=trace)
    if "world" in graph.meta:
        row["forecasts"] = forecasts
    return (row, state["memory"]) if return_memory else row


def build(data, checkpoint, out, nets=None, weights=None):
    graph = compile_actor(data, checkpoint, out, 56, nets)
    integrate(graph, None if weights is None else np.load(weights)).save(out / "graph")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "checkpoint", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--nets", type=Path)
    p.add_argument("--weights", type=Path)
    build(**vars(p.parse_args()))
