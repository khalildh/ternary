"""Route fresh observations to an active, cached or unknown numeric rule."""
import numpy as np

from .numeric_edit import predict
from .tensor_recurrence import Graph


def compile_monitor(rules, probes):
    """Compare every rule at distinct inputs. A zero route requires rediscovery."""
    if not rules or len(set(probes)) < 2:
        raise ValueError("need rules and distinct probes")
    expected = np.array([[predict(rule, x) for x in probes] for rule in rules])
    g = Graph()
    op, c = g.op, g.const
    g.meta.update(probes=list(probes))
    replies = g.state("replies", np.zeros(len(probes), np.int64))
    active = g.state("active", np.zeros(1, np.int64))
    g.outputs.update(replies=replies, active=active)
    errors = op("max", op("abs", op("sub", c(expected), replies)), axis=1)
    hits = op("sub", c(1), op("sign", errors))
    count = op("sum", hits, axis=0)
    unique = op("sub", c(1), op("sign", op("abs", op("sub", count, c(1)))))
    route = op("mul", unique, op("matmul", hits, c(np.arange(1, len(rules)+1))))
    accept = op("sub", c(1), op("sign", op("abs", op("sub", route, active))))
    g.observers.update(route=route, accept=op("mul", unique, accept))
    return g


def check(graph, active, observe):
    state = graph.fresh()
    state["active"][0] = active + 1
    for i, x in enumerate(graph.meta["probes"]):
        value = observe(x)
        if type(value) is not int or not 0 <= value <= 999999:
            raise ValueError("invalid monitor reply")
        state["replies"][i] = value
    obs = graph(state)[1]
    return bool(obs["accept"].item()), obs["route"].item()-1
