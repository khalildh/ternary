"""Route fresh observations to an active, cached or unknown numeric rule."""
import numpy as np

from .numeric_edit import predict
from .tensor_recurrence import Graph


def _lookup(g, expected, replies, size):
    op, c = g.op, g.const
    errors = op("max", op("abs", op("sub", expected, replies)), axis=1)
    hits = op("sub", c(1), op("sign", errors))
    count = op("sum", hits, axis=0)
    unique = op("sub", c(1), op("sign", op("abs", op("sub", count, c(1)))))
    route = op("mul", unique, op("matmul", hits, c(np.arange(1, size+1))))
    return route, count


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
    route, _ = _lookup(g, c(expected), replies, len(rules))
    unique = op("sign", route)
    accept = op("sub", c(1), op("sign", op("abs", op("sub", route, active))))
    g.observers.update(route=route, accept=op("mul", unique, accept))
    return g


def check(graph, active, observe):
    state = graph.fresh()
    state["active"][0] = active + 1
    state["replies"] = _measure(graph, observe)
    obs = graph(state)[1]
    return bool(obs["accept"].item()), obs["route"].item()-1


VERIFY, DISCOVER, ACCEPT, STOP = range(4)
EVENTS = ("", "reuse", "learn", "reconfirm", "inconclusive")


def controller(rules, probes, active, attempts):
    """One transition consumes either a verification batch or discovery result.

    Rows and active IDs are one-based. Unused rows contain -1, outside the
    measurement domain. At most one new row can be learned per retry.
    """
    if not 0 <= active < len(rules) or len(set(probes)) < 2:
        raise ValueError("invalid initial rule or probes")
    if type(attempts) is not int or attempts < 1:
        raise ValueError("expected a positive attempt budget")
    size = len(rules) + attempts - 1
    initial = np.full((size, len(probes)), -1, np.int64)
    initial[:len(rules)] = [[predict(rule, x) for x in probes] for rule in rules]
    g = Graph()
    g.meta.update(probes=list(probes))
    op, c = g.op, g.const
    zero, one = c(0), c(1)

    def equal(a, b):
        return op("sub", one, op("sign", op("abs", op("sub", a, b))))

    bank = g.state("bank", initial)
    used = g.state("used", len(rules))
    current = g.state("active", active+1)
    left = g.state("left", attempts)
    phase = g.state("phase", VERIFY)
    replies = g.state("replies", np.zeros(len(probes), np.int64))
    valid = g.state("valid", 0)
    route, count = _lookup(g, bank, replies, size)
    checking = equal(phase, c(VERIFY))
    learning = equal(phase, c(DISCOVER))
    remaining = op("sub", left, checking)
    unique = op("mul", valid, op("sign", route))
    accepted = op("mul", unique, equal(route, current))
    retry = op("where", unique, c(VERIFY), c(DISCOVER))
    after_check = op("where", accepted, c(ACCEPT),
                     op("where", remaining, retry, c(STOP)))
    # Terminal phases are absorbing. A discovery can only trigger another
    # verification, never authorize publication.
    next_phase = op("where", checking, after_check, op("where", learning, c(VERIFY), phase))
    reusing = op("mul", checking, equal(next_phase, c(VERIFY)))
    write = op("mul", learning, op("mul", valid, equal(count, zero)))
    next_used = op("add", used, write)
    rows = equal(c(np.arange(1, size+1)[:, None]), next_used)
    updated = op("where", op("mul", rows, write), replies, bank)
    selected = op("where", write, next_used, op("where", unique, route, current))
    next_active = op("where", equal(next_phase, c(VERIFY)), selected, current)
    discovered = op("where", write, c(2), op("where", unique, c(3), c(4)))
    event = op("where", learning, discovered, reusing)
    g.outputs.update(bank=updated, used=next_used, active=next_active, left=remaining,
                     phase=next_phase, replies=replies, valid=zero)
    g.observers.update(event=event, write=write)
    return g


def _measure(graph, observe):
    replies = np.zeros(len(graph.meta["probes"]), np.int64)
    for i, x in enumerate(graph.meta["probes"]):
        value = observe(x)
        if type(value) is not int or not 0 <= value <= 999999:
            raise ValueError("invalid monitor reply")
        replies[i] = value
    return replies


def advance(graph, state, read):
    """Supply a batch from a sensor or a candidate rule. None means discovery failed."""
    replies = _measure(graph, read) if read is not None else np.zeros_like(state["replies"])
    return graph(dict(state, replies=replies, valid=np.asarray(int(read is not None))))


def _inline(graph, child, inputs):
    """Copy one tensor DAG into another, wiring its state ports to supplied nodes."""
    wires = {"s:"+key: inputs[key] for key in child.initial}
    wires.update({key: graph.const(value) for key, value in child.constants.items()})
    for node in child.nodes:
        args = [wires[key] for key in node["inputs"]]
        wires[node["name"]] = graph.op(node["op"], *args, **node["attrs"])
    return tuple({key: wires[value] for key, value in ports.items()}
                 for ports in (child.outputs, child.observers))


def fused_controller(rules, probes, active, attempts, pool):
    """Consume one measurement per tick across verification and rediscovery."""
    from .numeric_edit import discovery_graph

    outer = controller(rules, probes, active, attempts)
    search = discovery_graph(pool)
    g = Graph()
    op, c = g.op, g.const
    zero, one = c(0), c(1)

    def equal(a, b):
        return op("sub", one, op("sign", op("abs", op("sub", a, b))))

    # Both DAGs run every tick. Commit a transition only when its input is ready.
    policy = {k: g.state(k, v) for k, v in outer.initial.items() if k not in ("valid", "replies")}
    checking = equal(policy["phase"], c(VERIFY))
    learning = equal(policy["phase"], c(DISCOVER))
    reply = g.state("reply", 0)
    index = g.state("index", 0)
    batch = g.state("batch", np.zeros(len(probes), np.int64))
    mask = op("mul", checking, equal(index, c(np.arange(len(probes)))))
    batch = op("where", mask, reply, batch)
    checked = op("mul", checking, equal(index, c(len(probes)-1)))
    next_index = op("where", checked, zero, op("add", index, checking))

    history = {k: g.state("search_"+k, v) for k, v in search.initial.items() if k != "reply"}
    result, coefficients = _inline(g, search, dict(history, reply=reply))
    finished = op("mul", learning, op("sign", op("abs", result["status"])))
    collecting = op("sub", learning, finished)
    for k in history:
        g.outputs["search_"+k] = op("where", collecting, result[k], c(search.initial[k]))

    predicted = op("add", op("mul", coefficients["slope"], c(probes)), coefficients["bias"])
    # Out-of-domain predictions cannot enter the cache.
    outside = op("maximum", op("sub", zero, predicted), op("sub", predicted, c(999999)))
    bounded = equal(op("maximum", zero, op("max", outside, axis=0)), zero)
    valid = op("where", checking, one, op("mul", bounded, equal(result["status"], one)))
    inputs = dict(policy, valid=valid, replies=op("where", checking, batch, predicted))
    updated, actions = _inline(g, outer, inputs)
    commit = op("add", checked, finished)
    for key, old in policy.items():
        g.outputs[key] = op("where", commit, updated[key], old)
    for key, action in actions.items():
        g.observers[key] = op("mul", commit, action)
    for key, value in coefficients.items():
        g.observers[key] = op("mul", g.observers["write"], value)

    phase = g.outputs["phase"]
    verifying = equal(phase, c(VERIFY))
    next_check = op("take", c(probes), next_index)
    query = op("where", verifying, next_check,
               op("where", equal(phase, c(DISCOVER)), g.outputs["search_probe"], c(-1)))
    g.state("probe", probes[0])
    g.outputs.update(probe=query, reply=zero, index=next_index, batch=batch)
    g.observers["replan"] = op("mul", commit, verifying)
    return g
