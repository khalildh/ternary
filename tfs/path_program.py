"""Search for programs over learned path rules with no per-action host calls."""
import numpy as np

from .path_edit import WIDTH, _encode, _spans
from .tensor_frontier import compile_search


def compile_program(rules, examples, capacity=128):
    """Connect frontier requests to the learned span actions in the same DAG."""
    if not rules or not examples:
        raise ValueError("expected rules and examples")
    masks = np.stack([rule(rule.fresh())[1]["hits"] for rule in rules])
    if not (masks.sum(axis=1) == 1).all():
        raise ValueError("need unambiguous tool rules")
    vocab = {}
    source = np.array([_encode(x, vocab) for x, _ in examples])
    target = np.array([_encode(y, vocab) for _, y in examples])
    if len(vocab) > np.iinfo(np.int16).max:
        raise ValueError("too many components")
    g = compile_search(len(rules), capacity, source.size)
    g.initial["table"][0] = source.ravel()
    g.initial["goal"][:] = target.ravel()
    op, c = g.op, g.const
    action = g.observers["action"]
    issued = op("sign", op("add", action, c(1)))
    selected = op("take", c(masks), action)
    rows = op("reshape", g.observers["request"], shape=[len(examples), WIDTH])
    spans = _spans(g, rows, len(examples))
    # An undefined intermediate becomes an all-zero row. Every subsequent
    # span on that row is empty, so it can never reach a nonempty goal.
    result = op("matmul", selected, spans)
    packed = op("cast", op("pack", result), dtype="int16")
    g.outputs["result"] = op("where", issued, packed, g.outputs["result"])
    g.outputs["valid"] = op("maximum", issued, g.outputs["valid"])
    return g


def solve(graph):
    """Tick a compiled search to its terminal status and decode its trace."""
    state = graph.fresh()
    while True:
        state, obs = graph(state)
        if obs["full"].item():
            raise ValueError("path search capacity exhausted")
        if obs["unreachable"].item():
            raise ValueError("no matching path program")
        if obs["done"].item():
            return state["program"][:state["length"].item()][::-1].tolist()
