"""Lower a continual instruction head and persistent correction slots into the actor."""
import argparse
from types import SimpleNamespace
from pathlib import Path

import numpy as np

from tern import intref_hybrid_decode as HD
from tfs import actor_mid_data as D, compiled_clock, recurrent_actor, region
from tfs.tensor_recurrence import Graph
from .agent_trial import PROGRAMS, V

CAPACITY = 56
SLOTS = 16
PERSISTENT = ("keys", "actions", "valid", "cursor")


def add_request(graph, weights):
    """Prepend numeric nodes to the existing clock. Replace only its prompt wires."""
    if weights.shape != (2+30*769,) or weights[:2].tolist() != [1, 30]:
        raise ValueError("expected one 30-program next6 readout")
    if graph.meta["vocabulary"] != V or graph.meta["capacity"] < 7:
        raise ValueError("incompatible actor")
    start = len(graph.nodes)
    op, c = graph.op, graph.const
    def port(name, shape):
        wire = graph.state(name, np.zeros(shape, np.int64))
        graph.outputs[name] = wire
        return wire

    def equal(x, y):
        return op("sub", one, op("sign", op("abs", op("sub", x, y))))

    one = c(np.ones(1, dtype=np.int64))
    x = port("instruction", (768,))
    args = port("operands", (2,))
    keys = port("keys", (SLOTS, 768))
    actions = port("actions", (SLOTS,))
    valid = port("valid", (SLOTS,))
    cursor = port("cursor", (1,))
    # Zero means inference. A trusted outcome verifier can submit a one-based
    # program correction. The current episode always uses the pre-update choice.
    lesson = port("lesson", (1,))
    scores = op("matmul", c(weights[2:].reshape(30, 769)), op("pack", x, one))
    ids = c(np.arange(30, dtype=np.int64))
    # Break ties like numpy's first-index argmax.
    ranked = op("sub", op("mul", scores, c(30)), ids)
    chosen = op("max", op("mul", ids, equal(ranked, op("max", ranked, axis=0))), axis=0, keepdims=True)
    hits = op("mul", valid, equal(op("max", op("abs", op("sub", keys, x)), axis=1), c(0)))
    hit = op("max", hits, axis=0, keepdims=True)
    lookup = op("sum", op("mul", hits, actions), axis=0, keepdims=True)
    decision = op("where", hit, lookup, chosen)
    codes = c(np.array([[p[0], p[1] if len(p)==2 else D.UNKNOWN] for p in PROGRAMS], np.int64))
    pair = op("matmul", equal(ids, decision), codes)
    def at(v, i):
        return op("take", v, c(np.array([i], np.int64)))
    operands = op("add", args, c(D.NUM))
    prompt = op("pack", c([D.BOS, D.CHAIN]), at(operands, 0), at(pair, 0), at(operands, 1),
                at(pair, 1), c([D.QEND]), c(np.zeros(graph.meta["capacity"]-7, np.int64)))
    length = c(np.array([7], np.int64))
    front = graph.nodes[start:]
    for node in graph.nodes[:start]:
        node["inputs"] = [{"s:p": prompt, "s:prompt_length": length}.get(v, v) for v in node["inputs"]]
    graph.nodes[:] = front + graph.nodes[:start]
    # Write at root halt only. The host can persist these four output tensors
    # between episodes. No mutation on inference, fault or idle ticks.
    halt = region.REGS.index("halt")
    event = op("sub", at(graph.outputs["regs"], halt), at("s:regs", halt))
    allowed = op("max", equal(op("sub", lesson, one), ids), axis=0, keepdims=True)
    write = op("mul", event, op("mul", allowed, equal(graph.outputs["fault"], c(0))))
    slot = op("where", hit, hits, equal(c(np.arange(SLOTS)), cursor))
    select = op("mul", write, slot)
    graph.outputs["keys"] = op("where", op("reshape", select, shape=[SLOTS, 1]), x, keys)
    graph.outputs["actions"] = op("where", select, op("sub", lesson, one), actions)
    graph.outputs["valid"] = op("maximum", valid, select)
    nxt = op("add", cursor, op("mul", write, op("sub", one, hit)))
    graph.outputs["cursor"] = op("mul", nxt, op("sub", one, equal(nxt, c(SLOTS))))
    graph.observers.update(program=decision, memory_hit=hit, memory_write=write)
    graph.meta.update(request="next6-int8", memory_slots=SLOTS, program_table=[list(p) for p in PROGRAMS])
    return graph


def build(data, checkpoint, policy, out):
    out.mkdir(exist_ok=False)
    cfg, params = HD.load_params(checkpoint)
    region.export(out / "actors", V)
    actors = region.Nets(out / "actors", V)
    actors.control.fast = actors.permission.fast = True
    # Only token delivery is used, so the inline projection is intentionally zero.
    skill = SimpleNamespace()
    skill.net = region.NumericCircuit(data / "skill", V)
    skill.net.fast = True
    skill.state_names = tuple(n for n in skill.net.inputs if n.startswith("fs_"))
    skill.projection = np.zeros((31, cfg.D), dtype=np.int64)
    skill.inline_stage = "publish"
    clock = compiled_clock.Nets(compiled_clock.export(out / "clock", CAPACITY, V))
    phase = recurrent_actor.export_phase(out / "phase", CAPACITY, V, cfg.NL)
    graph = recurrent_actor.compile_graph(cfg, params, actors, skill, clock, phase, "token", toy_only=False)
    add_request(graph, np.load(policy)).save(out / "graph")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "checkpoint", "policy", "out"):
        parser.add_argument(name, type=Path)
    build(**vars(parser.parse_args()))
