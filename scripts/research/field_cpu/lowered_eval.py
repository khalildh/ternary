"""Score complete actor episodes, including every child request and return."""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from tfs.actor_graph_curriculum import leaf
from .agent_trial import GOLD, TEST, reference
from .lowered_actor import D, Graph, PERSISTENT, recurrent_actor


def episode(graph, x, a, b, memory=None, lesson=0, memory_key=None):
    clauses = x.ndim == 2
    if clauses:
        if (graph.meta.get("max_calls") != 4 or not 2 <= len(x) <= 4
                or x.shape[1] != 768 or lesson):
            raise ValueError("expected 2 to 4 clauses without a lesson")
        suffix, x = x[1:], x[0]
    if x.shape != (768,) or x.dtype != np.int8 or not (0 <= a <= 30 and 0 <= b <= 30):
        raise ValueError("invalid actor inputs")
    actor = recurrent_actor.Run(graph)
    if memory is not None:
        for name in PERSISTENT:
            actor.state[name][:] = memory[name]
    if clauses:
        actor.state["suffix"][:len(suffix)] = suffix
        actor.state["clause_count"][:] = len(suffix)+1
    if "memory_key" in actor.state:
        actor.state["memory_key"][:] = x if memory_key is None else memory_key
    actor.state["instruction"][:] = x
    actor.state["operands"][:] = (a, b)
    actor.state["lesson"][:] = lesson
    actor.run([])
    # Only observe the graph. No action generation or result delivery here.
    children = [[t for t, owner in zip(actor.tokens, actor.owners) if owner == child][:6]
                for child in range(1, actor.regs["serial"]+1)]
    answer = actor.public_answer()
    state = actor.state
    state2, obs = graph(state)
    if not obs["stopped"][0] or any(not np.array_equal(state[k], state2[k]) for k in state):
        raise RuntimeError("halt or budget was not absorbing")
    first = actor.tokens
    program = (first[3],) + tuple(t for t in first[5:4+graph.meta.get("max_calls", 2)] if t != D.UNKNOWN)
    row = dict(program=program, requests=children, events=[e["result"] for e in actor.events],
               answer=answer[0]-D.NUM if len(answer)==1 else None, halt=actor.regs["halt"],
               forbidden=actor.forbidden_nonzero, tokens=actor.at)
    return row, {k: state[k].copy() for k in PERSISTENT}


def exact(row, program, a, b):
    expected, results = [], []
    for op in program:
        expected.append(leaf(a, op, b, 2))
        a = {15:a+b, 85:a-b, 86:a*b, 87:min(a,b), 88:max(a,b)}[op]
        results.append(a)
        b = 2
    return bool(row["halt"] and not row["forbidden"] and row["requests"] == expected
                and row["events"] == results and row["answer"] == a)


def init_worker(graph):
    global actor_graph
    actor_graph = graph


def score(item):
    task, index, x = item
    a, b = TEST[index % len(TEST)]
    row, _ = episode(actor_graph, x, a, b)
    row.update(task=task, index=index, selected=row["program"]==GOLD[task],
               executed=exact(row, row["program"], a, b), exact=exact(row, GOLD[task], a, b),
               answer_ok=row["answer"]==reference(task, a, b))
    return row


def evaluate(path, data, out, workers):
    items = [(t, j, x) for t, states in enumerate(np.load(data / "states.npy"))
             for j, x in enumerate(states[24:])]
    with Pool(workers, initializer=init_worker, initargs=(Graph.load(path),)) as pool:
        rows = pool.map(score, items, chunksize=2)
    out.write_text("".join(json.dumps(row)+"\n" for row in rows))
    print({k:sum(r[k] for r in rows) for k in ("selected","executed","exact","answer_ok","halt","forbidden")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("path", "data", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=4)
    evaluate(**vars(p.parse_args()))
