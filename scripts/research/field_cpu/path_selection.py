"""Compare probe policies across all orders of a shared path pool."""
from itertools import permutations
import json

from tfs import path_edit
from .path_requests import PROBES, TOOLS, measure

POOL = ("a/b", "c/d", "x/y/y", "m/n/o")
TARGET = "dist/code/new/site.css"


def evaluate():
    rows = []
    for i, tool in enumerate(TOOLS):
        previous = TOOLS[i-1]
        rule = path_edit.train([(x, measure(previous, x)) for x in PROBES])
        # Reuse deterministic GNU outputs across policies to isolate query counts.
        outputs = {x: measure(tool, x) for x in (*POOL, TARGET)}
        for adaptive in (False, True):
            calls = correct = 0
            for probes in permutations(POOL):
                graph = path_edit.recovery(rule, TARGET, probes, attempts=2, adaptive=adaptive)
                state = graph.fresh()
                while state["status"].item() == 0:
                    calls += 1
                    state, obs = path_edit.observe(graph, state, outputs.__getitem__)
                    if obs["replan"].item():
                        proposed = path_edit.export_rule(state["hits"])
                        if path_edit.predict(proposed, TARGET) != outputs[TARGET]:
                            raise AssertionError("wrong replacement rule")
                correct += int(state["status"].item() == 1)
            rows.append(dict(tool=tool, adaptive=adaptive, correct=correct, calls=calls))
    return rows


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
