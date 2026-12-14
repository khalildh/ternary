"""Run text and operands through a saved actor. Optional supervised memory update."""
import argparse
import json
from pathlib import Path

import numpy as np

from .agent_trial import circuit, discover
from .continual_trial import features
from .lowered_actor import Graph
from .lowered_eval import episode
from .lowered_memory import read_memory
from .pilot import Stream, encode, tokenizer


def run(model, library, graph, request, a, b, memory=None, teach=None, data=None, save=None):
    if teach is not None and (data is None or save is None):
        raise ValueError("lessons require --data and a fresh --save file")
    if save is not None and save.exists():
        raise ValueError("use a new memory path")
    target = 0
    if teach is not None:
        target = 1 + discover(circuit(data), json.loads(teach.read_text()))
    stream = Stream(model, library)
    x = features(stream, encode(tokenizer(model), request))
    prior = read_memory(memory) if memory else None
    row, updated = episode(Graph.load(graph), x, a, b, prior, target)
    if save is not None:
        if not row["halt"]:
            raise RuntimeError("actor did not halt, memory not saved")
        with save.open("xb") as f:
            np.savez(f, **updated)
    print(json.dumps(row))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "library", "graph"):
        p.add_argument(name, type=Path)
    p.add_argument("request")
    p.add_argument("a", type=int)
    p.add_argument("b", type=int)
    for name in ("memory", "teach", "data", "save"):
        p.add_argument("--"+name, type=Path)
    run(**vars(p.parse_args()))
