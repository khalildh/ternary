"""Teach verified associations and test the graph after a cold restart."""
import argparse
import json
from pathlib import Path

import numpy as np

from .agent_trial import GOLD, circuit, identify
from .continual_trial import features
from .chain_policy import combine
from .lowered_actor import Graph, PERSISTENT
from .lowered_eval import episode, exact
from .pilot import Stream, encode, tokenizer


def read_memory(path):
    with np.load(path, allow_pickle=False) as data:
        return {k:data[k] for k in PERSISTENT}


def trial(model, library, data, path, out):
    out.mkdir(exist_ok=False)
    stream = Stream(model, library)
    tok = tokenizer(model)
    net = circuit(data)
    graph = Graph.load(path)
    names = "amber pearl violet ruby teal azure ivory coral".split()
    vectors = [features(stream, encode(tok, f"Apply the {name} rule.")) for name in names]
    keys = vectors
    if graph.meta.get("max_calls") == 4:
        vectors = [combine(f"Apply the {name} rule.", v) for name, v in zip(names, keys)]
    samples = []
    memory = None
    for i, x in enumerate(vectors):
        label = identify(net, i)
        before, memory = episode(graph, x, 5, 2, memory, label+1, keys[i])
        samples.append(dict(name=names[i], before=exact(before, GOLD[i], 5, 2)))
    np.savez(out / "learned.npz", **memory)
    memory = read_memory(out / "learned.npz")
    graph = Graph.load(path)
    for i, x in enumerate(vectors):
        after, _ = episode(graph, x, 7, 2, memory, memory_key=keys[i])
        samples[i]["restart"] = exact(after, GOLD[i], 7, 2)
    # Correct one binding. It must affect the next request, never its own input.
    previous, memory = episode(graph, vectors[0], 5, 2, memory, identify(net, 6)+1, keys[0])
    if not exact(previous, GOLD[0], 5, 2):
        raise RuntimeError("correction leaked into the current request")
    np.savez(out / "revised.npz", **memory)
    memory = read_memory(out / "revised.npz")
    for i, x in enumerate(vectors):
        revised, _ = episode(graph, x, 4, 3, memory, memory_key=keys[i])
        samples[i]["revised"] = exact(revised, GOLD[6 if i == 0 else i], 4, 3)
    result = dict(samples=samples, slots=int(memory["valid"].sum()))
    print(result)
    (out / "results.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "library", "data", "path", "out"):
        p.add_argument(name, type=Path)
    trial(**vars(p.parse_args()))
