"""Identify opaque GNU stable sorts and replace later calls with tensor predictions."""
import json
import random

import numpy as np

from tfs.key_order import encode_keys, key_graph, predict, probe_selector
from .manual_tools import execute


def table(rng, rows, columns):
    choices = ["0", "-0", "000", "09", "-15", "-2", "2", "10", "100", "17", "-007"]
    return "".join("\t".join(rng.choices(choices, k=columns))+"\n" for _ in range(rows)).encode()


def identify(invoke, probes, columns):
    alive = np.ones(4*columns, np.int64)
    selector = probe_selector(len(probes))
    calls = 0
    while alive.sum() > 1:
        def score(data):
            inputs = encode_keys(data, columns)
            graph = key_graph(columns, len(inputs["source"]))
            return graph(dict(inputs, alive=alive))[1]["score"].item()

        scores = np.array([score(data) for data in probes], np.int64)
        choice = selector(dict(scores=scores))[1]["choice"].item()
        if choice < 0:
            break
        probe = probes[choice]
        inputs = encode_keys(probe, columns, invoke(probe))
        graph = key_graph(columns, len(inputs["source"]))
        alive = graph(dict(inputs, alive=alive))[0]["alive"]
        calls += 1
    return alive, calls


def evaluate(seed=147, trials=10):
    rng = random.Random(seed)
    columns = 3
    probes = [b"1\t1\t1\n2\t2\t2\n"] + [table(rng, 8, columns) for _ in range(5)]
    unseen = [table(rng, rng.randint(10, 40), columns) for _ in range(trials)]
    rows = []
    for index, (mode, col, direction) in enumerate(key_graph(columns, 1).meta["rules"]):
        flags = ("n" if mode == "integer" else "") + ("r" if direction == "desc" else "")
        argv = ["/usr/bin/sort", "-s", "-t", "\t", f"-k{col+1},{col+1}{flags}"]
        def invoke(data):
            return execute(argv, data)

        alive, calls = identify(invoke, probes, columns)
        exact = sum(predict(data, columns, alive) == invoke(data) for data in unseen)
        rows.append(dict(mode=mode, column=col+1, direction=direction, calls=calls,
                         identified=bool(alive[index] and alive.sum() == 1), exact=exact))
    return dict(seed=seed, trials_per_rule=trials, rules=rows)


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
