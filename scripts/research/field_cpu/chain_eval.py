"""End-to-end evaluation on old requests, fresh wording and held-out chains."""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path
import random

import numpy as np

from .agent_trial import GOLD, TEST, TOOLS
from .chain_train import programs
from .lowered_eval import Graph, episode, exact


def panel(data):
    for i, x in enumerate(data["panel"]):
        yield ("original", i, x, GOLD[i//16], *TEST[i % len(TEST)])
    for i, x in enumerate(data["fresh"]):
        yield ("fresh", i, x, GOLD[i], *TEST[i])
    rng = random.Random(923)
    for length in (3, 4):
        choices = programs(length, held=True)
        rng.shuffle(choices)
        index = 0
        for program in choices:
            pairs = list(TEST)
            rng.shuffle(pairs)
            for a, b in pairs:
                value, right = a, b
                for op in program:
                    value = {15:value+right, 85:value-right, 86:value*right,
                             87:min(value,right), 88:max(value,right)}[op]
                    if not 0 <= value <= 30:
                        break
                    right = 2
                else:
                    x = np.stack([data["first" if j == 0 else "tail"][TOOLS.index(op)]
                                  for j, op in enumerate(program)])
                    yield (f"held{length}", index, x, program, a, b)
                    index += 1
                    break
            if index == 16:
                break
        if index != 16:
            raise ValueError("not enough valid chains")


def init(graph):
    global actor
    actor = graph


def score(item):
    group, index, x, target, a, b = item
    row, _ = episode(actor, x, a, b)
    row.update(group=group, index=index, operands=[a, b], target=target, selected=row["program"] == target,
               executed=exact(row, row["program"], a, b), exact=exact(row, target, a, b))
    return row


def evaluate(graph, queries, out, workers):
    with np.load(queries) as data:
        items = list(panel(dict(data)))
    with Pool(workers, initializer=init, initargs=(Graph.load(graph),)) as pool, out.open("x") as f:
        for row in pool.imap(score, items):
            f.write(json.dumps(row)+"\n")
            f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("graph", "queries", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=4)
    evaluate(**vars(p.parse_args()))
