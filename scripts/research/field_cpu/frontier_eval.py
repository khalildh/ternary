"""Learn variable-length pipelines using a tensor queue and real stdin commands."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import random

from tfs.tensor_frontier import solve
from .manual_tools import execute
from .pipeline_discovery import replay

TOOLS = (("/usr/bin/cut", "-c", "2-"), ("/usr/bin/rev",))


def evaluate():
    rng = random.Random(812)
    def frame():
        return bytes(rng.sample(range(33, 127), 32))+b"\n"
    training = [frame(), frame()]
    unseen = [frame() for _ in range(10)]
    invoke = lru_cache(maxsize=8192)(execute)
    rows = []
    for left, right, reverse in [(3, 4, True), (7, 10, False), (11, 13, True)]:
        def target(data):
            part = data[left:-right-1]
            return (part[::-1] if reverse else part)+b"\n"
        row = solve(training, list(map(target, training)), TOOLS, invoke, width=72, initial=4)
        program = [TOOLS[i] for i in row["ids"]]
        exact = sum(replay(program, data) == target(data) for data in unseen)
        rows.append(dict(left=left, right=right, reverse=reverse, exact=exact, **row))
    return dict(seed=812, tools=TOOLS, training=len(training), unseen=len(unseen),
                subprocesses=invoke.cache_info().misses, tasks=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows = evaluate()
    args.out.write_text(json.dumps(rows, indent=2)+"\n")
    print(rows)
