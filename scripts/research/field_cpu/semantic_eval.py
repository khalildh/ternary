"""Benchmark shared intermediate states on real filters and unseen file contents."""
import argparse
from itertools import groupby
import json
from pathlib import Path
import random

from .pipeline_discovery import replay
from .semantic_search import Search

TOOLS = (("/usr/bin/cat", "-n"), ("/usr/bin/cat", "-T"), ("/usr/bin/cat", "-E"),
         ("/usr/bin/head", "-n", "5"), ("/usr/bin/tail", "-n", "3"),
         ("/usr/bin/cat", "-s"), ("/usr/bin/uniq", "-d"))
TRAIN = (b"foo\n\n\n\n\nbar\nbar\nlast\n", b"a\tb\nb\nc\nd\ne\nf\ng\n", b"\nA\n\n\nB\tB\nC\nd\n")
TASKS = ((5, 3, 0, 4, 1, 2), (3, 0, 4, 1, 2), (6, 0, 1, 2),
         (5, 4, 0, 1), (3, 5, 4, 0), (0, 4, 2), (3, 6, 0), (4, 6, 2),
         (6, 5, 0, 1), (6, 4, 0), (5, 3, 4, 1, 0, 2), (3, 5, 0, 1, 4, 2))


def reference(steps, data):
    """Independent byte oracle for newline-terminated ASCII fixtures."""
    for i in steps:
        lines = data.splitlines(True)
        if i == 0:
            data = b"".join(f"{n:6d}\t".encode()+line for n, line in enumerate(lines, 1))
        elif i == 1:
            data = data.replace(b"\t", b"^I")
        elif i == 2:
            data = data.replace(b"\n", b"$\n")
        elif i == 3:
            data = b"".join(lines[:5])
        elif i == 4:
            data = b"".join(lines[-3:])
        elif i == 5:
            data = b"".join(line if line == b"\n" else b"".join(group)
                            for line, group in groupby(lines))
        elif i == 6:
            data = b"".join(line for line, group in groupby(lines) if len(list(group)) > 1)
        else:
            raise ValueError(i)
    return data


def fixtures(seed, size):
    rng = random.Random(seed)
    return [b"".join(rng.choice([b"\n", b"x\n", b"a\tb\n", b"Q\n"])*rng.randint(1, 3)
                       for _ in range(rng.randint(1, 8))) for _ in range(size)]


def evaluate():
    unseen = fixtures(741, 12)
    search = Search(TOOLS)
    depth = 6
    naive = sum(len(TOOLS)**i for i in range(1, depth+1))
    rows = [dict(task=task) for task in TASKS]
    metrics = {}
    for n in (1, len(TRAIN)):
        stats = search.build(TRAIN[:n], depth)
        metrics[n] = stats
        for task, row in zip(TASKS, rows):
            program = search.plan(reference(task, x) for x in TRAIN[:n])
            assert program is not None
            exact = sum(replay(program, x) == reference(task, x) for x in unseen)
            row[n] = dict(plan=[TOOLS.index(op) for op in program], exact=exact)
    # Only training probes can feed a failure back into search.
    stress = fixtures(901, 24)
    fresh = fixtures(1016, 18)
    assert len(set(fresh)) == len(fresh) and set(fresh).isdisjoint((*TRAIN, *stress, *unseen))
    for task, row in zip(TASKS, rows):
        examples = [(x, reference(task, x)) for x in (*TRAIN, *stress)]
        program, history = search.refine(examples, depth)
        baseline = [TOOLS[i] for i in row[3]["plan"]]
        assert program is not None
        row["refined"] = dict(plan=[TOOLS.index(op) for op in program], rounds=len(history),
                              original=sum(replay(baseline, x) == reference(task, x) for x in fresh),
                              exact=sum(replay(program, x) == reference(task, x) for x in fresh))
    return dict(depth=depth, tools=TOOLS, programs=naive, unseen=len(unseen),
                fresh=len(fresh), stress=len(stress), total_calls=search.invoke.cache_info().misses,
                metrics=metrics, tasks=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = evaluate()
    args.out.write_text(json.dumps(result, indent=2)+"\n")
    print(result["metrics"])
    for n in result["metrics"]:
        print(n, sum(r[n]["exact"] for r in result["tasks"]))
