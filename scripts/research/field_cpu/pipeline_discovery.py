"""Infer the length, options and order of stdin filters from final outputs only."""
import argparse
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import random

import numpy as np

from tfs.manual_grounding import compile_index, query
from .manual_tools import discover, execute

INPUTS = (
    b"alpha beta\ncat\ndog fish\nnew\nlast\n",
    b"a\na\na\n\n\n\n\nlast word\n",
    b"\nX\tY\nY\n\t\n\nZ\n",
    b"One\ntwo\nThree\nthree\nthree\n",
    b"long abcdefgh\n\nlonger sentence with many words\nshort\n",
    b"no newline",
)


def candidates(tools, number):
    if type(number) is not int or not 1 <= number <= 999:
        raise ValueError("one bounded count is required")
    for length in (1, 2):
        for steps in product(tools, repeat=length):
            if sum(t[2] for t in steps) != 1:
                continue
            yield tuple((path, flag, *((str(number),) if numeric else ()))
                        for path, flag, numeric, _ in steps)


def replay(program, data, invoke=execute):
    for argv in program:
        data = invoke(argv, data)
    return data


def prepare(number):
    programs = list(candidates(discover()[0], number))
    # Cache identical prefixes and suffix inputs only during probing.
    cached = lru_cache(maxsize=2048)(execute)
    graph = compile_index([("", True)]*len(programs), len(INPUTS))
    state = query(graph, "", True)
    # Only when no available input separates the survivors, prefer a
    # uniquely shortest matching program. Refuse ties at the same length.
    op, c = graph.op, graph.const
    active = graph.outputs["alive"]
    sizes = c(np.array([len(program) for program in programs]))
    ranks = op("where", active, op("sub", c(3), sizes), c(0))
    best = op("max", ranks, axis=0)
    winners = op("where", op("sub", best, ranks), c(0), active)
    tie = op("sub", op("sum", winners, axis=0), c(1))
    index = op("sum", op("mul", winners, c(np.arange(len(programs)))), axis=0)
    graph.observers["shortest"] = op("where", tie, c(-1), index)
    outputs = []
    for j, data in enumerate(INPUTS):
        row = [replay(program, data, cached) for program in programs]
        groups = {}
        state["groups"][j] = [groups.setdefault(value, len(groups)) for value in row]
        outputs.append(row)
    return programs, graph, state, outputs


def infer(prepared, answer):
    programs, graph, state, outputs = prepared
    probes = []
    for _ in range(len(INPUTS)+1):
        _, obs = graph(state)
        selected = obs["choice"].item()
        if selected >= 0:
            return programs[selected], probes, 1
        j = obs["probe"].item()
        if j < 0:
            shortest = obs["shortest"].item()
            return programs[shortest] if shortest >= 0 else None, probes, obs["survivors"].item()
        expected = answer(INPUTS[j])
        probes.append(j)
        matches = np.array([value == expected for value in outputs[j]], np.int64)
        state, _ = graph(dict(state, matches=matches))
    raise RuntimeError("probe budget")


def tasks(n):
    def number(data):
        return b"".join(f"{i:6d}\t".encode()+s for i, s in enumerate(data.splitlines(True), 1))

    def count(values):
        return f"{len(values)}\n".encode()

    def first(data):
        return b"".join(data.splitlines(True)[:n])

    def last(data):
        return b"".join(data.splitlines(True)[-n:])

    return {
        "words in opening rows": lambda d: count(first(d).split()),
        "words in closing rows": lambda d: count(last(d).split()),
        "bytes in opening rows": lambda d: count(first(d)),
        "bytes in closing rows": lambda d: count(last(d)),
        "line numbers before tail": lambda d: last(number(d)),
        "line numbers after tail": lambda d: number(last(d)),
        "line numbers before head": lambda d: first(number(d)),
        "show tabs in initial bytes": lambda d: d[:n].replace(b"\t", b"^I"),
        "show tabs before clipping": lambda d: d.replace(b"\t", b"^I")[:n],
        "final bytes": lambda d: d[-n:],
    }


def evaluate(number=3):
    bank = prepare(number)
    rng = random.Random(1843)
    inputs = [b"".join(rng.choice([b"a\n", b"\tfoo\n", b"c d\n", b"\n", b"long name\n"])
                       for _ in range(12)) for _ in range(10)]
    rows = []
    for name, oracle in tasks(number).items():
        program, probes, remaining = infer(bank, oracle)
        exact = sum(replay(program, d) == oracle(d) for d in inputs) if program else 0
        rows.append(dict(task=name, probes=probes, remaining=remaining, program=program, exact=exact))
    return dict(number=number, candidates=len(bank[0]), inputs=len(inputs), results=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.write_text(json.dumps(evaluate(), indent=2)+"\n")
