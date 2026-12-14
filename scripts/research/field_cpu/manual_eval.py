"""Evaluate documentation retrieval and correction from different sample bytes."""
import argparse
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
import random

from .manual_tools import choose, discover, execute

DEMO = b"R\tq\nR\tq\n\n\n\nblue word\nEND\n"


def numbered(data, skip=False):
    n = 0
    result = []
    for line in data.splitlines(True):
        if not skip or line != b"\n":
            n += 1
            line = f"{n:6d}\t".encode()+line
        result.append(line)
    return b"".join(result)


def count(n):
    return f"{n}\n".encode()


def tasks():
    return [
        ("give me the first 3 lines", lambda d: b"".join(d.splitlines(True)[:3])),
        ("last 2 lines", lambda d: b"".join(d.splitlines(True)[-2:])),
        ("first 7 bytes", lambda d: d[:7]),
        ("last 9 bytes", lambda d: d[-9:]),
        ("count words", lambda d: count(len(d.split()))),
        ("count lines", lambda d: count(d.count(b"\n"))),
        ("byte count", lambda d: count(len(d))),
        ("maximum display width", lambda d: count(max(map(lambda x:len(x.expandtabs()), d.splitlines())))),
        ("number all lines", numbered),
        ("number nonempty lines", lambda d: numbered(d, True)),
        ("display tabs", lambda d: d.replace(b"\t", b"^I")),
        ("squeeze repeated empty lines", lambda d: b"".join(
            line if line == b"\n" else b"".join(items) for line, items in groupby(d.splitlines(True)))),
        ("only print duplicate lines", lambda d: b"".join(
            line for line, items in groupby(d.splitlines(True)) if len(list(items)) > 1)),
        ("only print unique lines", lambda d: b"".join(
            line for line, items in groupby(d.splitlines(True)) if len(list(items)) == 1)),
        ("how many tokens are there", lambda d: count(len(d.split()))),
        ("put an index next to every row", numbered),
        ("keep the opening 3 rows", lambda d: b"".join(d.splitlines(True)[:3])),
        ("trim down to the final 6 octets", lambda d: d[-6:]),
    ]


def evaluate(seed=719):
    catalog = discover()
    rng = random.Random(seed)
    data = []
    for _ in range(8):
        rows = [rng.choice([b"red", b"green tea", b"\t", b"BLUE", b""]) for _ in range(18)]
        data.append(b"\n".join(rows)+b"\n")
    results = []
    for text, oracle in tasks():
        row = dict(text=text)
        for mode in ("manual", "example", "adaptive"):
            examples = [] if mode == "manual" else [(DEMO, oracle(DEMO))]
            probes = []
            def answer(data):
                probes.append(data.decode())
                return oracle(data)
            command = choose(catalog, text, examples, ask=answer if mode == "adaptive" else None)
            commands = [command] if command else []
            # Freeze the synthesized program before checking any target bytes.
            def replay(d):
                for command in commands:
                    d = execute(command, d)
                return d
            row[mode] = dict(argv=commands, probes=probes, exact=sum(bool(commands) and replay(d) == oracle(d) for d in data))
        results.append(row)
    return dict(seed=seed, candidates=len(catalog[0]), payloads=len(data), results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    rows = evaluate()
    p.parse_args().out.write_text(json.dumps(rows, indent=2)+"\n")
    for mode in ("manual", "example", "adaptive"):
        print(mode, Counter(row[mode]["exact"] for row in rows["results"]))
