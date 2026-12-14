"""Learn per-line occurrence counters from GNU filters and plan without subprocesses."""
import json
import random
import re

from tfs import byte_induction, hidden_filter
from tfs.tensor_frontier import solve
from .manual_tools import execute

ALPHABET = b"abAB_\n"
TOOLS = (("/usr/bin/sed", "s/a/A/3"), ("/usr/bin/sed", "s/b/B/2"),
         ("/usr/bin/tr", "-d", "_"), ("/usr/bin/tr", "-s", "b"))
CHECKS = (b"aaaa", b"bbb", b"aba_ba\naaabbb", b"A_B_bbb")


def goal(data):
    def line(row):
        row = re.sub(b"b+", b"b", row.replace(b"_", b""))
        for symbol, index in ((b"a", 3), (b"b", 2)):
            parts = row.split(symbol)
            if len(parts) > index:
                row = symbol.join(parts[:index])+symbol.upper()+symbol.join(parts[index:])
        return row
    return b"\n".join(line(row) for row in data.split(b"\n"))


def evaluate(seed=951, trials=12):
    rng = random.Random(seed)
    tools = list(TOOLS)
    rng.shuffle(tools)
    files = [bytes(rng.choices(b"aaabbb_\n", k=rng.randint(55, 120))) for _ in range(trials)]
    files.append(b"aa"+b"_"*1024+b"a\naab"+b"_"*1024+b"ba")
    fresh_rng = random.Random(23718)
    fresh = [bytes(fresh_rng.choices(ALPHABET, k=fresh_rng.randint(50, 300))) for _ in range(20)]
    models, results = [], []
    for command in tools:
        def invoke(data):
            return execute(command, data)
        sparse = hidden_filter.infer(ALPHABET, invoke, CHECKS)
        runs = tuple(bytes([x])*6 for x in ALPHABET)
        model = hidden_filter.infer(ALPHABET, invoke, CHECKS+runs)
        baseline = byte_induction.infer(ALPHABET, invoke)
        targets = list(map(invoke, files))
        models.append(model)
        results.append(dict(command=command, **model.meta,
                            fresh_exact=sum(hidden_filter.apply(model, x) == invoke(x) for x in fresh),
                            sparse_states=sparse.meta["states"],
                            sparse_exact=sum(hidden_filter.apply(sparse, x) == y
                                             for x, y in zip(files, targets)),
                            previous_byte=sum(byte_induction.apply(baseline, x) == y
                                              for x, y in zip(files, targets)),
                            learned=sum(hidden_filter.apply(model, x) == y
                                        for x, y in zip(files, targets))))
    inputs = [b"aab_bba_bbaa", b"b_abbaabbb\nabbbab_a"]
    plan = solve(inputs, list(map(goal, inputs)), models, hidden_filter.apply, width=64, limit=256)
    if plan["status"] != "solved":
        raise ValueError(plan["status"])

    def run(data):
        for slot in plan["ids"]:
            data = execute(tools[slot], data)
        return data

    return dict(seed=seed, files=len(files), filters=results, plan=plan,
                exact=sum(run(x) == goal(x) for x in files), fresh_seed=23718, fresh_files=len(fresh),
                fresh_exact=sum(run(x) == goal(x) for x in fresh))


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
