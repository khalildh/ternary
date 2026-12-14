"""Learn from goal attempts without restoring SQLite between requests."""
import json
import random

from tfs.online_session import Online, compile_online
from .sqlite_session import act, database


def trial(seed, retain, depth=2):
    rng = random.Random(seed)
    slots = list(range(4))
    graph = compile_online(4, 4, depth)
    agent = Online(graph, seed)
    rows = []
    with database() as (writer, reader):
        def read():
            return reader.execute("SELECT value FROM counter").fetchone()[0]

        def invoke(slot):
            act(writer, slots[slot])

        last = 0
        for epoch in range(3):
            previous = slots.copy()
            while slots == previous:
                rng.shuffle(slots)
            for block in range(4):
                calls = correct = planned = false_done = unverified = 0
                for _ in range(10):
                    target = rng.choice([v for v in range(4) if v != last])
                    last = target
                    if not retain:
                        agent.state = graph.fresh()
                    status, trace = agent.run(read, invoke, target)
                    valid = read() == target and not writer.in_transaction
                    unverified += int(status == "unverified")
                    calls += len(trace)
                    planned += sum(trace)
                    correct += int(status == "done" and valid)
                    false_done += int(status == "done" and not valid)
                rows.append(dict(epoch=epoch, block=block, correct=correct, calls=calls,
                                 planned=planned, false_done=false_done, unverified=unverified))
    return rows


def evaluate():
    result = {}
    for name, retain, depth in (("fresh", False, 2), ("single", True, 1), ("pairs", True, 2)):
        rows = [row for seed in range(10) for row in trial(seed, retain, depth)]
        def summary(items):
            return {k:sum(r[k] for r in items) for k in ("correct", "calls", "planned", "false_done", "unverified")}
        result[name] = dict(total=summary(rows), blocks=[summary([r for r in rows if r["block"] == i])
                                                        for i in range(4)])
    return result


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
