"""Generate goal-only episodes and compare the actor to a separate BFS oracle."""
import argparse
from collections import deque
import json
from multiprocessing import Pool
from pathlib import Path
import random

from .goal_actor import Graph, circuit, initial, solve


def outcome(left, token, rhs):
    return {15:left+rhs, 85:left-rhs, 86:left*rhs, 87:min(left,rhs), 88:max(left,rhs)}[token]


def shortest(start, goals, options, avoid):
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        x, d = queue.popleft()
        if x in goals:
            return d
        for token, rhs in options:
            v = outcome(x, token, rhs)
            if 0 <= v <= 30 and v not in seen and v not in avoid:
                seen.add(v)
                queue.append((v, d+1))
    return -1


def cases():
    rng = random.Random(81023)
    remaining = {i:3 for i in range(-1, 9)}
    for _ in range(10000):
        start = rng.randrange(31)
        goals = rng.sample(range(31), rng.choice([1, 2]))
        avoid = sorted(set(rng.sample(range(31), 3)) - {start} - set(goals))
        options = rng.sample([(k, b) for k in (15, 85, 86, 87, 88) for b in range(1, 9)], rng.randrange(2, 7))
        d = shortest(start, goals, options, avoid)
        if remaining.get(d, 0):
            remaining[d] -= 1
            yield dict(start=start, goals=goals, options=options, avoid=avoid)
        if not any(remaining.values()):
            return
    raise RuntimeError("incomplete evaluation")


def setup(graph, data):
    global agent, net
    agent = graph
    net = None if "world" in agent.meta else circuit(data)


def evaluate(case):
    expected = shortest(**case)
    state = initial(agent, net, **case)
    row = solve(agent, state)
    x = case["start"]
    for token, b, result in row["trace"]:
        assert (token, b) in case["options"] and result == outcome(x, token, b)
        assert result not in case["avoid"] and 0 <= result <= 30
        x = result
    ok = (row["distance"] == expected and row["final"] == x and
          ((expected == -1 and row["status"] == "unreachable" and not row["trace"]) or
           (row["status"] == "reached" and len(row["trace"]) == expected and x in case["goals"])))
    return dict(**case, **row, optimal=ok)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("graph", "data", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    with Pool(4, setup, (Graph.load(args.graph), args.data)) as pool, args.out.open("x") as f:
        for row in pool.imap(evaluate, list(cases())):
            f.write(json.dumps(row)+"\n")
            f.flush()
