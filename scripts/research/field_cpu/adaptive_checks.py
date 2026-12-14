"""Compare verification policies against common, hidden random switches."""
import gzip
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

import numpy as np

from tfs.table_dialogue import verification_graph
from .live_table import LiveTable
from .table_transfer import load


def schedules(seed, length):
    rates = [0, .01, .05, .15, .35, .5]
    rng = random.Random(seed)
    streams = []
    for rate in rates:
        stream = [1]
        for _ in range(length-1):
            stream.append(8-stream[-1] if rng.random() < rate else stream[-1])
        streams.append(stream)

    return rates, streams


def replay(stream, interval, graph):
    """Exact two-reply oracle for the binary fixture. Never show unchecked values to the graph."""
    state = graph.fresh() if graph is not None else None
    stale = replies = age = 0
    field = stream[0]
    for i, target in enumerate(stream):
        if i == 0 or (interval and age >= interval):
            field = target
            if i:
                replies += 2
            if graph is not None:
                state, obs = graph(dict(state, field=np.array([field]), uses=np.array([age])))
                interval = obs["interval"].item()
            age = 0
        stale += int(field != target)
        age += 1
    return stale, replies


def replicate(seed, length, results):
    graph = verification_graph()
    totals = {}
    for key, result in results.items():
        stale = replies = 0
        for offset in range(100):
            _, streams = schedules(seed+offset, length)
            for stream, row in zip(streams, result["streams"]):
                a, b = (replay(stream, 0, graph) if key == "adaptive"
                        else replay(stream, int(key), None))
                if offset == 0 and (a, b) != (row["stale"], row["replies"]):
                    raise ValueError("oracle replay diverged from live dialogue")
                stale += a
                replies += b
        totals[key] = dict(stale=stale, replies=replies, cost=8*stale+replies)
    return totals


def evaluate(models, path, seed=19237, length=80):
    path.write_bytes(gzip.compress(b"site,x,y\nA,1,7\nB,7,1\n"))
    rates, streams = schedules(seed, length)
    results = {}
    for interval in [*range(9), "adaptive"]:
        live = LiveTable(models, path, track_changes=True, adaptive=interval == "adaptive",
                         recheck_after=interval if isinstance(interval, int) else 0)
        revision = live.turn({})["revision"]
        rows = []
        for i, stream in enumerate(streams):
            name = f"metric{i}"
            item = dict(revision=revision, phrase=name, operation="min", category="A",
                        expected=1, probe_categories=["A", "B"])
            for _ in range(2):
                live.turn(item)
            replies = stale = 0
            for expected in stream:
                query = f'total {name} for "A"'
                result = live.turn(query)
                if "next_operation" in result:
                    for _ in range(3):
                        category = result["next_category"]
                        value = {"A": expected, "B": 8-expected}[category]
                        result = live.turn(dict(item, category=category, expected=value,
                                                operation=result["next_operation"]))
                        replies += 1
                        if len(result["candidates"]) == 1:
                            break
                    result = live.turn(query)
                stale += int(result["result"] != str(expected))
            rows.append(dict(rate=rates[i], stale=stale, replies=replies))
        replies = sum(r["replies"] for r in rows)
        stale = sum(r["stale"] for r in rows)
        results[str(interval)] = dict(stale=stale, replies=replies, cost=8*stale+replies, streams=rows)
    return dict(seed=seed, requests=len(rates)*length, policies=results,
                replay_100_seeds=replicate(seed, length, results))


if __name__ == "__main__":
    with TemporaryDirectory() as root:
        print(json.dumps(evaluate(load(Path(sys.argv[1])), Path(root) / "table"), indent=2))
