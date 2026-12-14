"""Measure the cost and stale answers of scheduled alias verification."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from .live_table import LiveTable
from .table_transfer import load


def evaluate(models, path):
    path.write_bytes(gzip.compress(b"site,x,y\nA,1,7\nB,7,1\n"))
    results = {}
    for interval in (0, 1, 3, 6):
        live = LiveTable(models, path, track_changes=True, recheck_after=interval)
        revision = live.turn({})["revision"]
        counts = Counter(stale=0, checks=0, replies=0, worst_stale=0)
        # Include every possible single switch after the first answer, plus no switch.
        for switch in range(2, 14):
            name = f"delay{switch}"
            item = dict(revision=revision, phrase=name, operation="min", category="A",
                        expected=1, probe_categories=["A", "B"])
            for _ in range(2):
                live.turn(item)
            stale = 0
            for turn in range(1, 13):
                expected = 7 if turn >= switch else 1
                query = f'total {name} for "A"'
                result = live.turn(query)
                if "next_operation" in result:
                    counts["checks"] += 1
                    for _ in range(3):
                        category = result["next_category"]
                        value = {"A": expected, "B": 8-expected}[category]
                        result = live.turn(dict(item, category=category, expected=value,
                                                operation=result["next_operation"]))
                        counts["replies"] += 1
                        if len(result["candidates"]) == 1:
                            break
                    result = live.turn(query)
                stale += int(result["result"] != str(expected))
            counts["worst_stale"] = max(stale, counts["worst_stale"])
            counts["stale"] += stale
        results[str(interval)] = dict(counts)
    return dict(requests_per_interval=144, intervals=results)


if __name__ == "__main__":
    with TemporaryDirectory() as root:
        print(json.dumps(evaluate(load(Path(sys.argv[1])), Path(root) / "table"), indent=2))
