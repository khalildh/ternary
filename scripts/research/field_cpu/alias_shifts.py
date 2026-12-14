"""Change the intended column while the compressed table stays identical."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from .live_table import LiveTable
from .table_transfer import load


def evaluate(models, path):
    fields = ["east", "west", "north", "south"]
    values = [7, 21, 34, 53]
    raw = ",".join(fields) + "\n" + ",".join(map(str, values)) + "\n"
    path.write_bytes(gzip.compress(raw.encode()))
    results = {}
    for tracking in (False, True):
        live = LiveTable(models, path, error_budget=1, track_changes=tracking)
        revision = live.turn({})["revision"]
        counts = Counter()
        for old, original in enumerate(values):
            for new, changed in enumerate(values):
                if old == new:
                    continue
                for kind, replies in (
                    ("change", [changed, changed, changed]),
                    ("outlier", [changed, original, original]),
                    ("change_with_noise", [changed, original, changed]),
                ):
                    alias = f"signal{old}{new}{kind.replace('_', '')}"
                    item = dict(revision=revision, phrase=alias, operation="min")
                    for value in (original, original):
                        live.turn(dict(item, expected=value))
                    query = "maximum " + alias
                    assert live.turn(query)["field"] == fields[old]
                    for i, value in enumerate(replies):
                        response = live.turn(dict(item, expected=value))
                        if i == 0:
                            counts["paused"] += int("abstained" in live.turn(query))
                        item["operation"] = response.get("next_operation") or "min"
                    final = live.turn(query)
                    assert final["revision"] == revision
                    target = old if kind == "outlier" else new
                    counts[kind] += int(final.get("field") == fields[target])
        results["tracking" if tracking else "fixed"] = dict(counts)
    return dict(trials_per_kind=12, **results)


if __name__ == "__main__":
    with TemporaryDirectory() as root:
        print(json.dumps(evaluate(load(Path(sys.argv[1])), Path(root) / "table"), indent=2))
