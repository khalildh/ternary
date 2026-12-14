"""Replace a real compressed file between questions and check stale feedback."""
from collections import Counter
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

from .active_import import CODECS, FORMATS
from .live_table import LiveTable
from .table_dialogue import session
from .table_transfer import load


def evaluate(models, path, seed=726):
    rng = random.Random(seed)
    formats = list(FORMATS)
    rng.shuffle(formats)
    counts = Counter()
    live = LiveTable(models, path)
    for i, (codec, sep) in enumerate(formats):
        raw = f"site{sep}x{sep}y\nA{sep}{i}{sep}{i+2}\nB{sep}{i+2}{sep}{i}\n"
        data = CODECS[codec](raw.encode())
        path.write_bytes(data)
        if i:
            counts["changes"] += 1
            # An old answer is plausible in the old session, but stale here.
            answer = dict(phrase=alias, operation="min", category="A", expected=i-1)
            counts["frozen_accepted"] += int(bool(frozen.teach(**answer)))
            counts["live_rejected"] += live.turn(dict(revision=revision, **answer)).get(
                "abstained") == "missing or stale revision"
            counts["followup_cleared"] += "abstained" in live.turn("maximum?")
            refreshed = live.turn({})
            fresh = live.turn(dict(answer, revision=refreshed["revision"], expected=i+2))
            counts["relearned"] += (fresh.get("candidates") == ["y"]
                                    and live.turn(f'total {alias} for "B"').get("result") == str(i))
            counts["frozen_stale"] += frozen.ask("maximum x")["result"] != str(i+2)
        current = live.turn("maximum x")
        counts["correct"] += current.get("result") == str(i+2)
        counts["format"] += (current.get("codec"), current.get("delimiter")) == (codec, sep)
        revision = current["revision"]
        frozen, _ = session(models, data)
        alias = ("delay", "lag")[i % 2]
        teach = dict(phrase=alias, operation="sum", expected=2*i+2)
        frozen.teach(**teach)
        probe = live.turn(dict(revision=revision, probe_categories=["A", "B"], **teach))
        counts["replanned"] += probe.get("next_category") == "A"
    return dict(seed=seed, versions=len(formats), **counts)


if __name__ == "__main__":
    with TemporaryDirectory() as root:
        print(json.dumps(evaluate(load(Path(sys.argv[1])), Path(root) / "data"), indent=2))
