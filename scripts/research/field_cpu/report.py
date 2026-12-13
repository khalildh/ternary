"""Package the audited results without copying model weights, input or checkpoints."""
import argparse
import json
from pathlib import Path

from .audit import audit
from .pilot import MILESTONES, REV


def report(run, dest):
    summary = []
    records = []
    modes = ("auto", "none", "wrong", "archive")
    for n in MILESTONES:
        variants = [(False, False)]
        if n >= 4000000:
            variants.extend([(True, False), (True, True)])
        for short, weighted in variants:
            tag = f"{n}.short" if short else str(n)
            if weighted:
                tag += ".weighted"
            metrics = audit(run, n, short=short, weighted=weighted)
            metrics["search"] = "weighted" if weighted else "longest"
            metrics["question"] = "short" if short else "standard"
            summary.append(metrics)
            scores = json.loads((run / f"{tag}.json").read_text())["modes"]
            for i, row in enumerate(scores["auto"]["rows"]):
                record = dict(tokens=n, question=metrics["question"], search=metrics["search"],
                              position=row["position"],
                              match=row["match"], expected=row["expected"])
                for mode in modes:
                    record[mode] = scores[mode]["rows"][i]["predicted"]
                records.append(record)
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "metrics.json").write_text(json.dumps(dict(source_tree=REV, runs=summary), indent=2) + "\n")
    (dest / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    report(args.run, args.dest)
