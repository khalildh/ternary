"""Summarize preregistered FB-AUTO resplit runs after RAM has terminated."""

import argparse
import json
import re
from pathlib import Path


def fields(line: str) -> dict[str, str]:
    return dict(token.split("=", 1) for token in line.split() if "=" in token)


def tern_metrics(path: Path, expected: int) -> dict:
    lines = path.read_text().splitlines()
    rows = [fields(line) for line in lines if line.startswith("QUERY ")]
    assert len(rows) == expected, (path, len(rows), expected)
    assert [int(row["index"]) for row in rows] == list(range(expected))
    for row in rows:
        assert int(row["selected_best"]) + int(row["selected_worst"]) == int(row["selected"])
    return {
        "queries": len(rows),
        "average_tie_mrr": sum(2 / int(row["selected"]) for row in rows) / len(rows),
        "worst_tie_mrr": sum(1 / int(row["selected_worst"]) for row in rows) / len(rows),
        "best_tie_mrr": sum(1 / int(row["selected_best"]) for row in rows) / len(rows),
        "average_tie_hits1": sum(int(row["selected"]) == 2 for row in rows) / len(rows),
    }


def ram_metrics(path: Path) -> dict:
    text = path.read_text()
    assert "++++++++++++ Early Stopping +++++++++++++" in text, "RAM run incomplete"
    epoch = re.search(r"Best epoch (\d+)", text)
    mrr = re.search(r"Mean reciprocal rank: ([0-9.]+)", text)
    hits1 = re.search(r"Hits @1: ([0-9.]+)", text)
    hits10 = re.search(r"Hits @10: ([0-9.]+)", text)
    assert epoch and mrr and hits1 and hits10
    return {"best_validation_epoch": int(epoch.group(1)),
            "test_mrr": float(mrr.group(1)),
            "test_hits1": float(hits1.group(1)),
            "test_hits10": float(hits10.group(1))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("seeds", nargs="+", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = {}
    for seed in args.seeds:
        manifest = json.loads((args.run_dir / f"tern_fbauto_resplit_{seed}" /
                               "resplit_manifest.json").read_text())
        audit = json.loads((args.run_dir / f"fbauto_resplit_{seed}_protocol_audit.json").read_text())
        assert manifest["seed"] == seed
        expected = audit["splits"]["test"]["masked_queries"]
        assert audit["splits"]["valid"]["masked_queries"] == 8895
        assert expected == 8564
        tern = tern_metrics(args.run_dir / f"fbauto_resplit_{seed}_tern.log", expected)
        ram = ram_metrics(args.run_dir / f"fbauto_resplit_{seed}_ram.log")
        runs[str(seed)] = {
            "split_sha256": manifest["split_sha256"],
            "tern": tern,
            "ram": ram,
            "worst_tie_minus_ram_mrr": tern["worst_tie_mrr"] - ram["test_mrr"],
        }
    result = {
        "protocol": "full-entity filtered MRR over all masked positions on relation-stratified FB-AUTO resplits",
        "runs": runs,
        "mean_worst_tie_minus_ram_mrr": sum(r["worst_tie_minus_ram_mrr"] for r in runs.values()) / len(runs),
        "preregistered_criterion_met": all(r["worst_tie_minus_ram_mrr"] > 0 for r in runs.values()),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
