"""Summarize preregistered FB-AUTO resplit runs after RAM has terminated."""

import argparse
import gzip
import json
import math
import re
from pathlib import Path


def fields(line: str) -> dict[str, str]:
    return dict(token.split("=", 1) for token in line.split() if "=" in token)


def read_text(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as handle:
            return handle.read()
    return path.read_text()


def choose(*paths: Path) -> Path:
    return next(path for path in paths if path.exists())


def tern_metrics(path: Path, expected: int) -> dict:
    lines = read_text(path).splitlines()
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


def ram_metrics(path: Path, max_epochs: int = 200) -> dict:
    text = read_text(path)
    marker = "++++++++++++ Early Stopping +++++++++++++"
    assert text.count(marker) == 1, "RAM run incomplete or duplicate terminal block"
    terminal = text.split(marker, 1)[1]
    started = [int(value) for value in re.findall(
        r"^Epoch (\d+) starts training\.\.\.$", text, re.MULTILINE
    )]
    improved = [int(value) for value in re.findall(
        r"^Epoch=(\d+), Valid MRR increases\.$", text, re.MULTILINE
    )]
    losses = re.findall(r"^Epoch (\d+) train, Loss=([^\n]+)$", text, re.MULTILINE)
    assert started == list(range(1, started[-1] + 1)), "missing RAM training epoch"
    assert len(losses) == len(started), "missing RAM training loss"
    assert [int(epoch) for epoch, _ in losses] == started
    assert all(math.isfinite(float(loss)) for _, loss in losses), "nonfinite RAM loss"
    assert improved and improved == sorted(set(improved)), "invalid validation history"
    epoch = re.search(r"Best epoch (\d+)", terminal)
    mrr = re.search(r"Mean reciprocal rank: ([0-9.]+)", terminal)
    hits1 = re.search(r"Hits @1: ([0-9.]+)", terminal)
    hits10 = re.search(r"Hits @10: ([0-9.]+)", terminal)
    assert epoch and mrr and hits1 and hits10
    best_epoch = int(epoch.group(1))
    assert best_epoch == improved[-1], "terminal best epoch differs from validation selection"
    assert started[-1] <= max_epochs and (
        started[-1] - best_epoch >= 10 or started[-1] == max_epochs
    ), "RAM stopped before its configured gate"
    test_mrr = float(mrr.group(1))
    test_hits1 = float(hits1.group(1))
    test_hits10 = float(hits10.group(1))
    assert 0 <= test_hits1 <= test_hits10 <= 1
    assert 0 <= test_mrr <= 1
    return {"best_validation_epoch": best_epoch,
            "last_training_epoch": started[-1],
            "validation_improvement_count": len(improved),
            "test_mrr": test_mrr,
            "test_hits1": test_hits1,
            "test_hits10": test_hits10}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("seeds", nargs="+", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = {}
    for seed in args.seeds:
        manifest_path = choose(args.run_dir / f"fbauto_resplit_{seed}_manifest.json",
                               args.run_dir / f"tern_fbauto_resplit_{seed}" /
                               "resplit_manifest.json")
        manifest = json.loads(manifest_path.read_text())
        audit = json.loads((args.run_dir / f"fbauto_resplit_{seed}_protocol_audit.json").read_text())
        assert manifest["seed"] == seed
        expected = audit["splits"]["test"]["masked_queries"]
        assert audit["splits"]["valid"]["masked_queries"] == 8895
        assert expected == 8564
        tern_path = choose(args.run_dir / f"fbauto_resplit_{seed}_tern.log.gz",
                           args.run_dir / f"fbauto_resplit_{seed}_tern.log")
        ram_path = choose(args.run_dir / f"fbauto_resplit_{seed}_ram.log.gz",
                          args.run_dir / f"fbauto_resplit_{seed}_ram.log")
        tern = tern_metrics(tern_path, expected)
        ram = ram_metrics(ram_path)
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
