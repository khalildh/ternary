"""Aggregate Tern's integer scene-order pilot logs without fitting a model."""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def summarize(path: Path) -> dict[str, dict[str, float | int]]:
    totals: dict[tuple[str, int], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    runs: dict[tuple[str, int], set[int]] = defaultdict(set)
    for line in path.read_text().splitlines():
        fields = dict(token.split("=", 1) for token in line.split()[1:])
        assert line.startswith("RESULT ")
        key = (fields["split"], int(fields["erase"]))
        seed = int(fields["seed"])
        assert seed not in runs[key], (key, seed)
        runs[key].add(seed)
        for name in ("scenes", "withheld_pairs", "predicted_pairs", "both_correct", "x_correct", "z_correct", "fit_elapsed_ns"):
            totals[key][name] += int(fields[name])
    out = {}
    for (split, erase), row in sorted(totals.items()):
        n, p, c = (row[name] for name in ("withheld_pairs", "predicted_pairs", "both_correct"))
        out[f"{split}_{erase}"] = {
            "seeds": sorted(runs[split, erase]),
            **row,
            "pair_precision": c / p,
            "pair_recall": c / n,
            "pair_f1": 2 * c / (n + p),
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = summarize(args.log)
    result = json.dumps(summary, indent=2) + "\n"
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end="")
