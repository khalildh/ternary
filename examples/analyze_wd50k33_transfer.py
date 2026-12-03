"""Report WD50K_33 transfer on statements absent from earlier WD variants."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from summarize_nary_adaptive_paths import fields, read_log_lines


def queries(path):
    return [fields(line) for line in read_log_lines(path) if line.startswith("QUERY ")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source33", type=Path)
    parser.add_argument("source66", type=Path)
    parser.add_argument("source100", type=Path)
    parser.add_argument("pair_log", type=Path)
    parser.add_argument("combined_log", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    test_statements = (args.source33 / "test.txt").read_text().splitlines()
    previous = {line for source in (args.source66, args.source100)
                for split in ("train", "valid", "test")
                for line in (source / f"{split}.txt").read_text().splitlines()}
    pair, combined = queries(args.pair_log), queries(args.combined_log)
    assert len(pair) == len(combined)
    records = []
    statement = -1
    for left, right in zip(pair, combined):
        assert (left["index"], left["kind"], left["role"]) == (
            right["index"], right["kind"], right["role"])
        if left["kind"] == "0":
            statement += 1
        assert statement >= 0
        records.append((statement, int(left["kind"]),
                        2 / int(left["selected"]), 2 / int(right["selected"])))
    assert statement + 1 == len(test_statements)
    rng = np.random.default_rng(20261125)
    result = {"dataset": "WD50K_33/statements",
              "prior_variants": ("WD50K_66", "WD50K_100"),
              "source_test_statements": len(test_statements),
              "shared_statements": sum(row in previous for row in test_statements),
              "exclusive_statements": sum(row not in previous for row in test_statements),
              "groups": {}}
    for cohort, keep in (("all", lambda row: True),
                         ("exclusive", lambda row: row not in previous),
                         ("shared", lambda row: row in previous)):
        for kind, name in ((None, "all_roles"), (0, "subject"),
                           (1, "object"), (2, "qualifier")):
            chosen = [(s, a, b) for s, k, a, b in records
                      if keep(test_statements[s]) and (kind is None or k == kind)]
            if not chosen:
                continue
            pair_mrr = sum(a for _, a, _ in chosen) / len(chosen)
            combined_mrr = sum(b for _, _, b in chosen) / len(chosen)
            label = f"{cohort}_{name}"
            result["groups"][label] = {"queries": len(chosen),
                                       "pair_mrr": pair_mrr,
                                       "combined_mrr": combined_mrr,
                                       "delta_mrr": combined_mrr - pair_mrr}
            if kind is None:
                statement_ids = sorted({s for s, _, _ in chosen})
                sums = np.zeros(len(statement_ids))
                sizes = np.zeros(len(statement_ids), dtype=int)
                slot = {s: i for i, s in enumerate(statement_ids)}
                for s, a, b in chosen:
                    sums[slot[s]] += b - a
                    sizes[slot[s]] += 1
                samples = []
                for _ in range(2000):
                    indices = rng.integers(0, len(statement_ids), len(statement_ids))
                    samples.append(float(sums[indices].sum() / sizes[indices].sum()))
                result["groups"][label]["bootstrap_95_percent"] = [
                    float(x) for x in np.quantile(samples, [0.025, 0.975])]
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    labels = ("all", "exclusive", "shared")
    fig, ax = plt.subplots(figsize=(6.8, 3.7))
    for offset, model, title in ((-0.17, "pair", "Pair only"),
                                 (0.17, "combined", "Pair and walk")):
        ax.bar([i + offset for i in range(3)],
               [result["groups"][f"{label}_all_roles"][f"{model}_mrr"]
                for label in labels], width=0.32, label=title)
    ax.set_xticks(range(3), ("All", "Exclusive", "Shared"))
    ax.set_ylabel("Filtered all-role MRR")
    ax.set_ylim(0, 0.31)
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output.with_suffix(".png"), dpi=160)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
