"""Summarize Tern CLEVR-CoGenT relation-memory runs and plot answer-set F1."""

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def fields(line):
    return {key: int(value) if value.isdigit() else value
            for key, value in re.findall(r"(\w+)=([A-Za-z0-9_]+)", line)}


def measures(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
    return {"precision": precision, "recall": recall, "f1": f1}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = []
    for path in args.logs:
        lines = path.read_text().splitlines()
        rules = [fields(line) for line in lines if line.startswith("RULE ")]
        training = fields(next(line for line in lines if line.startswith("TRAIN ")))
        facts = [fields(line) for line in lines if line.startswith("FACTS ")]
        queries = [fields(line) for line in lines if line.startswith("QUERY ")]
        examples = [line for line in lines if line.startswith("EXAMPLE ")]
        assert len(rules) == 4 and len(facts) == 2 and len(queries) == 6
        assert all(row["false"] == 0 for row in facts)
        for row in queries:
            assert row["baseline_tp"] + row["baseline_fn"] == row["model_tp"] + row["model_fn"]
            assert row["model_tp"] >= row["baseline_tp"]
        runs.append({"log": str(path), "rules": rules, "training": training,
                     "facts": facts, "queries": queries, "examples": examples})
    assert all(run["rules"] == runs[0]["rules"] for run in runs)

    fact_summary = {}
    for split in ("valA", "valB"):
        rows = [row for run in runs for row in run["facts"] if row["split"] == split]
        keys = ("total", "observed", "withheld", "recovered", "false",
                "novel_withheld", "novel_recovered", "observed_tuples", "predicted_tuples",
                "build_elapsed_ns")
        totals = {key: sum(row[key] for row in rows) for key in keys}
        totals["withheld_recall"] = totals["recovered"] / totals["withheld"]
        totals["novel_withheld_recall"] = (
            totals["novel_recovered"] / totals["novel_withheld"]
            if totals["novel_withheld"] else None)
        totals["mean_observed_tuple_ids_per_scene"] = totals["observed_tuples"] / (len(rows)*128)
        totals["mean_predicted_tuple_ids_per_scene"] = totals["predicted_tuples"] / (len(rows)*128)
        fact_summary[split] = totals

    query_summary = {}
    for split in ("valA", "valB"):
        for condition in ("clean2", "clean4", "noisy4"):
            rows = [row for run in runs for row in run["queries"]
                    if row["split"] == split and row["condition"] == condition]
            totals = {key: sum(row[key] for row in rows) for key in
                      ("baseline_tp", "baseline_fp", "baseline_fn", "baseline_source",
                       "model_tp", "model_fp", "model_fn", "model_source",
                       "observed_outputs", "inferred_outputs", "queries",
                       "baseline_query_ns", "model_query_ns")}
            totals["baseline"] = measures(totals["baseline_tp"], totals["baseline_fp"], totals["baseline_fn"])
            totals["model"] = measures(totals["model_tp"], totals["model_fp"], totals["model_fn"])
            totals["baseline_source_rate"] = totals["baseline_source"] / totals["queries"]
            totals["model_source_rate"] = totals["model_source"] / totals["queries"]
            totals["baseline_ms_per_query"] = totals["baseline_query_ns"] / totals["queries"] / 1e6
            totals["model_ms_per_query"] = totals["model_query_ns"] / totals["queries"] / 1e6
            query_summary[f"{split}_{condition}"] = totals

    result = {"dataset": json.loads(args.manifest.read_text()),
              "design": {"train_scenes": 1024, "validation_scenes_each": 128,
                         "withheld_unit": "unordered object pair, all directed relation facts",
                         "withhold_probability": 0.25,
                         "cue_conditions": ["2 missing", "4 missing", "4 missing and 1 wrong"],
                         "seeds": [run["facts"][0]["seed"] for run in runs]},
              "learned_rules": runs[0]["rules"], "facts": fact_summary,
              "queries": query_summary, "runs": runs}
    args.output.write_text(json.dumps(result, indent=2) + "\n")

    labels = [f"{split}\n{condition}" for split in ("valA", "valB")
              for condition in ("clean2", "clean4", "noisy4")]
    rows = [query_summary[f"{split}_{condition}"] for split in ("valA", "valB")
            for condition in ("clean2", "clean4", "noisy4")]
    x = np.arange(len(labels))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4))
    width = 0.37
    ax.bar(x-width/2, [row["baseline"]["f1"] for row in rows], width, label="observed only")
    ax.bar(x+width/2, [row["model"]["f1"] for row in rows], width, label="observed + learned rules")
    ax.set_ylabel("All-answer F1")
    ax.set_ylim(0, 1.03)
    ax.set_xticks(x, labels)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    bx.bar(x-width/2, [row["baseline_source_rate"] for row in rows], width)
    bx.bar(x+width/2, [row["model_source_rate"] for row in rows], width)
    bx.set_ylabel("Withheld source tuple recovered")
    bx.set_ylim(0, 1.03)
    bx.set_xticks(x, labels)
    bx.grid(axis="y", alpha=0.2)
    fig.suptitle("CLEVR-CoGenT nine-role relation memory (3 seeds)")
    fig.tight_layout()
    fig.savefig(args.output.with_suffix(".png"), dpi=160)
    for split in ("valA", "valB"):
        fact = fact_summary[split]
        print(f"{split}: withheld facts recovered {fact['recovered']}/{fact['withheld']} "
              f"({fact['withheld_recall']:.1%}), false={fact['false']}")
        for condition in ("clean2", "clean4", "noisy4"):
            row = query_summary[f"{split}_{condition}"]
            print(f"  {condition}: F1 {row['baseline']['f1']:.3f} -> {row['model']['f1']:.3f}; "
                  f"source {row['baseline_source_rate']:.1%} -> {row['model_source_rate']:.1%}")


if __name__ == "__main__":
    main()
