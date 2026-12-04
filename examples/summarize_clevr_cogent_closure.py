"""Summarize paired CLEVR-CoGenT erasure and rule-closure sweeps."""

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt


def fields(line):
    return {key: int(value) if value.isdigit() else value
            for key, value in re.findall(r"(\w+)=([A-Za-z0-9_]+)", line)}


def score(tp, fp, fn):
    return {"precision": tp / (tp + fp) if tp + fp else 0,
            "recall": tp / (tp + fn) if tp + fn else 0,
            "f1": 2*tp / (2*tp + fp + fn) if 2*tp + fp + fn else 0}


def load(path):
    lines = path.read_text().splitlines()
    rules = [fields(line) for line in lines if line.startswith("RULE ")]
    facts = {row["split"]: row for row in
             (fields(line) for line in lines if line.startswith("FACTS "))}
    queries = {(row["split"], row["condition"]): row for row in
               (fields(line) for line in lines if line.startswith("QUERY "))}
    assert len(rules) == 4 and len(facts) == 2 and len(queries) == 6
    return {"path": path.name, "rules": rules, "facts": facts, "queries": queries}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("examples", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    seeds = (20261124, 20261125, 20261126)
    rates = (25, 50, 75)
    rounds = (1, 16)
    runs = {(seed, rate, limit): load(args.examples /
            f"clevr_cogent_closure_seed{seed}_p{rate}_r{limit}.txt")
            for seed in seeds for rate in rates for limit in rounds}
    reference_rules = runs[(seeds[0], rates[0], 1)]["rules"]
    assert all(run["rules"] == reference_rules for run in runs.values())
    for seed in seeds:
        for rate in rates:
            one = runs[(seed, rate, 1)]
            fixed = runs[(seed, rate, 16)]
            for split in ("valA", "valB"):
                a, b = one["facts"][split], fixed["facts"][split]
                assert a["withheld"] == b["withheld"] and a["observed"] == b["observed"]
                assert a["recovered"] <= b["recovered"] and a["false"] == b["false"] == 0
                assert b["rounds_used_max"] < 16, "closure did not converge"
                for condition in ("clean2", "clean4", "noisy4"):
                    aq = one["queries"][(split, condition)]
                    bq = fixed["queries"][(split, condition)]
                    assert aq["queries"] == bq["queries"]
                    assert all(aq[key] == bq[key] for key in
                               ("baseline_tp", "baseline_fp", "baseline_fn", "baseline_source"))
                    assert aq["model_tp"] <= bq["model_tp"]
                    assert aq["model_fn"] >= bq["model_fn"]
    for seed in seeds:
        for split in ("valA", "valB"):
            assert all(runs[(seed, rates[i], 1)]["facts"][split]["observed"] >=
                       runs[(seed, rates[i+1], 1)]["facts"][split]["observed"]
                       for i in range(len(rates)-1)), "erasure masks are not nested"

    grouped = {}
    for rate in rates:
        for limit in rounds:
            for split in ("valA", "valB"):
                records = [runs[(seed, rate, limit)]["facts"][split] for seed in seeds]
                totals = {key: sum(row[key] for row in records) for key in
                          ("total", "observed", "withheld", "recovered", "false",
                           "novel_withheld", "novel_recovered", "observed_tuples",
                           "predicted_tuples", "build_elapsed_ns")}
                totals["withheld_recall"] = totals["recovered"] / totals["withheld"]
                totals["total_fact_coverage"] = (totals["observed"]+totals["recovered"]) / totals["total"]
                totals["max_rounds_used"] = max(row["rounds_used_max"] for row in records)
                totals["queries"] = {}
                for condition in ("clean2", "clean4", "noisy4"):
                    qrows = [runs[(seed, rate, limit)]["queries"][(split, condition)] for seed in seeds]
                    qtotal = {key: sum(row[key] for row in qrows) for key in
                              ("queries", "baseline_tp", "baseline_fp", "baseline_fn",
                               "baseline_source", "model_tp", "model_fp", "model_fn",
                               "model_source", "observed_outputs", "inferred_outputs",
                               "baseline_query_ns", "model_query_ns")}
                    qtotal["baseline"] = score(qtotal["baseline_tp"], qtotal["baseline_fp"], qtotal["baseline_fn"])
                    qtotal["model"] = score(qtotal["model_tp"], qtotal["model_fp"], qtotal["model_fn"])
                    qtotal["baseline_source_rate"] = qtotal["baseline_source"] / qtotal["queries"]
                    qtotal["model_source_rate"] = qtotal["model_source"] / qtotal["queries"]
                    qtotal["baseline_ms_per_query"] = qtotal["baseline_query_ns"]/qtotal["queries"]/1e6
                    qtotal["model_ms_per_query"] = qtotal["model_query_ns"]/qtotal["queries"]/1e6
                    totals["queries"][condition] = qtotal
                grouped[f"{split}_p{rate}_r{limit}"] = totals
    result = {"seeds": list(seeds), "erasure_percentages": list(rates),
              "max_rounds": list(rounds), "learned_rules": reference_rules,
              "grouped": grouped,
              "raw_logs": [runs[key]["path"] for key in sorted(runs)]}
    args.output.write_text(json.dumps(result, indent=2) + "\n")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4))
    for split, color in (("valA", "tab:blue"), ("valB", "tab:orange")):
        for limit, style in ((1, "--"), (16, "-")):
            rows = [grouped[f"{split}_p{rate}_r{limit}"] for rate in rates]
            ax.plot(rates, [100*row["withheld_recall"] for row in rows],
                    marker="o", linestyle=style, color=color,
                    label=f"{split}, {'one pass' if limit == 1 else 'closure'}")
    ax.set_xlabel("Object pairs erased (%)")
    ax.set_ylabel("Withheld relation facts recovered (%)")
    ax.set_xticks(rates)
    ax.set_ylim(0, 70)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

    for limit, style in ((1, "--"), (16, "-")):
        rows = [grouped[f"valB_p{rate}_r{limit}"]["queries"]["noisy4"] for rate in rates]
        bx.plot(rates, [row["model"]["f1"] for row in rows], marker="o",
                linestyle=style, label="one pass" if limit == 1 else "closure")
    baseline = [grouped[f"valB_p{rate}_r1"]["queries"]["noisy4"]["baseline"]["f1"]
                for rate in rates]
    bx.plot(rates, baseline, marker="o", color="gray", label="observed only")
    bx.set_xlabel("Object pairs erased (%)")
    bx.set_ylabel("valB all-answer F1: 4 missing, 1 wrong")
    bx.set_xticks(rates)
    bx.set_ylim(0, 1.02)
    bx.grid(alpha=0.2)
    bx.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output.with_suffix(".png"), dpi=160)
    for rate in rates:
        for split in ("valA", "valB"):
            one = grouped[f"{split}_p{rate}_r1"]
            fixed = grouped[f"{split}_p{rate}_r16"]
            print(f"{split} erasure={rate}% one_pass={one['recovered']}/{one['withheld']} "
                  f"closure={fixed['recovered']}/{fixed['withheld']} "
                  f"false={fixed['false']} max_rounds={fixed['max_rounds_used']}")


if __name__ == "__main__":
    main()
