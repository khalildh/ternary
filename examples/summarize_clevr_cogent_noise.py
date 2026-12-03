"""Summarize relation-error propagation and two-witness readout tradeoffs."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from summarize_clevr_cogent_closure import load, score


def run_path(examples, seed, corrupt, rounds, witnesses):
    if corrupt == 0 and witnesses == 1:
        return examples / f"clevr_cogent_closure_seed{seed}_p25_r{rounds}.txt"
    return examples / f"clevr_cogent_noise_seed{seed}_c{corrupt}_r{rounds}_w{witnesses}.txt"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("examples", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    seeds = (20261124, 20261125, 20261126)
    corruptions = (0, 5, 10)
    rounds = (1, 16)
    witnesses = (1, 2)
    runs = {(seed, corruption, r, w): load(run_path(args.examples, seed, corruption, r, w))
            for seed in seeds for corruption in corruptions for r in rounds for w in witnesses}
    # The clean one-witness sweep predates the corruption fields in FACTS.
    for run in runs.values():
        for row in run["facts"].values():
            row.setdefault("corrupted_pairs", 0)
            row.setdefault("corrupted_wrong_facts", 0)
    for seed in seeds:
        for corruption in corruptions:
            ref = runs[(seed, corruption, 1, 1)]
            for r in rounds:
                for w in witnesses:
                    test = runs[(seed, corruption, r, w)]
                    assert test["rules"] == ref["rules"]
                    for split in ("valA", "valB"):
                        a, b = ref["facts"][split], test["facts"][split]
                        assert all(a[key] == b[key] for key in
                                   ("withheld", "observed", "corrupted_pairs",
                                    "corrupted_wrong_facts"))
                        assert b["false"] >= b["corrupted_wrong_facts"]
                        for condition in ("clean2", "clean4", "noisy4"):
                            aq = ref["queries"][(split, condition)]
                            bq = test["queries"][(split, condition)]
                            assert all(aq[key] == bq[key] for key in
                                       ("queries", "baseline_tp", "baseline_fp", "baseline_fn",
                                        "baseline_source"))
    grouped = {}
    for corruption in corruptions:
        for r in rounds:
            for w in witnesses:
                for split in ("valA", "valB"):
                    facts = [runs[(seed, corruption, r, w)]["facts"][split] for seed in seeds]
                    f = {key: sum(row[key] for row in facts) for key in
                         ("total", "observed", "withheld", "recovered", "false",
                          "corrupted_pairs", "corrupted_wrong_facts", "build_elapsed_ns")}
                    f["new_false_after_rules"] = f["false"] - f["corrupted_wrong_facts"]
                    f["erasure_recall"] = f["recovered"] / f["withheld"]
                    f["queries"] = {}
                    for condition in ("clean2", "clean4", "noisy4"):
                        rows = [runs[(seed, corruption, r, w)]["queries"][(split, condition)]
                                for seed in seeds]
                        q = {key: sum(row[key] for row in rows) for key in
                             ("queries", "baseline_tp", "baseline_fp", "baseline_fn",
                              "baseline_source", "model_tp", "model_fp", "model_fn",
                              "model_source", "observed_outputs", "inferred_outputs",
                              "model_query_ns")}
                        q["baseline"] = score(q["baseline_tp"], q["baseline_fp"], q["baseline_fn"])
                        q["model"] = score(q["model_tp"], q["model_fp"], q["model_fn"])
                        q["source_recovery"] = q["model_source"] / q["queries"]
                        q["model_ms_per_query"] = q["model_query_ns"]/q["queries"]/1e6
                        f["queries"][condition] = q
                    grouped[f"{split}_c{corruption}_r{r}_w{w}"] = f
    result = {"seeds": list(seeds), "erasure_percent": 25,
              "corruption_percentages": list(corruptions),
              "maximum_rounds": list(rounds), "minimum_witnesses": list(witnesses),
              "grouped": grouped,
              "raw_logs": [runs[key]["path"] for key in sorted(runs)]}
    args.output.write_text(json.dumps(result, indent=2) + "\n")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4))
    styles = ((1, 1, "one pass, 1 witness", "tab:red", "--"),
              (16, 1, "closure, 1 witness", "tab:red", "-"),
              (1, 2, "one pass, 2 witnesses", "tab:blue", "--"),
              (16, 2, "closure, 2 witnesses", "tab:blue", "-"))
    for r, w, label, color, linestyle in styles:
        rows = [grouped[f"valB_c{c}_r{r}_w{w}"] for c in corruptions]
        ax.plot(corruptions, [row["new_false_after_rules"] for row in rows],
                color=color, linestyle=linestyle, marker="o", label=label)
        bx.plot(corruptions, [row["queries"]["noisy4"]["model"]["f1"] for row in rows],
                color=color, linestyle=linestyle, marker="o")
    baseline = [grouped[f"valB_c{c}_r1_w1"]["queries"]["noisy4"]["baseline"]["f1"]
                for c in corruptions]
    bx.plot(corruptions, baseline, color="gray", marker="o", label="observed only")
    ax.set_xlabel("Observed pairs corrupted (%)")
    ax.set_ylabel("valB false facts added by rules, 3 seeds")
    ax.set_xticks(corruptions)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7)
    bx.set_xlabel("Observed pairs corrupted (%)")
    bx.set_ylabel("valB all-answer F1: 4 missing, 1 wrong")
    bx.set_xticks(corruptions)
    bx.set_ylim(0, 1.02)
    bx.grid(alpha=0.2)
    bx.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.output.with_suffix(".png"), dpi=160)
    for corruption in corruptions:
        for r, w in ((1, 1), (16, 1), (1, 2), (16, 2)):
            row = grouped[f"valB_c{corruption}_r{r}_w{w}"]
            q = row["queries"]["noisy4"]
            print(f"corruption={corruption}% rounds={r} witnesses={w} "
                  f"erasure_recall={row['erasure_recall']:.3f} "
                  f"new_false={row['new_false_after_rules']} "
                  f"F1={q['model']['f1']:.3f}")


if __name__ == "__main__":
    main()
