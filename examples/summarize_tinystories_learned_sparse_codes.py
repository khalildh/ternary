"""Plot sparse-code retrieval tradeoffs and decode Tern generations."""

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
from transformers import AutoTokenizer

from summarize_tinystories_sparse_decoder import longest_training_run

TOKENIZER = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


def parse_log(path):
    lines = path.read_text().splitlines()
    numbers = lambda line: {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
    index = numbers(next(line for line in lines if line.startswith("INDEX ")))
    evaluation = numbers(next(line for line in lines if line.startswith("EVAL ")))
    generations = []
    for line in lines:
        if line.startswith("GENERATE "):
            prefix, ids = line.split(" ids=", 1)
            generations.append({**numbers(prefix), "ids": [int(x) for x in ids.split(",") if x]})
    return {"index": index, "evaluation": evaluation, "generations": generations}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--sweep", type=Path, nargs="+", required=True)
    p.add_argument("--log", type=Path, nargs="+", required=True)
    p.add_argument("--baseline-log", type=Path, required=True)
    p.add_argument("--control", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    mapping = json.loads((args.data / "mapping.json").read_text())
    original = mapping["original_ids_at_offset_2"]
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=REVISION,
                                               use_fast=True, trust_remote_code=False)
    train = [[int(x) for x in line.split()] for line in
             (args.data / "train.compact.tokens").read_text().splitlines()]
    valid = [[int(x) for x in line.split()] for line in
             (args.data / "valid.compact.tokens").read_text().splitlines()]

    def decode(ids):
        return tokenizer.decode([original[x-2] for x in ids if x >= 2])

    baseline = parse_log(args.baseline_log)
    baseline_ids = [row["ids"] for row in baseline["generations"]]
    all_sweeps = [json.loads(path.read_text()) for path in args.sweep]
    methods = [all_sweeps[0]["methods"][0]]
    for sweep in all_sweeps:
        assert sweep["valid_queries"] == 5678
        methods.extend(row for row in sweep["methods"] if row["name"] == "learned_trit_pairs")
    methods.sort(key=lambda row: (row.get("code_width", 0), row.get("min_pair_hits", 0)))
    controls = []
    if args.control:
        controls = [row for row in json.loads(args.control.read_text())["methods"]
                    if row["name"] == "shuffled_training_targets"]
    runs = []
    for path in args.log:
        run = parse_log(path)
        assert run["evaluation"]["queries"] == 5678
        run["log"] = str(path)
        for i, row in enumerate(run["generations"]):
            row["prompt_text"] = decode(valid[i][:16])
            row["continuation"] = decode(row["ids"])
            row["same_as_original_index"] = row["ids"] == baseline_ids[i]
            row["matching_original_tokens"] = sum(a == b for a, b in zip(row["ids"], baseline_ids[i]))
            row["longest_training_run"] = longest_training_run(row["ids"], train)
        matching = next(row for row in methods if row.get("code_width") == run["index"]["code_width"]
                        and row.get("min_pair_hits") == run["index"]["min_hits"])
        assert matching["covered"] == run["evaluation"]["covered"]
        assert matching["correct"] == run["evaluation"]["correct"]
        assert matching["index_links"] == run["index"]["links"]
        runs.append(run)
    report = {"checkpoint_seed": 20261119, "training_stories": len(train),
              "validation_stories": len(valid), "methods": methods,
              "shuffled_controls": controls, "tern_runs": runs,
              "baseline_generations": [{"prompt": i, "continuation": decode(ids), "ids": ids}
                                       for i, ids in enumerate(baseline_ids)]}
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4))
    widths = sorted({r["code_width"] for r in methods if "code_width" in r})
    colors = plt.cm.viridis([i/(max(1, len(widths)-1)) for i in range(len(widths))])
    for width, color in zip(widths, colors):
        rows = sorted((r for r in methods if r.get("code_width") == width),
                      key=lambda r: r["candidate_mean"])
        x = [r["candidate_mean"] for r in rows]
        ax.plot(x, [100*r["recall"] for r in rows], marker="o", color=color, label=f"{width} trits")
        bx.plot(x, [100*r["accuracy"] for r in rows], marker="o", color=color)
    base = methods[0]
    ax.scatter([base["candidate_mean"]], [100*base["recall"]], marker="*", s=150,
               color="black", label="original index", zorder=5)
    bx.scatter([base["candidate_mean"]], [100*base["accuracy"]], marker="*", s=150,
               color="black", zorder=5)
    if controls:
        ax.scatter([r["candidate_mean"] for r in controls],
                   [100*r["recall"] for r in controls], marker="x", s=35,
                   color="gray", label="shuffled targets")
        bx.scatter([r["candidate_mean"] for r in controls],
                   [100*r["accuracy"] for r in controls], marker="x", s=35,
                   color="gray")
    for axes, label in ((ax, "True target in candidates (%)"), (bx, "Next-token top choice (%)")):
        axes.set_xscale("log")
        axes.set_xlabel("Mean candidates per query (log scale)")
        axes.set_ylabel(label)
        axes.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.suptitle("Learned sparse context codes, frozen Tern decoder (seed 20261119)")
    fig.tight_layout()
    fig.savefig(args.output.with_suffix(".png"), dpi=160)
    for run in runs:
        ix = run["index"]
        ev = run["evaluation"]
        print(f"width={ix['code_width']} hits={ix['min_hits']} recall={ev['covered']}/{ev['queries']} "
              f"correct={ev['correct']}/{ev['queries']} "
              f"unchanged_generations={sum(row['same_as_original_index'] for row in run['generations'])}/3")


if __name__ == "__main__":
    main()
