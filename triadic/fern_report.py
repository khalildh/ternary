"""Validate and summarize the paired integer actor and byte experiments."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from triadic.fern_language import DEPTHS, MODES, corpora, windows

SEEDS = range(3)


def rows(folder, prefix):
    for seed in SEEDS:
        for line in (folder/f"{prefix}{seed}.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["seed"] != seed:
                raise ValueError("seed mismatch")
            yield row


def summarize(folder, output):
    actor = list(rows(folder, "actor"))
    lm = list(rows(folder, "lm"))
    graphs = json.loads(Path("docs/results/fern_probe/transfer_graphs.json").read_text())
    checksums = {g["seed"]: g["checkpoint_sha256"] for g in graphs}
    for r in actor:
        if r["checkpoint_sha256"] != checksums[r["seed"]] or r["forbidden_attention"]:
            raise ValueError("unexpected checkpoint or attention violation")
    for mode in ("plain", "norm", "reset2", "reset8"):
        group = [r for r in actor if r["mode"] == mode]
        scores = []
        for length in (4, 8, 16):
            subset = [r for r in group if r["length"] == length]
            if sorted(r["seed"] for r in subset) != list(SEEDS) or any(r["count"] != 4 for r in subset):
                raise ValueError("expected four paired cases per length and seed")
            scores.append(sum(r["complete_chain"] for r in subset))
        print(mode, scores, "state checks", sum(r["explicit_state_checks"] for r in group))

    train, test, hashes = corpora()
    targets = np.concatenate([y for i, data in enumerate(test)
                              for _, y in windows(data, 8, 9000+i)])
    baseline = []
    for seed in SEEDS:
        labels = np.concatenate([y for _, y in windows(train, 300, 4000+seed)])
        counts = np.bincount(labels, minlength=256)+1
        baseline.append(float(-np.log(counts[targets]/counts.sum()).mean()))
    print("add-one unigram", baseline, mean(baseline))
    for mode in MODES:
        group = [r for r in lm if r["mode"] == mode]
        if sorted(r["seed"] for r in group) != list(SEEDS):
            raise ValueError("unpaired language runs")
        for r in group:
            if r["steps"] != 300 or r["hashes"] != hashes or bool(r["changed"]) != (mode in ("project", "anchor")):
                raise ValueError("unexpected training data, schedule or matrix update")
            if any(r["metrics"][str(d)]["count"] != len(targets) for d in DEPTHS):
                raise ValueError("incomplete held-out results")
        print(mode, [round(mean(r["metrics"][str(d)]["nats"] for r in group), 5) for d in DEPTHS])
    if len(actor) != 36 or len(lm) != 12:
        raise ValueError("unexpected extra runs")
    output.mkdir(parents=True, exist_ok=True)
    for name, data in (("actor", actor), ("language", dict(unigram=baseline, runs=lm))):
        (output/f"integer_{name}.json").write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    summarize(**vars(parser.parse_args()))
