"""Compare all-cue graph support with prior fixed energies on JF17K validation."""

import argparse
import gzip
import json
import random
import re
from pathlib import Path


MODES = "f0 f1 f1tn q0 q1 q1tn p1 p2 p4 up1 up2 up4 w1 w2 qw1".split()


def details(path):
    opener = gzip.open if path.suffix == ".gz" else open
    output = {}
    with opener(path, "rt") as source:
        for line in source:
            if line.startswith("DETAIL split=valid "):
                row = {key: int(value) for key, value in
                       re.findall(r"(\w+)=([0-9]+)", line)}
                output[row["index"]] = row
    return output


def mrr(rows, name):
    return sum(2 / row[name] for row in rows) / len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source_valid", type=Path)
    parser.add_argument("prior_log", type=Path)
    parser.add_argument("probe_log", type=Path)
    parser.add_argument("--design-queries", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261125)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    old = details(args.prior_log)
    new = details(args.probe_log)
    assert old.keys() == new.keys() == set(range(len(old)))
    for i in old:
        assert (old[i]["kind"], old[i]["role"], old[i]["arity"]) == (
            new[i]["kind"], new[i]["role"], new[i]["arity"])
        for mode in MODES[:12]:
            assert old[i][mode] == new[i][mode]
    design = [i for i in range(args.design_queries) if new[i]["kind"] == 2]
    holdout = [i for i in range(args.design_queries, len(new))
               if new[i]["kind"] == 2]
    old_mode = max(MODES, key=lambda name: mrr([old[i] for i in design], name))
    design_old = mrr([old[i] for i in design], old_mode)
    design_new = mrr([new[i] for i in design], "mcs")
    holdout_old = mrr([old[i] for i in holdout], old_mode)
    holdout_new = mrr([new[i] for i in holdout], "mcs")
    groups = []
    offset = 0
    for line in args.source_valid.read_text().splitlines():
        arity = len(line.split()) - 1
        assert not (offset < args.design_queries < offset + arity), (
            "design boundary splits a source statement")
        indices = [i for i in range(offset, offset + arity)
                   if i in new and i >= args.design_queries and new[i]["kind"] == 2]
        if indices:
            groups.append((len(indices), sum(2 / new[i]["mcs"] -
                                             2 / old[i][old_mode] for i in indices)))
        offset += arity
    assert offset == len(new) and sum(n for n, _ in groups) == len(holdout)
    rng = random.Random(args.bootstrap_seed)
    changes = []
    for _ in range(2000):
        sampled = [groups[rng.randrange(len(groups))] for _ in groups]
        changes.append(sum(delta for _, delta in sampled) /
                       sum(count for count, _ in sampled))
    changes.sort()
    result = {
        "dataset": "JF17K", "source_prior_log": str(args.prior_log),
        "source_probe_log": str(args.probe_log),
        "design_queries": args.design_queries,
        "qualifier_design_queries": len(design),
        "qualifier_holdout_queries": len(holdout),
        "holdout_statements": len(groups),
        "original_mode_selected_on_design": old_mode,
        "design_original_mrr": design_old,
        "design_multicue_mrr": design_new,
        "holdout_original_mrr": holdout_old,
        "holdout_multicue_mrr": holdout_new,
        "holdout_delta": holdout_new - holdout_old,
        "statement_bootstrap_95_percent": [changes[49], changes[1949]],
        "bootstrap_seed": args.bootstrap_seed,
        "caution": "The test set was not evaluated; this is a validation-only feature probe.",
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
