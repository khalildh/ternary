"""Audit statement-separated JF17K validation probes against prior energies."""

import argparse
import gzip
import hashlib
import json
import random
import re
from pathlib import Path


OLD = "f0 f1 f1tn q0 q1 q1tn p1 p2 p4 up1 up2 up4 w1 w2 qw1".split()


def details(path):
    opener = gzip.open if path.suffix == ".gz" else open
    result = {}
    with opener(path, "rt") as source:
        for line in source:
            if line.startswith("DETAIL split=valid "):
                row = {key: int(value) for key, value in
                       re.findall(r"(\w+)=([0-9]+)", line)}
                result[row["index"]] = row
    return result


def mrr(rows, mode):
    return sum(2 / row[mode] for row in rows) / len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source_valid", type=Path)
    parser.add_argument("prior_log", type=Path)
    parser.add_argument("probe_log", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--new-modes", nargs="+", required=True)
    parser.add_argument("--design-queries", type=int, default=5001)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    assert hashlib.sha256(args.source_valid.read_bytes()).hexdigest() == (
        manifest["source_sha256"]["valid"])
    old = details(args.prior_log)
    new = details(args.probe_log)
    assert old.keys() == new.keys() == set(range(manifest["counts"]["valid"]))
    for i in old:
        assert (old[i]["kind"], old[i]["role"], old[i]["arity"]) == (
            new[i]["kind"], new[i]["role"], new[i]["arity"])
        assert all(old[i][mode] == new[i][mode] for mode in OLD[:12])
    statements = []
    offset = 0
    for line in args.source_valid.read_text().splitlines():
        arity = len(line.split()) - 1
        assert not (offset < args.design_queries < offset + arity)
        statements.append(range(offset, offset + arity))
        offset += arity
    assert offset == len(new)
    result = {"source_prior_log": str(args.prior_log),
              "source_probe_log": str(args.probe_log),
              "design_queries": args.design_queries,
              "heldout_queries": len(new) - args.design_queries,
              "new_modes": args.new_modes,
              "by_kind": {}}
    for kind, name in enumerate(("subject", "object", "qualifier")):
        design = [i for i in range(args.design_queries) if new[i]["kind"] == kind]
        held = [i for i in range(args.design_queries, len(new))
                if new[i]["kind"] == kind]
        old_mode = max(OLD, key=lambda mode: mrr([old[i] for i in design], mode))
        new_mode = max(args.new_modes, key=lambda mode: mrr([new[i] for i in design], mode))
        old_design = mrr([old[i] for i in design], old_mode)
        new_design = mrr([new[i] for i in design], new_mode)
        old_held = mrr([old[i] for i in held], old_mode)
        new_held = mrr([new[i] for i in held], new_mode)
        groups = []
        for span in statements:
            indices = [i for i in span if i >= args.design_queries and new[i]["kind"] == kind]
            if indices:
                groups.append((len(indices), sum(2 / new[i][new_mode] -
                                                 2 / old[i][old_mode] for i in indices)))
        assert sum(n for n, _ in groups) == len(held)
        rng = random.Random(20261125 + kind)
        changes = []
        for _ in range(2000):
            sampled = [groups[rng.randrange(len(groups))] for _ in groups]
            changes.append(sum(delta for _, delta in sampled) /
                           sum(count for count, _ in sampled))
        changes.sort()
        result["by_kind"][name] = {
            "design_queries": len(design), "heldout_queries": len(held),
            "heldout_statements": len(groups),
            "original_mode": old_mode, "new_mode": new_mode,
            "design_original_mrr": old_design, "design_new_mrr": new_design,
            "heldout_original_mrr": old_held, "heldout_new_mrr": new_held,
            "heldout_delta": new_held - old_held,
            "statement_bootstrap_95_percent": [changes[49], changes[1949]],
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
