"""Separate repeated principal links from unseen links in walk predictions."""

import argparse
import json
from pathlib import Path

from summarize_nary_adaptive_paths import BASE_MODES, fields, read_log_lines, selections
from verify_nary_adaptive_path_ranks import facts, labeled


def queries(path):
    return [fields(line) for line in read_log_lines(path)
            if line.startswith("QUERY ")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("walk_log", type=Path)
    parser.add_argument("--pair-log", type=Path)
    parser.add_argument("--include-qualifier", action="store_true")
    parser.add_argument("--model-name", default="walk")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train = facts(args.data / "train.facts.txt")
    train_kinds = labeled(args.data / "train.kind.txt")
    test = facts(args.data / "test.facts.txt")
    test_kinds = labeled(args.data / "test.kind.txt")
    assert len(train) == len(train_kinds) and len(test) == len(test_kinds)
    kinds = ("h", "t", "q") if args.include_qualifier else ("h", "t")
    names = {"h": "subject", "t": "object", "q": "qualifier"}
    direct = {(role, cues[0], target) for (role, target, cues), kind
              in zip(train, train_kinds) if kind in kinds}
    walk = queries(args.walk_log)
    pair = queries(args.pair_log) if args.pair_log else None
    assert len(walk) == len(test)
    if pair is not None:
        assert len(pair) == len(test)
    valid = [fields(line) for line in read_log_lines(args.walk_log)
             if line.startswith("DETAIL split=valid ")]
    global_gate, role_gate = selections(valid, BASE_MODES)
    groups = {f"{names[kind]}_{status}": [] for kind in kinds
              for status in ("seen_link", "unseen_link")}
    for i, ((role, target, cues), kind) in enumerate(zip(test, test_kinds)):
        if kind not in kinds:
            continue
        assert int(walk[i]["index"]) == i
        if pair is not None:
            assert int(pair[i]["index"]) == i
        status = "seen_link" if (role, cues[0], target) in direct else "unseen_link"
        group = groups[names[kind] + "_" + status]
        six = BASE_MODES[role_gate.get(role, global_gate[{"h": 0, "t": 1, "q": 2}[kind]])]
        group.append({"six": int(walk[i][six]), args.model_name: int(walk[i]["selected"]),
                      **({"pair": int(pair[i]["selected"])} if pair else {})})
    result = {}
    for name, rows in groups.items():
        if not rows:
            result[name] = {"queries": 0}
            continue
        result[name] = {"queries": len(rows), **{
            model + "_mrr": sum(2 / row[model] for row in rows) / len(rows)
            for model in rows[0]}}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
