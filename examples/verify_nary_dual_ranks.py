"""Check dual raw/filtered Tern ranks against independent prior runs."""

import argparse
from pathlib import Path

from summarize_nary_adaptive_paths import PAIR_WALK_MODES, fields, read_log_lines


def meaningful(path):
    return [line for line in read_log_lines(path)
            if line.startswith(("BUILD ", "DETAIL ", "QUERY ", "SELECT ", "ROLE_GATE "))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dual", type=Path)
    parser.add_argument("filtered_reference", type=Path)
    parser.add_argument("--raw-reference", type=Path)
    args = parser.parse_args()
    dual_lines = meaningful(args.dual)
    filtered_lines = meaningful(args.filtered_reference)
    assert len(dual_lines) == len(filtered_lines)
    query_count = 0
    for dual, reference in zip(dual_lines, filtered_lines):
        if dual.startswith("QUERY "):
            assert dual.split(" f0_raw=")[0] == reference
            query_count += 1
        else:
            assert dual == reference
    if args.raw_reference:
        raw = [fields(line) for line in read_log_lines(args.raw_reference)
               if line.startswith("QUERY ")]
        dual = [fields(line) for line in read_log_lines(args.dual)
                if line.startswith("QUERY ")]
        assert len(raw) == len(dual) == query_count
        for expected, actual in zip(raw, dual):
            mode = int(actual["selected_mode"])
            assert actual["index"] == expected["index"]
            assert actual["f0_raw"] == expected["f0"]
            assert actual["selected_raw"] == expected[PAIR_WALK_MODES[mode]]
    print(f"verified {query_count} exact filtered query rows"
          + (" and raw ranks" if args.raw_reference else ""))


if __name__ == "__main__":
    main()
