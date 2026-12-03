"""Compare three frozen Tern checkpoints under identical retrieval settings."""

import argparse
import json
from pathlib import Path


def parse(path):
    import re

    lines = path.read_text().splitlines()
    def fields(line):
        return {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", line)}
    index = fields(next(line for line in lines if line.startswith("INDEX ")))
    evaluation = fields(next(line for line in lines if line.startswith("EVAL ")))
    generated = [[int(x) for x in line.split(" ids=", 1)[1].split(",") if x]
                 for line in lines if line.startswith("GENERATE ")]
    return index, evaluation, generated


def main():
    p = argparse.ArgumentParser()
    p.add_argument("examples", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for seed, suffix in ((20261119, ""), (20261120, "_seed20261120"),
                         (20261121, "_seed20261121")):
        _, baseline, original_ids = parse(args.examples / f"tinystories_full_train_direct_head{suffix}_eval.txt")
        for width, min_hits in ((8, 2), (4, 2), (4, 4)):
            if seed == 20261119:
                path = args.examples / f"tinystories_learned_sparse_codes_w{width}_h{min_hits}.txt"
            else:
                path = args.examples / f"tinystories_learned_sparse_codes_seed{str(seed)[-2:]}_w{width}_h{min_hits}.txt"
            index, result, generated = parse(path)
            assert result["queries"] == baseline["queries"] == 5678
            assert len(generated) == len(original_ids) == 3
            rows.append({"seed": seed, "code_width": width, "minimum_pair_hits": min_hits,
                         "index_links": index["links"], "covered": result["covered"],
                         "correct": result["correct"],
                         "mean_candidates": result["candidates_total"]/result["queries"],
                         "original_index_covered": baseline["covered"],
                         "original_index_correct": baseline["correct"],
                         "unchanged_generations": sum(a == b for a, b in zip(generated, original_ids)),
                         "retrieval_elapsed_ns": result["retrieve_elapsed_ns"],
                         "candidate_scoring_elapsed_ns": result["score_elapsed_ns"]})
    args.output.write_text(json.dumps({"rows": rows}, indent=2) + "\n")
    for row in rows:
        print(f"seed={row['seed']} width={row['code_width']} hits={row['minimum_pair_hits']} "
              f"recall={row['covered']}/5678 mean_candidates={row['mean_candidates']:.1f} "
              f"correct={row['correct']}/5678 unchanged_generations={row['unchanged_generations']}/3")


if __name__ == "__main__":
    main()
