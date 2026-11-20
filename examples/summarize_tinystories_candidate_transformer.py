"""Summarize the Tern transformer candidate scorer and decode generations."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
from transformers import AutoTokenizer

from summarize_tinystories_sparse_decoder import longest_training_run

TOKENIZER = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


def numbers(line):
    return {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", line)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("train_log", type=Path)
    p.add_argument("eval_log", type=Path)
    p.add_argument("data", type=Path)
    args = p.parse_args()
    train_lines = args.train_log.read_text().splitlines()
    eval_lines = args.eval_log.read_text().splitlines()
    model = numbers(next(line for line in train_lines if line.startswith("MODEL ")))
    index = numbers(next(line for line in eval_lines if line.startswith("INDEX ")))
    training = []
    for line in train_lines:
        if line.startswith("TRAIN "):
            row = numbers(line)
            row["loss"] = float(re.search(r"\b(?:candidate_loss|loss)=([0-9.]+)", line).group(1))
            training.append(row)
    evaluation = [numbers(line) for line in eval_lines if line.startswith("EVAL ")]
    mapping = json.loads((args.data / "mapping.json").read_text())
    original = mapping["original_ids_at_offset_2"]
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=REVISION,
                                                use_fast=True, trust_remote_code=False)
    valid = [[int(x) for x in line.split()] for line in
             (args.data / "valid.compact.tokens").read_text().splitlines()]
    train = [[int(x) for x in line.split()] for line in
             (args.data / "train.compact.tokens").read_text().splitlines()]

    def decode(ids):
        return tokenizer.decode([original[x - 2] for x in ids if x >= 2])

    generations = []
    for line in eval_lines:
        if line.startswith("GENERATE "):
            info, ids = line.split(" ids=", 1)
            row = numbers(info)
            generated = [int(x) for x in ids.split(",") if x]
            row.update({"prompt": decode(valid[row["prompt"]][:16]),
                        "continuation": decode(generated),
                        "longest_training_run": longest_training_run(generated, train)})
            generations.append(row)
    mapping_summary = {"vocabulary_size": mapping["vocabulary_size"],
                       "files": mapping["files"],
                       "original_ids_sha256": hashlib.sha256(
                           json.dumps(original, separators=(",", ":")).encode()).hexdigest()}
    result = {"model": model, "index": index, "mapping": mapping_summary,
              "training": training, "evaluation": evaluation, "generations": generations,
              "model_parameter_bytes_float32": model["params"] * 4,
              "index_logical_link_bytes": index["links"] * 16}
    if (args.data / "candidate_masks.json").exists():
        result["candidate_masks"] = json.loads((args.data / "candidate_masks.json").read_text())
    output = args.eval_log.with_suffix(".json")
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    plt.figure(figsize=(7, 4))
    for width in (16, 64, 256):
        rows = [row for row in evaluation if row["width"] == width]
        plt.plot([r["checkpoint"] for r in rows],
                 [100 * r["correct"] / r["queries"] for r in rows],
                 marker="o", label=f"candidate gate {width}")
    rows = [row for row in evaluation if row["width"] == 256]
    if rows and "full_correct" in rows[0]:
        plt.plot([r["checkpoint"] for r in rows],
                 [100 * r["full_correct"] / r["queries"] for r in rows],
                 linestyle="--", color="black", label="full vocabulary")
    plt.xlabel("Training steps")
    plt.ylabel("Held out next-token accuracy (%)")
    plt.title("Small transformer with sparse candidate gate")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(args.eval_log.with_suffix(".png"), dpi=160)
    for row in generations:
        print(f"PROMPT {row['prompt']}: {row['continuation']}")
        print(f"LONGEST TRAINING RUN: {row['longest_training_run']}\n")


if __name__ == "__main__":
    main()
