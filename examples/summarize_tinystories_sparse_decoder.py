"""Turn the Tern probe's plain text output into a chart and decoded examples."""
import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
from transformers import AutoTokenizer

TOKENIZER = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


def fields(line):
    return {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", line)}


def longest_training_run(generated, training):
    """Longest exact contiguous token run shared with one training story."""
    best = {"tokens": 0, "training_story": -1, "generation_start": -1}
    for story_index, story in enumerate(training):
        previous = [0] * (len(story) + 1)
        for generation_index, token in enumerate(generated):
            current = [0] * (len(story) + 1)
            for j, training_token in enumerate(story, 1):
                if token == training_token:
                    current[j] = previous[j - 1] + 1
                    if current[j] > best["tokens"]:
                        best = {"tokens": current[j], "training_story": story_index,
                                "generation_start": generation_index + 1 - current[j]}
            previous = current
    return best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("data", type=Path)
    args = p.parse_args()
    lines = args.results.read_text().splitlines()
    index_line = next(line for line in lines if line.startswith("INDEX "))
    index = fields(index_line)
    training = [fields(line) for line in lines if line.startswith("TRAIN ")]
    evaluation = [fields(line) for line in lines if line.startswith("EVAL ")]
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=REVISION,
                                                use_fast=True, trust_remote_code=False)
    prompts = [[int(x) for x in line.split()] for line in
               (args.data / "valid.tokens").read_text().splitlines()]
    training_stories = [[int(x) for x in line.split()] for line in
                        (args.data / "train.tokens").read_text().splitlines()]
    generations = []
    for line in lines:
        if line.startswith("GENERATE "):
            info, ids = line.split(" ids=", 1)
            f = fields(info)
            generation = [int(x) for x in ids.split(",") if x]
            generations.append({"prompt_index": f["prompt"],
                                "prompt": tokenizer.decode(prompts[f["prompt"]][:16]),
                                "continuation": tokenizer.decode(generation),
                                "longest_training_run": longest_training_run(generation, training_stories),
                                "tokens": len(generation), "nanoseconds": f["ns"]})
    manifest = json.loads((args.data / "manifest.json").read_text())
    result = {"manifest": manifest, "index": index, "training": training,
              "evaluation": evaluation, "generations": generations,
              "training_mode": (re.search(r"\bmode=(\w+)", index_line).group(1)
                                if " mode=" in index_line else "perceptron"),
              "logical_payload_bytes_final": index["links"] * 16 + training[-1]["weights"] * 16}
    path = args.results.with_suffix(".json")
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    plt.figure(figsize=(7, 4))
    for width in (16, 64, 256):
        rows = [row for row in evaluation if row["width"] == width]
        plt.plot([r["epoch"] for r in rows], [100 * r["correct"] / r["queries"] for r in rows],
                 marker="o", label=f"decoder, width {width}")
        plt.axhline(100 * rows[0]["covered"] / rows[0]["queries"],
                    linestyle=":", linewidth=0.8)
    plt.xlabel("Training epoch")
    plt.ylabel("Held out next token (%)")
    plt.title("Sparse retrieval coverage (dotted) and decoder accuracy")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(args.results.with_suffix(".png"), dpi=160)
    for g in generations:
        print(f"PROMPT {g['prompt_index']}: {g['prompt']!r}")
        print(f"CONTINUATION: {g['continuation']!r}\n")
        print(f"LONGEST TRAINING RUN: {g['longest_training_run']}\n")


if __name__ == "__main__":
    main()
