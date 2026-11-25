#!/usr/bin/env python3
"""Inspect a pretrained Hugging Face tokenizer on the small memory corpus."""
import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="openai-community/gpt2")
    parser.add_argument("--cache-dir", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, cache_dir=args.cache_dir,
                                                use_fast=True, trust_remote_code=False)
    lines = [line for line in args.corpus.read_text().splitlines() if line]
    rows = []
    observed_ids = set()
    for line in lines:
        ids = tokenizer.encode(line, add_special_tokens=False)
        observed_ids.update(ids)
        rows.append({"text": line, "ids": ids,
                     "tokens": tokenizer.convert_ids_to_tokens(ids),
                     "pieces": [tokenizer.decode([token_id]) for token_id in ids]})
        assert tokenizer.decode(ids) == line
    probes = {}
    for text in ("fox", " fox", "the quick fox runs", "the red fox runs"):
        ids = tokenizer.encode(text, add_special_tokens=False)
        probes[text] = {"ids": ids, "tokens": tokenizer.convert_ids_to_tokens(ids),
                        "pieces": [tokenizer.decode([token_id]) for token_id in ids]}
    result = {"tokenizer": args.model, "tokenizer_class": type(tokenizer).__name__,
              "vocabulary_size": tokenizer.vocab_size,
              "sentences": len(lines), "characters": sum(map(len, lines)),
              "token_positions": sum(len(row["ids"]) for row in rows),
              "distinct_token_ids_used": len(observed_ids),
              "probes": probes, "tokenized_sentences": rows,
              "note": "This is tokenizer inspection only. No associative memory was trained. "
                      "A full pretrained vocabulary need not be materialized in the memory; "
                      "only observed token IDs require codes."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("tokenizer", "vocabulary_size", "sentences",
                    "characters", "token_positions", "distinct_token_ids_used", "probes")},
                     indent=2))


if __name__ == "__main__":
    main()
