#!/usr/bin/env python3
"""Re-evaluate saved readers and check future-token independence."""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from tinystories_generalization_probe import code_array, external_test_rows, selected_examples
from tinystories_learned_state_probe import (
    LENGTH, evaluate, pack_sequences, representations, states, token_codes,
)
from tinystories_probe import REVISION, TOKENIZER, TOKENIZER_REVISION, get_sample


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample-cache", type=Path, required=True)
    p.add_argument("--tokenizer-cache", type=Path, required=True)
    p.add_argument("--external-test-cache", type=Path, required=True)
    a = p.parse_args()
    here = Path(__file__).parent
    sample, _ = get_sample(a.sample_cache, 3072, 128, REVISION)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION,
                                               cache_dir=a.tokenizer_cache, use_fast=True,
                                               trust_remote_code=False)
    distant, _ = external_test_rows(a.external_test_cache, 10000)
    sequences = [tokenizer.encode(row["text"], add_special_tokens=False)[:LENGTH]
                 for row in sample["validation"][24:128] + distant]
    cases = ((20261109, ""), (20261110, "_seed20261110"),
             (20261109, "_energy"), (20261109, "_energy_topk16"),
             (20261110, "_energy_topk16_seed20261110"),
             (20261109, "_energy_poly2"), (20261109, "_energy_poly3"),
             (20261109, "_energy_poly_topk2"), (20261109, "_energy_poly_topk3"),
             (20261110, "_energy_poly_topk2_seed20261110"))
    for seed, suffix in cases:
        summary = json.loads((here / f"tinystories_learned_state_3072_r2{suffix}_results.json").read_text())
        with np.load(here / summary["model_file"]) as saved:
            vocab = saved["vocabulary"]
            codes = {int(token): code for token, code in zip(vocab, saved["codebook"])}
            par = {key: saved[key] for key in saved.files if key not in ("vocabulary", "codebook")}
            book = saved["codebook"].astype(np.float32) / math.sqrt(5)
        index = {int(token): i for i, token in enumerate(vocab)}
        lookup = code_array(codes, sequences)
        near = selected_examples(sequences[:104], codes, 20261109, 20)
        far = selected_examples(sequences[:24] + sequences[104:], codes, 20261109, 20)
        with gzip.open(here / summary["predictions_file"], "rt") as f:
            expected_predictions = json.load(f)
        for split, seq, rows in (
            ("near", sequences[:104], [r for r in near if r[0] >= 24]),
            ("far", sequences[:24] + sequences[104:], [r for r in far if r[0] >= 24]),
        ):
            correct, _, guesses, _ = evaluate(seq, rows, lookup, index, par, book, 2, 16)
            assert correct == summary["results"][split]["correct"]
            assert [int(vocab[i]) for i in guesses] == expected_predictions[split]
        ids, mask, _ = pack_sequences(sequences[:3], lookup)
        original = token_codes(ids, mask, lookup)
        mutated = original.copy()
        mutated[:, 25:] = np.roll(mutated[:, 25:], 1, axis=1)
        first = representations(original, states(original, par), par, 2)
        changed = representations(mutated, states(mutated, par), par, 2)
        assert np.array_equal(first[:, :25], changed[:, :25])
        print(f"seed {seed}, {summary.get('objective', 'softmax')}: "
              "checkpoint predictions reproduced; future-token independence confirmed")


if __name__ == "__main__":
    main()
