#!/usr/bin/env python3
"""Reload the four saved s-means prototype memories and reproduce predictions."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from tinystories_emeans_prototypes import extract_queries
from tinystories_generalization_probe import code_array, external_test_rows, selected_examples
from tinystories_learned_state_probe import LENGTH
from tinystories_probe import REVISION, TOKENIZER, TOKENIZER_REVISION, get_sample
from tinystories_smeans_prototypes import predict_exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-cache", type=Path, required=True)
    parser.add_argument("--tokenizer-cache", type=Path, required=True)
    parser.add_argument("--external-test-cache", type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).parent
    sample, _ = get_sample(args.sample_cache, 3072, 128, REVISION)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION,
                                               cache_dir=args.tokenizer_cache, use_fast=True,
                                               trust_remote_code=False)
    distant, _ = external_test_rows(args.external_test_cache, 10000)
    sequences = [tokenizer.encode(row["text"], add_special_tokens=False)[:LENGTH]
                 for row in sample["validation"][24:128] + distant]
    for suffix, checkpoint in (("", "tinystories_learned_state_3072_r2_model.npz"),
                               ("_seed20261110", "tinystories_learned_state_3072_r2_seed20261110_model.npz")):
        with np.load(here / checkpoint) as saved:
            codes = {int(token): code for token, code in zip(saved["vocabulary"], saved["codebook"])}
            par = {key: saved[key] for key in saved.files if key not in ("vocabulary", "codebook")}
        lookup = code_array(codes, sequences)
        near_rows = [row for row in selected_examples(sequences[:104], codes, 20261109, 20)
                     if row[0] >= 24]
        far_rows = [row for row in selected_examples(sequences[:24] + sequences[104:],
                                                   codes, 20261109, 20) if row[0] >= 24]
        query_cases = (
            ("near", near_rows, extract_queries(sequences[:104], near_rows, lookup,
                                                 par, "learned_unit", 32)),
            ("far", far_rows, extract_queries(sequences[:24] + sequences[104:],
                                              far_rows, lookup, par, "learned_unit", 32)),
        )
        old_name = f"tinystories_emeans_learned_unit{suffix}"
        old_summary = json.loads((here / f"{old_name}_results.json").read_text())
        with np.load(here / old_summary["memory_file"]) as old_memory:
            old_centers, old_labels = old_memory["centroids"], old_memory["labels"]
        with gzip.open(here / old_summary["predictions_file"], "rt") as stream:
            old_predictions = json.load(stream)["e_means"]
        for split, _, cues in query_cases:
            assert predict_exact(old_centers, old_labels, cues).tolist() == old_predictions[split]
        for epoch in (1, 5):
            name = f"tinystories_smeans_learned_unit_e{epoch}{suffix}"
            summary = json.loads((here / f"{name}_results.json").read_text())
            with np.load(here / summary["memory_file"]) as memory:
                centers, labels = memory["centroids"], memory["labels"]
            assert centers.shape == (5560, 256) and len(labels) == len(centers)
            assert np.isfinite(centers).all()
            with gzip.open(here / summary["predictions_file"], "rt") as stream:
                expected = json.load(stream)
            for split, rows, cues in query_cases:
                guesses = predict_exact(centers, labels, cues)
                assert guesses.tolist() == expected[split]
                target = np.asarray([row[5] for row in rows], np.int32)
                assert int((guesses == target).sum()) == summary["results"][split]["correct"]
            print(f"{name}: saved memory reproduced nearby and distant predictions")


if __name__ == "__main__":
    main()
