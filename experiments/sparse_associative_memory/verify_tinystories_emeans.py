#!/usr/bin/env python3
"""Re-evaluate saved e-means prototype memories on both held-out slices."""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from tinystories_emeans_prototypes import extract_queries, predict
from tinystories_generalization_probe import code_array, external_test_rows, selected_examples
from tinystories_learned_state_probe import LENGTH, WIDTH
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
    cases = (
        ("learned_unit", "tinystories_learned_state_3072_r2_model.npz"),
        ("learned_unit_seed20261110", "tinystories_learned_state_3072_r2_seed20261110_model.npz"),
    )
    for name, checkpoint in cases:
        summary = json.loads((here / f"tinystories_emeans_{name}_results.json").read_text())
        kind = summary["representation"]
        with np.load(here / checkpoint) as saved:
            codes = {int(token): code for token, code in zip(saved["vocabulary"], saved["codebook"])}
            par = {key: saved[key] for key in saved.files if key not in ("vocabulary", "codebook")}
        if kind == "fixed":
            par = {"input": np.eye(WIDTH, dtype=np.float32) * .5,
                   "decay_logit": np.full(WIDTH, math.log(9), np.float32)}
        lookup = code_array(codes, sequences)
        near_rows = [row for row in selected_examples(sequences[:104], codes, 20261109, 20)
                     if row[0] >= 24]
        far_rows = [row for row in selected_examples(sequences[:24] + sequences[104:],
                                                   codes, 20261109, 20) if row[0] >= 24]
        with gzip.open(here / summary["predictions_file"], "rt") as f:
            expected = json.load(f)["e_means"]
        with np.load(here / summary["memory_file"]) as saved:
            centers, labels = saved["centroids"], saved["labels"]
        for split, seq, rows in (("near", sequences[:104], near_rows),
                                 ("far", sequences[:24] + sequences[104:], far_rows)):
            cues = extract_queries(seq, rows, lookup, par, kind, 32)
            guesses, _ = predict(centers, labels, cues)
            assert guesses.tolist() == expected[split]
            assert int((guesses == np.asarray([row[5] for row in rows])).sum()) == (
                summary["results"]["e_means"][split]["correct"])
        print(f"{name}: saved memory reproduced both prediction slices")


if __name__ == "__main__":
    main()
