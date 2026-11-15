#!/usr/bin/env python3
"""Re-evaluate saved attention checkpoints and test causal masking."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from tinystories_generalization_probe import code_array, external_test_rows, selected_examples
from tinystories_learned_state_probe import LENGTH, pack_sequences
from tinystories_polynomial_attention import TinyAttention, evaluate, token_codes
from tinystories_probe import REVISION, TOKENIZER, TOKENIZER_REVISION, get_sample


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample-cache", type=Path, required=True)
    p.add_argument("--tokenizer-cache", type=Path, required=True)
    p.add_argument("--external-test-cache", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    here = Path(__file__).parent
    sample, _ = get_sample(a.sample_cache, 3072, 128, REVISION)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION,
                                               cache_dir=a.tokenizer_cache, use_fast=True,
                                               trust_remote_code=False)
    distant, _ = external_test_rows(a.external_test_cache, 10000)
    sequences = [tokenizer.encode(row["text"], add_special_tokens=False)[:LENGTH]
                 for row in sample["validation"][24:128] + distant]
    names = ("softmax_ce", "cubic_ce", "cubic_dynamic_ce", "cubic_dynamic_energy",
             "mixed23_pos_ce", "mixed23_centered_pos_ce", "mixed23_pos_ce_seed20261110",
             "mixed234_pos_ce", "mixed234_pos_ce_seed20261110", "mixed234_pos_dynamic_ce",
             "mixed2345_pos_ce", "mixed2345_pos_ce_seed20261110",
             "mixed345_pos_ce", "mixed345_pos_ce_seed20261110",
             "mixed45_pos_ce", "mixed45_pos_ce_seed20261110",
             "cubic_pos_ce_seed20261110",
             "softmax_pos_ce", "cubic_pos_ce", "cubic_pos_dynamic_ce",
             "softmax_pos_energy", "cubic_pos_energy", "cubic_pos_dynamic_energy",
             "cubic_pos_dynamic_energy_norm", "softmax_pos_ce_seed20261110",
             "cubic_pos_dynamic_ce_seed20261110",
             "cubic_pos_dynamic_energy_norm_seed20261110",
             "softmax_pos_energy_seed20261110")
    for name in names:
        summary = json.loads((here / f"tinystories_attention_{name}_results.json").read_text())
        saved = torch.load(here / summary["model_file"], map_location="cpu", weights_only=False)
        model = TinyAttention(saved["attention"], saved["learned_scale"],
                              saved.get("positional", False))
        missing, unexpected = model.load_state_dict(saved["state_dict"], strict=False)
        assert not unexpected
        assert missing == (["position"] if not saved.get("positional", False) else [])
        model.eval()
        vocabulary = saved["vocabulary"]
        codes = {int(token): code for token, code in zip(vocabulary, saved["codebook"])}
        lookup = code_array(codes, sequences)
        index = {int(token): i for i, token in enumerate(vocabulary)}
        book = torch.tensor(saved["codebook"], dtype=torch.float32) / np.sqrt(5)
        near_rows = [row for row in selected_examples(sequences[:104], codes, 20261109, 20)
                     if row[0] >= 24]
        far_rows = [row for row in selected_examples(sequences[:24] + sequences[104:],
                                                   codes, 20261109, 20) if row[0] >= 24]
        with gzip.open(here / summary["predictions_file"], "rt") as f:
            expected = json.load(f)
        for split, seq, rows in (("near", sequences[:104], near_rows),
                                 ("far", sequences[:24] + sequences[104:], far_rows)):
            result, guesses = evaluate(model, seq, rows, lookup, index, book,
                                       torch.device("cpu"), 16)
            assert result["correct"] == summary["results"][split]["correct"]
            assert [int(vocabulary[i]) for i in guesses] == expected[split]
        ids, _, _ = pack_sequences(sequences[:2], lookup)
        original = token_codes(ids, lookup, torch.device("cpu"))
        altered = original.clone()
        altered[:, 25:] = altered[:, 25:].roll(1, dims=1)
        with torch.no_grad():
            first, weights = model(original, True)
            changed = model(altered)
        assert torch.equal(first[:, :25], changed[:, :25])
        assert torch.count_nonzero(weights[:, ~model.causal]) == 0
        if summary["attention"] == "softmax":
            assert torch.allclose(weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1)), atol=1e-6)
        elif summary["attention"] == "mixed234":
            assert torch.all(weights[:, model.causal] >= 0)
        else:
            assert torch.any(weights[:, model.causal] < 0)
        print(f"{name}: predictions, causal mask, and attention signs verified")


if __name__ == "__main__":
    main()
