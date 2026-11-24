"""Whole-document hash selection and honest truncation/padding in validation."""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from phase0.sft_data import chat_mask
from tern import target
from tern.compiler import build
from ternary.paths import ROOT


@pytest.mark.parametrize("compiled", [False, True], ids=["interpreter", "native"])
def test_role_validation_selects_unique_whole_docs_and_masks_padding(tmp_path, compiled):
    if compiled and not target.RUNS_COMPILED:
        pytest.skip("native compiler unavailable")
    short = [1, 100, 4, 2, 101, 4, 3, 102, 4, 0]
    long = [2, 110, 4, 3] + [111] * 700 + [4, 0]
    raw = np.array(short + long + short + [170, 171, 0] + [2, 170], dtype="<u4")
    source = tmp_path / "valid.bin"
    raw.tofile(source)
    program = ROOT / "examples/seal_assistant_validation.tern"
    command = [sys.executable, "-m", "tern", str(program)]
    if compiled:
        binary = tmp_path / "select"
        build(program.read_text(), binary, program)
        command = [str(binary)]
    output = tmp_path / "validation"
    result = subprocess.run([*command, str(source), str(output), "8"], capture_output=True,
                            text=True, timeout=45, cwd=ROOT,
                            env={**os.environ, "TERN_NO_GPU": "1", "TERN_GC_MAX_MB": "128"})
    assert result.returncode == 0, result.stdout + result.stderr
    meta = json.loads((output / "manifest.json").read_text())
    assert meta["training_forbidden"] and meta["selected_documents"] == meta["eligible_documents"] == 2
    assert meta["invalid_role_documents"] == 1 and meta["unterminated_suffix_tokens"] == 2
    windows, masks = np.load(output / "windows.npy"), np.load(output / "target_mask.npy")
    assert windows.shape == masks.shape == (2, 513)
    ranks, supervised = [], 0
    for row, doc in enumerate(meta["documents"]):
        lo, hi = doc["document_token_span"]
        original = raw[lo:hi]
        digest = hashlib.sha256(original.tobytes()).hexdigest()
        assert digest == doc["document_sha256"]
        rank = hashlib.sha256(("stage1-assistant-validation-v1:" + digest).encode()).hexdigest()
        assert doc["rank"] == rank
        ranks.append(rank)
        kept = min(512, len(original))
        assert windows[row, 0] == masks[row, 0] == 0
        np.testing.assert_array_equal(windows[row, 1:kept+1], original[:kept])
        np.testing.assert_array_equal(masks[row, 1:kept+1], chat_mask(original)[:kept])
        assert not windows[row, kept+1:].any() and not masks[row, kept+1:].any()
        supervised += int(masks[row].sum())
    assert ranks == sorted(ranks) and supervised == meta["supervised_targets"]
