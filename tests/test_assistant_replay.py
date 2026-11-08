"""Source-byte preservation and target-position masks, including real leakage guards."""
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
def test_assistant_replay_preserves_documents_and_masks_only_replies(tmp_path, compiled):
    if compiled and not target.RUNS_COMPILED:
        pytest.skip("native compiler unavailable")
    first = [1, 100, 4, 2, 101, 4, 3, 102, 103, 4, 0]
    excluded = [2, 110, 4, 3, 111, 4, 0]
    invalid = [2, 120, 3, 121, 4, 0]
    heldout_phrase = [2, 130, 131, 4, 3, 132, 4, 0]
    last = [2, 140, 4, 3, 5, 141, 6, 142, 4, 2, 143, 4, 3, 144, 4, 0]
    empty_reply = [2, 150, 4, 3, 4, 0]
    raw = np.array(first + excluded + first + invalid + heldout_phrase + last + empty_reply + [2, 170], dtype="<u4")
    source = tmp_path / "source.bin"
    raw.tofile(source)
    hashes = tmp_path / "exclude.txt"
    hashes.write_text(hashlib.sha256(np.array(excluded, dtype="<u4").tobytes()).hexdigest() + "\n")
    np.save(tmp_path / "phrases.npy", np.array([[130, 131]], np.int64))
    np.save(tmp_path / "lengths.npy", np.array([2], np.int64))
    program = ROOT / "examples/build_assistant_replay.tern"
    command = [sys.executable, "-m", "tern", str(program)]
    if compiled:
        binary = tmp_path / "replay"
        build(program.read_text(), binary, program)
        command = [str(binary)]
    output = tmp_path / "output"
    args = [str(source), str(hashes), str(tmp_path / "phrases.npy"), str(tmp_path / "lengths.npy"), str(output), "1000"]
    env = {**os.environ, "TERN_NO_GPU": "1", "TERN_GC_MAX_MB": "128"}
    result = subprocess.run([*command, *args], capture_output=True, text=True, timeout=45, cwd=ROOT, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    np.testing.assert_array_equal(np.fromfile(output / "train.bin", "<u4"), first + last)
    expected_mask = np.concatenate([chat_mask(first), chat_mask(last)])
    np.testing.assert_array_equal(np.fromfile(output / "train.mask.bin", "u1"), expected_mask)
    meta = json.loads((output / "meta.json").read_text())
    assert meta["documents"] == 2 and meta["supervised_tokens"] == int(expected_mask.sum())
    assert meta["excluded_documents"] == meta["duplicates"] == meta["heldout_phrase_documents"] == 1
    assert meta["invalid_role_documents"] == 2 and meta["unterminated_suffix_tokens"] == 2
    for row in map(json.loads, (output / "documents.jsonl").read_text().splitlines()):
        lo, hi = row["input_token_span"]
        assert row["document_sha256"] == hashlib.sha256(raw[lo:hi].tobytes()).hexdigest()
    before = (output / "train.bin").read_bytes()
    result = subprocess.run([*command, *args], capture_output=True, text=True, timeout=45, cwd=ROOT, env=env)
    assert result.returncode != 0 and (output / "train.bin").read_bytes() == before
