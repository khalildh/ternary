"""Native general replay preserves complete original documents and every target."""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from tern import target
from tern.compiler import build
from ternary.paths import ROOT


@pytest.mark.parametrize("compiled", [False, True], ids=["interpreter", "native"])
def test_general_replay_complete_documents_exclusions_and_budget(tmp_path, compiled):
    if compiled and not target.RUNS_COMPILED:
        pytest.skip("native compiler unavailable")
    first = [11, 12, 0]
    excluded = [21, 22, 0]
    phrase = [31, 32, 0]
    oversized = [41] * 12 + [0]
    last = [177146, 42, 43, 0]
    parts = [first, excluded, first, phrase, oversized, [0], last, [51, 52]]
    raw = np.array(sum(parts, []), dtype="<u4")
    source = tmp_path / "source.bin"
    raw.tofile(source)
    hashes = tmp_path / "exclude.txt"
    hashes.write_text(hashlib.sha256(np.array(excluded, dtype="<u4").tobytes()).hexdigest() + "\n")
    np.save(tmp_path / "phrases.npy", np.array([[31, 32]], np.int64))
    np.save(tmp_path / "lengths.npy", np.array([2], np.int64))
    program = ROOT / "examples/build_general_replay.tern"
    command = [sys.executable, "-m", "tern", str(program)]
    if compiled:
        binary = tmp_path / "selector"
        build(program.read_text(), binary, program)
        command = [str(binary)]
    output = tmp_path / "output"
    args = [str(source), str(hashes), str(tmp_path / "phrases.npy"), str(tmp_path / "lengths.npy"),
            str(output), str(len(raw)), "8"]
    env = {**os.environ, "TERN_NO_GPU": "1", "TERN_DEVICE": "cpu", "TERN_GC_MAX_MB": "64"}
    result = subprocess.run([*command, *args], capture_output=True, text=True, timeout=20, cwd=ROOT, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    np.testing.assert_array_equal(np.fromfile(output / "train.bin", "<u4"), first + last)
    np.testing.assert_array_equal(np.fromfile(output / "train.mask.bin", "u1"), np.ones(7, np.uint8))
    meta = json.loads((output / "meta.json").read_text())
    assert meta["documents"] == 2 and meta["train_tokens"] == meta["supervised_tokens"] == 7
    assert meta["excluded_documents"] == meta["duplicate_documents"] == meta["heldout_phrase_documents"] == 1
    assert meta["over_budget_documents"] == meta["empty_documents"] == 1
    assert meta["unterminated_suffix_tokens"] == 2
    records = [json.loads(line) for line in (output / "documents.jsonl").read_text().splitlines()]
    assert [(r["output_start"], r["output_end"]) for r in records] == [(0, 3), (3, 7)]
    assert records[0]["document_sha256"] == "9902a4e06a95184a6e1f1223fcceddebdde6aa197c35f3885ad726b98922431f"
    for row in records:
        lo, hi = row["source_start"], row["source_end"]
        assert row["document_sha256"] == hashlib.sha256(raw[lo:hi].tobytes()).hexdigest()
    before = (output / "train.bin").read_bytes()
    result = subprocess.run([*command, *args], capture_output=True, text=True, timeout=20, cwd=ROOT, env=env)
    assert result.returncode != 0 and (output / "train.bin").read_bytes() == before
    # Even an unselected unterminated suffix cannot smuggle a new control ID.
    changed = raw.copy()
    changed[-1] = 178363
    changed.tofile(source)
    args[4] = str(tmp_path / "invalid")
    result = subprocess.run([*command, *args], capture_output=True, text=True, timeout=20, cwd=ROOT, env=env)
    assert result.returncode != 0
