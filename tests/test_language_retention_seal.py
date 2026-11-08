"""Whole-document exclusion and exact scored spans for the Tern suite selector."""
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
def test_exclusions_duplicates_hash_ranking_and_exact_windows(tmp_path, compiled):
    if compiled and not target.RUNS_COMPILED:
        pytest.skip("native compiler unavailable")
    docs = [np.array([value] * 48 + [0], dtype="<u4") for value in range(1, 6)]
    excluded = hashlib.sha256(docs[0].tobytes()).hexdigest()
    raw = np.concatenate([*docs, docs[2], np.array([99, 98], dtype="<u4")])
    source = tmp_path / "source.bin"
    raw.tofile(source)
    hashes = tmp_path / "exclude.txt"
    hashes.write_text(excluded + "\n")
    program = ROOT / "examples/seal_language_retention.tern"
    command = [sys.executable, "-m", "tern", str(program)]
    if compiled:
        binary = tmp_path / "seal"
        build(program.read_text(), binary, program)
        command = [str(binary)]
    env = {**os.environ, "TERN_NO_GPU": "1", "TERN_GC_MAX_MB": "128"}
    outputs = []
    for directory in (tmp_path / "one", tmp_path / "two"):
        result = subprocess.run([*command, str(source), str(hashes), str(directory), "fixture", "16"],
                                capture_output=True, text=True, timeout=45, cwd=ROOT, env=env)
        assert result.returncode == 0, result.stdout + result.stderr
        manifest = json.loads((directory / "selection.json").read_text())
        windows = np.load(directory / "windows.npy")
        assert windows.shape == (8, 17)
        assert manifest["excluded_documents"] == 1
        assert manifest["duplicate_documents_skipped"] == 1
        assert manifest["unscored_unterminated_suffix_tokens"] == 2
        assert manifest["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        ranks = []
        for i, entry in enumerate(manifest["windows"]):
            lo, hi = entry["document_token_span"]
            digest = hashlib.sha256(raw[lo:hi].tobytes()).hexdigest()
            assert digest == entry["document_sha256"] != excluded
            start, stop = entry["window_token_span"]
            assert lo <= start < stop <= hi
            assert entry["scored_target_span"] == [start + 1, stop]
            assert stop - start == 17 and entry["scored_targets"] == 16
            np.testing.assert_array_equal(windows[i], raw[start:stop])
            rank = hashlib.sha256(f"stage1-language-retention-v1:fixture:{digest}:{start-lo}".encode()).hexdigest()
            assert rank == entry["rank"]
            ranks.append(rank)
        assert ranks == sorted(ranks) and len(set(ranks)) == 8
        outputs.append(((directory / "windows.npy").read_bytes(), manifest))
    assert outputs[0] == outputs[1]
    # A repeat must refuse before replacing either sealed artifact.
    result = subprocess.run([*command, str(source), str(hashes), str(tmp_path / "one"), "fixture", "16"],
                            capture_output=True, text=True, timeout=45, cwd=ROOT, env=env)
    assert result.returncode != 0
    assert (tmp_path / "one/windows.npy").read_bytes() == outputs[0][0]
    hashes_out = tmp_path / "hashes"
    result = subprocess.run([*command, str(source), str(hashes), str(hashes_out), "fixture", "16", "hashes_only"],
                            capture_output=True, text=True, timeout=45, cwd=ROOT, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (hashes_out / "document_hashes.txt").read_text().splitlines() == [
        hashlib.sha256(doc.tobytes()).hexdigest() for doc in [*docs, docs[2]]]
    assert not (hashes_out / "windows.npy").exists()
    # Scarce sources report their smaller sample, rather than repeat scored tokens.
    scarce = tmp_path / "scarce.bin"
    np.array([7] * 17 + [0], dtype="<u4").tofile(scarce)
    scarce_out = tmp_path / "scarce"
    result = subprocess.run([*command, str(scarce), str(hashes), str(scarce_out), "scarce", "16"],
                            capture_output=True, text=True, timeout=45, cwd=ROOT, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert np.load(scarce_out / "windows.npy").shape == (1, 17)
    scarce_manifest = json.loads((scarce_out / "selection.json").read_text())
    assert scarce_manifest["eligible_windows"] == 1
    assert scarce_manifest["scored_targets"] == 16
