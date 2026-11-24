"""Source weighting must stay fixed when a scarce source has fewer windows."""
import hashlib
import json

import numpy as np
import pytest

from scripts.stage1_language_retention import score


def test_weighted_score_and_seal(tmp_path):
    np.save(tmp_path / "windows.npy", np.zeros((3, 3), dtype=np.int64))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(sequence=2, scored_targets=6,
        windows_sha256=hashlib.sha256((tmp_path / "windows.npy").read_bytes()).hexdigest(),
        sources=[dict(source_id="scarce", flat_window_span=[0, 1], weight_per_mille=250),
                 dict(source_id="plentiful", flat_window_span=[1, 3], weight_per_mille=750)])))
    seal = tmp_path / "SEALED.sha256"
    seal.write_text(hashlib.sha256(manifest.read_bytes()).hexdigest() + "\n")
    losses = tmp_path / "losses.npy"
    np.save(losses, np.array([[1, 1], [2, 2], [6, 6]], dtype=np.int64) * 65536)
    result = score(manifest, losses, tmp_path / "report.json")
    assert result["weighted_ce"] == 3.25
    assert result["unweighted_ce"] == 3.0
    # The integer log approximation can produce tiny negative losses. Preserve
    # those raw values rather than changing the model's metric by clamping.
    raw = np.load(losses)
    raw[0, 0] = -7
    np.save(losses, raw)
    rounded = score(manifest, losses, tmp_path / "rounded.json")
    assert rounded["minimum_token_loss_q16"] == -7 and rounded["negative_token_losses"] == 1
    assert rounded["sources"][0]["loss_sum_q16"] == 65529
    # Refuse altered sealed bytes before producing a second report.
    manifest.write_text(manifest.read_text() + " ")
    with pytest.raises(AssertionError):
        score(manifest, losses, tmp_path / "tampered.json")
    assert not (tmp_path / "tampered.json").exists()
