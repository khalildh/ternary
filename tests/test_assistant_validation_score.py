import hashlib
import json

import numpy as np
import pytest

from scripts.stage1_assistant_validation import score


def test_score_uses_only_supervised_targets_and_rejects_nonzero_padding_loss(tmp_path):
    np.save(tmp_path / "windows.npy", np.zeros((2, 3), np.int64))
    np.save(tmp_path / "target_mask.npy", np.array([[0, 1, 0], [0, 0, 1]], np.int64))
    m = dict(training_forbidden=True, supervised_targets=2,
             windows_sha256=hashlib.sha256((tmp_path / "windows.npy").read_bytes()).hexdigest(),
             target_mask_sha256=hashlib.sha256((tmp_path / "target_mask.npy").read_bytes()).hexdigest())
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(m))
    (tmp_path / "SEALED.sha256").write_text(hashlib.sha256(manifest.read_bytes()).hexdigest() + "\n")
    losses = tmp_path / "losses.npy"
    np.save(losses, np.array([[65536, 0], [0, 3 * 65536]], np.int64))
    result = score(manifest, losses, tmp_path / "score.json")
    assert result["scored_targets"] == 2 and result["assistant_ce"] == 2.0
    np.save(losses, np.array([[65536, 5], [0, 3 * 65536]], np.int64))
    with pytest.raises(AssertionError):
        score(manifest, losses, tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()
