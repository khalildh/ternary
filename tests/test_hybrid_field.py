"""Cross-check the Tern CPU field against the independent NumPy decoder."""
import os
import subprocess
import sys

import numpy as np
import pytest

from tern import intref_hybrid_decode as HD
from tern.intref_field import Field
from ternary.paths import ROOT
from test_hybrid_decode import make_ckpt, SMALL, PROMPT


def evaluator():
    exe = os.environ.get("TERN_FIELD_EXE")
    return [exe] if exe else [sys.executable, "-m", "tern", "examples/hybrid_int_field_eval.tern"]


@pytest.mark.parametrize("kvq,wells", [(1, 2), (4, 3), (4, 0)])
def test_field_logits(tmp_path, kvq, wells):
    frame = 7
    ckpt = make_ckpt(tmp_path, SMALL[:5] + [kvq] + SMALL[6:])
    if kvq == 4:
        np.save(ckpt / "window.npy", [1, 0, 3, 3, 0])
        np.save(ckpt / "qlevels.npy", [4])
        np.save(ckpt / "rope.npy", [16, 32])
    cfg, par = HD.load_params(ckpt)
    field = Field(cfg, par, frame, 1, wells)
    full = HD.Decoder(cfg, par, tmax=frame, window=cfg.window, qlevels=cfg.qlevels)
    ids = PROMPT * 2
    np.save(tmp_path / "ids.npy", ids)
    subprocess.run([*evaluator(),
                    str(ckpt), str(frame), "1", str(wells), str(tmp_path / "ids.npy"),
                    str(tmp_path / "out"), "dump"], cwd=ROOT, check=True, timeout=180)
    for i, token in enumerate(ids):
        actual = np.load(tmp_path / f"out_{i}.npy")
        np.testing.assert_array_equal(actual, field.step(token))
        if i < frame:
            np.testing.assert_array_equal(actual, full.step([token]))
        if i == frame - 1:
            prefix = field.raw[:, 0].copy()
        if i >= frame:
            np.testing.assert_array_equal(field.raw[:, 0], prefix)
            if wells:
                assert np.all(field.mass.sum(axis=1) == wells + i + 1 - frame)
        assert field.decoder.pos <= frame


def test_field_limits(tmp_path):
    cfg, par = HD.load_params(make_ckpt(tmp_path, SMALL))
    cfg.window = np.array([2, 0, 4, 4, 0])
    for a, w in [(1, 1), (2, 3), (2, -1), (-1, 0), (2, 6)]:
        with pytest.raises(ValueError):
            Field(cfg, par, 8, a, w)


def test_disk_recall(tmp_path):
    ckpt = make_ckpt(tmp_path, SMALL)
    field = Field(*HD.load_params(ckpt), 6, 1, 2)
    ids = PROMPT * 2
    np.save(tmp_path / "ids.npy", ids)
    subprocess.run([*evaluator(),
                    str(ckpt), "6", "1", "2", str(tmp_path / "ids.npy"), str(tmp_path / "out"),
                    "recall", "4", "2", "12", "18"], cwd=ROOT, check=True, timeout=180)
    record = np.load(tmp_path / "out_record.npy")
    loss = np.load(tmp_path / "out_loss.npy")
    pred = np.load(tmp_path / "out_pred.npy")
    for i, token in enumerate(ids):
        row = field.step(token, record if 12 <= i < 18 else None)[0]
        if i == 3:
            np.testing.assert_array_equal(record, field.raw[:, 2:4])
        assert pred[i] == row.argmax()
        if i + 1 < len(ids):
            logit = (row - row.max()) / 65536
            assert loss[i] == pytest.approx(np.log(np.exp(logit).sum()) - logit[ids[i + 1]])


def test_single_position_window(tmp_path):
    ckpt = make_ckpt(tmp_path, SMALL)
    np.save(tmp_path / "ids.npy", PROMPT)
    subprocess.run([*evaluator(), str(ckpt), "1", "0", "0", str(tmp_path / "ids.npy"),
                    str(tmp_path / "out"), "dump"], cwd=ROOT, check=True, timeout=180)
    cfg, par = HD.load_params(ckpt)
    for i, token in enumerate(PROMPT):
        expected = HD.Decoder(cfg, par, tmax=1).step([token])
        np.testing.assert_array_equal(np.load(tmp_path / f"out_{i}.npy"), expected)
