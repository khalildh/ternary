"""bilinear/sparsity.py (docs/bilinear.md): zeroed pair activations on a tiny random hybrid checkpoint.

No zeroing is the dense forward bit for bit; zeroing every pair is the FFN removed; the weak mode zeroes about the
quantile's share; a zeroed pair is a skipped C column (the cube of the zeroed codes); the CLI runs and exports
thresholds of shape (NL, F^2)."""

import json

import numpy as np
import pytest

from bilinear import core as BC
from bilinear import sparsity as BS
from bilinear.__main__ import main
from test_dla import hybrid_ckpt
from tern import intref_hybrid as IH

IDS = [0, 5, 9, 3, 7, 7, 1, 30, 12, 2, 44, 8, 8, 61, 19, 4]


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    return hybrid_ckpt(tmp_path_factory.mktemp("sp"), kvq=4, cq=45)


@pytest.fixture(scope="module")
def model(ckpt):
    return BC.Model.load(ckpt, tokenizer=False)


@pytest.fixture(scope="module")
def cal(model):
    ws = [np.array(w[:-1]) for w in BS.windows_of(None, 6, 16, 1, model.cfg.V)]
    return BS.calibrate(model, ws)


def test_identity_hook_is_dense(model):
    lg, _, _ = model.forward(IDS)
    lg2, _, _ = model.forward(IDS, xy_hook=lambda l, c8, ac, xy, axy: xy)
    assert np.array_equal(lg, lg2)


def test_zero_thresholds_are_dense(model, cal):
    z = dict(cal, pair=np.zeros_like(cal["pair"]))
    lg, _, _ = model.forward(IDS)
    assert np.array_equal(model.forward(IDS, xy_hook=BS.make_hook(model, z, "weak", 0.5))[0], lg)


def test_all_zeroed_removes_the_ffn(model):
    lg, _, _ = model.forward(IDS, xy_hook=lambda l, c8, ac, xy, axy: np.zeros_like(xy))
    lg0, _, _ = model.forward(IDS, hooks={l: (lambda l, L: -L["y"]) for l in range(model.NL)})
    assert np.array_equal(lg, lg0)


def test_weak_fraction(model, cal):
    h = BS.make_hook(model, cal, "weak", 0.75)
    model.forward(IDS, xy_hook=h)
    assert 0.5 < np.mean(h.zero) < 0.95


def test_zeroed_pairs_are_skipped_columns(model, cal):
    """acc over the kept pairs only (the decoder's sparse product) equals the dense product of the zeroed codes."""
    seen = {}

    def hook(l, c8, ac, xy, axy):
        out = BS.make_hook(model, cal, "weak", 0.5)(l, c8, ac, xy, axy)
        seen[l] = out
        return out

    model.forward(IDS, xy_hook=hook)
    C8 = model.W8["0.C"]
    xy = seen[0]
    dense = IH.mm(xy, C8.T)
    sparse = np.stack([(xy[t, nz][:, None] * C8.T[nz].astype(np.int64)).sum(0)
                       for t in range(len(xy)) for nz in [np.flatnonzero(xy[t])]])
    assert np.array_equal(dense, sparse)


def test_cli(ckpt, tmp_path):
    tok = (np.random.default_rng(0).integers(0, 70, 4000)).astype(np.uint16)
    tok.tofile(tmp_path / "v.bin")
    out = tmp_path / "o"
    assert main(["sparsity", str(ckpt), "--data", str(tmp_path / "v.bin"), "--cal", "2", "--eval", "2", "--T", "16",
                 "--runs", "weak:0.5,extreme:0.99,topk:0.9,code:0.5", "--out", str(out), "--export", "0.5"]) == 0
    res = json.loads((out / "sparsity.json").read_text())
    assert [r["mode"] for r in res["runs"]] == ["dense", "weak", "extreme", "topk", "code"]
    thr = np.load(out / "thr_weak_q0.5.npy")
    assert thr.shape == (2, 36) and thr.dtype == np.int64
