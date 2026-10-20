"""Edits as exact integer deltas (edit/delta.py) on a tiny random hybrid checkpoint: an edit written by
edit/model.py apply_delta (with rescaled rows) saved as a delta and reverted gives every file of the original
checkpoint back byte for byte and the same integer logits; two deltas compose and revert in either order; a delta
that would leave the int16 master range is refused."""

import subprocess
import sys

import numpy as np
import pytest

from edit import delta as DL, model as M
from test_modelbench_hybrid import make_ckpt

ROOT = DL.Path(__file__).resolve().parent.parent
V = 70


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    d = make_ckpt(tmp_path_factory.mktemp("edit_delta") / "run", V=V, cfg_rest=(32, 2, 2, 6, 4, 1, 64, 45))
    rng = np.random.default_rng(1)
    for n in ("0.C", "1.C", "1.xy"):              # trainer state files: an edit must leave them as they are
        a = np.load(d / f"{n}.npy")
        np.save(d / f"{n}.m.npy", rng.integers(-500, 500, a.shape).astype(np.int16))
        np.save(d / f"{n}.ct.npy", np.array([7, 9], np.int64))
    return d


def edit(cfg, par, layer, seed, scale, big=True):
    """apply_delta of a random low-rank dC (big: some rows big enough to be rescaled; rows already at the bound are
    rescaled by any write)."""
    rng = np.random.default_rng(seed)
    D, F2 = cfg.D, cfg.F * cfg.F
    dC = rng.normal(0, scale, (D, 2)) @ rng.normal(0, 1, (2, F2))
    if big:
        dC[:3] *= 40                               # rows past +-32512: rescaled
    p2, st = M.apply_delta(par, {layer: dC})
    assert st[layer]["rescaled"] > 0 or not big
    return p2


def logits(cfg, par):
    seqs = [[0, 5, 9, 11, 3], [0, 40, 41], list(range(1, 30))]
    return M.int_logits(cfg, par, seqs)


def write(src, dst, par, layers):
    return M.save_checkpoint(src, dst, par, layers)


def test_edit_revert_bit_identical(ckpt, tmp_path):
    cfg, par = M.load(ckpt)
    p2 = edit(cfg, par, 1, 0, 0.02)
    ed = write(ckpt, tmp_path / "ed" / ckpt.name, p2, [1])
    d = DL.diff_ckpt(ckpt, ed)
    assert d["names"] == ["1.C", "1.C.e"]
    path = DL.save(tmp_path / "e.npz", d)
    d = DL.load(path)
    ref = logits(cfg, par)
    _, pe = M.load(ed)
    assert any((a != b).any() for a, b in zip(ref, logits(cfg, pe)))         # the edit shows
    back = DL.apply_ckpt(ed, d, tmp_path / "back" / ckpt.name, sign=-1)
    val, byt, n = DL.compare(ckpt, back)
    assert n > 20 and val == [] and byt == []
    _, pb = M.load(back)
    assert all((a == b).all() for a, b in zip(ref, logits(cfg, pb)))
    # applying the delta to the original gives the edited checkpoint
    fwd = DL.apply_ckpt(ckpt, d, tmp_path / "fwd" / ckpt.name)
    assert DL.compare(ed, fwd)[:2] == ([], [])
    # the strict check: reverting from the original is refused
    with pytest.raises(ValueError, match="not the ones"):
        DL.apply_ckpt(ckpt, d, tmp_path / "x" / ckpt.name, sign=-1)


def test_compose_and_revert_either_order(ckpt, tmp_path):
    cfg, par = M.load(ckpt)
    pa = edit(cfg, par, 1, 1, 0.01)
    A = write(ckpt, tmp_path / "A" / ckpt.name, pa, [1])
    _, pa = M.load(A)
    # B, on top of A: layers 0 and 1, but not the rows A rescaled, nor the weights near the master bound (a fresh
    # quantization puts every row's max on it, so writing those would rescale the row): B fits without A
    rng = np.random.default_rng(2)
    d = {}
    for l in (0, 1):
        dl = rng.normal(0, 0.002, (cfg.D, 2)) @ rng.normal(0, 1, (2, cfg.F ** 2))
        dl[np.maximum(np.abs(pa[f"{l}.C"]), np.abs(par[f"{l}.C"])) > 30000] = 0
        dl[pa[f"{l}.C.e"] != par[f"{l}.C.e"]] = 0
        d[l] = dl
    pab, st = M.apply_delta(pa, d)
    assert st[0]["rescaled"] == st[1]["rescaled"] == 0
    AB = write(A, tmp_path / "AB" / ckpt.name, pab, [0, 1])
    dA, dB = DL.diff_ckpt(ckpt, A), DL.diff_ckpt(A, AB)
    assert set(dB["names"]) >= {"0.C", "1.C"}
    # last in, first out: AB - B == A
    assert DL.compare(A, DL.apply_ckpt(AB, dB, tmp_path / "r1" / ckpt.name, -1))[:2] == ([], [])
    # out of order: AB - A == original + B as integers (warned), then - B == the original
    with pytest.raises(ValueError):
        DL.apply_ckpt(AB, dA, tmp_path / "r2" / ckpt.name, -1)
    warned = []
    onlyB = DL.apply_ckpt(AB, dA, tmp_path / "r2" / ckpt.name, -1, strict=False, warn=warned.append)
    assert warned
    plusB = DL.apply_ckpt(ckpt, dB, tmp_path / "pB" / ckpt.name, strict=False, warn=warned.append)
    assert DL.compare(onlyB, plusB)[:2] == ([], [])
    assert DL.compare(ckpt, DL.apply_ckpt(onlyB, dB, tmp_path / "r3" / ckpt.name, -1, strict=False,
                                          warn=warned.append))[:2] == ([], [])
    assert DL.overlap(dA, dB) == 0
    # A's rescaled rows sit at the master bound, so a B that writes them rescales them again; that B cannot be
    # kept without A: refused, not clipped (last in, first out still works)
    pab2 = edit(cfg, pa, 1, 5, 0.01, big=False)
    AB2 = write(A, tmp_path / "AB2" / ckpt.name, pab2, [1])
    with pytest.raises(ValueError, match="leaves"):
        DL.apply_ckpt(AB2, dA, tmp_path / "r4" / ckpt.name, -1, strict=False, warn=warned.append)
    assert DL.compare(A, DL.apply_ckpt(AB2, DL.diff_ckpt(A, AB2), tmp_path / "r5" / ckpt.name, -1))[:2] == ([], [])


def test_out_of_range_refused(ckpt):
    a = DL.arrays(ckpt)
    P = np.array(a["0.C"])
    P[0, 0] = 32000
    E = P.copy()
    E[0, 0] = 32500
    d = DL.make({"0.C": P}, {"0.C": E})
    assert DL.apply({"0.C": P}, d)["0.C"][0, 0] == 32500
    with pytest.raises(ValueError, match="leaves"):           # twice: 33000 > 32512, not clipped
        DL.apply({"0.C": E}, d, strict=False, warn=lambda m: None)


def test_cli(ckpt, tmp_path):
    cfg, par = M.load(ckpt)
    ed = write(ckpt, tmp_path / "ed" / ckpt.name, edit(cfg, par, 0, 4, 0.02), [0])
    run = lambda *a: subprocess.run([sys.executable, "-m", "edit", *map(str, a)], cwd=ROOT,  # noqa: E731
                                    capture_output=True, text=True)
    r = run("diff", ckpt, ed, tmp_path / "d.npz")
    assert r.returncode == 0, r.stderr
    r = run("revert", ed, tmp_path / "d.npz", "--out", tmp_path / "back")
    assert r.returncode == 0, r.stderr
    assert run("compare", ckpt, tmp_path / "back" / ckpt.name).returncode == 0
    assert run("compare", ckpt, ed).returncode == 1
