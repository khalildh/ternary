"""tern/wcomp.py: trit matrices compiled to straight-line additions (docs/weight_compiler.md).
Every compiler must compute exactly W x: exhaustively on tiny matrices (every input in
{-1, 0, 1}^k, which determines W), and on random int8 vectors for larger ones."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tern import wcomp as wc
from tern.diagnostics import check_source

ROOT = Path(__file__).resolve().parent.parent
HAVE_CC = wc._cc() is not None
IMPLS = ["py", "c"] if HAVE_CC else ["py"]


def variants(W):
    yield wc.compile(W, "naive")
    yield wc.compile(W, "rsr")
    for b in (1, 2, 3):
        yield wc.compile(W, "rsr", b=b)
    for impl in IMPLS if W.size <= 1600 else ["c"] if HAVE_CC else []:
        yield wc.compile(W, "cse", impl=impl)
        yield wc.compile(W, "rsr+cse", impl=impl, b=2)
        yield wc.compile(W, "cse", impl=impl, min_count=3)


@pytest.mark.parametrize("m,k", [(1, 1), (3, 4), (5, 6), (8, 7), (4, 9)])
def test_exhaustive_tiny(m, k):
    for seed in range(6):
        for nz in (0.33, 0.67, 1.0):
            W = wc.random_trits(m, k, nz, seed)
            for p in variants(W):
                assert wc.verify_exhaustive(p, W), (p.method, seed, nz)


def test_edge_matrices():
    mats = [np.zeros((4, 5), np.int8), np.ones((6, 3), np.int8), -np.ones((1, 8), np.int8),
            np.array([[1, -1, 1, 0], [-1, 1, -1, 0], [1, -1, 1, 0], [0, 0, 0, 1]], np.int8),  # negated rows
            np.eye(5, dtype=np.int8), wc.random_trits(1, 9, 0.7, 3), wc.random_trits(9, 1, 0.7, 3)]
    for W in mats:
        for p in variants(W):
            assert wc.verify_exhaustive(p, W), (p.method, W)
    # repeated and negated rows share their whole sum
    p = wc.compile(mats[3], "cse")
    assert p.adds == 2 + 0  # t = x0 - x1, u = t + x2; rows are +-u, row 3 is x3


@pytest.mark.parametrize("seed", range(3))
def test_random_int8(seed):
    for shape in [(32, 40), (40, 32), (64, 64)]:
        for nz in (0.33, 0.67):
            W = wc.random_trits(*shape, nz, seed)
            naive = wc.compile(W, "naive").adds
            assert naive == int(np.maximum((W != 0).sum(1) - 1, 0).sum())
            for p in variants(W):
                assert wc.verify(p, W, 6, seed), p.method
                assert p.adds <= naive


def test_structured_and_savings():
    for kind in ("lowrank", "repeat", "blockrep"):
        W = wc.structured(kind, 48, 48)
        for p in variants(W):
            assert wc.verify(p, W), (kind, p.method)
    W = wc.random_trits(128, 128, 2 / 3, 0)
    naive, cse, rsr = (wc.compile(W, m).adds for m in ("naive", "cse", "rsr"))
    assert cse < 0.5 * naive and rsr < 0.6 * naive
    assert wc.counting_lower_bound(128, 128) < cse


@pytest.mark.skipif(not HAVE_CC, reason="no C compiler")
def test_c_matches_python_greedy():
    W = wc.random_trits(24, 24, 2 / 3, 4)
    a, b = wc.compile(W, "cse", impl="py").adds, wc.compile(W, "cse", impl="c").adds
    assert abs(a - b) <= 0.05 * a   # same greedy, different tie-breaking


@pytest.mark.skipif(not HAVE_CC, reason="no C compiler")
@pytest.mark.parametrize("batch", [1, 4])
def test_emitted_c_runs(batch):
    W = wc.random_trits(20, 31, 2 / 3, 2)
    for method in ("naive", "cse", "rsr+cse"):
        for strip in (None, 7, "auto"):
            r = wc.bench(wc.compile(W, method), W, batch, ("-O1",), budget=0.001, strip_cols=strip)
            assert r["agree"] is True, (method, strip, r)


def test_emitted_tern_runs(tmp_path):
    W = wc.random_trits(6, 9, 2 / 3, 5)
    x = np.random.default_rng(1).integers(-127, 128, 9)
    p = wc.compile(W, "cse")
    src = wc.emit_tern(p, "layer", W, x)
    assert not [d for d in check_source(src) if d.severity == "error"]
    f = tmp_path / "layer.tern"
    f.write_text(src)
    r = subprocess.run([sys.executable, "-m", "tern", str(f)], capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split()[-1] == "true"


def test_cli_npy_and_t5(tmp_path):
    from tern import storage

    W = wc.random_trits(12, 15, 2 / 3, 7)
    np.save(tmp_path / "w.npy", W)
    storage.save(tmp_path / "w.t5", {"layers.0.q": (W, None), "layers.0.k": (W.T.copy(), 0.5)})
    np.savez(tmp_path / "m.npz", **{"layers.0.q.codes": W, "layers.0.q.scale": np.int64(3)})
    assert set(wc.load_matrices(tmp_path / "w.t5")) == {"layers.0.q", "layers.0.k"}
    assert set(wc.load_matrices(tmp_path / "m.npz")) == {"layers.0.q.codes"}
    assert list(wc.load_matrices(tmp_path / "w.t5", "*.k")) == ["layers.0.k"]
    for path in ("w.npy", "w.t5", "m.npz"):
        r = subprocess.run([sys.executable, "-m", "tern.wcomp", "stats", str(tmp_path / path), "--json"],
                           capture_output=True, text=True, timeout=300, cwd=ROOT)
        assert r.returncode == 0, r.stderr
        assert '"ok": false' not in r.stdout and '"ok": true' in r.stdout
    out = tmp_path / "q.tern"
    r = subprocess.run([sys.executable, "-m", "tern.wcomp", "emit", str(tmp_path / "w.t5"), "--key", "*.q",
                        "-o", str(out)], capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert not [d for d in check_source(out.read_text()) if d.severity == "error"]
