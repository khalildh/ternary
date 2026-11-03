"""The block-sparse prefill (hybrid_int_gen sattn=W,N; spec tern/intref_sparse.py, docs/latent_sparse_attention.md
"Block-sparse prefill"): the selection's bounds, the reference decoder's sparse prefill, and the decoder's kernels
(sp_kst, sp_sel, ps_* over the block table) == the reference bit for bit: in the interpreter's simulation of the
kernels (races, barriers, the matrix units' exactness) and compiled on the GPU."""

import os
import subprocess

import numpy as np
import pytest

from tern import intref_hybrid_decode as HD
from tern import intref_sparse as SP
from tern import target
from tern.compiler import build
from ternary.paths import ROOT

from test_hybrid_decode import LONG, SMALL, make_ckpt
from test_hybrid_window import ckpt_with_window

PROG = ROOT / "examples" / "hybrid_int_gen.tern"


def test_select_within_slots():
    """Every query block's blocks fit the table (nslots), hold block 0 and the window, and are ascending."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        win, nsel = int(rng.integers(1, 400)), int(rng.integers(0, 6))
        p0, C = int(rng.integers(0, 3000)), int(rng.integers(8, 1025))
        a = 64 * int(rng.integers(0, -(-C // 64)))
        b = min(C, a + 64)
        nkb = (p0 + b - 1) // 64 + 1
        kmax = rng.integers(-50, 50, (nkb, 4))
        kmin = kmax - rng.integers(0, 20, (nkb, 4))
        blocks = SP.select(rng.integers(-9, 9, 4), kmax, kmin, p0, a, b, win, nsel)
        assert len(blocks) <= SP.nslots(win, nsel) and blocks == sorted(set(blocks)) and blocks[0] == 0
        first = max(0, p0 + a + 1 - win) // 64
        assert set(range(first, nkb)) <= set(blocks) and blocks[-1] == nkb - 1


def test_select_ties_and_bound():
    """The Quest bound (sum_d max(qs_d kmax_d, qs_d kmin_d)) picks the blocks; equal bounds go to the later block."""
    kmax = np.array([[0, 0], [5, 1], [9, 0], [5, 1], [0, 0], [0, 0]])
    kmin = np.array([[0, 0], [0, -1], [0, -3], [0, -1], [0, 0], [0, 0]])
    qs = np.array([1, -2])
    # positions 320..383 with a window of 64: blocks 4, 5 and block 0 always; candidates 1, 2, 3 bound 7, 15, 7
    assert SP.select(qs, kmax, kmin, 320, 0, 64, 64, 1) == [0, 2, 4, 5]
    assert SP.select(qs, kmax, kmin, 320, 0, 64, 64, 2) == [0, 2, 3, 4, 5]
    assert SP.select(qs, kmax, kmin, 320, 0, 64, 64, 0) == [0, 4, 5]


def test_reference_dense_when_everything_fits(tmp_path):
    """With a window past the context the sparse prefill reads every key: the dense prefill's logits."""
    ck = make_ckpt(tmp_path, [70] + SMALL[1:5] + [4] + SMALL[6:])
    cfg, par = HD.load_params(str(ck))
    toks = np.array(LONG[:200])[:, None]
    a = HD.Decoder(cfg, par, tmax=200, sparse=(256, 0)).prefill(toks, chunk=64)
    b = HD.Decoder(cfg, par, tmax=200).prefill(toks, chunk=64)
    c = HD.Decoder(cfg, par, tmax=200, sparse=(64, 0)).prefill(toks, chunk=64)
    assert np.array_equal(a, b) and not np.array_equal(b, c)


def run_gen(cmd, ck, toks, tmax, pfc, win, nsel, extra, pre):
    r = subprocess.run([*cmd, str(ck), "ids=" + ",".join(map(str, toks)), f"tmax={tmax}", f"prefill={pfc}",
                        f"sattn={win},{nsel}", f"dump={pre}", *extra], capture_output=True, text=True, timeout=1800,
                       cwd=ROOT, env=dict(os.environ, TERN_DEVICE="gpu"))
    assert r.returncode == 0, r.stderr[-3000:]
    assert f"dump {len(toks)} positions" in r.stdout, r.stdout
    return np.load(f"{pre}_last.npy")


def want(ck, toks, tmax, pfc, win, nsel, rows=1, ql=0, window=None):
    """The reference's sparse prefill, and whether it differs from the dense one (the selection dropped keys)."""
    cfg, par = HD.load_params(str(ck))
    T = np.array([[t] * rows for t in toks])
    kw = dict(rows=rows, tmax=tmax, qlevels=ql, window=window)
    s = HD.Decoder(cfg, par, sparse=(win, nsel), **kw).prefill(T, chunk=pfc)
    d = HD.Decoder(cfg, par, **kw).prefill(T, chunk=pfc)
    return s, not np.array_equal(s, d)


INTERP = ["uv", "run", "python", "-m", "tern", str(PROG)]


@pytest.mark.parametrize("kvq,n,pfc,win,nsel,extra", [(4, 300, 128, 64, 1, []), (1, 300, 64, 1, 0, ["qlevels=4"])],
                         ids=["kvq4", "kvq1-q4"])
def test_interpreter(tmp_path, kvq, n, pfc, win, nsel, extra):
    ck = make_ckpt(tmp_path, [70] + SMALL[1:5] + [kvq] + SMALL[6:])
    toks = LONG[:n]
    ql = 4 if "qlevels=4" in extra else 0
    s, sparse = want(ck, toks, n, pfc, win, nsel, ql=ql)
    assert sparse
    assert np.array_equal(run_gen(INTERP, ck, toks, n, pfc, win, nsel, extra, tmp_path / "d"), s)


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not target.METAL:
        pytest.skip("needs clang and Metal on Apple Silicon")
    out = tmp_path_factory.mktemp("bin") / "hybrid_int_gen"
    build(PROG.read_text(), str(out), str(PROG))
    return out


# compiled on the GPU: several key chunks (1100 positions), 3 rows, chunks not aligned to 64, quantized queries, one
# head per pass, the packed cache, ternary K / V
@pytest.mark.parametrize("kvq,pfc,win,nsel,extra", [(4, 256, 64, 2, ["rows=3"]), (1, 100, 70, 2, []),
                                                    (4, 1024, 128, 3, ["qlevels=4"]), (4, 512, 64, 1, ["fast_mb=1"]),
                                                    (4, 256, 64, 2, ["kvpack=1"])],
                         ids=["rows3", "kvq1-c100", "q4-c1024", "g1", "packed"])
def test_compiled(exe, tmp_path, kvq, pfc, win, nsel, extra):
    ck = make_ckpt(tmp_path, [70] + SMALL[1:5] + [kvq] + SMALL[6:])
    toks = LONG
    rows = 3 if "rows=3" in extra else 1
    s, sparse = want(ck, toks, 1100, pfc, win, nsel, rows=rows, ql=4 if "qlevels=4" in extra else 0)
    assert sparse
    assert np.array_equal(run_gen([str(exe)], ck, toks, 1100, pfc, win, nsel, extra, tmp_path / "d"), s)


def test_windows_interpreter(tmp_path):
    """Local heads (windows of 40 / 70 / 33 keys, 3 sinks) keep their windows; the global head reads its blocks."""
    ck, win = ckpt_with_window(tmp_path, [[40, 0], [70, 33]], 3)
    toks = LONG[:600]
    s, sparse = want(ck, toks, 600, 256, 64, 1, window=win)
    assert sparse
    assert np.array_equal(run_gen(INTERP, ck, toks, 600, 256, 64, 1, [], tmp_path / "d"), s)
