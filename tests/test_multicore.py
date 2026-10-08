"""Multicore kernels (rt_kernel_par in tern/rt.c): every kernel gives bit-identical results for
any TERN_THREADS. Each program runs with TERN_THREADS=1 (the single-threaded path) and with
2, 3, 4, 8 threads and TERN_PAR_MIN=0 (parallelize even tiny calls); every output (results,
trits, accumulators, update statistics, flip counts) must be byte-identical, and the
single-threaded run must match numpy."""

import os
import platform
import shutil
import subprocess

import numpy as np
import pytest

from tern import intref as R
from tern.compiler import build

pytestmark = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)

THREADS = [2, 3, 4, 8]
ETA, GAMMA = 1 << 16, 6554


def run(exe, threads, par_min=None):
    env = dict(os.environ, TERN_THREADS=str(threads))
    env.pop("TERN_PAR_MIN", None)
    if par_min is not None:
        env["TERN_PAR_MIN"] = str(par_min)
    r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe)], capture_output=True, text=True,
                       timeout=200, env=env)
    assert r.returncode == 0, r.stderr
    return r.stdout


def outputs(d):
    return {p.name: p.read_bytes() for p in sorted(d.glob("*.npy"))}


def check_threads(src, tmp_path):
    """Build src (writing into {o}), run it single-threaded and multi-threaded; return the
    single-threaded output directory after asserting all runs agree byte for byte."""
    o = tmp_path / "o"
    o.mkdir()
    exe = tmp_path / "prog"
    build(src.replace("{o}", str(o)), exe)
    out1 = run(exe, 1)
    ref = outputs(o)
    assert ref
    for t in THREADS:
        for f in o.glob("*.npy"):
            f.unlink()
        assert run(exe, t, par_min=0) == out1, t
        got = outputs(o)
        assert got.keys() == ref.keys()
        for name in ref:
            assert got[name] == ref[name], (t, name)
    # the default threshold (some calls parallel, some not) agrees too
    for f in o.glob("*.npy"):
        f.unlink()
    assert run(exe, 4) == out1
    assert outputs(o) == ref
    for f in o.glob("*.npy"):
        f.unlink()
    run(exe, 1)
    return o, out1


# rows (out), cols (in), T: awkward sizes (partial row blocks, column groups split across
# 3-column bytes, T both below and above 4 x threads so both matvec_batch splits are used)
TRAIN_CASES = [(1, 1, 1), (5, 7, 2), (65, 13, 17), (130, 50, 40), (200, 37, 9), (64, 3, 3), (129, 769, 5)]


@pytest.mark.parametrize("rows, cols, T", TRAIN_CASES)
def test_train_kernels(rows, cols, T, tmp_path):
    rng = np.random.default_rng(rows * 7919 + cols * 31 + T)
    d = tmp_path
    w = rng.integers(-1, 2, (rows, cols)).astype(np.int8)
    x = rng.integers(-128, 128, (T, cols)).astype(np.int8)
    x[0, 0] = -128
    e = rng.integers(-1, 2, (T, rows)).astype(np.int8)
    ei = rng.choice(np.array([-128, 127, 5, -3, 0], np.int8), (T, rows))
    s = np.ones(T, np.int64)
    s16 = rng.integers(-255, 256, T).astype(np.int64)
    x1 = x[:1].copy()
    for k, v in dict(w=w, x=x, e=e, ei=ei, s=s, s16=s16, xv=x1).items():
        np.save(d / f"{k}.npy", v)
    steps = 3
    lines = [f'let W = load_trits("{d}/w.npy")', f'let X = load_ints("{d}/x.npy")',
             f'let E = load_trits("{d}/e.npy")', f'let s = load_ints("{d}/s.npy")',
             f'let s16 = load_ints("{d}/s16.npy")', f'let Ei = load_ints("{d}/ei.npy")',
             'save_ints("{o}/mv.npy", matvec(W, load_ints("' + f'{d}/xv.npy' + '")))',
             'save_ints("{o}/fwd.npy", matvec_batch(W, X))',
             'save_ints("{o}/mm.npy", matmul_cpu(W, X))',
             'save_ints("{o}/dx.npy", matvec_t(W, Ei))',
             'save_ints("{o}/dxc.npy", matvec_batch(transpose_trits(W), Ei))',
             'save_ints("{o}/dw.npy", outer_acc(E, s, X))',
             'save_ints("{o}/dw16.npy", outer_acc(E, s16, X))',
             f'save_ints("{{o}}/dw8.npy", outer_acc8(Ei, X, {rows}))',
             f'let W1 = load_trits("{d}/w.npy")', 'let S1 = train_state(W1, 987654321987)',
             f'let W2 = load_trits("{d}/w.npy")', 'let S2 = train_state(W2, 987654321987)']
    for k in range(steps):
        Tk = int(rng.integers(1, T + 1))
        np.save(d / f"e{k}.npy", rng.integers(-1, 2, (Tk, rows)).astype(np.int8))
        np.save(d / f"s{k}.npy", rng.integers(-200, 201, Tk).astype(np.int64) if k == 1 else np.ones(Tk, np.int64))
        np.save(d / f"x{k}.npy", rng.integers(-128, 128, (Tk, cols)).astype(np.int8))
        lines += [f'let E{k} = load_trits("{d}/e{k}.npy")', f'let s{k} = load_ints("{d}/s{k}.npy")',
                  f'let X{k} = load_ints("{d}/x{k}.npy")',
                  f'print(trit_update(W1, S1, outer_acc(E{k}, s{k}, X{k}), {ETA}, {GAMMA}))',
                  f'print(trit_update_fused(W2, S2, E{k}, s{k}, X{k}, {ETA}, {GAMMA}))']
        for i in "12":
            lines += [f'save_ints("{{o}}/w{i}_{k}.npy", trits_ints(W{i}))',
                      f'save_ints("{{o}}/a{i}_{k}.npy", acc_ints(S{i}))',
                      f'save_ints("{{o}}/st{i}_{k}.npy", train_stats(S{i}))']
    o, out = check_threads("\n".join(lines) + "\n", tmp_path)
    ld = lambda n: np.load(o / f"{n}.npy").tolist()
    w64, x64, ei64 = w.astype(np.int64), x.astype(np.int64), ei.astype(np.int64)
    assert ld("mv") == (w64 @ x64[0]).tolist()
    assert ld("fwd") == ld("mm") == (x64 @ w64.T).reshape(-1).tolist()
    assert ld("dx") == ld("dxc") == (ei64 @ w64).reshape(-1).tolist()
    assert ld("dw") == (e.T.astype(np.int64) @ x64).reshape(-1).tolist()
    assert ld("dw16") == (e.T.astype(np.int64) @ (s16[:, None] * x64)).reshape(-1).tolist()
    assert ld("dw8") == (ei64.T @ x64).reshape(-1).tolist()
    for k in range(steps):  # fused == unfused (independently checked in test_train_kernels.py)
        assert ld(f"w1_{k}") == ld(f"w2_{k}") and ld(f"a1_{k}") == ld(f"a2_{k}") and ld(f"st1_{k}") == ld(f"st2_{k}")
    flips = out.split()
    assert flips[0::2] == flips[1::2]


def test_large_update_and_matvec(tmp_path):
    """Shapes big enough that the default threshold parallelizes (768 x 768 class)."""
    rng = np.random.default_rng(5)
    rows, cols, T = 770, 767, 33
    d = tmp_path
    np.save(d / "w.npy", rng.integers(-1, 2, (rows, cols)).astype(np.int8))
    np.save(d / "x.npy", rng.integers(-128, 128, (T, cols)).astype(np.int8))
    np.save(d / "xv.npy", rng.integers(-128, 128, cols).astype(np.int8))
    np.save(d / "e.npy", rng.integers(-1, 2, (T, rows)).astype(np.int8))
    np.save(d / "ei.npy", rng.integers(-128, 128, (T, rows)).astype(np.int8))
    np.save(d / "s.npy", np.ones(T, np.int64))
    src = f"""
let W = load_trits("{d}/w.npy")
let X = load_ints("{d}/x.npy")
let E = load_trits("{d}/e.npy")
let s = load_ints("{d}/s.npy")
save_ints("{{o}}/mv.npy", matvec(W, load_ints("{d}/xv.npy")))
save_ints("{{o}}/fwd.npy", matvec_batch(W, X))
save_ints("{{o}}/dx.npy", matvec_t(W, load_ints("{d}/ei.npy")))
let S = train_state(W, 42)
let k = 0
while k < 3 {{
    print(trit_update_fused(W, S, E, s, X, {ETA}, {GAMMA}))
    k = k + 1
}}
save_ints("{{o}}/w.npy", trits_ints(W))
save_ints("{{o}}/a.npy", acc_ints(S))
save_ints("{{o}}/st.npy", train_stats(S))
"""
    check_threads(src, tmp_path)


def test_integer_forward_ops(tmp_path):
    """iattend over many keys (heads in parallel) and the int8 head over many rows."""
    import sys
    sys.path.insert(0, str(os.path.dirname(__file__)))
    from test_int_forward import random_float_model

    rng = np.random.default_rng(11)
    d = tmp_path
    np.savez(d / "m.npz", **R.quantize_model(random_float_model(3, vocab=3001, dim=96, heads=6, ffn=8, layers=1)))
    np.save(d / "q.npy", rng.integers(-32768, 32768, 96).astype(np.int64))
    np.save(d / "g.npy", rng.integers(0, 2**17, 96).astype(np.int64))
    n_keys = 300
    lines = [f'let M = load_imodel("{d}/m.npz")', f'let q = load_ints("{d}/q.npy")',
             f'let g = load_ints("{d}/g.npy")', 'let K = []', 'let V = []']
    for t in range(n_keys):
        np.save(d / f"k{t}.npy", rng.integers(-32768, 32768, 96).astype(np.int64))
        lines += [f'push(K, load_ints("{d}/k{t}.npy"))', f'push(V, irope(load_ints("{d}/k{t}.npy"), {t}, 6, M.rope))']
    lines += ['save_ints("{o}/att.npy", iattend(q, K, V, 6))',
              'save_ints("{o}/att1.npy", iattend(q, [K[0]], [V[0]], 6))',
              'save_ints("{o}/head.npy", ihead(M, inorm(q, g)))']
    o, _ = check_threads("\n".join(lines) + "\n", tmp_path)
    M = R.IntModel(dict(np.load(d / "m.npz")))
    qn, a = R.inorm(np.load(d / "q.npy"), np.load(d / "g.npy"))
    assert np.array_equal(np.load(o / "head.npy"), R.ihead(M.E8, M.Escale, qn, a, exact=True))
