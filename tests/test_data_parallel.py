"""Data parallelism for the BitLinear training step (tern/rt_dp.c, tern/dp.py).

The headline property: N training steps with W = 1, 2, 3, 4, 5, 8 CPU workers, and with the
GPU as one more worker, leave the trits, accumulators and stats BIT-IDENTICAL after every
step, to each other and to the single-worker reference (tern/trainops.py:
matvec_t + trit_update_fused); dX too. Uneven shards, T < W, T = 1, int16 scales (multi-digit
paths on CPU and GPU), extreme activations / hyper-parameters, several column panels."""

import functools
import os
import platform
import shutil
import subprocess

import numpy as np
import pytest

from tern import trainops
from tern.compiler import build
from tern.interp import Interpreter
from tern.runtime import TernError

needs_arm64 = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)

SEED = 0x1234_5678_9ABC
CPU_WORKERS = (1, 2, 3, 4, 5, 8)
GPU_WORKERS = (1, 2, 4)


def run_exe(exe, **env):
    r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe)], capture_output=True, text=True,
                       env={**os.environ, **env}, timeout=200)
    return r


@functools.cache
def has_gpu(tmp):
    np.save(f"{tmp}/w.npy", np.ones((1, 1), np.int8))
    np.save(f"{tmp}/x.npy", np.ones(1, np.int64))
    build(f'print(matmul_gpu(load_trits("{tmp}/w.npy"), load_ints("{tmp}/x.npy")))', f"{tmp}/probe")
    r = run_exe(f"{tmp}/probe")
    return r.returncode == 0


def make_case(rng, out, n_in, T, steps, smax=1, xlo=-128, xhi=128, density=0.6):
    W = rng.integers(-1, 2, (out, n_in)).astype(np.int8)
    data = []
    for _ in range(steps):
        E = (rng.integers(-1, 2, (T, out)) * (rng.random((T, out)) < density)).astype(np.int8)
        s = rng.integers(-smax, smax + 1, T) if smax > 1 else np.ones(T, np.int64)
        X = rng.integers(xlo, xhi, (T, n_in)).astype(np.int64)
        data.append((E, s.astype(np.int64), X))
    return W, data


def reference(W, data, eta, gamma):
    """Single-worker reference after every step: (trits, acc, stats, dx)."""
    w = trainops.from_dense(W)
    st = trainops.TrainState(*W.shape, SEED)
    res = []
    for E, s, X in data:
        dx = np.asarray(trainops.matvec_t(w, trainops.out(E)).values)
        trainops.trit_update_fused(w, st, trainops.from_dense(E), trainops.out(s), trainops.out(X), eta, gamma)
        res.append((trainops.dense(w).copy(), st.acc.copy(), np.array([st.t, st.flips, st.rms_q, st.K, st.S]), dx))
    return res


CHURN = """fn churn(n, out) {
    let k = 0
    let acc = 0
    while k < n {
        let l = [k, k + 1]
        push(l, k)
        acc = acc + len(l)
        k = k + 1
    }
    send(out, acc)
}
let done = chan()
let task = spawn churn(300000, done)"""


def program(d, o, steps, eta, gamma, configs, churn=False):
    """churn: a concurrent task allocates all along (the collector runs while workers do)."""
    lines = [CHURN] if churn else []
    for k in range(steps):
        lines += [f'let E{k} = load_trits("{d}/e{k}.npy")', f'let s{k} = load_ints("{d}/s{k}.npy")',
                  f'let X{k} = load_ints("{d}/x{k}.npy")']
    for name, fn, w in configs:
        lines += [f'let W_{name} = load_trits("{d}/w.npy")', f"let S_{name} = train_state(W_{name}, {SEED})"]
        for k in range(steps):
            lines += [f"let dx_{name}_{k} = {fn}(W_{name}, S_{name}, E{k}, s{k}, X{k}, {eta}, {gamma}, {w})",
                      f'save_ints("{o}/{name}_{k}_w.npy", trits_ints(W_{name}))',
                      f'save_ints("{o}/{name}_{k}_a.npy", acc_ints(S_{name}))',
                      f'save_ints("{o}/{name}_{k}_s.npy", train_stats(S_{name}))',
                      f'save_ints("{o}/{name}_{k}_dx.npy", dx_{name}_{k})']
    if churn:
        lines.append("print(recv(done))")
    return "\n".join(lines)


def check_case(tmp_path, W, data, eta, gamma, gpu, churn=False, **env):
    d, o = tmp_path / "in", tmp_path / "out"
    d.mkdir(), o.mkdir()
    np.save(d / "w.npy", W)
    for k, (E, s, X) in enumerate(data):
        np.save(d / f"e{k}.npy", E), np.save(d / f"s{k}.npy", s), np.save(d / f"x{k}.npy", X.reshape(-1))
    configs = [(f"c{w}", "bitlinear_backward_dp", w) for w in CPU_WORKERS]
    if gpu:
        configs += [(f"g{w}", "bitlinear_backward_dp_gpu", w) for w in GPU_WORKERS]
    build(program(d, o, len(data), eta, gamma, configs, churn), tmp_path / "prog")
    r = run_exe(tmp_path / "prog", **env)
    assert r.returncode == 0, r.stderr
    ref = reference(W, data, eta, gamma)
    for name, _, _ in configs:
        for k, (tw, ta, ts, tdx) in enumerate(ref):
            got = [np.load(o / f"{name}_{k}_{x}.npy") for x in "wasx"[:3]] + [np.load(o / f"{name}_{k}_dx.npy")]
            assert np.array_equal(got[0].reshape(tw.shape), tw), (name, k, "trits")
            assert np.array_equal(got[1].reshape(ta.shape), ta), (name, k, "acc")
            assert np.array_equal(got[2], ts), (name, k, "stats", got[2], ts)
            assert np.array_equal(got[3], tdx), (name, k, "dx")
    return ref


CASES = {  # name: (out, in, T, steps, make_case kwargs, eta, gamma)
    "uneven": (70, 50, 37, 4, {}, 1 << 16, 6554),
    "t_lt_w": (64, 33, 3, 3, {}, 1 << 16, 6554),
    "one_token": (5, 7, 1, 3, {}, 1 << 17, 0),
    "int16_scales": (65, 31, 29, 3, {"smax": 255}, 1 << 15, 300),
    "extreme_x": (128, 12, 40, 3, {"xlo": -128, "xhi": -127, "density": 1.0}, (1 << 31) - 1, 65536),
    "zero_errors": (20, 9, 11, 2, {"density": 0.0}, 1 << 16, 6554),
    "zero_eta": (33, 18, 16, 2, {}, 0, 100),
}


@needs_arm64
@pytest.mark.parametrize("case", sorted(CASES))
def test_bit_identical_across_workers(case, tmp_path, tmp_path_factory):
    out, n_in, T, steps, kw, eta, gamma = CASES[case]
    W, data = make_case(np.random.default_rng(sum(map(ord, case))), out, n_in, T, steps, **kw)
    gpu = has_gpu(str(tmp_path_factory.mktemp("probe")))
    ref = check_case(tmp_path, W, data, eta, gamma, gpu)
    if case == "uneven":
        assert ref[-1][2][1] > 0  # some trits moved: the test exercises the update


@needs_arm64
def test_bit_identical_many_panels(tmp_path, tmp_path_factory):
    """Columns in several panels (TERN_DP_PANEL_MB=1), so step 1 recomputes the gradient."""
    W, data = make_case(np.random.default_rng(7), 200, 700, 64, 3)
    gpu = has_gpu(str(tmp_path_factory.mktemp("probe")))
    ref = check_case(tmp_path, W, data, 1 << 16, 6554, gpu, TERN_DP_PANEL_MB="1")
    assert ref[-1][2][1] > 0


@needs_arm64
@pytest.mark.parametrize("stress", ["0", "1"])
def test_bit_identical_with_concurrent_task(stress, tmp_path, tmp_path_factory):
    """Another task allocates (and collects, TERN_GC_STRESS) while the workers run."""
    W, data = make_case(np.random.default_rng(11), 96, 80, 45, 3)
    gpu = has_gpu(str(tmp_path_factory.mktemp("probe")))
    check_case(tmp_path, W, data, 1 << 16, 6554, gpu, churn=True, TERN_GC_STRESS=stress)


def interp(src):
    out = []
    Interpreter(out=out.append).run(src)
    return out


def test_interpreter_reference_and_ints_trits():
    lines = [
        "let W = ints_trits(ints_zeros(6), 3)",
        "let tw = trits_ints(W)",
        "print(tw[0], tw[5])",
        "let v = ints_zeros(6)",
        "v[0] = 1",
        "v[4] = -1",
        "let E = ints_trits(v, 2)",
        "let te = trits_ints(E)",
        "print(te[0], te[1], te[4])",
        "let S = train_state(W, 5)",
        "let X = ints_zeros(9)",
        "X[1] = 100",
        "let s = ints_zeros(3)",
        "s[0] = 1", "s[1] = 1", "s[2] = 1",
        "let dx = bitlinear_backward_dp(W, S, E, s, X, 65536, 0, 4)",
        "print(dx[1], train_stats(S)[0])",
    ]
    assert interp("\n".join(lines))[:2] == ["0 0", "1 0 -1"]
    with pytest.raises(TernError, match="workers must be in"):
        interp("\n".join(lines[:-1] + ["bitlinear_backward_dp(W, S, E, s, X, 65536, 0, 0)"]))
    with pytest.raises(TernError, match="not -1, 0 or 1"):
        interp("let v = ints_zeros(2)\nv[0] = 2\nlet W = ints_trits(v, 2)")


@needs_arm64
def test_compiled_matches_interpreter_and_errors(tmp_path):
    src = "\n".join([
        "let v = ints_zeros(12)", "v[0] = 1", "v[5] = -1", "v[7] = 1",
        "let W = ints_trits(v, 4)", "let S = train_state(W, 99)",
        "let e = ints_zeros(6)", "e[0] = 1", "e[4] = -1", "let E = ints_trits(e, 3)",
        "let X = ints_zeros(8)", "X[0] = 5", "X[3] = -7", "X[6] = 9",
        "let s = ints_zeros(2)", "s[0] = 1", "s[1] = -2",
        "let dx = bitlinear_backward_dp(W, S, E, s, X, 200000, 10, 3)",
        "print(dx[0], dx[1], dx[2], dx[3], dx[4], dx[5], dx[6], dx[7])",
        "let st = train_stats(S)", "print(st[0], st[1], st[2], st[3], st[4])",
        "let t = trits_ints(W)", "print(t[0], t[5], t[7], t[11])",
    ])
    build(src, tmp_path / "prog")
    r = run_exe(tmp_path / "prog")
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == interp(src)
    for bad, msg in [("bitlinear_backward_dp(W, S, E, s, X, 1, 1, 0)", "workers must be in"),
                     ("bitlinear_backward_dp(W, S, E, s, X, -1, 1, 2)", "eta must be in"),
                     ("bitlinear_backward_dp(W, S, W, s, X, 1, 1, 2)", "errors have"),
                     ("ints_trits(X, 3)", "not a multiple")]:
        build(src + f"\nlet z = {bad}", tmp_path / "bad")
        r = run_exe(tmp_path / "bad")
        assert r.returncode != 0 and msg in r.stderr, r.stderr
        with pytest.raises(TernError, match=msg):
            interp(src + f"\nlet z = {bad}")


@needs_arm64
def test_demo_checksums_identical(tmp_path):
    """examples/dp_train_layers.tern: the loss goes down and every worker count (and the GPU
    worker) ends with the same trits."""
    from pathlib import Path
    src = (Path(__file__).parent.parent / "examples" / "dp_train_layers.tern").read_text()
    build(src, tmp_path / "demo")
    r = run_exe(tmp_path / "demo")
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[-1] == "identical checksums for every worker count: true"
    losses = [int(ln.split()[-1]) for ln in lines if ln.startswith("  steps")]
    assert losses[-1] < losses[0] * 0.8
