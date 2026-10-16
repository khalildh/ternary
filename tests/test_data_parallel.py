"""Data parallelism for the BitLinear training step (tern/rt_dp.c, tern/dp.py) with the tern trit update.

The headline property: N training steps (bitlinear_grad_dp: dX and the gradient G from W = 1, 2, 3, 4, 5, 8
CPU workers, and with the GPU as one more worker, reduced exactly; then examples/trit_update.tern's update on
the same ptrit weights) leave the trits, accumulators and stats BIT-IDENTICAL after every step, to each other
and to the single-worker reference (dX = E W with the weights before the update, G = E^T (s X), then
tern/intref_update.py's step: the spec); dX and G too. Uneven shards, T < W, T = 1, int16 scales (multi-digit
paths on CPU and GPU), extreme activations / hyper-parameters, several column panels."""

import functools
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tern import target
from tern import intref_update as IU
from tern.compiler import build
from tern.interp import Interpreter
from tern.runtime import TernError

needs_arm64 = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
SEED = 0x1234_5678_9ABC
CPU_WORKERS = (1, 2, 3, 4, 5, 8)
GPU_WORKERS = (1, 2, 4)


@pytest.fixture(autouse=True)
def _tern_path(monkeypatch):
    monkeypatch.setenv("TERN_PATH", str(EXAMPLES))  # import trit_update


def run_exe(exe, **env):
    t = 120 * target.TIME_SCALE
    r = subprocess.run(["perl", "-e", f"alarm {t}; exec @ARGV", str(exe)], capture_output=True, text=True,
                       env={**os.environ, **env}, timeout=t + 80)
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
        X = rng.integers(xlo, xhi, (T, n_in)).astype(np.int8)
        data.append((E, s.astype(np.int64), X))
    return W, data


def reference(W, data, eta, gamma):
    """Single-worker reference after every step: (trits, acc, stats, dx, G)."""
    W = W.copy()
    st = IU.TrainState(*W.shape, SEED)
    res = []
    for E, s, X in data:
        dx = E.astype(np.int64) @ W.astype(np.int64)
        G = IU.outer_grad(E, s, X)
        IU.apply_update(W, st, G, eta, gamma)
        res.append((W.copy(), st.acc.copy(), np.array(st.stats()), dx, G))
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
    lines = ["import trit_update as U"] + ([CHURN] if churn else [])
    for k in range(steps):
        lines += [f'let E{k} = load_tensor("{d}/e{k}.npy", "trit", 2)', f'let s{k} = load_tensor("{d}/s{k}.npy", "int64", 1)',
                  f'let X{k} = load_tensor("{d}/x{k}.npy", "int8", 2)']
    for name, fn, w in configs:
        lines += [f'let W_{name} = load_tensor("{d}/w.npy", "ptrit", 2)', f"let S_{name} = U.state(W_{name}, {SEED})"]
        for k in range(steps):
            lines += [f"let r_{name}_{k} = {fn}(W_{name}, E{k}, s{k}, X{k}, {w})",
                      f"let f_{name}_{k} = U.update(W_{name}, S_{name}, r_{name}_{k}.g, {eta}, {gamma})",
                      f'save_ints("{o}/{name}_{k}_w.npy", to_ints(cast(W_{name}, "int8")))',
                      f'save_ints("{o}/{name}_{k}_a.npy", U.acc_ints(S_{name}))',
                      f'save_ints("{o}/{name}_{k}_s.npy", U.stats(S_{name}))',
                      f'save_ints("{o}/{name}_{k}_dx.npy", to_ints(r_{name}_{k}.dx))',
                      f'save_ints("{o}/{name}_{k}_g.npy", to_ints(r_{name}_{k}.g))']
    if churn:
        lines.append("print(recv(done))")
    return "\n".join(lines)


def check_case(tmp_path, W, data, eta, gamma, gpu, churn=False, **env):
    d, o = tmp_path / "in", tmp_path / "out"
    d.mkdir(), o.mkdir()
    np.save(d / "w.npy", W)
    for k, (E, s, X) in enumerate(data):
        np.save(d / f"e{k}.npy", E), np.save(d / f"s{k}.npy", s), np.save(d / f"x{k}.npy", X)
    configs = [(f"c{w}", "bitlinear_grad_dp", w) for w in CPU_WORKERS]
    if gpu:
        configs += [(f"g{w}", "bitlinear_grad_dp_gpu", w) for w in GPU_WORKERS]
    build(program(d, o, len(data), eta, gamma, configs, churn), tmp_path / "prog")
    r = run_exe(tmp_path / "prog", **env)
    assert r.returncode == 0, r.stderr
    ref = reference(W, data, eta, gamma)
    for name, _, _ in configs:
        for k, want in enumerate(ref):
            for x, tw in zip(("w", "a", "s", "dx", "g"), want):
                got = np.load(o / f"{name}_{k}_{x}.npy")
                assert np.array_equal(got.reshape(tw.shape), tw), (name, k, x)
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
    """Columns in several panels (TERN_DP_PANEL_MB=1)."""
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


SMALL = """import trit_update as U
let W = cast(tensor([[1, 0, -1, 0], [0, -1, 0, 1], [1, 1, 0, 0]], "int8"), "ptrit")
let st = U.state(W, 99)
let E = cast(tensor([[1, 0, 0], [0, -1, 0]], "int8"), "trit")
let X = tensor([[5, 0, 0, 0], [0, 0, -7, 9]], "int8")
let s = tensor([1, -2], "int64")
let r = bitlinear_grad_dp(W, E, s, X, 3)
print(r.dx)
print(r.g)
let f = U.update(W, st, r.g, 200000, 10)
print(f, U.stats(st), cast(W, "int8"))
let q = bitlinear_grad_dp_gpu(W, E, s, X, 2)
print(q.dx == E @ W, q.g == transpose(E) @ (cast(X, "int64") * reshape(s, [2, 1])))
"""


def test_interpreter_reference_and_ints_trits():
    out = interp(SMALL)
    assert out[0] == "<tensor int64 [2, 4]: [[1, 0, -1, 0], [0, 1, 0, -1]]>"
    assert out[1] == "<tensor int64 [3, 4]: [[5, 0, 0, 0], [0, 0, -14, 18], [0, 0, 0, 0]]>"
    assert out[3] == "true true"
    lines = ["let W = ints_trits(ints_zeros(6), 3)", "let tw = trits_ints(W)", "print(tw[0], tw[5])",
             "let v = ints_zeros(6)", "v[0] = 1", "v[4] = -1", "let E = ints_trits(v, 2)", "let te = trits_ints(E)",
             "print(te[0], te[1], te[4])"]
    assert interp("\n".join(lines)) == ["0 0", "1 0 -1"]
    with pytest.raises(TernError, match="not -1, 0 or 1"):
        interp("let v = ints_zeros(2)\nv[0] = 2\nlet W = ints_trits(v, 2)")


ERRORS = [("bitlinear_grad_dp(W, E, s, X, 0)", "workers must be in"),
          ("bitlinear_grad_dp(W, E, s, X, 257)", "workers must be in"),
          ("bitlinear_grad_dp(W, transpose(E), s, X, 2)", "errors have"),
          ("bitlinear_grad_dp(W, E[0..0], s[0..0], X[0..0], 2)", "no tokens"),
          ("bitlinear_grad_dp(W, E, tensor([1], \"int64\"), X, 2)", "1 scales for 2 tokens"),
          ("bitlinear_grad_dp(W, E, s, transpose(X), 2)", "activations of shape [4, 2], expected [2, 4]"),
          ("bitlinear_grad_dp(W, E, tensor([40000, 1], \"int64\"), X, 2)", "scale too large"),
          ("bitlinear_grad_dp(W, E, tensor([300, 1], \"int64\"), tensor([[127, 0, 0, 0], [0, 0, 0, 0]], \"int8\"), 2)",
           "s * x does not fit int16"),
          ("bitlinear_grad_dp(W[0..2], E, s, X, 2)", "the weights must be a whole ptrit matrix"),
          ("bitlinear_grad_dp_gpu(transpose(transpose(W)), E, s, X, 0)", "bitlinear_grad_dp_gpu: workers must be in"),
          ("ints_trits(ints_zeros(5), 3)", "not a multiple")]


@needs_arm64
@pytest.mark.skipif(not target.METAL, reason="runs bitlinear_grad_dp_gpu (needs Metal)")
def test_compiled_matches_interpreter_and_errors(tmp_path):
    build(SMALL, tmp_path / "prog")
    r = run_exe(tmp_path / "prog")
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == interp(SMALL)
    for bad, msg in ERRORS:
        build(SMALL + f"\nlet z = {bad}", tmp_path / "bad")
        r = run_exe(tmp_path / "bad")
        assert r.returncode != 0 and msg in r.stderr, (bad, r.stderr)
        with pytest.raises(TernError, match=msg.replace("[", r"\[").replace("*", r"\*")):
            interp(SMALL + f"\nlet z = {bad}")


def test_gradient_overflow_check():
    big = ('let W = zeros("ptrit", [1, 1])\nlet E = cast(zeros("int8", [70000, 1]) + 1, "trit")\n'
           'let X = zeros("int8", [70000, 1]) + 127\nlet s = zeros("int64", [70000]) + 256\n'
           "let r = bitlinear_grad_dp(W, E, s, X, 1)")
    with pytest.raises(TernError, match="gradient may overflow int32"):
        interp(big)


@needs_arm64
@pytest.mark.skipif(not target.METAL, reason="runs bitlinear_grad_dp_gpu (needs Metal)")
def test_demo_checksums_identical(tmp_path):
    """examples/dp_train_layers.tern: the loss goes down and every worker count (and the GPU
    worker) ends with the same trits."""
    path = EXAMPLES / "dp_train_layers.tern"
    build(path.read_text(), tmp_path / "demo", str(path))
    r = run_exe(tmp_path / "demo")
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[-1] == "identical checksums for every worker count: true"
    # the checksum of the C update this step replaced (and of intref_update: the same trits)
    assert all(" checksum 367983293 " in ln for ln in lines if ln.startswith("workers"))
    losses = [int(ln.split()[-1]) for ln in lines if ln.startswith("  steps")]
    assert losses[-1] < losses[0] * 0.8
