"""GPU (Metal) ternary matmul: bit-exact against the CPU NEON kernel, lazy initialization."""

import functools
import os
import platform
import shutil
import subprocess

import numpy as np
import pytest

from tern.compiler import build
from tern.interp import Interpreter
from tern.runtime import TernError

pytestmark = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)

NCONFIGS = 9  # kernel instances in tern/rt_metal.m (CONFIGS)


def run(exe, **env):
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(exe)], capture_output=True, text=True,
                       env={**os.environ, "TERN_METAL_LOG": "1", **env})
    return r


@functools.cache
def has_gpu(tmp):
    np.save(f"{tmp}/w.npy", np.ones((1, 1), np.int8))
    np.save(f"{tmp}/x.npy", np.ones(1, np.int64))
    build(f'print(matmul_gpu(load_trits("{tmp}/w.npy"), load_ints("{tmp}/x.npy")))', f"{tmp}/probe")
    r = run(f"{tmp}/probe")
    if "no Metal GPU" in r.stderr:
        return False
    assert r.returncode == 0, r.stderr
    return True


@pytest.fixture
def gpu(tmp_path_factory):
    if not has_gpu(str(tmp_path_factory.mktemp("probe"))):
        pytest.skip("no Metal device")


def products(cases, tmp_path, configs=(None,), **env):
    """Run every (w, x, e) case through matmul_{cpu,gpu} and matmul_t_{cpu,gpu} in one program;
    check all four against numpy, under each kernel config."""
    lines = []
    for i, (w, x, e) in enumerate(cases):
        np.save(tmp_path / f"w{i}.npy", w)
        np.save(tmp_path / f"x{i}.npy", x.reshape(-1).astype(np.int64))
        np.save(tmp_path / f"e{i}.npy", e.reshape(-1).astype(np.int64))
        lines.append(f'let w{i} = load_trits("{tmp_path}/w{i}.npy")')
        lines.append(f'let x{i} = load_ints("{tmp_path}/x{i}.npy")')
        lines.append(f'let e{i} = load_ints("{tmp_path}/e{i}.npy")')
        for f, a in [("matmul_cpu", "x"), ("matmul_gpu", "x"), ("matmul_t_cpu", "e"), ("matmul_t_gpu", "e")]:
            lines.append(f'save_ints("{tmp_path}/{f}{i}.npy", {f}(w{i}, {a}{i}))')
    build("\n".join(lines), tmp_path / "prog")
    for c in configs:
        r = run(tmp_path / "prog", **env, **({"TERN_METAL_CONFIG": str(c)} if c is not None else {}))
        assert r.returncode == 0, r.stderr
        for i, (w, x, e) in enumerate(cases):
            w64 = w.astype(np.int64)
            fwd = (x.astype(np.int64) @ w64.T).reshape(-1)
            bwd = (e.astype(np.int64) @ w64).reshape(-1)
            for f, want in [("matmul_cpu", fwd), ("matmul_gpu", fwd), ("matmul_t_cpu", bwd), ("matmul_t_gpu", bwd)]:
                got = np.load(tmp_path / f"{f}{i}.npy")
                assert np.array_equal(got, want), (f, w.shape, x.shape, c)


def case(rng, rows, cols, T):
    return (rng.integers(-1, 2, (rows, cols)).astype(np.int8), rng.integers(-128, 128, (T, cols)),
            rng.integers(-128, 128, (T, rows)))


# rows around the 64-row block, cols around 3-column groups / 12-column steps / 8-group
# table chunks, T around the per-thread and per-threadgroup token tiles
AWKWARD = [(1, 1, 1), (63, 2, 3), (64, 3, 16), (65, 4, 17), (130, 49, 5), (2, 13, 33), (129, 25, 2),
           (17, 100, 31), (200, 777, 37), (64, 96, 64), (65, 97, 65), (3, 2048, 9)]


def test_awkward_shapes_every_kernel(gpu, tmp_path):
    rng = np.random.default_rng(7)
    products([case(rng, *s) for s in AWKWARD], tmp_path, configs=range(NCONFIGS))


@pytest.mark.parametrize("rows, cols, T", [(768, 768, 1), (2048, 768, 16), (768, 2048, 512)])
def test_model_shapes(gpu, rows, cols, T, tmp_path):
    products([case(np.random.default_rng(rows + cols + T), rows, cols, T)], tmp_path)


def test_extremes(gpu, tmp_path):
    cases = []
    for v in (-128, 127):
        for t in (-1, 1):
            # constant rows and activations: the largest sums of either sign; long rows
            w = np.full((5, 3001), t, np.int8)
            w[1, ::2] = -t
            w[2] = 0
            w[3, ::3] = 0
            cases.append((w, np.full((3, 3001), v), np.full((3, 5), v)))
    rng = np.random.default_rng(3)
    w = rng.integers(-1, 2, (70, 70)).astype(np.int8)
    cases.append((w, rng.choice([-128, 127, -1, 0, 1], (20, 70)), rng.choice([-128, 127], (20, 70))))
    products(cases, tmp_path, configs=range(NCONFIGS))


def test_errors_match_interpreter(gpu, tmp_path):
    np.save(tmp_path / "w.npy", np.ones((2, 3), np.int8))
    np.save(tmp_path / "x.npy", np.ones(7, np.int64))
    np.save(tmp_path / "big.npy", np.array([1, 2, 3, 4, 200, 6], np.int64))
    np.save(tmp_path / "neg.npy", np.array([1, -129, 3, 4], np.int64))
    for call, x in [("matmul_gpu", "x"), ("matmul_cpu", "x"), ("matmul_gpu", "big"), ("matmul_cpu", "big"),
                    ("matmul_t_gpu", "neg"), ("matmul_t_cpu", "neg"), ("matmul_t_gpu", "x")]:
        src = f'print(1)\nprint({call}(load_trits("{tmp_path}/w.npy"), load_ints("{tmp_path}/{x}.npy")))'
        build(src, tmp_path / "prog")
        r = run(tmp_path / "prog")
        with pytest.raises(TernError) as e:
            Interpreter(out=lambda s: None).run(src)
        assert r.returncode == 1 and r.stdout == "1\n"
        assert r.stderr.strip().endswith(str(e.value).split(": ", 1)[-1]), (call, x, r.stderr, str(e.value))


def test_interpreter_agrees(tmp_path):
    rng = np.random.default_rng(5)
    w, x, e = case(rng, 9, 14, 4)
    np.save(tmp_path / "w.npy", w)
    np.save(tmp_path / "x.npy", x.reshape(-1))
    np.save(tmp_path / "e.npy", e.reshape(-1))
    out = []
    Interpreter(out=out.append).run(f"""
let w = load_trits("{tmp_path}/w.npy")
save_ints("{tmp_path}/y.npy", matmul_cpu(w, load_ints("{tmp_path}/x.npy")))
save_ints("{tmp_path}/t.npy", matmul_t(w, load_ints("{tmp_path}/e.npy")))
""")
    assert np.array_equal(np.load(tmp_path / "y.npy"), (x @ w.T.astype(np.int64)).reshape(-1))
    assert np.array_equal(np.load(tmp_path / "t.npy"), (e @ w.astype(np.int64)).reshape(-1))


def lazy_program(tmp_path, body):
    rng = np.random.default_rng(1)
    w, x, e = case(rng, 70, 50, 2)
    np.save(tmp_path / "w.npy", w)
    np.save(tmp_path / "x.npy", x.reshape(-1))
    np.save(tmp_path / "x1.npy", x[0])
    build(f"""
let w = load_trits("{tmp_path}/w.npy")
let x = load_ints("{tmp_path}/x.npy")
let x1 = load_ints("{tmp_path}/x1.npy")
{body}
""", tmp_path / "prog")
    return (x @ w.T.astype(np.int64)).reshape(-1), x[0] @ w.T.astype(np.int64)


def test_cpu_only_program_never_starts_metal(tmp_path):
    want, want1 = lazy_program(tmp_path, f"""
save_ints("{tmp_path}/a.npy", matmul(w, x))
save_ints("{tmp_path}/b.npy", matmul_cpu(w, x))
save_ints("{tmp_path}/c.npy", matvec(w, x1))
print(len(matmul_t(w, load_ints("{tmp_path}/e.npy"))) > 0)
""")
    np.save(tmp_path / "e.npy", np.zeros(140, np.int64))  # matmul_t takes T x rows
    for env in ({}, {"TERN_DEVICE": "cpu"}, {"TERN_DEVICE": "auto"}):  # auto: too small for the GPU
        r = run(tmp_path / "prog", **env)
        assert r.returncode == 0 and r.stdout == "true\n", r.stderr
        assert "metal" not in r.stderr, env
        assert np.array_equal(np.load(tmp_path / "a.npy"), want)
        assert np.array_equal(np.load(tmp_path / "c.npy"), want1)


def test_tern_device_gpu_routes_matmul_and_matvec(gpu, tmp_path):
    want, want1 = lazy_program(tmp_path, f"""
save_ints("{tmp_path}/a.npy", matmul(w, x))
save_ints("{tmp_path}/c.npy", matvec(w, x1))
""")
    r = run(tmp_path / "prog", TERN_DEVICE="gpu")
    assert r.returncode == 0, r.stderr
    assert "metal ready" in r.stderr and "tern: matmul " in r.stderr and "tern: matvec " in r.stderr
    assert np.array_equal(np.load(tmp_path / "a.npy"), want)
    assert np.array_equal(np.load(tmp_path / "c.npy"), want1)
    r = run(tmp_path / "prog", TERN_DEVICE="tpu")
    assert r.returncode == 1 and "TERN_DEVICE must be cpu, gpu or auto" in r.stderr


def test_metal_starts_only_at_first_gpu_call(gpu, tmp_path):
    lazy_program(tmp_path, """
print(len(matmul_cpu(w, x)))
print(len(matmul_gpu(w, x)))
""")
    r = run(tmp_path / "prog")
    assert r.returncode == 0
    assert r.stdout == "140\n140\n"
    assert r.stderr.count("metal ready") == 1 and r.stderr.count("tern: matmul ") == 1
