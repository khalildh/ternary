"""gpu kernels on the NVIDIA backend (docs/cuda.md): the PTX of tern/gpuk_ptx.py, run in the PTX simulator
(tern/ptxsim.py), gives the interpreter's simulation's results exactly (tern/gpuk_sim.py).

- the interpreter runs each gpu test program twice: launches simulated (the reference) and launches as
  PTX in ptxsim (TERN_GPUK_BACKEND=ptx); the printed outputs must be equal;
- compiled end to end on Linux: the program's launches go through tern/rt_cuda.c to the fake driver
  (tests/fake_cuda), which runs them in ptxsim; the output must be the interpreter's;
- on a machine with a real NVIDIA driver (TERN_REAL_CUDA=1), the same compiled programs with libcuda.so.1.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tern import target
from tern.interp import Interpreter

ROOT = Path(__file__).resolve().parent.parent

# (kernels prepended to the driver or None, driver, argv): small shapes, edge values (the simulator is slow)
PROGRAMS = {
    "kernels": (None, "tests/gpu_kernels.tern", []),
    "paths": (None, "tests/gpu_ptx_paths.tern", []),  # (divergent collectives, early exits: tern/gpuk_ptx.py)
    "iops": ("tern/gpu/iops.tern", "tests/gpu_iops.tern", ["67", "40", "1"]),
    "iattn": ("tern/gpu/iattn.tern", "tests/gpu_iattn.tern", ["2", "37", "32", "2", "0"]),
    "igemm": ("tern/gpu/igemm.tern", "tests/gpu_igemm.tern", ["5", "131", "40"]),
    "ihead": ("tern/gpu/ihead.tern", "tests/gpu_ihead.tern", ["37", "67", "40", "0"]),
    "imma": ("tern/gpu/imma.tern", "tests/gpu_imma.tern", ["5", "67", "40", "1", "4096"]),
    "tmm": ("tern/gpu/tmm.tern", "tests/gpu_tmm.tern", ["5", "131", "40", "0"]),
}


def program(name, tmp_path):
    kernels, driver, argv = PROGRAMS[name]
    if kernels is None:
        return ROOT / driver, argv
    src = tmp_path / f"{name}.tern"
    src.write_text((ROOT / kernels).read_text() + (ROOT / driver).read_text())
    return src, argv


def interp(path, argv, backend=None):
    old = os.environ.pop("TERN_GPUK_BACKEND", None)
    if backend:
        os.environ["TERN_GPUK_BACKEND"] = backend
    try:
        out = []
        Interpreter(out=out.append, argv=list(argv)).run_file(str(path))
        return "".join(line + "\n" for line in out)
    finally:
        os.environ.pop("TERN_GPUK_BACKEND", None)
        if old is not None:
            os.environ["TERN_GPUK_BACKEND"] = old


@pytest.mark.parametrize("name", PROGRAMS)
def test_ptx_in_simulator_equals_interpreter(name, tmp_path):
    path, argv = program(name, tmp_path)
    want = interp(path, argv)
    assert want.strip()
    assert interp(path, argv, backend="ptx") == want


def test_simulated_float_min_max_of_equal_zeros():
    """min / max of +0 and -0 is b on every machine (numpy's fmin / fmax order the zeros on ARM64 only)."""
    import numpy as np
    from tern.gpuk_sim import h_max, h_min
    z, nz = np.float32(0.0), np.float32(-0.0)
    for a, b in ((z, nz), (nz, z)):
        for f in (h_min, h_max):
            assert np.signbit(f(a, b, "float32")) == np.signbit(b)
            r = f(np.full(40, a), np.full(40, b), "float32")
            assert r.dtype == np.float32 and np.all(np.signbit(r) == np.signbit(b))
    assert h_min(np.float32(np.nan), z, "float32") == 0 and h_max(z, np.float32(np.nan), "float32") == 0


@pytest.fixture(scope="module")
def fake_cuda(tmp_path_factory):
    if not (target.RUNS_COMPILED and target.LINUX):
        pytest.skip("needs compiled code on Linux")
    out = tmp_path_factory.mktemp("fake_cuda") / "libcuda.so.1"
    subprocess.run(target.cc("-O1", "-shared", "-fPIC", "-o", str(out), str(ROOT / "tests" / "fake_cuda" / "fake_cuda.c")),
                   check=True)
    return out


def run_compiled(path, argv, tmp_path, env):
    from tern.compiler import build
    exe = tmp_path / "prog"
    build(path.read_text(), exe, str(path))
    t = 1800 * target.TIME_SCALE
    r = subprocess.run(["perl", "-e", f"alarm {t}; exec @ARGV", str(exe), *argv], capture_output=True, text=True,
                       cwd=ROOT, env={**os.environ, **env}, timeout=t + 60)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


@pytest.mark.parametrize("name", ["kernels", "paths", "iops", "igemm"])
def test_compiled_through_fake_driver_equals_interpreter(name, fake_cuda, tmp_path):
    path, argv = program(name, tmp_path)
    env = {"TERN_LIBCUDA": str(fake_cuda), "TERN_FAKE_CUDA_ROOT": str(ROOT)}
    assert run_compiled(path, argv, tmp_path, env) == interp(path, argv)


@pytest.mark.skipif(os.environ.get("TERN_REAL_CUDA") != "1" or not shutil.which("nvidia-smi"),
                    reason="needs an NVIDIA GPU (TERN_REAL_CUDA=1)")
@pytest.mark.parametrize("name", PROGRAMS)
def test_compiled_on_real_gpu_equals_interpreter(name, tmp_path):
    path, argv = program(name, tmp_path)
    assert run_compiled(path, argv, tmp_path, {}) == interp(path, argv)
