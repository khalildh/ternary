"""gpu kernel launches on Linux through the CUDA driver API (tern/rt_cuda.c, docs/cuda.md "Host runtime"),
against the fake driver tests/fake_cuda/fake_cuda.c.

The fake driver hands each launch to a runner (docs/cuda.md's `python -m tern.ptxsim run DIR` protocol). Here the
runner is a stand-in written below: it checks what it was given (entry, grid, block, each parameter's kind and
value) and computes the known kernels' effect in numpy, so these tests cover the host side alone: argument
checks and their messages (the same as tern/rt_gpu_lang.m's, and as the interpreter's), groups, zero groups,
scalar packing, buffers copied to the device and back, the module cache, no driver / no device, a failing
launch. The PTX module is a stub with the right entry signatures (gpuk_ptx.source is replaced), and each
program's compiled output is compared with the interpreter's (tern/gpuk_sim.py).
"""

import json
import os
import subprocess
import sys
import types

import pytest
from test_parallel import interpret

import tern
from tern import gpuk, gpuk_msl, target
from tern.compiler import build
from ternary.paths import ROOT

pytestmark = pytest.mark.skipif(not (target.LINUX and target.RUNS_COMPILED),
                                reason="the CUDA host runtime is Linux's; needs to run compiled programs")

FAKE = ROOT / "tests" / "fake_cuda" / "fake_cuda.c"
PTX_TYPES = {"int64": "s64", "uint64": "u64", "int32": "s32", "uint32": "u32", "float32": "f32"}
NL = chr(10)


def stub_source(prog, prefix=""):
    """A PTX module text with every kernel's .entry and parameter list (docs/cuda.md: one parameter per tern
    parameter, a buffer .u64, then the three logical grid extents) and an empty body: the stand-in runner
    computes the effect."""
    out = [".version 7.8", ".target sm_90", ".address_size 64", "// test stub (tests/test_cuda_host.py)", ""]
    for fn in prog.fns.values():
        if not fn.kernel:
            continue
        params = ",\n".join(f"    .param .{'u64' if isinstance(t, gpuk.Buf) else PTX_TYPES[t]} {prefix}{p}"
                            for p, t in fn.params)
        name = f"{prefix}{gpuk_msl.ident(fn.name)}"
        grid = "," + NL + "    .param .u32 "
        params += "".join(grid + name + "_grid_" + ax for ax in "xyz")  # the linearised grid
        out += [f".visible .entry {name}(", params, f") .reqntid {', '.join(map(str, fn.group))}",
                "{", "    ret;", "}", ""]
    return "\n".join(out)


@pytest.fixture(autouse=True)
def stub_ptx(monkeypatch):
    stub = types.ModuleType("tern.gpuk_ptx")
    stub.source = stub_source
    monkeypatch.setitem(sys.modules, "tern.gpuk_ptx", stub)
    monkeypatch.setattr(tern, "gpuk_ptx", stub, raising=False)


# the stand-in runner: argv[1] is the launch directory
RUNNER = r'''
import json, os, sys
import numpy as np

d = sys.argv[1]
L = json.load(open(os.path.join(d, "launch.json")))
ptx = open(os.path.join(d, "module.ptx")).read()
with open(os.environ["TEST_RUNLOG"], "a") as f:
    f.write(json.dumps(L) + "\n")
assert ".visible .entry " + L["entry"] + "(" in ptx, L["entry"]
P = L["params"]
bx, by, bz = L["block"]
# CUDA takes only 65535 blocks on axes 1 and 2, so the host launches gx * gy * gz blocks on axis 0 and
# passes the logical extents as three more u32 parameters (tern/gpuk_ptx.py, tern/rt_cuda.c).
gx, gy, gz = (p["value"] for p in P[-3:])
assert [p["kind"] for p in P[-3:]] == ["u32"] * 3, P
assert L["grid"] == [gx * gy * gz, 1, 1], L


def buf(k, dtype):
    assert P[k]["kind"] == "buf", P[k]
    return np.fromfile(os.path.join(d, P[k]["file"]), dtype=dtype)


def put(k, a):
    a.tofile(os.path.join(d, P[k]["file"]))


if L["entry"] == "tk_affine":   # y[i] = a * x[i] + int64(b) + int64(c) + int64(m), i < n
    assert [p["kind"] for p in P] == ["buf", "buf", "s64", "s32", "f32", "u32", "u64", "u32", "u32", "u32"], P
    assert L["block"] == [64, 1, 1], L
    x, y = buf(0, "<i8"), buf(1, "<i8")
    a, b, c, n, m = (p["value"] for p in P[2:-3])   # (the last three are the logical grid)
    assert c == float(np.float32(c)), c  # a float32 already
    nt = min(n, gx * gy * gz * 64, len(y))  # (a 1-d kernel: global_id(0) < n)
    with np.errstate(over="ignore"):
        y[:nt] = x[:nt] * np.int64(a) + np.int64(b) + np.int64(int(c)) + np.uint64(m).astype(np.int64)
    put(1, y)
elif L["entry"] == "tk_grid3":  # out[(z * h + y) * w + x] = x + 100 y + 10000 z
    assert [p["kind"] for p in P] == ["buf", "u32", "u32", "u32", "u32", "u32"], P
    assert L["block"] == [4, 2, 2] and gz == 1, L
    out = buf(0, "<i4")
    w, h = P[1]["value"], P[2]["value"]
    assert (w, h) == (gx * 4, gy * 2), (w, h, L)
    for X in range(w):
        for Y in range(h):
            for Z in range(2):
                out[(Z * h + Y) * w + X] = X + 100 * Y + 10000 * Z
    put(0, out)
elif L["entry"] == "tk_fails":
    print("PtxError: boom at line 3, thread (0, 0, 0)", file=sys.stderr)
    sys.exit(1)
elif L["entry"] == "tk_short":  # writes back a truncated buffer
    open(os.path.join(d, P[0]["file"]), "wb").write(b"\0")
else:
    sys.exit("unknown entry " + L["entry"])
'''

KERNELS = """
gpu kernel affine(x: buf[int64], y: buf[int64], a: int64, b: int32, c: float32, n: uint32, m: uint64) group 64 {
    let i = global_id()
    if i < n { y[i] = a * x[i] + int64(b) + int64(c) + int64(m) }
}
gpu kernel grid3(out: buf[int32], w: uint32, h: uint32) group [4, 2, 2] {
    let x = global_id(0)
    let y = global_id(1)
    let z = local_id(2)
    out[(z * h + y) * w + x] = int32(x + y * 100 + z * 10000)
}
gpu kernel fails(x: buf[int64]) group 1 {
    x[0] = 1
}
gpu kernel short(x: buf[int64]) group 1 {
    x[0] = 1
}
let x = tensor([1, -2, 3, 40, 5], "int64")
let y = tensor([7, 7, 7, 7, 7], "int64")
"""


@pytest.fixture(scope="module")
def fake_lib(tmp_path_factory):
    d = tmp_path_factory.mktemp("fake_cuda")
    lib = d / "libcuda.so.1"
    subprocess.run(target.cc("-O1", "-shared", "-fPIC", "-o", str(lib), str(FAKE), *target.LINK_FLAGS), check=True)
    return lib


@pytest.fixture
def run(tmp_path, fake_lib):
    """run(src, **env) -> (stdout, stderr's error message or None, launches the runner saw, driver log lines),
    after checking the compiled program's output and failure are the interpreter's."""
    runner = tmp_path / "runner.py"
    runner.write_text(RUNNER)

    def go(src, check_interp=True, **env):
        exe = tmp_path / "prog"
        build(src, exe)
        runlog, drvlog = tmp_path / "runs.jsonl", tmp_path / "driver.log"
        runlog.unlink(missing_ok=True)
        drvlog.unlink(missing_ok=True)
        e = {**os.environ, "TERN_LIBCUDA": str(fake_lib), "TERN_FAKE_CUDA_RUNNER": f"{sys.executable} {runner}",
             "TERN_FAKE_CUDA_LOG": str(drvlog), "TEST_RUNLOG": str(runlog), "TMPDIR": str(tmp_path), **env}
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120 * target.TIME_SCALE, env=e,
                           check=False)
        err = r.stderr.strip().removeprefix("error: ") if r.returncode else None
        if check_interp:
            out, ierr = interpret(src)
            assert r.stdout == out, (r.stdout, out, r.stderr)
            assert (err is None) == (ierr is None), (err, ierr)
        launches = [json.loads(line) for line in runlog.read_text().splitlines()] if runlog.exists() else []
        log = drvlog.read_text().splitlines() if drvlog.exists() else []
        return r.stdout, err, launches, log

    return go


def test_launch_scalars_buffers_and_cache(run):
    src = KERNELS + """
launch(affine, 1, x, y, 3, -2, 2.75, 4, 10)
print(y)
launch(affine, [1], x, y, -1, 2147483647, -1.5, 5, 6078832729528464400)
print(y)
print(x)
"""
    out, err, launches, log = run(src)
    assert err is None, err
    assert out == ("<tensor int64 [5]: [13, 4, 19, 130, 7]>\n"
                   "<tensor int64 [5]: [6078832731675948045, 6078832731675948048, 6078832731675948043, "
                   "6078832731675948006, 6078832731675948041]>\n"
                   "<tensor int64 [5]: [1, -2, 3, 40, 5]>\n")
    first, second = launches
    assert first["entry"] == "tk_affine" and first["grid"] == [1, 1, 1] and first["block"] == [64, 1, 1]
    assert first["params"][2:-3] == [{"kind": "s64", "value": 3}, {"kind": "s32", "value": -2},
                                     {"kind": "f32", "value": 2.75}, {"kind": "u32", "value": 4},
                                     {"kind": "u64", "value": 10}]
    assert first["params"][-3:] == [{"kind": "u32", "value": 1}] * 3  # the logical grid, appended
    assert [p["value"] for p in second["params"][2:-3]] == [-1, 2147483647, -1.5, 5, 6078832729528464400]
    assert log.count("cuModuleLoadData") == 1  # the module and the function are cached
    assert log.count("cuModuleGetFunction tk_affine") == 1
    assert log.count("cuInit 0") == 1
    assert sum(line.startswith("cuLaunchKernel tk_affine 1 1 1 64 1 1") for line in log) == 2
    # the device pool (tern/rt_cuda.c): each buffer is allocated once and kept, so the second launch only
    # uploads into the memory the first one got, and nothing is freed until the process exits
    assert sum(line.startswith("cuMemAlloc_v2 40") for line in log) == 2  # each buffer, once
    assert sum(line.startswith("cuMemcpyHtoD_v2 40") for line in log) == 4  # each buffer, each launch
    assert log.count("cuMemFree_v2") == 0


def test_float_rounded_to_float32(run):
    src = KERNELS + "launch(affine, 1, x, y, 0, 0, 0.1, 1, 0)\nprint(y)\n"
    out, err, launches, _ = run(src)
    assert err is None and out == "<tensor int64 [5]: [0, 7, 7, 7, 7]>\n", (out, err)
    import numpy as np
    assert launches[0]["params"][4] == {"kind": "f32", "value": float(np.float32(0.1))}


def test_grid_2d_group_3d(run):
    src = KERNELS + """
let out = zeros("int32", [2 * 6 * 8])
launch(grid3, [2, 3], out, 8, 6)
print(sum(out))
print(out[0], out[1], out[8], out[47], out[48], out[95])
launch(grid3, [2, 3, 1], out, 8, 6)
"""
    out, err, launches, log = run(src)
    assert err is None, err
    assert out.splitlines()[1] == "0 1 100 507 10000 10507"
    # a 2 x 3 logical grid launches as 6 blocks on one axis, with [2, 3, 1] passed as parameters
    assert [(L["grid"], L["block"]) for L in launches] == [([6, 1, 1], [4, 2, 2])] * 2
    assert [[p["value"] for p in L["params"][-3:]] for L in launches] == [[2, 3, 1]] * 2
    assert "cuLaunchKernel tk_grid3 6 1 1 4 2 2" in log


def test_zero_groups_no_launch(run):
    src = KERNELS + """
launch(affine, 0, x, y, 1, 1, 1.0, 5, 0)
launch(affine, [2, 0], x, y, 1, 1, 1.0, 5, 0)
launch(affine, [1, 1, 0], x, y, 1, 1, 1.0, 5, 0)
print(y)
"""
    out, err, launches, log = run(src)
    assert err is None and out == "<tensor int64 [5]: [7, 7, 7, 7, 7]>\n"
    assert launches == [] and log == []  # (the driver isn't even loaded)


def test_zero_groups_without_device(run):
    out, err, _, _ = run(KERNELS + "launch(affine, 0, x, y, 1, 1, 1.0, 5, 0)\nprint(1)\n",
                         TERN_FAKE_CUDA_NODEVICE="1")
    assert err is None and out == "1\n"


@pytest.mark.parametrize("call,msg", [
    ("launch(affine, 1, x, y, 1, 2147483648, 1.0, 5, 0)", "launch affine: b = 2147483648 does not fit int32"),
    ("launch(affine, 1, x, y, 1, -2147483649, 1.0, 5, 0)", "launch affine: b = -2147483649 does not fit int32"),
    ("launch(affine, 1, x, y, 1, 1, 1.0, -1, 0)", "launch affine: n = -1 does not fit uint32"),
    ("launch(affine, 1, x, y, 1, 1, 1.0, 4294967296, 0)", "launch affine: n = 4294967296 does not fit uint32"),
    ("launch(affine, 1, x, y, 1, 1, 1.0, 5, -1)", "launch affine: m = -1 does not fit uint64"),
    ("launch(affine, -1, x, y, 1, 1, 1.0, 5, 0)",
     "launch affine: groups is an int or a list of 1 to 3 ints >= 0 (threadgroups per axis)"),
    ("launch(affine, [1, 1, 1, 1], x, y, 1, 1, 1.0, 5, 0)", "launch affine: groups is an int or a list of 1 to 3 ints"),
    ("launch(affine, [], x, y, 1, 1, 1.0, 5, 0)", "launch affine: groups is an int or a list of 1 to 3 ints"),
    ("launch(affine, [1, -1], x, y, 1, 1, 1.0, 5, 0)", "launch affine: groups is an int or a list of 1 to 3 ints"),
    ('launch(affine, 1, transpose(reshape(tensor([1, 2, 3, 4, 5, 6], "int64"), [2, 3])), y, 1, 1, 1.0, 5, 0)',
     "launch affine: x must be contiguous (contiguous(t) makes a copy)"),
])
def test_launch_errors(run, call, msg):
    _, err, launches, log = run(KERNELS + call + "\n")
    assert err is not None and msg in err, err
    ierr = interpret(KERNELS + call + "\n")[1]
    assert ierr is not None and msg in ierr, ierr  # (the interpreter's message)
    assert launches == [] and not any(line.startswith("cuLaunchKernel") for line in log)


def test_no_device(run):
    src = KERNELS + "launch(affine, 1, x, y, 1, 1, 1.0, 5, 0)\n"
    msg = "launch affine: no CUDA device (gpu kernels need the GPU)"
    _, err, _, log = run(src, check_interp=False, TERN_FAKE_CUDA_NODEVICE="1")
    assert err is not None and msg in err, err
    assert log == ["cuInit 0"]
    _, err, _, log = run(src, check_interp=False, TERN_LIBCUDA="/nonexistent/libcuda.so.1")
    assert err is not None and msg in err, err
    assert log == []


def test_runner_failure(run):
    _, err, _, _ = run(KERNELS + "launch(fails, 1, x)\n", check_interp=False)
    assert err is not None and "launch fails: the GPU command failed: unspecified launch failure" in err, err
    assert "PtxError: boom at line 3" in err
    _, err, _, _ = run(KERNELS + "launch(short, 1, x)\n", check_interp=False)
    assert err is not None and "launch short: the GPU command failed: unspecified launch failure" in err, err
    assert "p0.bin is missing or not 40 bytes" in err

