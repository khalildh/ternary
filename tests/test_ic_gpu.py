"""The Interaction Calculus GPU reducer (tern/std/ic_gpu.tern + ic_kernels.tern, docs/ic.md step 3): in the
interpreter's simulation of the kernels (which stops on any race, divergent barrier or out-of-range index) it gives
the reference's normal forms and every interaction count (tern/ic_ref.py); the PTX of the NVIDIA backend, in the PTX
simulator, gives the same final heap bit for bit; compiled on Linux through the fake CUDA driver, the same output;
the kernels emit as Metal, WGSL and PTX."""

import os
import random
import subprocess
import sys

import pytest

from tern import ic_ref, target
from tern.interp import Interpreter
from ternary.paths import ROOT

sys.path.insert(0, str(ROOT / "tests"))
from test_ic import _expected, _gen, _tern_str, church  # noqa: E402

KERNELS = ROOT / "tern" / "std" / "ic_kernels.tern"

DRIVER = """
import ic
import ic_gpu
fn digest(xs: list[int]) -> int {
    let h = 7
    for x in xs { h = h * 31 + x + 1 }
    return h
}
let progs = [PROGS]
for src in progs {
    match ic.parse(src) {
        Err(e) => print("error: " + e)
        Ok(p) => {
            match ic.compile(p) {
                Err(e) => print("error: " + e)
                Ok(net) => {
                    match ic_gpu.reduce(net, 1000000) {
                        Err(e) => print("error: " + e)
                        Ok(out) => {
                            let bs: list[str] = []
                            match ic.readback(out) {
                                Err(e) => print("error: " + e)
                                Ok(t) => {
                                    for b in ic.collapse(t) { push(bs, ic.show(b)) }
                                    print(ic.show(t) + " ; " + ic.show_stats(out) + " ; " + join(bs, " | "))
                                    print(format("heap {} {} {} {} {}", len(out.k), digest(out.k), digest(out.v),
                                        digest(out.w), digest(out.p)))
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
"""


def search(d: int) -> str:
    ks = [3, 5, 2, 7, 4, 6]
    e = "2"
    for i in range(1, d + 1):
        k = ks[i - 1]
        e = f"!&{100 + i}{{a{i} b{i} c{i}}} = {e}; &{i}{{(+ a{i} {k}) (- b{i} {k}) (* c{i} {k})}}"
    return e


def corpus():
    rng = random.Random(11)
    progs = [p.read_text(encoding="utf-8") for p in sorted((ROOT / "examples" / "ic").glob("*.ic"))]
    progs += [
        f"({church(3)} {church(2)} λn (+ n 1) 0)",
        "λx λy (x &3{y 1 2})",
        "!&0{a b} = λx x; (a b)",
        "(λx * 3)",
        "λx (x x)",  # an error before the device
        search(4),  # 81 branches: more than 256 nodes (multi-group scans) and capacity growth
    ]
    progs += [_gen(rng, 4, [])[0] for _ in range(20)]
    return progs


def driver(progs):
    return DRIVER.replace("PROGS", ", ".join(_tern_str(p) for p in progs))


def run_interp(src, backend=None):
    old = os.environ.pop("TERN_GPUK_BACKEND", None)
    if backend:
        os.environ["TERN_GPUK_BACKEND"] = backend
    try:
        out = []
        Interpreter(out=out.append).run(src)
        return out
    finally:
        os.environ.pop("TERN_GPUK_BACKEND", None)
        if old is not None:
            os.environ["TERN_GPUK_BACKEND"] = old


@pytest.fixture(scope="module")
def simulated():
    progs = corpus()
    return progs, run_interp(driver(progs))


def test_simulation_matches_reference(simulated):
    progs, out = simulated
    results = [line for line in out if not line.startswith("heap ")]
    assert results == [_expected(p) for p in progs]


def test_ptx_heap_equals_simulation(simulated):
    """The NVIDIA backend's PTX (tern/gpuk_ptx.py) in the PTX simulator: the same normal forms and the same heap,
    every kind, value and port (the layout is a function of the net, not of the schedule)."""
    progs, out = simulated
    assert sum(line.startswith("heap ") for line in out) >= len(progs) - 1
    assert run_interp(driver(progs), backend="ptx") == out


def test_numbers_out_of_range_fail():
    from tern.runtime import TernError

    src = 'import ic_gpu\nprint(ic_gpu.run("(* 3000000000 3000000000)", 100))'
    with pytest.raises(TernError, match=r"gpu_fail\(2\)"):
        run_interp(src)
    assert ic_ref.run("(* 3000000000 3000000000)")[0] == str(ic_ref.wrap(9 * 10**18))  # the CPU reducers wrap


def test_kernels_emit():
    from tern import gpuk_msl, gpuk_ptx, gpuk_wgsl
    from tern import parser as P
    from tern.gpuk import check, program_funcs

    msl = gpuk_msl.compile_file(KERNELS)
    assert "kernel void ic_rewrite" in msl
    prog = check(program_funcs(P.parse(KERNELS.read_text(), str(KERNELS))))
    assert "ic_resolve" in gpuk_wgsl.source(prog)
    assert ".entry tk_ic_rewrite" in gpuk_ptx.source(prog, prefix="tk_")


@pytest.fixture(scope="module")
def fake_cuda(tmp_path_factory):
    if not (target.RUNS_COMPILED and target.LINUX):
        pytest.skip("needs compiled code on Linux")
    out = tmp_path_factory.mktemp("fake_cuda") / "libcuda.so.1"
    subprocess.run(target.cc("-O1", "-shared", "-fPIC", "-o", str(out), str(ROOT / "tests" / "fake_cuda" / "fake_cuda.c")),
                   check=True)
    return out


def test_compiled_through_fake_driver(fake_cuda, tmp_path):
    """Compiled: the launches go through tern/rt_cuda.c to the fake driver, which runs them in the PTX simulator."""
    from tern.compiler import build

    progs = [(ROOT / "examples" / "ic" / "three_way.ic").read_text(), "(&0{λx (+ x 1) λx (* x 10)} 7)"]
    src = driver(progs)
    exe = tmp_path / "ic_gpu_prog"
    build(src, str(exe))
    t = 1800 * target.TIME_SCALE
    env = {**os.environ, "TERN_LIBCUDA": str(fake_cuda), "TERN_FAKE_CUDA_ROOT": str(ROOT)}
    r = subprocess.run(["perl", "-e", f"alarm {t}; exec @ARGV", str(exe)], capture_output=True, text=True, cwd=ROOT,
                       env=env, timeout=t + 60)
    assert r.returncode == 0, r.stderr[-3000:]
    assert r.stdout.splitlines() == run_interp(src)


def test_rounds_are_batched():
    """The host waits once per GPU batch, not once per round: R rounds per batch, R doubling from 4 to 256; rounds
    after the net is done do nothing, and a round that would pass the capacity halts its batch to be redone after
    the arrays grow, with the same counts."""
    progs = [(ROOT / "examples" / "ic" / "not_tower.ic").read_text(), search(4)]
    src = """
import ic
import ic_gpu
let progs = [PROGS]
for src in progs {
    let net = unwrap(ic.compile(unwrap(ic.parse(src))))
    let b: list[int] = []
    let out = unwrap(ic_gpu.reduce_logged(net, 1000000, b))
    print(ic.show_stats(out) + " ; " + join(map(b, str), ","))
}
""".replace("PROGS", ", ".join(_tern_str(p) for p in progs))
    out = run_interp(src)
    for line, p in zip(out, progs):
        stats, batches = line.split(" ; ")
        assert stats == ic_ref.show_stats(ic_ref.run(p)[1])
        rounds = int(stats.split("rounds=")[1].split()[0])
        b = [int(x) for x in batches.split(",")]
        assert b[:3] == [4, 8, 16] and sum(b) >= rounds
        assert len(b) <= 8  # waits: 132 rounds in 6 batches for the tower, against 132 waits unbatched
    assert out[0].endswith("; 4,8,16,32,64,128")
