"""GC safepoint polls on loop back-edges (CodeGen.safepoint / poll_free): elided only where the
loop allocates every iteration or is a short bounded innermost `for`; a long non-allocating loop
in one task must still let another task's collection stop the world."""

import os
import platform
import re
import shutil
import subprocess

import pytest

from tern.compiler import build, compile_source

pytestmark = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)

SPIN = """
fn spin_for(n) {
    let s = 0
    for i in 0..n { s = s + i % 7 }
    return s
}
fn spin_while(n) {
    let s = 0
    let i = 0
    while i < n {
        s = s + i % 3
        i = i + 1
    }
    return s
}
fn spin_bounded(n) {
    let s = 0
    for k in 0..n {
        for j in 0..100 { s = s + j }
    }
    return s
}
fn alloc_loop(n) {
    let total = 0
    for i in 0..n {
        let l = [i, i + 1]
        total = total + l[1]
    }
    return total
}
fn churn(n) {
    let keep = []
    for i in 0..n {
        push(keep, [i, i])
        if len(keep) > 1000 { keep = [] }
    }
    return len(keep)
}
let a = spawn spin_for(SPIN_N)
let b = spawn spin_while(SPIN_N)
let c = spawn spin_bounded(SPIN_N / 100)
let d = spawn alloc_loop(ALLOC_N)
print(churn(ALLOC_N))
print(join(a), join(b), join(c), join(d))
"""


def polls(asm, fn):
    m = re.search(rf"\n(_f_{fn}(_\d+)?):\n(.*?)\nLend\1:", asm, re.S)
    return m.group(3).count("_rt_gc_stop@PAGEOFF]")


def test_polls_kept_and_elided():
    asm = compile_source(SPIN.replace("SPIN_N", "10").replace("ALLOC_N", "10"))
    assert polls(asm, "spin_for") == 1  # long, no allocation
    assert polls(asm, "spin_while") == 1
    assert polls(asm, "spin_bounded") == 1  # the outer loop polls; the inner 100-trip loop doesn't
    assert polls(asm, "alloc_loop") == 0  # every iteration allocates (a safepoint)
    assert polls(asm, "churn") == 0


def test_no_polls_without_tasks():
    asm = compile_source("let s = 0\nfor i in 0..10 { s = s + i }\nprint(s)\n")
    assert "_rt_gc_stop" not in asm


def expected(spin_n, alloc_n):
    a = sum(bal_mod(i, 7) for i in range(spin_n))
    b = sum(bal_mod(i, 3) for i in range(spin_n))
    c = (spin_n // 100) * sum(range(100))
    d = sum(i + 1 for i in range(alloc_n))
    return a, b, c, d


def bal_mod(a, m):
    r = a % m
    return r - m if r > m // 2 else r


@pytest.mark.parametrize("stress", [False, True])
def test_spinning_task_lets_others_collect(tmp_path, stress):
    """One task spins (no allocation) while the main task allocates heavily: every collection
    must stop the spinning tasks at their back-edge polls (no deadlock, correct results)."""
    spin_n, alloc_n = (300000, 3000) if stress else (20000000, 400000)
    exe = tmp_path / "prog"
    build(SPIN.replace("SPIN_N", str(spin_n)).replace("ALLOC_N", str(alloc_n)), exe)
    env = dict(os.environ, TERN_GC_STRESS="1" if stress else "0", TERN_GC_STATS="1")
    r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe)], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.split("\n")
    a, b, c, d = expected(spin_n, alloc_n)
    assert lines[1] == f"{a} {b} {c} {d}"


RESPONSIVE = """
fn spin(n) {
    let t0 = clock_ns()
    let s = 0
    let i = 0
    while i < n {
        s = s + i % 7
        i = i + 1
    }
    return clock_ns() - t0 + s * 0
}
fn spin_for(n) {
    let t0 = clock_ns()
    let s = 0
    for i in 0..n { s = s + i % 5 }
    return clock_ns() - t0 + s * 0
}
fn churn(n) {
    let keep = []
    for i in 0..n {
        push(keep, [i, i])
        if len(keep) > 1000 { keep = [] }
    }
    return len(keep)
}
let a = spawn spin(N)
let b = spawn spin_for(N)
sleep_ms(20)
let t0 = clock_ns()
churn(300000)
let churn_ns = clock_ns() - t0
let spin_ns = min(join(a), join(b))
match churn_ns * 3 < spin_ns {
    true => print("responsive")
    _ => print("slow", churn_ns, spin_ns)
}
"""


def test_long_spin_does_not_delay_collections(tmp_path):
    """Collections (many, from churn) run while two tasks spin without allocating: they stop at
    the back-edge polls, so churn finishes long before the spinners. Without the polls every
    collection would wait for the spinners to end."""
    exe = tmp_path / "prog"
    build(RESPONSIVE.replace("N)", "1500000000)"), exe)
    r = subprocess.run(["perl", "-e", "alarm 300; exec @ARGV", str(exe)], capture_output=True, text=True,
                       env=dict(os.environ, TERN_GC_STRESS="0"))  # timing: not under the stress run
    assert r.returncode == 0, r.stderr
    assert r.stdout == "responsive\n"  # else "slow <churn ns> <spin ns>"


def test_sleeping_task_does_not_delay_collections(tmp_path):
    """sleep_ms is a safe state: a collection doesn't wait for a sleeping task to wake up."""
    src = """
fn nap(ms) {
    sleep_ms(ms)
    return 1
}
fn churn(n) {
    let keep = []
    for i in 0..n {
        push(keep, [i, i])
        if len(keep) > 1000 { keep = [] }
    }
    return len(keep)
}
let t = spawn nap(5000)
sleep_ms(50)
let t0 = clock_ns()
churn(300000)
let dt = clock_ns() - t0
print(dt < 3500000000, dt, join(t))
"""
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(exe)], capture_output=True, text=True,
                       env=dict(os.environ, TERN_GC_STATS="1", TERN_GC_STRESS="0"))  # timing: not under the stress run
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("true ") and r.stdout.endswith(" 1\n"), r.stdout
