"""Garbage collector (tern/rt_gc.c): churn programs must run in bounded memory, and data
that stays reachable (through lists of lists, closures and their boxes, globals) must
survive collections intact, checked against the interpreter with TERN_GC_STRESS=1
(a collection on every allocation). The page-locked second heap region is driven from C
(tests/gc_pin_region.c), which installs its own rt_gc_pin_hook, so it needs no GPU."""

import os
import re
import subprocess
from pathlib import Path

import pytest

from tern import target
from tern.compiler import build
from tern.interp import Interpreter
from tern.runtime import TernError

pytestmark = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)


def interpret(src):
    out = []
    try:
        Interpreter(out=out.append).run(src)
        return "".join(line + "\n" for line in out), 0
    except TernError:
        return "".join(line + "\n" for line in out), 1


def run(exe, stress=False, seconds=60):
    """(stdout, exit code, max RSS in bytes) of a capped run."""
    env = dict(os.environ, TERN_GC_STRESS="1" if stress else "0")
    r = subprocess.run(["perl", "-e", f"alarm {seconds}; exec @ARGV", "/usr/bin/time", "-v" if target.LINUX else "-l",
                        str(exe)], capture_output=True, text=True, env=env, timeout=seconds + 30)
    if target.LINUX:  # (GNU time, in kbytes)
        rss = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", r.stderr).group(1)) << 10
    else:
        rss = int(re.search(r"(\d+)\s+maximum resident set size", r.stderr).group(1))
    return r.stdout, r.returncode, rss


MB = 1 << 20

# Each allocates gigabytes in total if nothing is freed; with the collector each must
# stay under the cap.
CHURN = {
    "lists": ("""
        let i = 0
        let total = 0
        while i < 3000000 {
            let l = [i, 1, 2, 3, 4, 5, 6, 7, 8]
            push(l, 9)
            push(l, 10)
            total = total + l[0] % 7 + len(l)
            i = i + 1
        }
        print(total)
    """, "33000003\n"),  # balanced %: residues -3..3 sum to 0 per cycle
    "closures_and_boxes": ("""
        fn adder(k) { fn add(x) { return x + k }; return add }
        fn counter() {
            let n = 0
            fn inc() { n = n + 1; return n }
            return inc
        }
        let i = 0
        let total = 0
        while i < 3000000 {
            let f = adder(i % 5)
            let c = counter()
            c()
            total = total + f(c())
            i = i + 1
        }
        print(total)
    """, None),
    "tvecs": ("""
        let a = tvec_zeros(8192)
        let i = 0
        let total = 0
        while i < 100000 {
            let b = rot(a | tvec_zeros(8192))
            total = total + tvec_count(-b & a, '0')
            i = i + 1
        }
        print(total)
    """, None),
    "strings": ("""
        let i = 0
        let s = tern(0)
        while i < 5000000 {
            s = tern(i)
            i = i + 1
        }
        print(s)
    """, None),
}


@pytest.mark.parametrize("name", CHURN)
def test_churn_runs_in_bounded_memory(name, tmp_path):
    src, expect = CHURN[name]
    exe = tmp_path / "prog"
    build(src, exe)
    out, code, rss = run(exe)
    assert code == 0, out
    if expect is not None:
        assert out == expect
    assert rss < 64 * MB, f"max RSS {rss / MB:.0f} MB"


# Live data built up across many collections while garbage is churned in between.
SURVIVE = {
    "list_of_lists": """
        let rows = []
        let i = 0
        while i < 300 {
            let row = []
            let j = 0
            while j < 9 + i % 17 {
                push(row, i * 100 + j)
                let junk = [j, j, j]
                j = j + 1
            }
            push(rows, row)
            i = i + 1
        }
        let total = 0
        let k = 0
        while k < len(rows) {
            let r = rows[k]
            total = total + r[len(r) - 1] - r[0] + len(r)
            k = k + 1
        }
        print(len(rows), total, rows[299][0], rows[16][len(rows[16]) - 1])
    """,
    "linked_through_lists": """
        fn cons(head, tail) {
            let cell = [head]
            push(cell, tail)
            return cell
        }
        let nil = [0]
        let list = [[0]]
        let i = 1
        while i <= 200 {
            let node = [i]
            push(node, len(list))
            push(list, node)
            let garbage = [i, i, i, i, i, i, i, i, i, i]
            i = i + 1
        }
        let s = 0
        let k = 1
        while k < len(list) {
            s = s + list[k][0] * list[k][1]
            k = k + 1
        }
        print(s, len(list))
    """,
    "closures_keep_boxes": """
        fn counter(start) {
            let n = start
            fn inc() { n = n + 1; return n }
            return inc
        }
        let cs = []
        let i = 0
        while i < 50 {
            push(cs, counter(i * 10))
            let junk = counter(0)
            junk()
            i = i + 1
        }
        let total = 0
        let r = 0
        while r < 3 {
            let k = 0
            while k < len(cs) {
                let c = cs[k]
                total = total + c()
                k = k + 1
            }
            r = r + 1
        }
        print(total)
    """,
    "globals_from_functions": """
        let keep = []
        fn remember(x) {
            let l = [x, x + 1]
            push(keep, l)
            let junk = [x, x, x, x]
            return len(junk)
        }
        let i = 0
        let t = 0
        while i < 200 {
            t = t + remember(i)
            i = i + 1
        }
        let s = 0
        let k = 0
        while k < len(keep) {
            s = s + keep[k][1]
            k = k + 1
        }
        print(t, s, keep[123][0])
    """,
    "strings_and_tvecs_survive": """
        let names = []
        let vs = []
        let i = 0
        while i < 60 {
            push(names, tern(i * 7 - 200))
            push(vs, tvec(tvec_list(tvec_of(i * 1000))))
            let junk = tvec_zeros(300)
            i = i + 1
        }
        print(names[0], names[59], vs[59], tvec_int(vs[42]), -vs[3])
    """,
}


@pytest.mark.parametrize("name", SURVIVE)
def test_live_data_survives_collections(name, tmp_path):
    src = SURVIVE[name]
    expect = interpret(src)
    assert expect[1] == 0
    exe = tmp_path / "prog"
    build(src, exe)
    assert run(exe)[:2] == expect
    assert run(exe, stress=True)[:2] == expect  # a collection on every allocation


def test_slot_lookup_is_exact():
    """mark_word and set_alloc_bit find a slot as (offset * class_recip) >> 32 (rt_gc.c slot_of): it must
    equal offset // size for every size class and every offset into a page."""
    src = (Path(__file__).parent.parent / "tern" / "rt_gc.c").read_text()
    page = 1 << int(re.search(r"#define PAGE_SHIFT (\d+)", src).group(1))
    sizes = [int(x) for x in re.search(r"class_size\[\] = \{([^}]*)\}", src).group(1).split(",")]
    assert len(sizes) > 20 and max(sizes) * page <= 1 << 27
    for size in sizes:
        recip = (1 << 32) // size + 1
        assert recip < 1 << 32
        assert all((x * recip) >> 32 == x // size for x in range(page)), size


def test_fragmented_large_workspaces(tmp_path):
    source = Path(__file__).with_name("gc_fragmented_pages.c")
    exe = tmp_path / "gc_fragmented_pages"
    subprocess.run(target.cc("-O2", "-o", str(exe), str(source), "-pthread", *target.LINK_FLAGS),
                   capture_output=True, text=True, check=True)
    result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30,
                            env=dict(os.environ, TERN_GC_STATS="0"))
    assert result.returncode == 0, result.stderr
    assert result.stdout == "bounded fragmented workspaces fit\n"


GROWTH = """
    let keep = []
    let i = 0
    while i < 200000 {
        push(keep, [i, i + 1])
        let junk = [i, i, i, i]
        i = i + 1
    }
    print(len(keep), keep[123][1])
"""


def test_growth_policy(tmp_path):
    """Pointer-holding live data earns headroom: by default the heap grows to live + 3 x scanned before a
    collection, TERN_GC_GROWTH=2 collects at 2 x live (more often), and the output is the same."""
    exe = tmp_path / "prog"
    build(GROWTH, exe)
    stats = {}
    for g in ("2", "4", ""):
        env = dict(os.environ, TERN_GC_STATS="1", TERN_GC_STRESS="0", TERN_GC_GROWTH=g)
        r = subprocess.run([str(exe)], capture_output=True, text=True, env=env, timeout=60)
        assert r.returncode == 0 and r.stdout == "200000 124\n", r.stderr
        stats[g] = int(re.search(r"gc: (\d+) collections", r.stderr).group(1))
        assert re.search(r"mark [\d.]+ s, sweep [\d.]+ s", r.stderr), r.stderr
    assert stats[""] == stats["4"] < stats["2"], stats


PIN_C = Path(__file__).parent / "gc_pin_region.c"


def build_pin_region(tmp_path):
    """tests/gc_pin_region.c linked against the collector: it installs its own rt_gc_pin_hook, so the
    second heap region can be exercised with no GPU and no CUDA driver."""
    exe = tmp_path / "gc_pin_region"
    gc = Path(__file__).parent.parent / "tern" / "rt_gc.c"
    cmd = target.cc("-O2", "-o", str(exe), str(PIN_C), str(gc), "-I", str(gc.parent), "-pthread",
                    *target.LINK_FLAGS)
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return exe


def run_pin_region(exe, args, **env):
    r = subprocess.run([str(exe), *args], capture_output=True, text=True, timeout=600 * target.TIME_SCALE,
                       env=dict(os.environ, **env))
    assert r.returncode == 0, (r.stdout, r.stderr)
    return dict(kv.split("=") for kv in r.stdout.split())


def test_page_locked_region(tmp_path):
    """The page-locked arena is a second heap region (rt_gc.c "page-locked pages"): with a hook installed
    the collector allocates pointer-free objects there and spills the rest into the reserved range, and
    every object survives collections with its bytes and its pointers intact. TERN_GPU_PIN_MB=0 turns the
    arena off and the same program must still be correct, with nothing in it."""
    exe = build_pin_region(tmp_path)
    off = run_pin_region(exe, ["8", "5000"], TERN_GPU_PIN_MB="0", TERN_GC_STRESS="0")
    assert off["calls"] == "0" and off["in_arena"] == "0", off
    on = run_pin_region(exe, ["8", "5000"], TERN_GC_STRESS="0")
    assert on["calls"] == "1" and int(on["arena_mb"]) > 0, on
    assert int(on["in_arena"]) > 0, on  # the payloads a GPU would read are in the arena
    assert on["nodes"] == off["nodes"], (on, off)
    # a collection on every allocation, with both regions in use
    stress = run_pin_region(exe, ["4", "300"], TERN_GC_STRESS="1")
    assert stress["calls"] == "1" and int(stress["in_arena"]) > 0, stress
