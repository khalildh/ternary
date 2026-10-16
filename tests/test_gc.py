"""Garbage collector (tern/rt_gc.c): churn programs must run in bounded memory, and data
that stays reachable (through lists of lists, closures and their boxes, globals) must
survive collections intact, checked against the interpreter with TERN_GC_STRESS=1
(a collection on every allocation)."""

import os
import re
import subprocess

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
