"""Range analysis (tern/ranges.py): int + - * proven in range are compiled without the overflow /
range check. Values at the edges of the 40-trit range must still wrap exactly like the
interpreter wherever the proof does not hold; and the elision must actually happen where it does."""

import random
import re
import subprocess

import pytest

from tern import target
from tern.compiler import build, compile_source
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


def native(src, tmp_path):
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(exe)], capture_output=True, text=True)
    return r.stdout, r.returncode


def same(src, tmp_path):
    want = interpret(src)
    assert want[1] == 0, want
    assert native(src, tmp_path) == want
    return want[0]


def checks(src, fn):
    """Number of range-checked + - * (slow-path calls) in function fn's code."""
    asm = compile_source(src)
    m = re.search(rf"\n({fn}(_\d+)?):\n(.*?)\nLend\1:", asm, re.S)
    return len(re.findall(r"bl _rt_(add|sub|mul)\n", m.group(3)))


EDGES = [
    # a while counter: i + 1 is proven inside the loop (i < INT_MAX), not after it
    """
    let i = INT_MAX - 3
    while i < INT_MAX { i = i + 1 }
    print(i, i + 1, i - 1 + 2)
    """,
    # for over a range ending at INT_MAX: i + 1 proven, i * 2 / i + 2 not
    """
    for i in INT_MAX - 2..INT_MAX { print(i + 1, i * 2, i + 2) }
    for i in -INT_MAX..-INT_MAX + 2 { print(i - 1, i * 3, i + 1) }
    """,
    # products that leave the range on the second multiplication
    """
    fn f(n) {
        let x = 3
        for k in 0..n { x = x * 1000000000 }
        return x
    }
    print(f(1), f(2), f(3))
    let y = 2000000000
    print(y * y, y * y * 2, y * y * y)
    """,
    # no refinement from != : the counter is unbounded, its + 1 stays checked
    """
    fn g(start) {
        let k = start
        let n = 0
        while k != 2 & n < 5 {
            k = k + 1
            n = n + 1
        }
        return n
    }
    print(g(INT_MAX - 1), g(0))
    """,
    # conditions refine each branch
    """
    fn h(a) {
        if a < 10 { return a + INT_MAX - 10 } else { return a + INT_MAX - 10 }
    }
    print(h(9), h(10), h(20), h(-INT_MAX))
    fn h2(a, b) {
        if a > 0 & b > 0 { return a - b } else { return a - b }
    }
    print(h2(5, 3), h2(-INT_MAX, INT_MAX), h2(INT_MAX, -5))
    """,
    # % / abs min max bounds
    """
    fn m(n) {
        let r = n % 1000
        let q = n / 1000000000
        return r * r * r + q * q + abs(n) - 1 + min(n, 5) * 2
    }
    print(m(INT_MAX), m(-INT_MAX), m(12345678), m(0))
    """,
    # shadowing: the inner x is INT_MAX, the outer one small
    """
    let x = 1
    if true {
        let x = INT_MAX
        print(x + 1)
    }
    print(x + 1)
    """,
    # a local changed by a nested function (captured): never tracked
    """
    fn outer() {
        let x = 1
        fn bump() { x = INT_MAX }
        bump()
        return x + 1
    }
    print(outer())
    """,
    # a global changed by a function
    """
    let g = 1
    fn setg() { g = INT_MAX }
    setg()
    print(g + 1)
    """,
    # an assignment inside a match arm's block
    """
    fn t(v) {
        let y = 0
        let z = match v {
            0 => {
                y = INT_MAX
                1
            }
            _ => 2
        }
        return y + z
    }
    print(t(0), t(1))
    """,
    # break / continue states reach the exit / the head
    """
    fn b(lim) {
        let i = 0
        let j = 0
        while true {
            if i > 3 {
                j = INT_MAX
                break
            }
            i = i + 1
            if i == 2 {
                j = INT_MAX - 1
                continue
            }
            j = j + 1
        }
        return j + 1
    }
    print(b(0))
    """,
    # a user function named like a bounded builtin
    """
    fn len(x) { return INT_MAX }
    print(len([1]) + 1)
    """,
    # shifts and tritwise & |
    """
    let a = 5
    print(a << 39, a << 38, (INT_MAX & 5) + 1, (INT_MAX | 0) + 1, (a >> 1) + INT_MAX)
    """,
    # destructuring and string bytes
    """
    let (p, q) = (INT_MAX, 1)
    print(p + q)
    let s = 0
    for c in "az" { s = s + c * 3 }
    print(s)
    """,
    # nested loops: the inner counter's bound comes from the outer one
    """
    let t = 0
    for i in 0..30 {
        let j = i
        while j < 40 { j = j + 7 }
        t = t + j * i
    }
    print(t)
    let big = INT_MAX - 50
    for i in 0..3 {
        let j = big
        while j < INT_MAX - 10 { j = j + 7 }
        print(j + 9, j + 20)
    }
    """,
    # a running average: x's bound grows, is widened to the end of the range, then shrinks back by half each
    # round; the fixpoint has to be found on the widened state, or the analysis never converges
    """
    fn avg_walk(n) {
        let x = 0
        for i in 0..n { x = (x + 1000) / 2 }
        return x
    }
    print(avg_walk(0), avg_walk(1), avg_walk(5), avg_walk(100))
    fn two(n) {
        let a = 0
        let b = INT_MAX
        for i in 0..n {
            a = (a + 3) / 2
            b = b / 3 + 1
        }
        return a + b
    }
    print(two(0), two(1), two(4), two(60))
    """,
]


@pytest.mark.parametrize("src", EDGES)
def test_edges_match_interpreter(src, tmp_path):
    same(src, tmp_path)


def test_wraps_where_not_proven(tmp_path):
    out = same("let i = INT_MAX - 1\nwhile i < INT_MAX { i = i + 1 }\nprint(i + 1)\n", tmp_path)
    assert out == f"{-6078832729528464400}\n"


def test_elided_where_proven():
    src = """
fn count(l) {
    let n = 0
    for i in 0..len(l) { n = n + i * 2 + 1 }
    let k = 0
    while k < len(l) { k = k + 1 }
    let j = 0
    while j < 1000 { j = j + 3 }
    return n + k
}
print(count([1, 2]))
"""
    # i * 2, k + 1 and j + 3 are proven; (n + i * 2) + 1, its n + i * 2 and n + k are not
    assert checks(src, "_f_count") == 3


def test_std_hot_loops_have_no_checks():
    src = 'let m = map_new()\nmap_set(m, 1, 2)\nprint(map_get_or(m, 1, 0), find("abc", "c"))\n'
    asm = compile_source(src)
    # (arithmetic on parameters, like _find_from's n - m + 1, stays checked: the analysis is per function)
    for fn in ("_find_",):
        body = re.search(rf"\n(_f_std\.\w+\.{fn[:-1]}(_\d+)?):\n(.*?)\nLend\1:", asm, re.S)
        assert body is not None, fn
        assert not re.search(r"bl _rt_(add|sub|mul)\n", body.group(3)), fn


def test_fuzz_bounded_loops(tmp_path):
    """Random loops with counters near the edges, stepped by constants, under random conditions."""
    rng = random.Random(7)
    lines = []
    for k in range(60):
        start = rng.choice(["0", "INT_MAX - 20", "-INT_MAX + 5", "INT_MAX / 2", str(rng.randint(-50, 50))])
        step = rng.choice([1, 2, 7, -1, -3])
        op = rng.choice(["<", "<=", ">", ">=", "!="])
        bound = rng.choice(["INT_MAX", "INT_MAX - 3", "-INT_MAX", "-INT_MAX + 4", "0", "100", str(rng.randint(-100, 100))])
        mult = rng.choice(["1", "2", "3", "1000000007", "-2"])
        lines.append(f"""
fn f{k}() {{
    let i = {start}
    let acc = 0
    let n = 0
    while i {op} {bound} & n < 12 {{
        acc = acc + i * {mult}
        i = i + {step}
        n = n + 1
    }}
    return acc + i + i * {mult}
}}
print(f{k}())""")
    same("\n".join(lines) + "\n", tmp_path)
