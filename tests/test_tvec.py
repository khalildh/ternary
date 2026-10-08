"""Packed trit vectors: interpreter semantics, then compiled-vs-interpreted output."""

import platform
import random
import shutil
import subprocess

import pytest

from tern import tvec as T
from tern.compiler import build
from tern.interp import Interpreter
from tern.runtime import INT_MAX, NEG, POS, ZERO, TernError, rotate, trit

SIZES = [0, 1, 127, 128, 129, 1000]
needs_arm64 = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)


def run(src):
    out = []
    Interpreter(out=out.append).run(src)
    return out


def rand_trits(n, seed):
    rng = random.Random(seed)
    return [rng.choice((NEG, ZERO, POS)) for _ in range(n)]


def check_valid(v):
    assert v.p & v.n == 0, "(1, 1) state produced"
    assert (v.p | v.n) >> v.len == 0, "bits set past the length"


# ------------------------------------------------------- interpreter


def test_kleene_tables_elementwise():
    pairs = [(a, b) for a in (NEG, ZERO, POS) for b in (NEG, ZERO, POS)]
    a = T.from_list([x for x, _ in pairs])
    b = T.from_list([y for _, y in pairs])
    for op, f in (("&", min), ("|", max)):
        r = T.binary(op, a, b)
        check_valid(r)
        assert T.to_list(r) == [trit(f(x.v, y.v)) for x, y in pairs]


def test_negate_and_rotate_cycle():
    v = T.from_list([NEG, ZERO, POS])
    assert T.to_list(T.negate(v)) == [POS, ZERO, NEG]
    assert T.to_list(T.rotate(v)) == [ZERO, POS, NEG]
    r3 = T.rotate(T.rotate(T.rotate(v)))
    assert T.to_list(r3) == T.to_list(v)


@pytest.mark.parametrize("n", SIZES)
def test_sizes_against_reference(n):
    xs, ys = rand_trits(n, n), rand_trits(n, n + 1)
    a, b = T.from_list(xs), T.from_list(ys)
    cases = [
        (T.binary("&", a, b), [trit(min(x.v, y.v)) for x, y in zip(xs, ys)]),
        (T.binary("|", a, b), [trit(max(x.v, y.v)) for x, y in zip(xs, ys)]),
        (T.negate(a), [trit(-x.v) for x in xs]),
        (T.rotate(a), [trit(rotate(x.v)) for x in xs]),
        (T.rotate(T.rotate(T.rotate(a))), xs),
        (T.zeros(n), [ZERO] * n),
    ]
    for v, want in cases:
        check_valid(v)
        assert v.len == n and T.to_list(v) == want
    for t in (NEG, ZERO, POS):
        assert T.count(a, t) == xs.count(t)
    assert T.all_(a) == trit(min((x.v for x in xs), default=1))
    assert T.any_(a) == trit(max((x.v for x in xs), default=-1))
    for i in (0, n // 2, n - 1):
        if 0 <= i < n:
            assert T.get(a, i) == xs[i]


def test_int_round_trip():
    for x in (0, 1, -1, 19, -123456789, INT_MAX, -INT_MAX):
        v = T.of_int(x)
        check_valid(v)
        assert v.len == 40 and T.to_int(v) == x
    assert T.to_int(T.negate(T.of_int(55))) == -55
    assert T.to_int(T.from_list([POS] * 41)) == INT_MAX  # trits past the 40th are dropped


def test_show_and_language_ops():
    out = run("""
    let a = tvec(['+', '0', '-'])
    let b = tvec(['-', '+', '0'])
    print(a, -a, rot a, a & b, a | b, len(a), tvec_len(a), tvec_get(a, 2))
    print(tvec_zeros(0), tvec_zeros(65), tvec_of(19), tvec_int(tvec_of(19)))
    print(tvec_count(a, '0'), tvec_all(a), tvec_any(a), tvec_all(tvec_zeros(0)), tvec_any(tvec_zeros(0)))
    print(tvec_list(a))
    """)
    assert out == [
        "<tvec 3:+0-> <tvec 3:-0+> <tvec 3:-+0> <tvec 3:-0-> <tvec 3:++0> 3 3 '-'",
        "<tvec 0:> <tvec 65:" + "0" * 64 + "...> <tvec 40:+0-+" + "0" * 36 + "> 19",
        "1 '-' '+' '+' '-'",
        "['+', '0', '-']",
    ]


@pytest.mark.parametrize("src, msg", [
    ("tvec(['+']) & tvec(['+', '-'])", "lengths 1 and 2"),
    ("tvec(['+']) | tvec_zeros(0)", "lengths 1 and 0"),
    ("tvec_get(tvec_zeros(3), 3)", "out of range"),
    ("tvec_zeros(0 - 1)", "negative length"),
    ("tvec([1, 2])", "list of trits"),
    ("tvec(['+']) + tvec(['+'])", "not defined on tvecs"),
    ("tvec(['+']) & '+'", "between tvec and trit"),
])
def test_errors(src, msg):
    with pytest.raises(TernError, match=msg):
        run(src)


# ------------------------------------------------- compiled vs interpreted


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
    r = subprocess.run(["perl", "-e", "alarm 20; exec @ARGV", str(exe)], capture_output=True, text=True, timeout=30)
    return r.stdout, r.returncode


# Builds pseudo-random vectors with an LCG so both implementations see the same data.
PRELUDE = """
let seed = 12345
fn next() { seed = (seed * 1103515245 + 12345) % 2147483648; return seed }
fn rand_tvec(n) {
    let xs = []
    let i = 0
    while i < n {
        push(xs, match next() % 3 { 0 => '0', 1 => '+', _ => '-' })
        i = i + 1
    }
    return tvec(xs)
}
fn counts(v) { print(len(v), tvec_count(v, '-'), tvec_count(v, '0'), tvec_count(v, '+'), tvec_all(v), tvec_any(v)) }
fn same(a, b) {
    let i = 0
    while i < len(a) {
        if tvec_get(a, i) != tvec_get(b, i) { return '-' }
        i = i + 1
    }
    return '+'
}
"""

PROGRAMS = [
    # Kleene tables per element, negate, rotate, show
    """
    let a = tvec(['-', '-', '-', '0', '0', '0', '+', '+', '+'])
    let b = tvec(['-', '0', '+', '-', '0', '+', '-', '0', '+'])
    print(a & b, a | b, -a, rot a, rot rot a, rot rot rot a, -(-b))
    print(tvec_list(a & b)[4], len(tvec_list(b)), tvec_int(a), tvec_int(b))
    """,
    # ints <-> vectors; trit-wise ops on tvec_of agree with trit-wise ops on ints
    """
    let xs = [0, 1, -1, 19, 55, -123456789, INT_MAX, -INT_MAX, 3 * 3 * 3 * 3 * 3 * 3 * 3 * 3]
    let i = 0
    while i < len(xs) {
        let j = 0
        while j < len(xs) {
            let a = tvec_of(xs[i])
            let b = tvec_of(xs[j])
            print(tvec_int(a & b) == (xs[i] & xs[j]), tvec_int(a | b) == (xs[i] | xs[j]), tvec_int(rot a) == rot xs[i], tvec_int(-a) == -xs[i])
            j = j + 1
        }
        print(tvec_of(xs[i]), tvec_int(tvec_of(xs[i])))
        i = i + 1
    }
    """,
    # reductions on empty / all-equal vectors, sharing after negation
    """
    let e = tvec_zeros(0)
    counts(e); counts(-e); counts(rot e); print(e, e & e, rot e)
    let z = tvec_zeros(200)
    counts(z); counts(rot z); counts(rot rot z); counts(-(rot z))
    let a = rot z
    let n = -a
    counts(a); counts(n & a); counts(n | a)
    """,
    # errors exit with status 1 after earlier output
    "print(1)\nprint(tvec_zeros(3) & tvec_zeros(4))",
    "print(1)\nprint(tvec_zeros(129) | tvec_zeros(128))",
    "print(tvec_get(tvec_zeros(5), 5))",
    "print(tvec_get(tvec_zeros(5), 0 - 1))",
    "print(tvec_zeros(0 - 1))",
]


@needs_arm64
@pytest.mark.parametrize("src", PROGRAMS)
def test_programs(src, tmp_path):
    src = PRELUDE + src
    assert native(src, tmp_path) == interpret(src)


@needs_arm64
@pytest.mark.parametrize("n", SIZES)
def test_sizes_differential(n, tmp_path):
    src = PRELUDE + f"""
    let a = rand_tvec({n})
    let b = rand_tvec({n})
    print(a); print(b); print(a & b); print(a | b); print(-a); print(rot a); print(rot rot b)
    counts(a); counts(b); counts(a & b); counts(a | b); counts(-a); counts(rot a); counts(rot rot a)
    print(same(rot rot rot a, a), same(-(-a), a), same(a & a, a), same(a | -a, -(a & -a)))
    print(tvec_int(a), tvec_int(rot b), tvec_all(a | rot a | rot rot a), tvec_any(a & rot a & rot rot a))
    if {n} > 0 {{ print(tvec_get(a, 0), tvec_get(a, {n} - 1), tvec_get(a & b, {n} / 2)) }}
    """
    out = native(src, tmp_path)
    assert out == interpret(src)
    assert out[1] == 0
