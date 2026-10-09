"""Packed trit vectors: interpreter semantics, then compiled-vs-interpreted output."""

import platform
import random
import shutil
import subprocess

import numpy as np
import pytest

from tern import tvec as T
from tern.compiler import build
from tern.interp import Interpreter
from tern.runtime import FALSE, INT_MAX, NEG, POS, TRUE, ZERO, TernError, bdivmod, logic, rotate, trit, wrap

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
    assert T.all_(a) == logic(min((x.v for x in xs), default=1))
    assert T.any_(a) == logic(max((x.v for x in xs), default=-1))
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
        "1 false true true false",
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
        if tvec_get(a, i) != tvec_get(b, i) { return false }
        i = i + 1
    }
    return true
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


# ------------------------------------------- indexing and equality


def test_index_and_equality_interpreted():
    out = run("""
    let a = tvec(['+', '0', '-'])
    print(a[0], a[1], a[2], (-a)[0], (rot a)[2], tvec_of(19)[3])
    print(a == a, a != a, a == -a, a != -a, tvec_zeros(0) == tvec_zeros(0), tvec_zeros(0) != tvec_zeros(0))
    print(a == tvec(['+', '0', '-']), a == tvec(['+', '0', '0']), rot rot rot a == a)
    if a != rot a { print("ne") }
    """)
    assert out == ["'+' '0' '-' '-' '0' '+'", "true false false true true false", "true false true", "ne"]


@pytest.mark.parametrize("n", SIZES)
def test_equality_sizes(n):
    xs = rand_trits(n, 7 * n + 3)
    a = T.from_list(xs)
    assert T.binary("==", a, T.from_list(list(xs))) is TRUE
    assert T.binary("!=", a, T.from_list(list(xs))) is FALSE
    for k in {0, 62, 63, 64, 65, 126, 127, 128, n - 1} - {-1}:
        if k >= n:
            continue
        for d in (1, 2):  # every other trit value at position k
            ys = list(xs)
            ys[k] = trit(rotate(rotate(ys[k].v)) if d == 2 else rotate(ys[k].v))
            b = T.from_list(ys)
            assert T.binary("==", a, b) is FALSE and T.binary("!=", a, b) is TRUE
    interp = Interpreter()
    assert [interp.index(a, i, None) for i in range(n)] == xs


@pytest.mark.parametrize("src, msg", [
    ("tvec_zeros(3)[3]", "index 3 out of range for length 3"),
    ("tvec_zeros(3)[0 - 1]", "index -1 out of range"),
    ("tvec_zeros(0)[0]", "out of range for length 0"),
    ("tvec_zeros(3)['+']", "index must be an int"),
    ("[1, 2][0 - 1]", "index -1 out of range"),  # lists have no negative indices either
    ("tvec_zeros(3) == tvec_zeros(4)", "'==' on tvecs of lengths 3 and 4"),
    ("tvec_zeros(0) != tvec_zeros(1)", "'!=' on tvecs of lengths 0 and 1"),
    ("tvec_zeros(3) <=> tvec_zeros(3)", "'<=>' is not defined on tvecs"),
    ("tvec_zeros(3) < tvec_zeros(4)", "'<' is not defined on tvecs"),
    ("tvec_zeros(3) == '0'", "between tvec and trit"),
])
def test_index_equality_errors(src, msg):
    with pytest.raises(TernError, match=msg):
        run(src)


@pytest.mark.parametrize("src", ["print(tvec_zeros(3) <=> tvec_zeros(3))", "print(tvec_zeros(3) < tvec_zeros(3))",
                                 "print(tvec_zeros(3) == '0')"])
def test_compiler_rejects(src, tmp_path):
    with pytest.raises(TernError):
        build(src, tmp_path / "prog")


EQ_PRELUDE = """
fn flip(v, k, steps) {
    let xs = []
    let i = 0
    while i < len(v) {
        let t = v[i]
        if i == k { t = rot t }
        if i == k { if steps == 2 { t = rot t } }
        push(xs, t)
        i = i + 1
    }
    return tvec(xs)
}
fn eqs(a, b) { print(a == b, a != b, b == a, b != a) }
"""


@needs_arm64
@pytest.mark.parametrize("n", SIZES)
def test_index_equality_differential(n, tmp_path):
    ks = sorted(k for k in {0, 1, 62, 63, 64, 65, 126, 127, 128, n // 2, n - 2, n - 1} if 0 <= k < n)
    flips = "\n".join(f"eqs(a, flip(a, {k}, 1)); eqs(a, flip(a, {k}, 2)); print(flip(a, {k}, 1)[{k}])" for k in ks)
    src = PRELUDE + EQ_PRELUDE + f"""
    let a = rand_tvec({n})
    let b = flip(a, 0 - 1, 1)
    eqs(a, a); eqs(a, b); eqs(a, -(-a)); eqs(a, rot rot rot a); eqs(rot a, a); eqs(a & b, a | b)
    eqs(tvec_zeros({n}), -tvec_zeros({n})); eqs(rot tvec_zeros({n}), -(rot rot tvec_zeros({n})))
    if a == b {{ print("same") }} else {{ print("diff") }}
    if a != rot a {{ print("rot differs") }}
    let i = 0
    let s = 0
    while i < len(a) {{
        s = s + int(a[i]) * (i % 7 + 1)
        if a[i] != tvec_get(a, i) {{ print("bad", i) }}
        i = i + 1
    }}
    print(s)
    {flips}
    """
    out = native(src, tmp_path)
    assert out == interpret(src)
    assert out[1] == 0


@needs_arm64
@pytest.mark.parametrize("src", [
    "print(1)\nprint(tvec_zeros(5)[5])",
    "print(tvec_zeros(5)[0 - 1])",
    "print(tvec_zeros(0)[0])",
    "print(tvec_zeros(1000)[1000])",
    "print(1)\nprint(tvec_zeros(3) == tvec_zeros(4))",
    "print(tvec_zeros(128) != tvec_zeros(129))",
])
def test_index_equality_errors_differential(src, tmp_path):
    assert native(src, tmp_path) == interpret(src)


# ------------------------------------------------------------- tvec_dot


@pytest.mark.parametrize("n", SIZES + [300000])
def test_dot_reference(n):
    xs, ys = rand_trits(n, 11 * n + 1), rand_trits(n, 13 * n + 2)
    assert T.dot(T.from_list(xs), T.from_list(ys)) == sum(x.v * y.v for x, y in zip(xs, ys))


def test_dot_errors():
    with pytest.raises(TernError, match="tvec_dot.. on tvecs of lengths 3 and 4"):
        run("print(tvec_dot(tvec_zeros(3), tvec_zeros(4)))")


def dot_expected(n):
    """What the program in test_dot_differential prints, computed directly: the interpreter's
    push loop for two vectors of 262221 trits takes 10-20 s. Same LCG and trit order as PRELUDE;
    the interpreter itself is compared on the smaller sizes."""
    seed, ts = 12345, []
    for _ in range(2 * n):  # tern's * and + wrap to 40 trits, % is balanced (tern/runtime.py)
        seed = bdivmod(wrap(wrap(seed * 1103515245) + 12345), 2147483648)[1]
        ts.append(bdivmod(seed, 3)[1])  # match next() % 3 { 0 => '0', 1 => '+', _ => '-' }
    a, b = np.array(ts[:n], np.int64), np.array(ts[n:], np.int64)
    rot = lambda v: np.where(v == 1, -1, v + 1)  # noqa: E731  ('-' -> '0' -> '+' -> '-')
    dot = lambda x, y: int(x @ y)  # noqa: E731
    ones = np.ones(n, np.int64)  # rot rot rot (a | rot a | rot rot a): each trit's max over its rotations
    line1 = [dot(a, b), dot(a, a), dot(a, -a), dot(ones, ones), dot(np.minimum(a, b), rot(b))]
    s = [dot(a, b), dot(b, b), dot(-a, b)]
    line2 = s + [dot(a, a) + dot(b, a) + dot(-a, a)]
    return " ".join(map(str, line1)) + "\n" + " ".join(map(str, line2)) + "\n", 0


@needs_arm64
@pytest.mark.parametrize("n", SIZES + [262144 + 77])
def test_dot_differential(n, tmp_path):
    # > 2048 chunks (262144 trits) exercises the u16 accumulator flush in rt_tvec_dot
    src = PRELUDE + f"""
    let a = rand_tvec({n})
    let b = rand_tvec({n})
    let ones = rot rot rot (a | rot a | rot rot a)
    print(tvec_dot(a, b), tvec_dot(a, a), tvec_dot(a, -a), tvec_dot(ones, ones), tvec_dot(a & b, rot b))
    let db = [a, b, -a]
    let s = ints_zeros(3)
    parallel for i in 0..3 {{ s[i] = tvec_dot(db[i], b) }}
    print(s[0], s[1], s[2], parallel sum i in 0..3 {{ tvec_dot(db[i], a) }})
    """
    out = native(src, tmp_path)
    assert out == (interpret(src) if n <= 1000 else dot_expected(n))
    if n <= 1000:
        assert out == dot_expected(n)  # (the direct computation agrees with the interpreter)
    assert out[1] == 0
