"""tvec building, rotation, distance and search builtins (tvec_concat / repeat / reverse / rotl / rotr /
hamming / agree / sum / find): the interpreter against per-trit references, then compiled vs interpreted
(the plane / word-level code in tern/rt_tvec.c)."""

import random
import subprocess

import pytest

from tern import target
from tern import tvec as T
from tern.compiler import build
from tern.interp import Interpreter
from tern.runtime import INT_MAX, NEG, POS, ZERO, TernError

SIZES = [0, 1, 2, 63, 64, 65, 127, 128, 129, 200, 1000]
SHIFTS = [0, 1, 2, 63, 64, 65, -1, -64, -65, 199, 200, 201, 1000, -1001, INT_MAX, -INT_MAX]
needs_arm64 = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)


def run(src):
    out = []
    Interpreter(out=out.append).run(src)
    return out


def rand_trits(n, seed, zeros=1):
    rng = random.Random(seed)
    return [rng.choice((NEG, POS) + (ZERO,) * zeros) for _ in range(n)]


def check(v, want):
    assert v.p & v.n == 0, "(1, 1) state produced"
    assert (v.p | v.n) >> v.len == 0, "bits set past the length"
    assert v.len == len(want) and T.to_list(v) == want


# ------------------------------------------------------- interpreter vs per-trit references


@pytest.mark.parametrize("n", SIZES)
def test_reference(n):
    for seed in range(4):
        xs, ys = rand_trits(n, 7 * n + seed, zeros=seed), rand_trits(n, 11 * n + seed, zeros=3 - seed)
        a, b = T.from_list(xs), T.from_list(ys)
        assert T.hamming(a, b) == sum(x != y for x, y in zip(xs, ys))
        assert T.hamming(a, a) == 0 and T.hamming(a, T.negate(a)) == n - xs.count(ZERO)
        assert T.agree(a, b) == sum(x == y and x != ZERO for x, y in zip(xs, ys))
        assert T.agree(a, a) == n - xs.count(ZERO)
        assert T.sum_(a) == sum(x.v for x in xs)
        for t in (NEG, ZERO, POS):
            assert T.find(a, t) == (xs.index(t) if t in xs else -1)
        check(T.reverse(a), xs[::-1])
        check(T.concat(a, b), xs + ys)
        check(T.concat(T.zeros(0), a), xs)
        for m in (0, 1, 63, 65):
            zs = rand_trits(m, m + seed)
            check(T.concat(a, T.from_list(zs)), xs + zs)
        for k in (0, 1, 2, 3, 7):
            check(T.repeat(a, k), xs * k)
        for k in SHIFTS + [n, n - 1, n + 1, -n, 3 * n + 7]:
            kk = k % n if n else 0
            check(T.rotl(a, k), xs[kk:] + xs[:kk])
            check(T.rotr(a, k), (xs[n - kk:] + xs[:n - kk]) if n else [])
            check(T.rotr(T.rotl(a, k), k), xs)


def test_examples():
    out = run("""
    let v = tvec(['+', '0', '-', '-'])
    print(tvec_concat(v, tvec(['+'])), tvec_repeat(tvec(['+', '-']), 3), tvec_reverse(v))
    print(tvec_rotl(v, 1), tvec_rotr(v, 1), tvec_rotl(v, 0 - 5), tvec_rotr(tvec_zeros(0), 7))
    print(tvec_hamming(v, tvec_zeros(4)), tvec_agree(v, -v), tvec_agree(v, v), tvec_sum(v))
    print(tvec_find(v, '-'), tvec_find(v, '0'), tvec_find(tvec_zeros(3), '+'), tvec_find(tvec_zeros(0), '0'))
    print(tvec_repeat(v, 0), tvec_repeat(tvec_zeros(0), INT_MAX), tvec_reverse(tvec_zeros(0)))
    """)
    assert out == [
        "<tvec 5:+0--+> <tvec 6:+-+-+-> <tvec 4:--0+>",
        "<tvec 4:0--+> <tvec 4:-+0-> <tvec 4:-+0-> <tvec 0:>",
        "3 0 3 -1",
        "2 1 -1 -1",
        "<tvec 0:> <tvec 0:> <tvec 0:>",
    ]


def test_value_semantics():
    # results are new vectors: writing to one never shows in its source (rotl by 0 too)
    out = run("""
    let v = tvec(['+', '0', '-'])
    let r = tvec_rotl(v, 0)
    let c = tvec_concat(v, tvec_zeros(0))
    r[0] = '-'
    c[1] = '+'
    print(v, r, c)
    """)
    assert out == ["<tvec 3:+0-> <tvec 3:-0-> <tvec 3:++->"]


@pytest.mark.parametrize("src, msg", [
    ("tvec_hamming(tvec_zeros(3), tvec_zeros(4))", r"tvec_hamming\(\) on tvecs of lengths 3 and 4"),
    ("tvec_agree(tvec_zeros(0), tvec_zeros(1))", r"tvec_agree\(\) on tvecs of lengths 0 and 1"),
    ("tvec_repeat(tvec_zeros(2), 0 - 1)", r"tvec_repeat\(\) got a negative count -1"),
    ("tvec_repeat(tvec_zeros(2), INT_MAX)", r"tvec_repeat\(\) result is too long"),
    ("tvec_find(tvec_zeros(2), 1)", r"tvec_find\(\) needs a trit"),
    ("tvec_rotl([1], 1)", r"tvec_rotl\(\) needs a tvec"),
    ("tvec_rotr(tvec_zeros(2), '+')", r"tvec_rotr\(\) needs an int"),
    ("tvec_sum(3)", r"tvec_sum\(\) needs a tvec"),
])
def test_errors(src, msg):
    with pytest.raises(TernError, match=msg):
        run(f"print({src})")


@pytest.mark.parametrize("src", ["tvec_find(tvec_zeros(2), 1)", "tvec_rotl(tvec_zeros(2), '+')",
                                 "tvec_concat(tvec_zeros(2), [1])", "tvec_sum([1])"])
def test_compiler_rejects(src, tmp_path):
    with pytest.raises(TernError):
        build(f"print({src})", tmp_path / "prog")


def test_parallel_body():
    # the int-valued ones are pure builtins usable in parallel bodies (like tvec_dot)
    out = run("""
    let v = tvec(['+', '0', '-', '-'])
    let nv = -v
    let xs = [v, nv, rot v]
    let s = ints_zeros(3)
    parallel for i in 0..3 { s[i] = tvec_hamming(xs[i], v) + 10 * tvec_agree(xs[i], v) + 100 * tvec_sum(xs[i]) + 1000 * tvec_find(xs[i], '0') }
    print(s[0], s[1], s[2], parallel sum i in 0..3 { tvec_hamming(xs[i], nv) })
    """)
    assert out == ["930 1103 2004 6"]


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
    t = 60 * target.TIME_SCALE
    r = subprocess.run(["perl", "-e", f"alarm {t}; exec @ARGV", str(exe)], capture_output=True, text=True,
                       timeout=t + 10)
    return r.stdout, r.returncode


PRELUDE = """
let seed = 12345
fn next() { seed = (seed * 1103515245 + 12345) % 2147483648; return seed }
fn rand_tvec(n, zeros) {
    let xs = []
    for i in 0..n { push(xs, match next() % (2 + zeros) { 0 => '+', 1 => '-', _ => '0' }) }
    return tvec(xs)
}
fn show(v) { print(len(v), tvec_list(v)) }
"""


@needs_arm64
@pytest.mark.parametrize("n", SIZES)
def test_differential(n, tmp_path):
    shifts = ", ".join(str(k) for k in SHIFTS + [n, n - 1, n + 1, -n, 3 * n + 7])
    src = PRELUDE + f"""
    let a = rand_tvec({n}, 1)
    let b = rand_tvec({n}, 3)
    let z = rand_tvec({n}, 0)
    for v in [a, b, z, rot z, -z] {{
        print(tvec_hamming(v, a), tvec_agree(v, a), tvec_hamming(v, b), tvec_agree(v, b), tvec_sum(v))
        print(tvec_find(v, '-'), tvec_find(v, '0'), tvec_find(v, '+'))
    }}
    show(tvec_reverse(a)); show(tvec_reverse(-b)); show(tvec_concat(a, b)); show(tvec_concat(b, tvec_zeros(0)))
    for m in [0, 1, 63, 64, 65, 200] {{ show(tvec_concat(a, rand_tvec(m, 1))) }}
    for k in [0, 1, 2, 3, 7] {{ show(tvec_repeat(a, k)) }}
    for k in [{shifts}] {{
        show(tvec_rotl(a, k)); show(tvec_rotr(a, k))
        print(tvec_rotr(tvec_rotl(b, k), k) == b, tvec_rotl(a, k) == tvec_rotr(a, 0 - k))
    }}
    let xs = [a, b, -a]
    let s = ints_zeros(3)
    parallel for i in 0..3 {{ s[i] = tvec_hamming(xs[i], b) + 1000 * tvec_agree(xs[i], a) }}
    print(s[0], s[1], s[2], parallel sum i in 0..3 {{ tvec_sum(xs[i]) + tvec_find(xs[i], '0') }})
    """
    out = native(src, tmp_path)
    assert out == interpret(src)
    assert out[1] == 0


@needs_arm64
@pytest.mark.parametrize("src", [
    "print(1)\nprint(tvec_hamming(tvec_zeros(3), tvec_zeros(4)))",
    "print(tvec_agree(tvec_zeros(129), tvec_zeros(128)))",
    "print(tvec_repeat(tvec_zeros(3), 0 - 2))",
    "print(tvec_repeat(tvec_zeros(3), INT_MAX))",
    "print(tvec_repeat(tvec_of(5), 1000), tvec_repeat(tvec_zeros(0), INT_MAX))",
    "let v = tvec_of(19)\nlet w = tvec_rotl(v, 0)\nw[0] = '-'\nlet c = tvec_concat(v, tvec_zeros(0))\nc[1] = '+'\n"
    "print(v, w, c, tvec_reverse(v), tvec_rotr(v, 0 - INT_MAX))",
])
def test_programs(src, tmp_path):
    assert native(src, tmp_path) == interpret(src)
