"""GF(3) and the trit algebra: gf3_add / gf3_sub / gf3_mul / consensus / accept on trits (all 9 input pairs),
their tvec_* plane formulas against a per-trit reference (random vectors of many lengths), tvec_matches, and
compiled-vs-interpreted output."""

import random
import subprocess

import pytest

from tern import target
from tern import tvec as T
from tern.compiler import build
from tern.interp import Interpreter
from tern.runtime import NEG, POS, ZERO, TernError, trit

TRITS = (NEG, ZERO, POS)
PAIRS = [(a, b) for a in TRITS for b in TRITS]
SIZES = [0, 1, 2, 9, 63, 64, 65, 127, 128, 129, 191, 200, 256, 257, 1000]
needs_arm64 = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)


def gf3(x):
    return {-2: 1, -1: -1, 0: 0, 1: 1, 2: -1}[x]


# the reference tables, written out from the definitions
REF = {
    "gf3_add": lambda a, b: gf3(a + b),
    "gf3_sub": lambda a, b: gf3(a - b),
    "gf3_mul": lambda a, b: a * b,
    "consensus": lambda a, b: a if a == b else 0,
    "accept": lambda a, b: b if a == 0 else a if b == 0 else a if a == b else 0,
}
TABLES = {  # rows a = - 0 +, columns b = - 0 +
    "gf3_add": "+-0 -0+ 0+-",
    "gf3_sub": "0-+ +0- -+0",
    "gf3_mul": "+0- 000 -0+",
    "consensus": "-00 000 00+",
    "accept": "--0 -0+ 0++",
}


def run(src):
    out = []
    Interpreter(out=out.append).run(src)
    return out


def rand_trits(n, rng):
    return [rng.choice(TRITS) for _ in range(n)]


def check_valid(v):
    assert v.p & v.n == 0, "(1, 1) state produced"
    assert v.p >= 0 and v.n >= 0 and (v.p | v.n) >> v.len == 0, "bits set past the length"


# ------------------------------------------------------- interpreter


@pytest.mark.parametrize("name", REF)
def test_trit_tables(name):
    f = T.BUILTINS[name]
    got = " ".join("".join("-0+"[f(a, b).v + 1] for b in TRITS) for a in TRITS)
    assert got == TABLES[name]
    for a, b in PAIRS:
        assert f(a, b) is trit(REF[name](a.v, b.v))


def test_field_laws():
    add, sub, mul = T.gf3_add, T.gf3_sub, T.gf3_mul
    for a, b in PAIRS:
        assert add(a, b) is add(b, a) and mul(a, b) is mul(b, a)
        assert sub(a, b) is add(a, trit(-b.v)) and add(sub(a, b), b) is a
        for c in TRITS:
            assert add(add(a, b), c) is add(a, add(b, c))
            assert mul(a, add(b, c)) is add(mul(a, b), mul(a, c))
    for a in (NEG, POS):  # every nonzero element is its own inverse
        assert mul(a, a) is POS
    assert T.consensus(POS, NEG) is ZERO and T.accept(POS, NEG) is ZERO and T.accept(ZERO, NEG) is NEG


@pytest.mark.parametrize("name", REF)
def test_plane_formula_on_all_pairs(name):
    a = T.from_list([x for x, _ in PAIRS])
    b = T.from_list([y for _, y in PAIRS])
    r = T.BUILTINS[f"tvec_{name}"](a, b)
    check_valid(r)
    assert T.to_list(r) == [trit(REF[name](x.v, y.v)) for x, y in PAIRS]


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("name", REF)
def test_plane_formula_random(name, n):
    rng = random.Random(n * 31 + len(name))
    f = T.BUILTINS[f"tvec_{name}"]
    for _ in range(5):
        xs, ys = rand_trits(n, rng), rand_trits(n, rng)
        r = f(T.from_list(xs), T.from_list(ys))
        check_valid(r)
        assert r.len == n
        assert T.to_list(r) == [trit(REF[name](x.v, y.v)) for x, y in zip(xs, ys)]


def matches_ref(rule, key):
    return all(r is ZERO or r is k for r, k in zip(rule, key))


@pytest.mark.parametrize("n", SIZES)
def test_matches_random(n):
    rng = random.Random(n)
    for _ in range(20):
        rule = rand_trits(n, rng)
        # a key built from the rule (don't-cares filled at random), sometimes with one changed trit
        key = [rng.choice(TRITS) if r is ZERO else r for r in rule]
        if n and rng.random() < 0.5:
            i = rng.randrange(n)
            key[i] = rng.choice([t for t in TRITS if t is not key[i]])
        for k in (key, rand_trits(n, rng)):
            assert (T.tvec_matches(T.from_list(rule), T.from_list(k)).v == 1) == matches_ref(rule, k)


def test_errors():
    with pytest.raises(TernError, match=r"gf3_add\(\) needs trits, got int"):
        run("print(gf3_add(1, '+'))")
    with pytest.raises(TernError, match=r"accept\(\) needs trits, got logic"):
        run("print(accept(true, '+'))")
    with pytest.raises(TernError, match=r"tvec_gf3_mul\(\) on tvecs of lengths 3 and 4"):
        run("print(tvec_gf3_mul(tvec_zeros(3), tvec_zeros(4)))")
    with pytest.raises(TernError, match=r"tvec_matches\(\) needs a tvec"):
        run("print(tvec_matches(['+'], tvec_zeros(1)))")


def test_interpreter_program():
    assert run("""
let x = tvec(['-', '-', '-', '0', '0', '0', '+', '+', '+'])
let y = tvec(['-', '0', '+', '-', '0', '+', '-', '0', '+'])
print(tvec_gf3_add(x, y), tvec_gf3_sub(x, y), tvec_gf3_mul(x, y))
print(tvec_consensus(x, y), tvec_accept(x, y), tvec_matches(x, x), tvec_matches(y, x))
print(gf3_add('+', '+'), gf3_mul('-', '-'), consensus('+', '-'), accept('0', '-'))
""") == ["<tvec 9:+-0-0+0+-> <tvec 9:0-++0--+0> <tvec 9:+0-000-0+>",
         "<tvec 9:-0000000+> <tvec 9:--0-0+0++> true false",
         "'-' '+' '0' '-'"]


# ------------------------------------------------------- compiled vs interpreted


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
    r = subprocess.run(["perl", "-e", f"alarm {20 * target.TIME_SCALE}; exec @ARGV", str(exe)], capture_output=True,
                       text=True, timeout=30 * target.TIME_SCALE)
    return r.stdout, r.returncode


PRELUDE = """
let seed = 12345
fn next() { seed = (seed * 1103515245 + 12345) % 2147483648; return seed }
fn rand_list(n) {
    let xs = []
    for i in 0..n { push(xs, match next() % 3 { 0 => '0', 1 => '+', _ => '-' }) }
    return xs
}
# per-trit reference of every op, compared with the plane op; prints a digest of the result
fn check(n) {
    let xs = rand_list(n)
    let ys = rand_list(n)
    let a = tvec(xs)
    let b = tvec(ys)
    let r = [tvec_gf3_add(a, b), tvec_gf3_sub(a, b), tvec_gf3_mul(a, b), tvec_consensus(a, b), tvec_accept(a, b)]
    let bad = 0
    for i in 0..n {
        let want = [gf3_add(xs[i], ys[i]), gf3_sub(xs[i], ys[i]), gf3_mul(xs[i], ys[i]), consensus(xs[i], ys[i]),
                    accept(xs[i], ys[i])]
        for k in 0..5 {
            if r[k][i] != want[k] { bad = bad + 1 }
        }
    }
    let line = format("{} bad={}", n, bad)
    for k in 0..5 { line = line + format(" {}/{}/{}", tvec_count(r[k], '-'), tvec_count(r[k], '+'), tvec_int(r[k])) }
    print(line)
    # matches: a rule against itself with don't-cares filled, and against the other vector
    let key = []
    for i in 0..n { push(key, match xs[i] { '0' => ys[i], '+' => '+', '-' => '-' }) }
    print(tvec_matches(a, tvec(key)), tvec_matches(a, b), tvec_matches(tvec_consensus(a, b), a),
          tvec_gf3_sub(tvec_gf3_add(a, b), b) == a, tvec_gf3_mul(a, a) == tvec_gf3_mul(-a, -a))
}
"""

PROGRAMS = [
    """
    let ts = ['-', '0', '+']
    for a in ts {
        for b in ts { print(a, b, gf3_add(a, b), gf3_sub(a, b), gf3_mul(a, b), consensus(a, b), accept(a, b)) }
    }
    """,
    # parallel bodies may call the trit ops and tvec_matches (pure, no allocation)
    """
    let x = tvec(['-', '-', '-', '0', '0', '0', '+', '+', '+'])
    let y = tvec(['-', '0', '+', '-', '0', '+', '-', '0', '+'])
    let rules = [x, y, tvec_consensus(x, y), tvec_zeros(9)]
    let s = parallel sum i in 0..9 { int(gf3_add(gf3_mul(x[i], y[i]), accept(x[i], consensus(x[i], y[i])))) }
    let first = parallel min r in 0..4 {
        let hit = 4
        if tvec_matches(rules[r], y) { hit = r }
        hit
    }
    print(s, first)
    """,
    # errors exit with status 1 after earlier output
    "print(1)\nprint(tvec_gf3_add(tvec_zeros(3), tvec_zeros(4)))",
    "print(1)\nprint(tvec_accept(tvec_zeros(129), tvec_zeros(128)))",
    "print(1)\nprint(tvec_matches(tvec_zeros(64), tvec_zeros(65)))",
]


@needs_arm64
@pytest.mark.parametrize("src", PROGRAMS)
def test_programs(src, tmp_path):
    src = PRELUDE + src
    assert native(src, tmp_path) == interpret(src)


@needs_arm64
def test_sizes_differential(tmp_path):
    src = PRELUDE + "\n".join(f"check({n})" for n in SIZES)
    out = native(src, tmp_path)
    assert out == interpret(src)
    lines = [line for line in out[0].splitlines() if " bad=" in line]
    assert out[1] == 0 and len(lines) == len(SIZES) and all(" bad=0 " in line for line in lines)
