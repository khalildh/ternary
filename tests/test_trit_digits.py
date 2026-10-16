"""Digit access on ints (trit_at, with_trit, trit_weight, trit_len) and tfloat parts (tfloat_parts,
tfloat_from_parts): the interpreter's builtins (tern/numbers.py) against references built from
tvec_of / tern(), and compiled code (tern/rt_numbers.c) against the interpreter."""

import random
import subprocess
from fractions import Fraction

import pytest

from tern import numbers as N
from tern import target
from tern import tvec
from tern.interp import Interpreter
from tern.runtime import INT_MAX, NEG, POS, ZERO, TernError, to_ternary

TRITS = (NEG, ZERO, POS)
EDGES = [0, 1, -1, 2, -2, INT_MAX, -INT_MAX, INT_MAX - 1, -INT_MAX + 1, 3**39, -3**39, (3**39 - 1) // 2,
         (3**39 + 1) // 2, -(3**39 + 1) // 2, 3**20, -3**20, (3**20 - 1) // 2, 2**62, -2**62, 2**31, -2**63 // 4]


def ref_digits(n):
    """The 40 balanced digits of n, least significant first, from tvec_of (checked against tern())."""
    ds = [t.v for t in tvec.BUILTINS["tvec_list"](tvec.BUILTINS["tvec_of"](n))]
    text = to_ternary(n)[2:]
    assert ds == ([{"+": 1, "0": 0, "-": -1}[c] for c in reversed(text)] + [0] * 40)[:40]
    return ds


def values():
    rnd = random.Random(40)
    return [*range(-3**6, 3**6 + 1), *EDGES, *(rnd.randint(-INT_MAX, INT_MAX) for _ in range(1500))]


def test_int_digits_against_tvec_of():
    for n in values():
        ds = ref_digits(n)
        for i in range(40):
            assert N.trit_at(n, i).v == ds[i], (n, i)
            for t in TRITS:
                want = ds[:]
                want[i] = t.v
                assert N.with_trit(n, i, t) == sum(d * 3**k for k, d in enumerate(want)), (n, i, t)
        assert N.trit_weight(n) == sum(1 for d in ds if d), n
        assert N.trit_len(n) == (0 if n == 0 else len(to_ternary(n)) - 2), n
        assert N.trit_len(n) == max((i + 1 for i, d in enumerate(ds) if d), default=0)


def test_int_digit_errors():
    for bad in (-1, 40, 41, INT_MAX, -INT_MAX):
        with pytest.raises(TernError, match=rf"trit_at\(\): digit {bad} out of range 0\.\.39"):
            N.trit_at(5, bad)
        with pytest.raises(TernError, match=rf"with_trit\(\): digit {bad} out of range 0\.\.39"):
            N.with_trit(5, bad, POS)
    with pytest.raises(TernError, match="with_trit.*needs a trit"):
        N.with_trit(5, 0, 1)
    with pytest.raises(TernError, match=r"trit_weight\(\) got float"):
        N.trit_weight(1.5)


def canonical(m, e):
    return (m == 0 and e == 0) or m % 3 != 0


def test_tfloat_parts_round_trip():
    rnd = random.Random(3)
    xs = [N.tfloat(s) for s in ("0", "1", "-1", "18", "0.5", "-0.5", "1/3", "2/3", "1e30", "-7e-25", "0t+-.0+",
                                "123456789012345678901234567890", str(INT_MAX), str(-INT_MAX), str(3**45), "1/7")]
    xs += [N.TFloat.from_fraction(Fraction(rnd.randint(-10**25, 10**25), rnd.randint(1, 10**20))) for _ in range(500)]
    for x in xs:
        m, e = N.tfloat_parts(x)
        assert canonical(m, e) and abs(m) <= INT_MAX and m * Fraction(3) ** e == x.exact()
        y = N.tfloat_from_parts(m, e)
        assert y == x and (y.m, y.e) == (m, e)
    for _ in range(500):
        m, e = rnd.randint(-INT_MAX, INT_MAX) // 3 ** rnd.randint(0, 5) * 3 ** rnd.randint(0, 5), rnd.randint(-60, 60)
        x = N.tfloat_from_parts(m, e)
        assert x.exact() == m * Fraction(3) ** e  # exact: every int is a mantissa
        assert N.tfloat_parts(x) == (x.m, x.e) and canonical(x.m, x.e)
    assert N.tfloat_parts(N.tfloat_from_parts(0, 9)) == (0, 0)
    assert N.tfloat_parts(N.tfloat_from_parts(-3**39, 2)) == (-1, 41)
    assert N.tfloat_parts(N.tfloat_from_parts(3**39, INT_MAX - 39)) == (1, INT_MAX)
    with pytest.raises(TernError, match=r"tfloat_from_parts\(\): exponent 6078832729528464401 .* out of the int range"):
        N.tfloat_from_parts(3, INT_MAX)
    with pytest.raises(TernError, match=r"tfloat_parts\(\) got rational"):
        N.tfloat_parts(N.rational(1, 3))


def run(src):
    out = []
    try:
        Interpreter(out=out.append).run(src)
        code = 0
    except TernError:
        code = 1
    return "".join(line + "\n" for line in out), code


# A tern program checking the builtins against tvec_of / tern() itself, and printing a digest of
# results (for the differential test); the same in both implementations.
PROGRAM = """
fn ref_len(n) {
    if n == 0 { return 0 }
    return len(tern(n)) - 2
}
fn check(n) {
    let v = tvec_of(n)
    let w = 0
    for i in 0..40 {
        assert_eq(trit_at(n, i), v[i])
        if v[i] != '0' { w = w + 1 }
    }
    assert_eq(trit_weight(n), w)
    assert_eq(trit_len(n), ref_len(n))
    for i in [0, 1, 7, 19, 20, 38, 39] {
        for t in ['-', '0', '+'] {
            let u = v
            u[i] = t
            assert_eq(with_trit(n, i, t), tvec_int(u))
        }
    }
    return format("{} {} {} {} {}", trit_weight(n), trit_len(n), with_trit(n, 39, '+'), with_trit(n, 0, '-'),
                  trit_at(n, 39))
}
let lines = []
for n in -729..730 { push(lines, check(n)) }
rand_seed(9)
for k in 0..300 { push(lines, check(rand_int(-INT_MAX, INT_MAX))) }
for n in [INT_MAX, -INT_MAX, INT_MAX - 1, -INT_MAX + 1, 4052555153018976267, -4052555153018976267,
          2026277576509488133, 2026277576509488134, -2026277576509488134] {
    push(lines, check(n))
}
print(len(lines), lines[0], lines[729], lines[1458], lines[1600])
print(lines[1759], lines[1760], lines[1761], lines[1767])
let h = 0
for s in lines { h = h * 31 + len(s) }
print(h)
let x = tfloat(1)
for k in 0..60 {
    let (m, e) = tfloat_parts(x)
    assert(tfloat_from_parts(m, e) == x, "round trip")
    if k % 15 == 0 { print(m, e, tfloat_from_parts(m * 9, e - 2)) }
    x = x / tfloat(7) + tfloat(k)
}
print(tfloat_parts(tfloat(0)), tfloat_parts(tfloat(-18)), tfloat_parts(tfloat(1) / tfloat(2)), tfloat_from_parts(0, 5))
print(tfloat_parts(tfloat_from_parts(-INT_MAX, -INT_MAX)), tfloat_parts(tfloat_from_parts(3, INT_MAX - 1)))
"""

def test_program_interpreted():
    out, code = run(PROGRAM)
    assert code == 0, out
    first = out.splitlines()[0].split()
    assert first[0] == "1768"
    assert out.splitlines()[-1] == "(-6078832729528464400, -6078832729528464400) (1, 6078832729528464400)"


ERRORS = [
    ("print(trit_at(5, 40))", "1:14: trit_at(): digit 40 out of range 0..39"),
    ("print(with_trit(5, -1, '+'))", "1:16: with_trit(): digit -1 out of range 0..39"),
    ("print(tfloat_from_parts(9, INT_MAX))", "1:24: tfloat_from_parts(): exponent 6078832729528464402 (after normalizing the "
                                             "mantissa) is out of the int range"),
]


@pytest.mark.parametrize("src,msg", ERRORS)
def test_errors_interpreted(src, msg):
    with pytest.raises(TernError) as e:
        Interpreter(out=lambda s: None).run(src)
    assert str(e.value) == msg


@pytest.mark.parametrize("src,err", [
    ("print(trit_at(1, '+'))", "1:18: type mismatch: trit vs int"),
    ("print(with_trit(1, 2, 3))", "1:23: type mismatch: int vs trit"),
    ("print(tfloat_parts(1.5))", "1:20: type mismatch: float vs tfloat"),
    ("print(tfloat_from_parts(1, tfloat(2)))", "1:34: type mismatch: tfloat vs int"),
    ("let (a, b) = tfloat_parts(tfloat(3))\nprint(a + 1.0)", "type mismatch"),
])
def test_type_errors(src, err):
    from tern.compiler import compile_source

    with pytest.raises(TernError, match=err):
        compile_source(src)


needs_native = pytest.mark.skipif(
    not target.RUNS_COMPILED, reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)")


def native(src, tmp_path):
    from tern.compiler import build

    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run(["perl", "-e", f"alarm {60 * target.TIME_SCALE}; exec @ARGV", str(exe)],
                       capture_output=True, text=True)
    return r.stdout, r.returncode, r.stderr


@needs_native
def test_program_compiled(tmp_path):
    out, code, err = native(PROGRAM, tmp_path)
    assert (out, code) == run(PROGRAM), err


@needs_native
@pytest.mark.parametrize("src,msg", ERRORS)
def test_errors_compiled(src, msg, tmp_path):
    out, code, err = native(src, tmp_path)
    assert code == 1 and msg in err, err


@pytest.mark.parametrize("src,msg", ERRORS)
def test_error_hints(src, msg):
    from tern import diagnostics as D

    assert D.hint_for(msg.split(": ", 1)[1])
