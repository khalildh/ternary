import random
from fractions import Fraction

import pytest

from tern.interp import Interpreter
from tern.numbers import DECIMAL_DIGITS, TFLOAT_TRITS, Decimal, Rational, TFloat
from tern.runtime import FALSE, NEG, POS, TRUE, ZERO, TernError, show


def run(src):
    out = []
    result = Interpreter(out=out.append).run(src)
    return result, out


def ev(src):
    return run(src)[0]


# ------------------------------------------------------------ tfloat


def test_tfloat_thirds_are_exact():
    third = ev("tfloat(1) / tfloat(3)")
    assert (third.m, third.e) == (1, -1) and third.exact() == Fraction(1, 3)
    assert ev("tfloat(1) / tfloat(3) * tfloat(3) == tfloat(1)") is TRUE
    assert ev("tfloat(1) / tfloat(3) + tfloat(1) / tfloat(3) + tfloat(1) / tfloat(3) == tfloat(1)") is TRUE
    assert ev("tfloat(2) / tfloat(27)").exact() == Fraction(2, 27)
    assert show(third) == "0t0.+ (~0.333333333333)"


def test_tfloat_half_is_rounded():
    half = ev("tfloat(1) / tfloat(2)")
    assert half.exact() != Fraction(1, 2)
    # 1/2 = 0.+++... in balanced ternary; the tie goes toward zero, i.e. the 40-trit truncation
    assert half.exact() == Fraction((3**TFLOAT_TRITS - 1) // 2, 3**TFLOAT_TRITS)
    assert abs(half.exact() - Fraction(1, 2)) < Fraction(1, 3**TFLOAT_TRITS)
    assert ev("rational(tfloat(1) / tfloat(2)) == rational(1, 2)") is FALSE
    assert show(half).startswith("0t0." + "+" * 40)


def test_tfloat_correctly_rounded_and_canonical():
    rng = random.Random(3)
    limit = (3**TFLOAT_TRITS - 1) // 2
    for _ in range(300):
        a = TFloat.from_fraction(Fraction(rng.randint(-10**15, 10**15), rng.randint(1, 10**9)))
        b = TFloat.from_fraction(Fraction(rng.randint(-10**15, 10**15), rng.randint(1, 10**9)))
        for op, f in (("+", lambda x, y: x + y), ("-", lambda x, y: x - y), ("*", lambda x, y: x * y),
                      ("/", lambda x, y: x / y)):
            if op == "/" and b.m == 0:
                continue
            r = Interpreter().binary(op, a, b, (1, 1))
            exact = f(a.exact(), b.exact())
            assert abs(r.m) <= limit and (r.m == 0 or r.m % 3 != 0)
            if r.m:  # error is at most half a unit in the last trit
                assert abs(r.exact() - exact) <= Fraction(3) ** r.e / 2


def test_tfloat_display_and_parse():
    assert ev('tfloat("0t+.-")').exact() == Fraction(2, 3)
    assert ev('tfloat("-0t+0")').exact() == -3
    assert show(ev("tfloat(9)")) == "0t+00 (=9)"
    assert show(ev("-tfloat(5)")) == "0t-++ (=-5)"
    assert show(ev("tfloat(0)")) == "0t0 (=0)"
    assert show(TFloat(1, -200)) == "0t+*3^-200 (~3.7648619496e-96)"
    assert show(TFloat(-8, 100)) == "0t-.0+*3^102 (~-4.12302016586e+48)"
    assert ev("tfloat(0.25)").exact() != Fraction(1, 4)  # 1/4 is not a ternary fraction


# ------------------------------------------------------------ rational


def test_rational_normalized_and_exact():
    r = ev("rational(6, -4)")
    assert (r.f.numerator, r.f.denominator) == (-3, 2) and show(r) == "-3/2"
    assert show(ev("rational(1, 3) + rational(1, 6)")) == "1/2"
    assert show(ev("rational(1, 2) / rational(1, 4)")) == "2/1"
    assert ev("rational(1, 3) * rational(3, 1) == rational(1, 1)") is TRUE
    assert show(ev('rational(decimal("0.1"))')) == "1/10"
    assert show(ev("rational(0.5)")) == "1/2"
    assert show(ev('rational("2/6")')) == "1/3"


# ------------------------------------------------------------ decimal


def test_decimal_exact_tenths():
    assert ev("decimal(0.1) + decimal(0.2) == decimal(0.3)") is TRUE
    assert show(ev('decimal("1.10") + decimal("2.205")')) == "3.305"
    assert show(ev("decimal(1) / decimal(3)")) == "0." + "3" * DECIMAL_DIGITS
    assert show(ev("decimal(2) / decimal(3)")) == "0." + "6" * (DECIMAL_DIGITS - 1) + "7"
    assert show(ev('decimal("1e40")')) == "1e+40"
    assert show(ev('decimal("-0.00000000000012")')) == "-1.2e-13"
    assert show(ev("decimal(100)")) == "100"


def test_decimal_round_half_even():
    base = 10 ** (DECIMAL_DIGITS - 1)  # smallest 28-digit mantissa
    def rounded(k):  # (base + k).5 x 10 has 29 digits, so the final 5 is a tie
        return Decimal.from_fraction(Fraction((base + k) * 10 + 5)).exact()
    assert rounded(0) == base * 10  # ...0|5 -> 0
    assert rounded(1) == (base + 2) * 10  # ...1|5 -> 2
    assert rounded(2) == (base + 2) * 10  # ...2|5 -> 2
    assert Decimal.from_fraction(Fraction((base + 2) * 10 + 6)).exact() == (base + 3) * 10


# ------------------------------------------------------------ shared rules


@pytest.mark.parametrize("t", ["tfloat", "rational", "decimal"])
def test_comparisons(t):
    assert ev(f"{t}(2) <=> {t}(3)") is NEG
    assert ev(f"{t}(3) <=> {t}(3)") is ZERO
    assert ev(f"{t}(4) <=> {t}(3)") is POS
    for op, want in (("<", TRUE), ("<=", TRUE), (">", FALSE), (">=", FALSE), ("==", FALSE), ("!=", TRUE)):
        assert ev(f"{t}(-1) {op} {t}(1)") is want
    assert ev(f"if {t}(1) < {t}(2) {{ 1 }} else {{ 0 }}") == 1


@pytest.mark.parametrize("t", ["tfloat", "rational", "decimal"])
def test_conversions_back(t):
    assert ev(f"int({t}(7) / {t}(4))") == 2
    assert ev(f"int({t}(-9) / {t}(4))") == -2
    assert ev(f"float({t}(3) / {t}(4))") == pytest.approx(0.75)
    assert ev(f"int({t}(-42))") == -42
    assert ev(f"int({t}(5) / {t}(2))") == 2  # ties to even (or just below 5/2 for tfloat)


@pytest.mark.parametrize("src, msg", [
    ("tfloat(1) + 1", "between tfloat and int"),
    ("rational(1, 2) * decimal(1)", "between rational and decimal"),
    ("tfloat(1) < 1.0", "between tfloat and float"),
    ("decimal(1) / decimal(0)", "division by zero"),
    ("tfloat(1) / tfloat(0)", "division by zero"),
    ("rational(1, 0)", "division by zero"),
    ("rational(1.5, 2)", "needs two ints"),
    ("tfloat(1) % tfloat(2)", "not defined on tfloats"),
    ("rational(1, 2) & rational(1, 2)", "not defined on rationals"),
    ('decimal("abc")', "cannot parse"),
    ("tfloat('+')", r"tfloat\(\) got trit"),
])
def test_errors(src, msg):
    with pytest.raises(TernError, match=msg):
        ev(src)


def test_print():
    assert run("print(rational(1, 3), decimal(0.5), tfloat(3))")[1] == ["1/3 0.5 0t+0 (=3)"]
    assert ev("rational(1, 3)") == Rational(Fraction(1, 3))
