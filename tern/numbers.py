"""Software numeric types: tfloat (m x 3^e), rational (p/q) and decimal (m x 10^e).

Every operation computes the exact result as a Fraction and rounds it once into
the result type, so + - * / are correctly rounded (like IEEE 754, but in base 3
or base 10). Values are kept canonical (no trailing zero digits in the mantissa,
zero is 0 x b^0), so equal values have equal representations.

- tfloat: balanced-ternary mantissa of at most TFLOAT_TRITS trits, unbounded
  integer exponent. Rounding is to nearest; in balanced ternary that is the same
  as dropping the low trits. Exact ties only arise for values whose denominator
  has a factor of 2 (e.g. 1/2 = 0.+++...), and they go toward zero, as with int
  `/`; this makes 1/2 the 40-trit truncation 0.++...+.
- rational: an exact Fraction, always reduced with a positive denominator.
- decimal: at most DECIMAL_DIGITS significant digits, unbounded exponent,
  round-half-even (the IEEE 754 decimal default).
"""

import math
from fractions import Fraction

from .runtime import INT_MAX, SYMBOLS, TRITS, TernError, Trit, bdivmod, digits, trit, wrap

TFLOAT_TRITS = 40
DECIMAL_DIGITS = 28


class Number:
    """Common base: subclasses implement exact() -> Fraction and from_fraction()."""

    __slots__ = ()

    def __eq__(self, other):
        return type(other) is type(self) and other.exact() == self.exact()

    def __hash__(self):
        return hash((type(self).__name__, self.exact()))

    def __repr__(self):
        return f"{type(self).NAME}({self})"


def _scaled_round(f, base, precision, rnd):
    """Canonical (m, e) with m = rnd(f / base^e), |m| < base^precision-ish, e minimal."""
    if f == 0:
        return 0, 0
    limit = (base**precision - 1) // 2 if base == 3 else base**precision - 1

    def at(e):
        x = f / Fraction(base) ** e
        return rnd(x)

    lg = abs(f.numerator).bit_length() - f.denominator.bit_length()
    e = math.floor(lg / math.log2(base)) - precision
    while abs(at(e)) > limit:
        e += 1
    while abs(at(e - 1)) <= limit:
        e -= 1
    m = at(e)
    while m and m % base == 0:
        m //= base
        e += 1
    if m == 0:
        e = 0
    return m, e


def _nearest_tie_to_zero(x):
    return bdivmod(x.numerator, x.denominator)[0]


class TFloat(Number):
    NAME = "tfloat"
    __slots__ = ("m", "e")

    def __init__(self, m, e):
        self.m, self.e = m, e

    @classmethod
    def from_fraction(cls, f):
        return cls(*_scaled_round(Fraction(f), 3, TFLOAT_TRITS, _nearest_tie_to_zero))

    def exact(self):
        return self.m * Fraction(3) ** self.e

    def tern_digits(self):
        """Balanced-ternary text with a radix point, e.g. 1/3 -> 0t0.+"""
        ds = digits(self.m)  # m has at most 40 trits
        while len(ds) > 1 and ds[-1] == 0:
            ds.pop()
        s = "".join(SYMBOLS[d] for d in reversed(ds))
        e = self.e
        if -50 <= e <= 20:
            if e >= 0:
                return "0t" + s + "0" * e
            s = "0" * max(0, -e - len(s) + 1) + s
            return "0t" + s[:e] + "." + s[e:]
        point = "." + s[1:] if len(s) > 1 else ""
        return f"0t{s[0]}{point}*3^{e + len(s) - 1}"

    def __str__(self):
        f = self.exact()
        try:
            approx = float(f)
        except OverflowError:
            return self.tern_digits()
        return f"{self.tern_digits()} ({'=' if Fraction(approx) == f else '~'}{approx:.12g})"


class Rational(Number):
    NAME = "rational"
    __slots__ = ("f",)

    def __init__(self, f):
        self.f = Fraction(f)  # Fraction keeps it reduced with a positive denominator

    @classmethod
    def from_fraction(cls, f):
        return cls(f)

    def exact(self):
        return self.f

    def __str__(self):
        return f"{self.f.numerator}/{self.f.denominator}"


class Decimal(Number):
    NAME = "decimal"
    __slots__ = ("m", "e")

    def __init__(self, m, e):
        self.m, self.e = m, e

    @classmethod
    def from_fraction(cls, f):
        return cls(*_scaled_round(Fraction(f), 10, DECIMAL_DIGITS, round))  # round(Fraction) is half-even

    def exact(self):
        return self.m * Fraction(10) ** self.e

    def __str__(self):
        sign, s, e = "-" if self.m < 0 else "", str(abs(self.m)), self.e
        adjusted = e + len(s) - 1
        if 0 <= e and adjusted < DECIMAL_DIGITS:
            return sign + s + "0" * e
        if e < 0 and adjusted >= -10:
            s = "0" * max(0, -e - len(s) + 1) + s
            return sign + s[:e] + "." + s[e:]
        return f"{sign}{s[0]}{'.' + s[1:] if len(s) > 1 else ''}e{adjusted:+d}"


TYPES = (TFloat, Rational, Decimal)


# ------------------------------------------------------------ operators


def binary(op, a, b, comparisons):
    """a and b have the same Number subclass (the interpreter checks)."""
    x, y = a.exact(), b.exact()
    if op in comparisons:
        return (x > y) - (x < y)
    if op == "+":
        r = x + y
    elif op == "-":
        r = x - y
    elif op == "*":
        r = x * y
    elif op == "/":
        if y == 0:
            raise TernError("division by zero")
        r = x / y
    else:
        raise TernError(f"'{op}' is not defined on {type(a).NAME}s")
    return type(a).from_fraction(r)


def negate(a):
    return type(a).from_fraction(-a.exact())


# ------------------------------------------------------------ conversions


def _exact(x, name):
    """Exact Fraction of an int, float or Number argument."""
    if isinstance(x, Number):
        return x.exact()
    if type(x) is int:
        return Fraction(x)
    if type(x) is float:
        if not math.isfinite(x):
            raise TernError(f"{name}() got non-finite float {x}")
        return Fraction(x)
    from .interp import type_name  # interp imports this module

    raise TernError(f"{name}() got {type_name(x)}")


def _parse_tern(text):
    """'0t+-.0+' (optional radix point) -> Fraction, or None if not that form."""
    t = text.strip()
    neg = t.startswith("-0t")
    if neg:
        t = t[1:]
    if not t.startswith("0t"):
        return None
    whole, _, frac = t[2:].partition(".")
    ds = whole + frac
    if not ds or any(c not in "+-0" for c in ds):
        raise TernError(f"bad ternary number {text!r}")
    value = 0
    for c in ds:
        value = value * 3 + {"-": -1, "0": 0, "+": 1}[c]
    f = Fraction(value, 3 ** len(frac))
    return -f if neg else f


def _parse(text, name):
    f = _parse_tern(text)
    if f is not None:
        return f
    try:
        return Fraction(text.strip())  # "1.25", "-3e5", "1/3"
    except (ValueError, ZeroDivisionError):
        raise TernError(f"{name}() cannot parse {text!r}") from None


def tfloat(x):
    if isinstance(x, str):
        return TFloat.from_fraction(_parse(x, "tfloat"))
    return TFloat.from_fraction(_exact(x, "tfloat"))


def decimal(x):
    if isinstance(x, str):
        return Decimal.from_fraction(_parse(x, "decimal"))
    if type(x) is float and math.isfinite(x):
        return Decimal.from_fraction(Fraction(repr(x)))  # shortest round-trip text: decimal(0.1) is 0.1
    return Decimal.from_fraction(_exact(x, "decimal"))


def rational(a, b=None):
    if b is not None:
        if type(a) is not int or type(b) is not int:
            raise TernError("rational(a, b) needs two ints")
        if b == 0:
            raise TernError("division by zero")
        return Rational(Fraction(a, b))
    if isinstance(a, str):
        return Rational(_parse(a, "rational"))
    return Rational(_exact(a, "rational"))


def to_int(x):
    """Nearest int (ties to even, like int(float)), wrapped to 40 trits."""
    return wrap(round(x.exact()))


def to_float(x):
    try:
        return float(x.exact())
    except OverflowError:
        raise TernError(f"float() overflow converting {x.NAME}") from None


# ------------------------------------------------------------ digits of ints and tfloats
#
# An int n is 40 balanced trits d_0 .. d_39 (least significant first), n = sum d_i 3^i. Adding
# INT_MAX (the all-'+' number) maps every balanced digit d to the ordinary base-3 digit d + 1 with
# no carries, so the digits of n are those of u = n + INT_MAX in [0, 3^40), minus one; the compiled
# runtime (tern/rt_numbers.c) works on u as an unsigned 64-bit value the same way.


def _need(name, v, *types):
    if not isinstance(v, types) or isinstance(v, bool):
        from .interp import type_name  # interp imports this module

        raise TernError(f"{name}() got {type_name(v)}")
    return v


def _digit_index(name, i):
    _need(name, i, int)
    if not 0 <= i < TRITS:
        raise TernError(f"{name}(): digit {i} out of range 0..{TRITS - 1}")
    return i


def trit_at(n, i):
    """Balanced digit i of n (trit i weighs 3^i), as a trit."""
    _need("trit_at", n, int)
    i = _digit_index("trit_at", i)
    return trit((n + INT_MAX) // 3**i % 3 - 1)


def with_trit(n, i, t):
    """n with digit i replaced by t: n + (t - d_i) 3^i, which is always in range."""
    _need("with_trit", n, int)
    i = _digit_index("with_trit", i)
    if not isinstance(t, Trit):
        raise TernError("with_trit() needs a trit as its third argument")
    p = 3**i
    return n + (t.v - ((n + INT_MAX) // p % 3 - 1)) * p


def trit_weight(n):
    """Number of nonzero balanced digits of n (its ternary Hamming weight)."""
    return sum(1 for d in digits(_need("trit_weight", n, int)) if d)


def trit_len(n):
    """Number of significant trits: the least k with |n| <= (3^k - 1) / 2 (0 for 0, 40 for +-INT_MAX)."""
    a, k, h = abs(_need("trit_len", n, int)), 0, 0
    while h < a:
        k, h = k + 1, 3 * h + 1
    return k


def tfloat_parts(x):
    """(m, e) with x = m * 3^e: the canonical form (m not a multiple of 3; (0, 0) for zero)."""
    _need("tfloat_parts", x, TFloat)
    if abs(x.e) > INT_MAX:
        raise TernError(f"tfloat_parts(): exponent {x.e} does not fit an int")
    return (x.m, x.e)


def tfloat_from_parts(m, e):
    """The tfloat m * 3^e, exactly (every int fits the 40-trit mantissa), in canonical form."""
    _need("tfloat_from_parts", m, int)
    _need("tfloat_from_parts", e, int)
    if m == 0:
        return TFloat(0, 0)
    while m % 3 == 0:
        m //= 3
        e += 1
    if e > INT_MAX:
        raise TernError(f"tfloat_from_parts(): exponent {e} (after normalizing the mantissa) is out of the int range")
    return TFloat(m, e)


BUILTINS = {f.__name__: f for f in (trit_at, with_trit, trit_weight, trit_len, tfloat_parts, tfloat_from_parts)}
