"""Values and balanced-ternary arithmetic.

`int` is a 40-trit balanced integer held in a Python int; every result is
wrapped back into range, which is exactly what dropping the high trits does
(symmetric overflow). A `Trit` is a single digit in {-1, 0, +1}: a number (or an
ordering, from <=>). A `Logic` is a Kleene truth value (false < unknown < true),
the result of comparisons and the only thing `if` / `while` accept; it has the
same -1/0/+1 encoding, so & | - are min / max / negate on both.
"""

import sys
from fractions import Fraction

sys.set_int_max_str_digits(0)  # print exact rationals / bignums of any size

TRITS = 40
MODULUS = 3**TRITS
INT_MAX = (MODULUS - 1) // 2  # 6078832729528464400
SYMBOLS = {-1: "-", 0: "0", 1: "+"}


class TernError(Exception):
    """pos: (line, col) in the main file, or (line, col, file) in an imported module, shown as
    "file:line:col: msg" (self.file is set then, so the CLIs don't prefix the main file's name)."""

    def __init__(self, msg, pos=None):
        self.msg = msg  # without the position
        self.file = pos[2] if pos and len(pos) > 2 else None
        self.msg, self.pos = msg, pos  # the message without the position
        where = f"{pos[2]}:{pos[0]}:{pos[1]}: " if self.file else f"{pos[0]}:{pos[1]}: " if pos else ""
        super().__init__(where + msg)


class Trit:
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v

    def __eq__(self, other):
        return isinstance(other, Trit) and other.v == self.v

    def __hash__(self):
        return hash(("trit", self.v))

    def __repr__(self):
        return f"'{SYMBOLS[self.v]}'"


NEG, ZERO, POS = Trit(-1), Trit(0), Trit(1)


LOGIC_NAMES = {-1: "false", 0: "unknown", 1: "true"}


class Logic:
    """Kleene truth value: -1 false, 0 unknown, +1 true (distinct from a Trit)."""
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v

    def __eq__(self, other):
        return isinstance(other, Logic) and other.v == self.v

    def __hash__(self):
        return hash(("logic", self.v))

    def __repr__(self):
        return LOGIC_NAMES[self.v]


FALSE, UNKNOWN, TRUE = Logic(-1), Logic(0), Logic(1)


def logic(v):
    return (FALSE, UNKNOWN, TRUE)[v + 1]


def truth(b):
    return TRUE if b else FALSE


def trit(v):
    return (NEG, ZERO, POS)[v + 1]


def wrap(x):
    """Reduce into the balanced 40-trit range, i.e. keep the low 40 trits."""
    return (x + INT_MAX) % MODULUS - INT_MAX


def digits(x):
    """Balanced digits of x, least significant first, padded to 40 trits."""
    out = []
    for _ in range(TRITS):
        r = x % 3
        if r == 2:
            r = -1
        out.append(r)
        x = (x - r) // 3
    return out


def from_digits(ds):
    return sum(d * 3**i for i, d in enumerate(ds))


def to_ternary(x):
    """`0t` literal text for an int, e.g. 19 -> 0t+-0+."""
    ds = digits(x)
    while len(ds) > 1 and ds[-1] == 0:
        ds.pop()
    return "0t" + "".join(SYMBOLS[d] for d in reversed(ds))


def parse_ternary(text):
    """Value of the digits after `0t`, most significant first."""
    value = 0
    for ch in text:
        value = value * 3 + {"-": -1, "0": 0, "+": 1}[ch]
    return value


def rotate(v):
    """- -> 0 -> + -> -"""
    return (v + 2) % 3 - 1


def tritwise(op, a, b=None):
    """Apply a digit op to trits directly, or to every digit of 40-trit ints."""
    if isinstance(a, Trit):
        return trit(op(a.v) if b is None else op(a.v, b.v))
    if b is None:
        return from_digits(op(d) for d in digits(a))
    return from_digits(op(x, y) for x, y in zip(digits(a), digits(b)))


def bdivmod(a, b):
    """Quotient rounded to nearest (ties toward zero) and balanced remainder,
    so |r| <= |b| / 2. For b = 3^k this is plain truncation of trits."""
    if b == 0:
        raise TernError("division by zero")
    f = Fraction(a, b)
    q = f.numerator // f.denominator
    frac = f - q
    if frac > Fraction(1, 2) or (frac == Fraction(1, 2) and q < 0):
        q += 1
    return q, a - q * b


def show(v):
    if isinstance(v, bool) or v is None:
        return "()" if v is None else str(v)
    if isinstance(v, (Trit, Logic)):
        return repr(v)
    if isinstance(v, tuple):  # a tern tuple (strings inside are quoted, as in records / variants)
        return "(" + ", ".join(f'"{x}"' if isinstance(x, str) else show(x) for x in v) + ")"
    if isinstance(v, list):  # items as inside any value (not Python's repr): ["a", (1, "b"), ()]
        return "[" + ", ".join(f'"{x}"' if isinstance(x, str) else show(x) for x in v) + "]"
    return str(v)
