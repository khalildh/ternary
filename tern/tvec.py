"""Packed trit vectors (`tvec`) in the (p, n) bit-pair encoding.

Trit i of a vector of length `n` is bit i of two bit planes: p (set where the
trit is +) and n (set where it is -); 0 is (0, 0). The (1, 1) state is never
produced. The planes are Python ints used as bitsets, so every op is a few
whole-vector bit operations:

    a & b (Kleene AND, min):  p = a.p & b.p,  n = a.n | b.n
    a | b (Kleene OR,  max):  p = a.p | b.p,  n = a.n & b.n
    -a    (negate):           swap p and n
    rot a (- -> 0 -> + -> -): p = ~(a.p | a.n) & mask,  n = a.p

GF(3) and the trit algebra (gf3_* / consensus / accept on trits, tvec_* elementwise). Balanced trits
are the field GF(3) with -1 for 2; each elementwise op is a plane formula (found by exhaustive search
over the 9 input pairs; tests/test_tvec_gf3.py checks each against the trit tables):

    tvec_gf3_add: u = a.p | b.n;  p = u ^ ((b.p | b.n) & ~a.n),  n = u ^ ((a.p | a.n) & ~b.p)
    tvec_gf3_sub: u = a.p | b.p;  p = u ^ ((b.p | b.n) & ~a.n),  n = u ^ ((a.p | a.n) & ~b.n)
    tvec_gf3_mul: p = (a.p & b.p) | (a.n & b.n),  n = (a.p & b.n) | (a.n & b.p)
    tvec_consensus (a if a == b else 0): p = a.p & b.p,  n = a.n & b.n
    tvec_accept (saturating a + b): x = a.p | b.p, y = a.n | b.n;  p = x & ~y,  n = y & ~x
    tvec_matches(rule, key) (rule 0 = don't care): no bit set in (rule.p & ~key.p) | (rule.n & ~key.n)

Each formula maps (0, 0) x (0, 0) to (0, 0), so zero padding stays zero.

tern/rt_tvec.c implements the same ops with NEON over 128 trits at a time (64-bit words, an odd
last word in scalar code); show()
here must match its printing exactly.
"""

from .runtime import INT_MAX, FALSE, TRUE, UNKNOWN, TRITS, Trit, TernError, digits, trit, truth, wrap

SHOW_CAP = 64  # trits printed before "..."


class TVec:
    __slots__ = ("len", "p", "n")

    def __init__(self, length, p, n):
        self.len, self.p, self.n = length, p, n

    def mask(self):
        return (1 << self.len) - 1

    def get(self, i):
        return ((self.p >> i) & 1) - ((self.n >> i) & 1)

    def __str__(self):
        shown = min(self.len, SHOW_CAP)
        s = "".join({1: "+", -1: "-", 0: "0"}[self.get(i)] for i in range(shown))
        return f"<tvec {self.len}:{s}{'...' if self.len > shown else ''}>"


def _need(name, v):
    if not isinstance(v, TVec):
        from .interp import type_name  # local import: interp imports this module
        raise TernError(f"{name}() needs a tvec, got {type_name(v)}")
    return v


def _need_int(name, v):
    if type(v) is not int:
        from .interp import type_name
        raise TernError(f"{name}() needs an int, got {type_name(v)}")
    return v


def from_list(items):
    """tvec([t0, t1, ...]): element i becomes trit i."""
    if not isinstance(items, list):
        raise TernError("tvec() needs a list of trits")
    p = n = 0
    for i, t in enumerate(items):
        if not isinstance(t, Trit):
            raise TernError("tvec() needs a list of trits")
        if t.v == 1:
            p |= 1 << i
        elif t.v == -1:
            n |= 1 << i
    return TVec(len(items), p, n)


def of_int(x):
    """tvec_of(x): the 40 balanced digits of x, least significant first."""
    p = n = 0
    for i, d in enumerate(digits(_need_int("tvec_of", x))):
        if d == 1:
            p |= 1 << i
        elif d == -1:
            n |= 1 << i
    return TVec(TRITS, p, n)


def zeros(length):
    if _need_int("tvec_zeros", length) < 0:
        raise TernError(f"tvec_zeros() got a negative length {length}")
    return TVec(length, 0, 0)


def get(v, i):
    """tvec_get(v, i) and v[i]: like list indexing, 0 <= i < len (no negative indices)."""
    _need("tvec_get", v)
    _need_int("tvec_get", i)
    if not 0 <= i < v.len:
        raise TernError(f"index {i} out of range for length {v.len}")
    return trit(v.get(i))


def slice_(v, lo, hi):
    """v[lo..hi]: trits lo <= i < hi as a new tvec (0 <= lo <= hi <= len; empty when lo == hi)."""
    if not 0 <= lo <= hi <= v.len:
        raise TernError(f"slice {lo}..{hi} out of range for length {v.len}")
    m = (1 << (hi - lo)) - 1
    return TVec(hi - lo, (v.p >> lo) & m, (v.n >> lo) & m)


def with_(v, i, t):
    """v[i] = t: a new tvec equal to v except at i (values are immutable; the variable is rebound)."""
    if not 0 <= i < v.len:
        raise TernError(f"index {i} out of range for length {v.len}")
    bit = 1 << i
    p, n = v.p & ~bit, v.n & ~bit
    return TVec(v.len, p | bit if t.v == 1 else p, n | bit if t.v == -1 else n)


def to_list(v):
    _need("tvec_list", v)
    return [trit(v.get(i)) for i in range(v.len)]


def to_int(v):
    """Trit i has weight 3^i; trits past the 40th are dropped (symmetric wrap)."""
    _need("tvec_int", v)
    return wrap(sum(v.get(i) * 3**i for i in range(min(v.len, TRITS))))


def count(v, t):
    _need("tvec_count", v)
    if not isinstance(t, Trit):
        raise TernError("tvec_count() needs a trit")
    if t.v == 1:
        return v.p.bit_count()
    if t.v == -1:
        return v.n.bit_count()
    return v.len - (v.p | v.n).bit_count()


def all_(v):
    """Kleene AND (min) over the vector, as logic; true when empty."""
    _need("tvec_all", v)
    return FALSE if v.n else TRUE if v.p.bit_count() == v.len else UNKNOWN


def any_(v):
    """Kleene OR (max) over the vector, as logic; false when empty."""
    _need("tvec_any", v)
    return TRUE if v.p else FALSE if v.n.bit_count() == v.len else UNKNOWN


def dot(a, b):
    """tvec_dot(a, b): sum of a[i] * b[i] over equal-length vectors, from four plane popcounts
    (same-sign pairs minus opposite-sign pairs). rt_tvec.c computes the same with NEON."""
    _need("tvec_dot", a)
    _need("tvec_dot", b)
    if a.len != b.len:
        raise TernError(f"tvec_dot() on tvecs of lengths {a.len} and {b.len}")
    return ((a.p & b.p).bit_count() + (a.n & b.n).bit_count()
            - (a.p & b.n).bit_count() - (a.n & b.p).bit_count())


def _same_len(name, a, b):
    _need(name, a)
    _need(name, b)
    if a.len != b.len:
        raise TernError(f"{name}() on tvecs of lengths {a.len} and {b.len}")


def hamming(a, b):
    """tvec_hamming(a, b): the number of positions where a and b differ (equal lengths)."""
    _same_len("tvec_hamming", a, b)
    return ((a.p ^ b.p) | (a.n ^ b.n)).bit_count()


def agree(a, b):
    """tvec_agree(a, b): the number of positions where a and b hold the same nonzero trit."""
    _same_len("tvec_agree", a, b)
    return ((a.p & b.p) | (a.n & b.n)).bit_count()


def sum_(v):
    """tvec_sum(v): the sum of the trits, count('+') - count('-')."""
    _need("tvec_sum", v)
    return v.p.bit_count() - v.n.bit_count()


def find(v, t):
    """tvec_find(v, t): the first index holding trit t, or -1 (like find() on strings)."""
    _need("tvec_find", v)
    if not isinstance(t, Trit):
        raise TernError("tvec_find() needs a trit")
    bits = v.p if t.v == 1 else v.n if t.v == -1 else ~(v.p | v.n) & v.mask()
    return (bits & -bits).bit_length() - 1


def concat(a, b):
    """tvec_concat(a, b): the trits of a, then those of b."""
    _need("tvec_concat", a)
    _need("tvec_concat", b)
    return TVec(a.len + b.len, a.p | (b.p << a.len), a.n | (b.n << a.len))


def repeat(v, k):
    """tvec_repeat(v, k): v k times in a row (k >= 0)."""
    _need("tvec_repeat", v)
    if _need_int("tvec_repeat", k) < 0:
        raise TernError(f"tvec_repeat() got a negative count {k}")
    if v.len * k > INT_MAX:
        raise TernError("tvec_repeat() result is too long")
    # the plane times (1 + 2^len + 2^(2 len) + ...): copies at offsets 0, len, 2 len, ... (no carries)
    ones = ((1 << (v.len * k)) - 1) // ((1 << v.len) - 1) if v.len else 0
    return TVec(v.len * k, v.p * ones, v.n * ones)


def reverse(v):
    """tvec_reverse(v): trit i of the result is trit len-1-i of v."""
    _need("tvec_reverse", v)
    if not v.len:
        return v
    rev = lambda x: int(format(x, f"0{v.len}b")[::-1], 2)  # noqa: E731
    return TVec(v.len, rev(v.p), rev(v.n))


def _rot(v, k):  # result[i] = v[(i + k) mod len]
    if not v.len:
        return v
    k %= v.len
    m = v.mask()
    return TVec(v.len, ((v.p >> k) | (v.p << (v.len - k))) & m, ((v.n >> k) | (v.n << (v.len - k))) & m)


def rotl(v, k):
    """tvec_rotl(v, k): cyclic rotation toward index 0, result[i] = v[(i + k) mod len]; any k (taken
    mod len, so negative k rotates right); an empty vector stays empty."""
    return _rot(_need("tvec_rotl", v), _need_int("tvec_rotl", k))


def rotr(v, k):
    """tvec_rotr(v, k): cyclic rotation away from index 0, result[i] = v[(i - k) mod len]."""
    return _rot(_need("tvec_rotr", v), -_need_int("tvec_rotr", k))


def binary(op, a, b):
    """& | trit-wise; == != compare whole vectors (logic true / false). Lengths must match for all four:
    tvecs of different lengths are different shapes, an error like & on them (not just '-').
    <=> and the orderings are not defined: there is no natural order on trit vectors."""
    if op not in ("&", "|", "==", "!="):
        raise TernError(f"'{op}' is not defined on tvecs")
    if a.len != b.len:
        raise TernError(f"'{op}' on tvecs of lengths {a.len} and {b.len}")
    if op == "&":
        return TVec(a.len, a.p & b.p, a.n | b.n)
    if op == "|":
        return TVec(a.len, a.p | b.p, a.n & b.n)
    return truth((a.p == b.p and a.n == b.n) == (op == "=="))


def negate(v):
    return TVec(v.len, v.n, v.p)


def rotate(v):
    return TVec(v.len, ~(v.p | v.n) & v.mask(), v.p)


# ---- GF(3) and the trit algebra

def _need_trit(name, t):
    if not isinstance(t, Trit):
        from .interp import type_name
        raise TernError(f"{name}() needs trits, got {type_name(t)}")
    return t.v


def _gf3(x):
    """x mod 3 as a balanced trit value (-1, 0, 1)."""
    return (x + 1) % 3 - 1


def gf3_add(a, b):
    return trit(_gf3(_need_trit("gf3_add", a) + _need_trit("gf3_add", b)))


def gf3_sub(a, b):
    return trit(_gf3(_need_trit("gf3_sub", a) - _need_trit("gf3_sub", b)))


def gf3_mul(a, b):
    return trit(_need_trit("gf3_mul", a) * _need_trit("gf3_mul", b))


def consensus(a, b):
    """a if a == b else '0' (agreement, or no opinion)."""
    x, y = _need_trit("consensus", a), _need_trit("consensus", b)
    return trit(x if x == y else 0)


def accept(a, b):
    """Accept-anything: '0' yields to the other side, equal trits stay, opposite ones cancel to '0'
    (the saturating sum max(-1, min(1, a + b)))."""
    x, y = _need_trit("accept", a), _need_trit("accept", b)
    return trit(max(-1, min(1, x + y)))


def _pair(name, a, b):
    _need(name, a)
    _need(name, b)
    if a.len != b.len:
        raise TernError(f"{name}() on tvecs of lengths {a.len} and {b.len}")


def tvec_gf3_add(a, b):
    _pair("tvec_gf3_add", a, b)
    u = a.p | b.n
    return TVec(a.len, u ^ ((b.p | b.n) & ~a.n), u ^ ((a.p | a.n) & ~b.p))


def tvec_gf3_sub(a, b):
    _pair("tvec_gf3_sub", a, b)
    u = a.p | b.p
    return TVec(a.len, u ^ ((b.p | b.n) & ~a.n), u ^ ((a.p | a.n) & ~b.n))


def tvec_gf3_mul(a, b):
    _pair("tvec_gf3_mul", a, b)
    return TVec(a.len, (a.p & b.p) | (a.n & b.n), (a.p & b.n) | (a.n & b.p))


def tvec_consensus(a, b):
    _pair("tvec_consensus", a, b)
    return TVec(a.len, a.p & b.p, a.n & b.n)


def tvec_accept(a, b):
    _pair("tvec_accept", a, b)
    x, y = a.p | b.p, a.n | b.n
    return TVec(a.len, x & ~y, y & ~x)


def tvec_matches(rule, key):
    """true iff key agrees with rule wherever rule is nonzero (rule '0' = don't care), TCAM-style."""
    _pair("tvec_matches", rule, key)
    return FALSE if (rule.p & ~key.p) | (rule.n & ~key.n) else TRUE


BUILTINS = {
    "tvec": from_list, "tvec_of": of_int, "tvec_zeros": zeros, "tvec_get": get,
    "tvec_len": lambda v: _need("tvec_len", v).len, "tvec_list": to_list, "tvec_int": to_int,
    "tvec_count": count, "tvec_all": all_, "tvec_any": any_,
    "tvec_dot": dot, "tvec_hamming": hamming, "tvec_agree": agree, "tvec_sum": sum_, "tvec_find": find,
    "tvec_concat": concat, "tvec_repeat": repeat, "tvec_reverse": reverse, "tvec_rotl": rotl, "tvec_rotr": rotr,
    **{f.__name__: f for f in (gf3_add, gf3_sub, gf3_mul, consensus, accept, tvec_gf3_add, tvec_gf3_sub,
                               tvec_gf3_mul, tvec_consensus, tvec_accept, tvec_matches)},
}
