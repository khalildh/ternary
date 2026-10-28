"""Integer RoPE / YaRN tables: the definition (tern/std/ropeint.tern computes the same integers, tests/test_ropeint.py).

The Q14 tables of tern/intref_hybrid.py rope_tables (k's cos / sin of p theta'_j, q's times YaRN's temperature) without
a float: libm's cos / sin / exp / log may round differently on another machine (macOS vs glibc), most at large
arguments (p theta up to ~2.6e5 rad at 256K positions), and a table off by one breaks bit-exactness across machines.
Everything below is integer arithmetic with floor shifts / divisions (Python's >> and //; tern's floordiv / bit_shr),
so every implementation that follows it gets the same integers. docs/integer_hybrid.md "Integer RoPE tables".

Per frequency (Python ints; tern: int128 tensors), Q60 (ONE = 2^60):
  exp_neg(x) = exp(-x): k = x // LN2, y = x - k LN2, sum_{n <= NEXP} (-y)^n / n! (each term t_n = ((t_{n-1} y) >> 60)
      // n), then >> k.  theta_j = exp_neg((2 j LN10000) // DH).
  the frequency in turns per position (so that the angle's reduction mod 2 pi is a mask): phi_j = (theta_j INV2PI) >> 60.
  YaRN for L over T0 (T0 <= L; s = L / T0, r_j = T0 phi_j the wavelengths per T0, g_j = clip((r_j - 1) / 31, 0, 1),
      theta'_j = (1 - g_j) theta_j / s + g_j theta_j): a = (phi_j T0) // L, g = clip((T0 phi_j - ONE) // 31, 0, ONE),
      phi'_j = a + ((g (phi_j - a)) >> 60).
  q's magnitude (0.1 ln s + 1)^2: ln_int(n) = e LN2 + 2 atanh(z) for n = 2^e m, m in [1, 2), z = (m - 1) / (m + 1)
      (NLN terms of z^(2i+1) / (2i+1)); u = (ln_int(L) - ln_int(T0)) // 10 + ONE, MAG = rshr((u u) >> 60, 20) (Q40);
      k's magnitude 2^40 (and the plain table's both).
Per entry (int64, numpy / tern int64 tensors; every product below 2^63):
  the turn u = (p phi) mod 2^60, exact: phi = ph 2^30 + pl, u = ((((p ph) mod 2^30) << 30) + p pl) mod 2^60 (p < 2^22).
  sector k = u >> 48 (4096 per turn), r = u mod 2^48; the angle past it delta (Q40 rad, < 2^30.65):
      d = (rh TP35 + ((rl TP35) >> 24)) >> 31 with r = rh 2^24 + rl, TP35 = round(2 pi 2^35).
  d2 = (d d) >> 40, d3 = (d2 d) >> 40, d4 = (d2 d2) >> 40; sin delta = d - d3 // 6, 1 - cos delta = (d2 >> 1) - d4 // 24.
  CT / ST (4096, Q40): cos / sin(2 pi k / 4096), from the quarter wave m < 1024 (Taylor in Q60, NTRIG terms of
      x = m TP48, then rshr 20) by the quadrant k >> 10.
  cos(A + delta) = C - mulc(C) - muls(S), sin = S - mulc(S) + muls(C), mulc(X) = (X cm) >> 40, muls(X) = (X sh + ((X sl)
      >> 20)) >> 20 with sin delta = sh 2^20 + sl.
  Q14 with the magnitude M (Q40, < 2^42): ((v >> 20) M + (((v mod 2^20) M) >> 20) + 2^45) >> 46 (M = 2^40: rshr(v, 26)).
Error (the integer tables against the exact values): the angle <= ~2^-38 rad at p = 2^18 (phi's few ulps of 2^-60
turns times p, delta's 2^-39), the tables and products ~2^-38: a Q14 entry is off the correctly rounded value only when
the exact one lies within ~2^-24 of a half (scripts/research/ropeint_diff.py measures it against libm and against
exact decimal values).

table_hash: sum_i v_i (i + 1) mod (2^31 - 1) over k's flattened table, then over q's (h = (h_k 1000003 + h_q) mod P):
a cheap guard printed by the decoders / trainer, so tables that differ across machines are seen.
"""

import numpy as np

I64 = np.int64
ONE = 1 << 60
LN2 = 799144290325165979                    # round(ln 2 2^60)
LN10000 = 10618799479599967255              # round(ln 10000 2^60)
INV2PI = 183493156455125077                 # round(2^60 / (2 pi))
TP35 = 215888603272                         # round(2 pi 2^35)
TP48 = 1768559438007110                     # round(2 pi 2^48) = 2 pi 2^60 / 4096
NEXP, NLN, NTRIG = 22, 21, 27               # series terms (fixed: the same integers everywhere)
SECT = 4096                                 # sectors per turn (12 bits of the turn), the quarter wave 1024
P_MAX = 1 << 22                             # positions: p phi's parts stay in int64
HASH_P = (1 << 31) - 1
M20, M30, M48, M60 = (1 << 20) - 1, (1 << 30) - 1, (1 << 48) - 1, (1 << 60) - 1


def exp_neg(x):
    """exp(-x) Q60 of x >= 0 Q60 (Python ints)."""
    assert x >= 0
    k = x // LN2
    y = x - k * LN2
    s = t = ONE
    for n in range(1, NEXP + 1):
        t = ((t * y) >> 60) // n
        s = s - t if n % 2 else s + t
    return s >> k


def ln_int(n):
    """ln n Q60 of an integer 1 <= n < 2^40."""
    assert 1 <= n < 1 << 40
    e = n.bit_length() - 1
    m = n << (60 - e)
    z = ((m - ONE) << 60) // (m + ONE)
    z2 = (z * z) >> 60
    s, t = 0, z
    for i in range(NLN):
        s += t // (2 * i + 1)
        t = (t * z2) >> 60
    return e * LN2 + 2 * s


def ln_base(base):
    """ln(base) Q60 of RoPE's base: LN10000 for 10000 (the constant every existing table uses), ln_int(base) otherwise
    (e.g. LFM3's 10^6 for rope_glob_theta=; docs/integer_hybrid.md "Positions on the global heads")."""
    assert 2 <= base < 1 << 40, f"RoPE base {base}: 2 .. 2^40"
    return LN10000 if base == 10000 else ln_int(base)


def phis(DH, T0=0, L=0, base=10000, nrot=None):
    """The frequencies in turns per position, Q60 ((DH / 2,) Python ints): plain (L = 0) or YaRN's for L over T0.
    base: theta_j = base^(-2j / DH) (default 10000); nrot: only the first nrot pairs rotate (partial RoPE: the
    highest frequencies of the full head-dim progression), the others get frequency 0 (cos 1, sin 0: the identity,
    also under YaRN: a = 0, g = 0); None: all DH / 2."""
    lnb = ln_base(base)
    nrot = DH // 2 if nrot is None else nrot
    out = []
    for j in range(DH // 2):
        if j >= nrot:
            out.append(0)
            continue
        th = exp_neg((2 * j * lnb) // DH)
        ph = (th * INV2PI) >> 60
        if L > 0:
            a = (ph * T0) // L
            g = min(max((T0 * ph - ONE) // 31, 0), ONE)
            ph = a + ((g * (ph - a)) >> 60)
        out.append(ph)
    return out


def mag(T0, L):
    """q's magnitude under YaRN, (0.1 ln(L / T0) + 1)^2 in Q40 (2^40 for L = 0: the plain table)."""
    if L <= 0:
        return 1 << 40
    u = (ln_int(L) - ln_int(T0)) // 10 + ONE
    return (((u * u) >> 60) + (1 << 19)) >> 20


def sector_tables():
    """CT, ST (4096,) int64: cos / sin(2 pi k / 4096) Q40."""
    c4, s4 = [], []
    for m in range(SECT // 4):
        x = m * TP48
        t, c, s = ONE, ONE, 0
        for n in range(1, NTRIG + 1):
            t = ((t * x) >> 60) // n
            if n % 4 == 1:
                s += t
            elif n % 4 == 2:
                c -= t
            elif n % 4 == 3:
                s -= t
            else:
                c += t
        c4.append((c + (1 << 19)) >> 20)
        s4.append((s + (1 << 19)) >> 20)
    c4, s4 = np.array(c4, I64), np.array(s4, I64)
    CT = np.concatenate([c4, -s4, -c4, s4])
    ST = np.concatenate([s4, c4, -s4, -c4])
    return CT, ST


_SECT = []


def _sectors():
    if not _SECT:
        _SECT.append(sector_tables())
    return _SECT[0]


def cos_sin(u):
    """cos, sin (Q40) of the turns u (int64 array, Q60 in [0, 2^60))."""
    CT, ST = _sectors()
    u = np.asarray(u, I64)
    k, r = u >> 48, u & M48
    rh, rl = r >> 24, r & ((1 << 24) - 1)
    d = (rh * TP35 + ((rl * TP35) >> 24)) >> 31
    d2 = (d * d) >> 40
    d3 = (d2 * d) >> 40
    d4 = (d2 * d2) >> 40
    sn = d - d3 // 6
    cm = (d2 >> 1) - d4 // 24
    sh, sl = sn >> 20, sn & M20
    C, S = CT[k], ST[k]

    def muls(X):
        return (X * sh + ((X * sl) >> 20)) >> 20

    return C - ((C * cm) >> 40) - muls(S), S - ((S * cm) >> 40) + muls(C)


def q14(v, M):
    """round(v M 2^-66) (Q40 v, Q40 M < 2^42) in two halves."""
    return ((v >> 20) * M + (((v & M20) * M) >> 20) + (1 << 45)) >> 46


def table(tmax, phi, M, chunk=4096):
    """(tmax, len(phi), 2) int64 Q14: round(cos / sin(2 pi p phi_j) M) for p < tmax."""
    assert 0 < tmax <= P_MAX
    phi = np.asarray(phi, I64)
    assert (phi >= 0).all() and (phi < ONE).all() and 0 < M < 1 << 42
    ph, pl = phi >> 30, phi & M30
    out = np.zeros((tmax, len(phi), 2), I64)
    for p0 in range(0, tmax, chunk):
        p = np.arange(p0, min(p0 + chunk, tmax), dtype=I64)[:, None]
        u = ((((p * ph) & M30) << 30) + p * pl) & M60
        c, s = cos_sin(u)
        out[p0:p0 + len(p), :, 0] = q14(c, M)
        out[p0:p0 + len(p), :, 1] = q14(s, M)
    return out


def rope_tables(tmax, DH, T0=0, L=0, base=10000, nrot=None):
    """The integer RoPE tables (k's, q's), each (tmax, DH / 2, 2) Q14: plain (L = 0: q's is k's) or YaRN's for the
    target length L of a model trained on T0 positions (T0 <= L); base, nrot: phis'."""
    if L > 0:
        assert 0 < T0 <= L, f"integer YaRN tables: 0 < T0 <= L (T0 = {T0}, L = {L})"
    ph = phis(DH, T0, L, base, nrot)
    tk = table(tmax, ph, 1 << 40)
    if L <= 0:
        return tk, tk
    return tk, table(tmax, ph, mag(T0, L))


def hash1(t):
    t = np.asarray(t, I64).reshape(-1)
    w = np.arange(1, len(t) + 1, dtype=I64)
    return int(((t * w) % HASH_P).sum() % HASH_P)


def table_hash(tk, tq):
    """The tables' guard: (h(k) 1000003 + h(q)) mod (2^31 - 1), h(t) = sum_i t_i (i + 1) mod (2^31 - 1)."""
    return (hash1(tk) * 1000003 + hash1(tq)) % HASH_P
