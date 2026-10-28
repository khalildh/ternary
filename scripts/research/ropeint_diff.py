"""The integer RoPE / YaRN tables (tern/intref_rope.py) against libm's (tern/intref_hybrid.py rope_tables) and both
against exact values (decimal, 40 digits) at the entries where they differ, for DH 96 (the d768 models):
docs/integer_hybrid.md "Integer RoPE tables".

  uv run python scripts/research/ropeint_diff.py [--tmax 262144] [--sample 20000]
"""

import argparse
import sys
import time
from pathlib import Path
from decimal import Decimal, getcontext

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the repo (tern/)
from tern import intref_hybrid as H
from tern import intref_rope as RI

getcontext().prec = 40


def dec_pi():
    def atan_inv(x):
        s, t, n, sg = Decimal(0), Decimal(1) / x, 1, 1
        while t / n > Decimal(10) ** -38:
            s += sg * t / n
            t /= x * x
            n += 2
            sg = -sg
        return s
    return 16 * atan_inv(Decimal(5)) - 4 * atan_inv(Decimal(239))


PI = dec_pi()


def dcos_sin(a):
    """cos, sin of a Decimal angle (reduced mod 2 pi first)."""
    a = a % (2 * PI)
    c, s, t, n = Decimal(1), Decimal(0), Decimal(1), 0
    while True:
        n += 1
        t = t * a / n
        if abs(t) < Decimal(10) ** -36:
            break
        if n % 4 == 1:
            s += t
        elif n % 4 == 2:
            c -= t
        elif n % 4 == 3:
            s -= t
        else:
            c += t
    return c, s


def exact_entry(p, j, DH, T0, L, q):
    """The exact table entry (Decimal, before rounding) of position p, frequency j."""
    th = (-(Decimal(2 * j) / DH) * Decimal(10000).ln()).exp()
    mag = Decimal(1)
    if L > 0:
        s = Decimal(L) / T0
        r = T0 * th / (2 * PI)
        g = min(max((r - 1) / 31, Decimal(0)), Decimal(1))
        th = (1 - g) * th / s + g * th
        if q:
            u = s.ln() / 10 + 1
            mag = u * u
    c, sn = dcos_sin(p * th)
    return c * 16384 * mag, sn * 16384 * mag


def rnd(x):
    return int(x.to_integral_value())        # half even; ties never happen here


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmax", type=int, default=262144)
    ap.add_argument("--dh", type=int, default=96)
    ap.add_argument("--sample", type=int, default=2000, help="random entries also checked against the exact values")
    a = ap.parse_args()
    DH = a.dh
    rng = np.random.default_rng(0)
    for T0, L in [(0, 0), (8192, max(a.tmax, 8192)), (1024, 8192)]:
        T = a.tmax if T0 != 1024 else min(a.tmax, 16384)
        t0 = time.time()
        ik, iq = RI.rope_tables(T, DH, T0, L)
        t1 = time.time()
        lk, lq = H.rope_tables(T, DH, T0, L)
        t2 = time.time()
        name = "plain" if L == 0 else f"yarn L={L} T0={T0}"
        print(f"{name}, {T} positions: integer {t1 - t0:.1f} s, libm {t2 - t1:.1f} s")
        for tag, it, lt, q in (("k", ik, lk, False), ("q", iq, lq, True)):
            if L == 0 and q:
                continue
            dif = np.argwhere(it != lt)
            print(f"  {tag}: {len(dif)} of {it.size} entries differ (max |d| {int(np.abs(it - lt).max())});"
                  f" first positions {sorted(set(int(x) for x in dif[:, 0]))[:8]}")
            wi = wl = 0
            for p, j, cs in dif:
                e = exact_entry(int(p), int(j), DH, T0, L, q)[cs]
                wi += rnd(e) != it[p, j, cs]
                wl += rnd(e) != lt[p, j, cs]
            print(f"     at those entries the exactly rounded value: integer wrong {wi}, libm wrong {wl}")
            idx = rng.integers(0, [T, DH // 2, 2], (a.sample, 3))
            wi = wl = 0
            worst = Decimal(0)
            for p, j, cs in idx:
                e = exact_entry(int(p), int(j), DH, T0, L, q)[cs]
                wi += rnd(e) != it[p, j, cs]
                wl += rnd(e) != lt[p, j, cs]
            print(f"     {a.sample} random entries vs exact: integer wrong {wi}, libm wrong {wl}")
        print(f"  hash: integer {RI.table_hash(ik, iq)}, libm {RI.table_hash(lk, lq)}")


if __name__ == "__main__":
    main()
