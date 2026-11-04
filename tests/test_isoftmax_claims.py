"""The integer softmax (tern/intref.py isoftmax / iexp) against the claims made about it.

Claims checked, with the measured numbers they rest on:
  * error vs the float softmax below 1e-4 (measured ~4.7e-5 over n = 2..4096 keys);
  * a competitor's weight is exactly 0 once its score is 16 ln 2 ~= 11.09 below the top, almost independent of n
    (strictly: 16 ln 2 - ln(S / e_max), so k tied winners lower it by ln k);
  * the top weight is exactly 32768 once the gap passes 16 ln 2 + ln(n - 1) (n - 1 equal competitors);
  * masked positions contribute exactly nothing (the row equals the softmax over the unmasked keys, bit for bit);
  * the exact zeros are only rounding: the dropped float mass is below n * 2^-16 per row, and the zero pattern is
    the float softmax's p < 2^-16 up to the boundary, so it does not sparsify beyond what Q15 output forces.
Two corrections to the description: a row's probabilities need not sum to exactly 32768 (one rounding per entry,
so off by < n / 2 units), and it is one division per entry (a shared divisor S), not one per row.
"""
import math

import numpy as np
import pytest

from tern.intref import EXP_COEFFS, LN2_S, iexp, isoftmax

Q = 1 << 16          # scores are Q16
ONE = 1 << 15        # probabilities are Q15
GAP0 = 16 * math.log(2)  # 11.0904: e_i / S < 2^-16 rounds to 0


def ref(si):
    s = si / Q
    f = np.exp(s - s.max(-1, keepdims=True))
    return f / f.sum(-1, keepdims=True)


def row(n, gap, top=1):
    """`top` keys at score 0, the other n - top at -gap (nats), Q16."""
    s = np.full(n, -round(gap * Q), dtype=np.int64)
    s[:top] = 0
    return s


def first_gap(pred, n, top=1, lo=8.0, hi=25.0):
    """Smallest gap (to 1e-3 nats) where pred(isoftmax(row)) holds; it is monotone in the gap."""
    g = np.arange(lo, hi, 1e-3)
    ok = [pred(isoftmax(row(n, x, top))) for x in g]
    return g[ok.index(True)]


def test_constants():
    assert LN2_S == 45426 == round(math.log(2) * Q)
    assert EXP_COEFFS == [127494503, 515997870, 1070942615, 1073682383]
    assert abs(EXP_COEFFS[-1] - (1 << 30)) < 2**30 * 1e-3  # c3 ~= 1.0 in Q30


def test_iexp_accuracy():
    d = -np.arange(0, 45 * Q, 7, dtype=np.int64)
    e = iexp(d)
    assert e[0] == pytest.approx(1 << 30, rel=1e-4)
    assert np.abs(e / 2**30 - np.exp(d / Q)).max() < 1e-4
    assert np.all(np.diff(e) <= 0)          # monotone
    assert np.all(iexp(-np.arange(41 * LN2_S, 60 * LN2_S, 1000)) == 0)  # z > 40 -> exactly 0


@pytest.mark.parametrize("n", [2, 8, 64, 512, 4096])
@pytest.mark.parametrize("scale", [0.5, 2.0, 5.0, 10.0])
def test_error_below_1e4(n, scale):
    rng = np.random.default_rng(n * 100 + int(scale * 10))
    si = np.round(rng.normal(0, scale, (64, n)) * Q).astype(np.int64)
    p = isoftmax(si)
    assert p.min() >= 0 and p.max() <= ONE
    assert np.abs(p / ONE - ref(si)).max() < 1e-4


@pytest.mark.parametrize("n", [2, 3, 10, 100, 1000])
def test_exact_zero_threshold(n):
    g = first_gap(lambda p: p[-1] == 0, n)
    # 11.09 for one winner; more keys at the bottom only add to S a little (1000 keys: 11.076)
    assert GAP0 - 0.02 < g < GAP0 + 0.01


@pytest.mark.parametrize("k", [2, 4, 16])
def test_ties_at_top_lower_zero_threshold(k):
    g = first_gap(lambda p: p[-1] == 0, k + 1, top=k, lo=5.0)
    assert g == pytest.approx(GAP0 - math.log(k), abs=0.01)


@pytest.mark.parametrize("n", [2, 3, 10, 100, 1000])
def test_exact_one_threshold(n):
    g = first_gap(lambda p: p[0] == ONE, n)
    assert g == pytest.approx(GAP0 + math.log(n - 1), abs=0.01)
    p = isoftmax(row(n, g))
    assert p[0] == ONE and not p[1:].any()  # a hard one-hot


def test_masking_is_exact():
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = int(rng.integers(2, 200))
        si = np.round(rng.normal(0, 4, n) * Q).astype(np.int64)
        mask = rng.random(n) < 0.6
        mask[rng.integers(n)] = True
        si[~mask] += 50 * Q  # masked keys may score highest: they must still count for nothing
        p = isoftmax(si, mask)
        assert not p[~mask].any()
        assert np.array_equal(p[mask], isoftmax(si[mask]))


def test_causal_mask():
    T = 32
    rng = np.random.default_rng(2)
    si = np.round(rng.normal(0, 3, (T, T)) * Q).astype(np.int64)
    mask = np.tril(np.ones((T, T), bool))
    p = isoftmax(si, mask)
    assert not p[~mask].any()
    assert p[0, 0] == ONE  # the first query sees only itself


@pytest.mark.parametrize("n", [64, 1024, 8192])
def test_zeros_are_only_rounding(n):
    """Long rows with many near-ties: the integer zeros drop at most n * 2^-16 of float mass, and every exact zero
    is a key whose float probability is below 2^-16 (with a small margin for the polynomial's error)."""
    rng = np.random.default_rng(n)
    si = np.round(rng.normal(0, 3, (16, n)) * Q).astype(np.int64)
    p, f = isoftmax(si), ref(si)
    zero = p == 0
    assert zero.any()
    assert (f * zero).sum(-1).max() < n * 2**-16
    assert f[zero].max() < 2**-16 * 1.01
    assert not ((f > 2**-16 * 1.1) & zero).any()


def test_sum_is_not_exactly_one():
    """Each entry is rounded on its own, so a row's sum misses 32768 by up to n / 2 units."""
    rng = np.random.default_rng(3)
    n = 64
    si = np.round(rng.normal(0, 3, (2000, n)) * Q).astype(np.int64)
    sums = isoftmax(si).sum(-1)
    assert (sums != ONE).any()
    assert np.abs(sums - ONE).max() <= n // 2


def test_shift_invariant():
    """Subtracting the row max makes the output depend on score differences only."""
    rng = np.random.default_rng(4)
    si = np.round(rng.normal(0, 4, (50, 37)) * Q).astype(np.int64)
    shift = rng.integers(-10**9, 10**9, (50, 1))
    assert np.array_equal(isoftmax(si), isoftmax(si + shift))
