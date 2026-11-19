"""round32's input width (PR #429's option) and the opt-in domain check of arithmetic_net.tern's down(): an input
outside a decomposition's range trips `fault` instead of producing a silently wrong quotient
(docs/reglu_selfimprove.md, "The rounding domain")."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tfs.arithmetic_circuits import Circuit, export

SOURCE = Path(__file__).resolve().parents[1] / 'examples/wire/arithmetic_net.tern'
HALF = 1 << 31
# the shipped (main) circuits' programs, pinned: the options must leave them unchanged
SHIPPED = {('round32', '0'): 'a7782d9343e86c5c', ('gain', '0'): 'd80abf11fd913a13'}


def net(tmp, kind, width, *extra):
    d = tmp / f'{kind}_{width}_{"_".join(extra)}'
    d.mkdir()
    subprocess.run([sys.executable, '-m', 'tern', str(SOURCE), kind, str(width), str(d), *extra], check=True,
                   env={**os.environ, 'TERN_NO_GPU': '1', 'TERN_DEVICE': 'cpu'})
    return Circuit(d)


def digest(c):
    h = hashlib.sha256()
    for a in c.program:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def test_default_circuits_unchanged(tmp_path):
    for (kind, width), sha in SHIPPED.items():
        assert digest(net(tmp_path, kind, width)) == sha
    assert digest(net(tmp_path, 'round32', 40)) == SHIPPED[('round32', '0')]


def test_round32_63_bits(tmp_path):
    n40, n63 = net(tmp_path, 'round32', 40), net(tmp_path, 'round32', 63)
    maximum = (1 << 63) - 1 - HALF
    rng = np.random.default_rng(20261119)
    vals = np.array([0, 1, HALF - 1, HALF, (1 << 40) - HALF - 1, (1 << 40) - HALF, maximum - 1, maximum]
                    + rng.integers(0, maximum, 1000, dtype=np.int64).tolist(), np.int64)
    np.testing.assert_array_equal(n63(vals)['q'], [(int(x) + HALF) >> 32 for x in vals])
    small = vals[vals < (1 << 40) - HALF]
    np.testing.assert_array_equal(n63(small)['q'], n40(small)['q'])
    with pytest.raises(ArithmeticError):
        n63(np.array([maximum + 1], np.int64))
    for width in (32, 64, True):
        with pytest.raises(ValueError):
            export(tmp_path / 'invalid', round_bits=width)


@pytest.mark.parametrize('width', [40, 63])
def test_round32_out_of_domain_faults(tmp_path, width):
    plain, checked = net(tmp_path, 'round32', width), net(tmp_path, 'round32', width, 'checked')
    top = (1 << width) - HALF                       # the first input outside the domain
    inside = np.array([0, 1, HALF, top - 1, top // 3], np.int64)
    out = checked(inside)
    np.testing.assert_array_equal(out['q'], [(int(x) + HALF) >> 32 for x in inside])
    np.testing.assert_array_equal(out['q'], plain(inside)['q'])
    assert not out['fault'].any()
    # the decomposed value is a + 2^31: an a below -2^31 is outside the domain, the rest is exact
    low = np.array([-1, -HALF], np.int64)
    assert not checked(low)['fault'].any() and (checked(low)['q'] == 0).all()
    negative = np.array([-HALF - 1, -(1 << 39)], np.int64)
    assert checked(negative)['fault'].all()
    if width == 40:
        outside = np.array([top, top + 1, 1632229668182 - HALF, (1 << 50)], np.int64)   # #429's archived inputs
        assert checked(outside)['fault'].all()
        wrong = plain(outside)['q'] != np.array([(int(x) + HALF) >> 32 for x in outside])
        assert wrong.all()                          # without the check: wrong values, silently


def test_gain_checked_in_domain(tmp_path):
    plain, checked = net(tmp_path, 'gain', 0), net(tmp_path, 'gain', 0, 'checked')
    rng = np.random.default_rng(3)
    a = rng.integers(-(1 << 31), 1 << 31, 300, dtype=np.int64)
    b = rng.integers(-(1 << 31), 1 << 31, 300, dtype=np.int64)
    o, p = checked(a, b), plain(a, b)
    np.testing.assert_array_equal(o['v'], p['v'])
    assert not o['fault'].any()                     # the clamp before it keeps gain's input inside 48 bits
