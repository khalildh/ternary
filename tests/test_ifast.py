"""tern/rt_ifast.h (the cross-entropy's reciprocal division and NEON iexp, used by
the tensor runtime tern/rt_tensor.c) gives the same integers as the plain formulas: rdiv against the
hardware division (extreme, power-of-two-adjacent and random divisors; every loss numerator
(e << 24) + S/2 for e in [0, 2^30) at the smallest and largest row sums), iexp4 against
tern/intref.py iexp on its whole domain and on large negative inputs (tests/ifast_check.c)."""

import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tern import intref as R  # noqa: E402

pytestmark = pytest.mark.skipif(platform.machine() != "arm64" or not shutil.which("clang"),
                                reason="needs clang on arm64 (NEON)")


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    out = tmp_path_factory.mktemp("ifast") / "ifast_check"
    subprocess.run(["clang", "-O2", "-o", str(out), str(ROOT / "tests" / "ifast_check.c")], check=True)
    return out


def test_rdiv_matches_division(exe):
    r = subprocess.run([str(exe), "rdiv"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and r.stdout.startswith("ok "), r.stdout + r.stderr
    assert int(r.stdout.split()[1]) > 3 * 2**30


def test_iexp4_matches_reference(exe, tmp_path):
    path = tmp_path / "iexp.bin"
    r = subprocess.run([str(exe), "iexp", str(path)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and r.stdout.startswith("ok "), r.stdout + r.stderr
    n = int(r.stdout.split()[1])
    z = np.fromfile(path, dtype=np.int64)
    d, e = z[:n], z[n:]
    assert d.min() < -(1 << 62) and d.max() == 0 and (d == -41 * 45426).any()
    assert np.array_equal(e, R.iexp(d))
