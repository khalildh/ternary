"""Differential fuzzer (tern/fuzz, docs/fuzzing.md): a smoke run and the minimized findings.

Each finding is a minimized program on which the interpreter and the compiled program
disagree, kept as a strict xfail with the issue described until it is fixed: when a fix makes
one pass (XPASS fails the run), drop its xfail mark and the matching gen.KNOWN entry.
"""

import platform
import shutil

import pytest

from tern.fuzz import gen as G
from tern.fuzz.run import compare, describe

pytestmark = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)

SMOKE_SEED = 900


@pytest.mark.parametrize("i", range(30))
def test_fuzz_smoke(i, tmp_path):
    """30 generated programs (default features, known issues avoided) agree in both implementations."""
    _, src, _ = G.generate(SMOKE_SEED + i, G.DEFAULT, size=25, avoid=tuple(G.KNOWN))
    kind, info = compare(src, workdir=tmp_path)
    assert kind in ("ok", "skip"), f"seed {SMOKE_SEED + i}: {kind}: {describe(kind, info)}\n{src}"


def same(src, tmp_path, mode="normal"):
    kind, info = compare(src, mode, workdir=tmp_path)
    assert kind == "ok", f"{kind}: {describe(kind, info)}"


def xfail(reason):
    return pytest.mark.xfail(reason=reason, strict=True)


# int(x) for a float |x| >= 2^127 (~1.7e38): the interpreter rounds exactly and wraps into the
# 40-trit range (LANGUAGE.md 13: "round to nearest (ties even), wrap"), the compiled program
# gives 279389256667889406 for every such x. Root cause guess: the float -> int conversion
# in compiled code goes through a saturating 128-bit integer conversion (__fixdfti), then
# reduces mod 3^40; values beyond the int128 range saturate. Wrong side: compiled.
# Generator workaround: --avoid int-big-float.
@xfail("compiled int(float) saturates for |x| >= 2^127")
def test_int_of_huge_float(tmp_path):
    same("""
let x = 1000000000000000000000000000000000000000.0
print(int(x), int(0.0 - x), int(x * 1000.0))
""", tmp_path)


# int(x) of inf / nan: compiled stops with "error: cannot convert a non-finite float to int"
# (exit 1); the interpreter crashes with a Python OverflowError / ValueError traceback
# instead of a TernError. Wrong side: interpreter (an internal crash, not a tern error).
# Generator workaround: --avoid int-nan.
@xfail("interpreter raises a Python OverflowError / ValueError on int(inf) / int(nan)")
@pytest.mark.parametrize("expr", ["inf", "inf - inf"])
def test_int_of_non_finite_float(expr, tmp_path):
    same(f"""
let big = 1000000000000000000000000000000000000000.0
let inf = big * big * big * big * big * big * big * big
print(1)
print(int({expr}))
""", tmp_path)


# NaN comparisons: the interpreter answers nan == nan -> true, nan != nan -> false,
# nan >= 0.0 / nan <= 0.0 -> true (it seems to derive every comparison from a three-way
# compare that falls through to "equal"); compiled code uses IEEE comparisons (== false,
# != true, ordered comparisons false). LANGUAGE.md 5: float is "IEEE f64", so the
# interpreter is wrong. Both print `nan <=> 0.0` as '0'. Found as a `fz_pick(0.0 >= x, ...)`
# choosing different branches after a float overflowed to inf and inf - inf gave nan.
# Generator workaround: --avoid nan-compare (products clamped by fz_fmul so no inf / nan).
@xfail("interpreter compares nan as equal to everything; compiled is IEEE")
def test_nan_comparisons(tmp_path):
    same("""
let big = 1000000000000000000000000000000000000000.0
let inf = big * big * big * big * big * big * big * big
let n = inf - inf
print(inf, n)
print(n == n, n != n, n < 0.0, n >= 0.0, n <= 0.0, 0.0 >= n, n > 0.0)
""", tmp_path)


# Recursion depth: the interpreter dies with a Python RecursionError (not a TernError) at a
# tern call depth of a few hundred (each tern call is several Python frames and the default
# limit is 1000); compiled code recurses 5000 deep fine. Wrong side: interpreter (found when a
# recursive function was passed to fz_twice and its depth argument was 243).
@xfail("interpreter hits Python's recursion limit at ~250 nested tern calls")
def test_deep_recursion(tmp_path):
    same("""
fn r(n) {
    if n <= 0 { return 0 }
    return r(n - 1) + 1
}
print(r(150))
print(r(400))
print(r(3000))
""", tmp_path)
