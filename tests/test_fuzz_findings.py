"""Differential fuzzer (tern/fuzz, docs/fuzzing.md): a smoke run and the minimized findings.

Each finding is a minimized program on which the interpreter and the compiled program
disagree, kept as a strict xfail with the issue described until it is fixed: when a fix makes
one pass (XPASS fails the run), drop its xfail mark and the matching gen.KNOWN entry.
"""

from pathlib import Path

import pytest

from tern import target
from tern.fuzz import gen as G
from tern.fuzz.run import compare, describe

pytestmark = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)

SMOKE_SEED = 900
ROOT = Path(__file__).resolve().parent.parent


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
# Fixed: rt_float_to_int reduces m * 2^e modulo 3^40 exactly beyond the i128 range.
def test_int_of_huge_float(tmp_path):
    same("""
let x = 1000000000000000000000000000000000000000.0
print(int(x), int(0.0 - x), int(x * 1000.0))
""", tmp_path)


# int(x) of inf / nan: the interpreter used to crash with a Python OverflowError / ValueError
# where compiled code stops with "cannot convert a non-finite float to int". Found by the
# fuzzer on the branch base, already fixed on main when merged; kept as a regression test.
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
# Fixed: the interpreter compares floats with IEEE semantics; nan <=> x is '0' in both (documented).
def test_nan_comparisons(tmp_path):
    same("""
let big = 1000000000000000000000000000000000000000.0
let inf = big * big * big * big * big * big * big * big
let n = inf - inf
print(inf, n)
print(n == n, n != n, n < 0.0, n >= 0.0, n <= 0.0, 0.0 >= n, n > 0.0)
""", tmp_path)


# Performance, not output: compiled rational arithmetic on growing values is ~30x slower than
# the interpreter (CPU time) and gets relatively worse as numbers grow: 10 iterations below
# take ~0.16 s interpreted vs ~4.7 s compiled, 12 iterations ~5 s vs > 30 s. Found as a
# compiled-timeout in the TERN_GC_STRESS=1 campaign (seed 50289), where the normal compiled run
# also exceeded the 15 s cap while the interpreter took ~1 s. Root cause guess: schoolbook /
# quadratic (or worse) bignum multiply, divide and gcd in tern/rt_numbers.c, where Python's
# ints use Karatsuba and a fast gcd. Wrong side: compiled (too slow).
# Fixed: the gcd that normalizes every rational result was plain Euclid with a full
# division per step; tern/rt_numbers.c bgcd now uses Lehmer's algorithm (~15x faster here).
@pytest.mark.skipif(target.CROSS, reason="compiled code is emulated here: timings mean nothing")
def test_rational_growth_speed(tmp_path):
    import resource
    import subprocess
    import time

    from tern.compiler import build
    from tern.fuzz.run import run_interp

    src = (ROOT / "fuzz" / "findings" / "rational-slow" / "min.tern").read_text()
    t = time.process_time()
    want = run_interp(src)
    interp_cpu = time.process_time() - t
    exe = tmp_path / "prog"
    build(src, exe)
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
    native_cpu = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime - before
    assert r.stdout == want[0]
    assert native_cpu < 5 * interp_cpu + 0.5, f"compiled {native_cpu:.2f} s CPU vs interpreter {interp_cpu:.2f} s"


# Recursion depth: the interpreter dies with a Python RecursionError (not a TernError) at a
# tern call depth of a few hundred (each tern call is several Python frames and the default
# limit is 1000); compiled code recurses 5000 deep fine. Wrong side: interpreter (found when a
# recursive function was passed to fz_twice and its depth argument was 243). Fixed: the
# interpreter raises Python's limit while running; past it both stop with "stack overflow".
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


# len(x) in a generic function where x is a set / map in the instance: the compiled program
# printed a heap address (e.g. 481036337184) instead of the size (fuzzer seed 54). Root cause:
# a map / set len is a call to std.map.map_len, bound by the checker (Checker.bind_std) only
# where the argument's type is known to be a map; in a generic function it is a type variable,
# so codegen fell back to the list lowering (rt_list_len on the Map record). Wrong side:
# compiled. Fixed: codegen calls the map_len instance for the type of the instance it generates.
LEN_VALUES = {
    "set": "set_of([0, 0, 5])",
    "map": 'map_of([("a", 1), ("b", 2), ("a", 3)])',
    "list": "[[1], [2], [3]]",
    "str": '"héllo"',
    "ints": "ints_zeros(4)",
    "floats": "floats_zeros(5)",
    "tvec": "tvec(['+', '0', '-'])",
}


@pytest.mark.parametrize("what", LEN_VALUES)
def test_len_in_generic_functions(what, tmp_path):
    same(f"""
type Box[a] = {{ v: a }}
fn g(x) {{ return len(x) }}
fn h(x) {{ return g(x) + g(x) }}
fn k(b) {{ return h(b.v) }}
fn both(x) {{
    fn inner(y) {{ return len(y) + len(x) }}
    return inner(x)
}}
fn apply(f, x) {{ return f(x) }}
let x = {LEN_VALUES[what]}
print(len(x))
print(g(x))
print(h(x))
print(k(Box {{ v: x }}))
print(both(x))
print(apply(g, x))
print(g((x, 1).0))
""", tmp_path)


def test_len_in_generic_function_of_several_types(tmp_path):
    """One generic function instantiated at every len-able type in one program."""
    calls = "\n".join(f"print(g({v}))" for v in LEN_VALUES.values())
    same(f"""
fn g(x) {{ return len(x) }}
{calls}
let s = set_of(["a", "b"])
set_add(s, "c")
print(g(s))
let m = map_of([(1, 1.5)])
map_set(m, 2, 2.5)
map_remove(m, 1)
print(g(m))
""", tmp_path)
