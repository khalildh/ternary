"""C FFI (tern/ffi.py): compiled extern calls must behave like the interpreter's ctypes calls."""

import subprocess

import pytest

from tern import target
from tern.compiler import build, compile_source
from tern.interp import Interpreter
from tern.runtime import TernError

pytestmark = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)

TEST_LIB = r"""
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

double mix(long a, double b, long c, double d) { return a * 1000.0 + b * 100.0 + c * 10.0 + d; }
double mix8(double a, long b, double c, long d, double e, long f, double g, long h) {
    return a + 2 * b + 4 * c + 8 * d + 16 * e + 32 * f + 64 * g + 128 * h;
}
long ilast(long a, long b, long c, long d, long e, long f, long g, long h) {
    return a - b + c - d + e - f + g * h;
}
long int_after_floats(double a, double b, long c) { return c + (long)(a * b); }
double fsum(double a, float b, double c) { return a + b + c; }
float halve32(float x) { return x / 2; }
int32_t neg32(int32_t x) { return -x; }
uint8_t inc8(uint8_t x) { return (uint8_t)(x + 1); }
bool both(bool a, bool b) { return a && b; }
bool is_pos(long x) { return x > 0; }
long big(void) { return 9000000000000000000L; }
long edge(void) { return -6078832729528464400L; }
const char *greet(const char *name, long n) {
    static char buf[128];
    snprintf(buf, sizeof buf, "hello %s x%ld", name, n);
    return buf;
}
const char *nullstr(void) { return NULL; }
void *box_new(long v) { long *p = malloc(sizeof *p); *p = v; return p; }
long box_get(void *p) { return *(long *)p; }
void box_free(void *p) { free(p); }
void *null_ptr(void) { return NULL; }
static long counter;
void bump(long k) { counter += k; }
long count(void) { return counter; }
"""


@pytest.fixture(scope="module")
def testlib(tmp_path_factory):
    d = tmp_path_factory.mktemp("ffilib")
    src = d / "ffitest.c"
    src.write_text(TEST_LIB)
    if target.CROSS:  # (the interpreter would load the library into this non-ARM64 Python)
        pytest.skip("one library for the interpreter and compiled code needs an ARM64 host")
    if target.LINUX:
        lib = d / "libffitest.so"
        subprocess.run(target.cc("-O1", "-shared", "-fPIC", "-o", str(lib), str(src)), check=True)
    else:
        lib = d / "libffitest.dylib"
        subprocess.run(["clang", "-O1", "-dynamiclib", "-o", str(lib), str(src)], check=True)
    return str(lib)


def interpret(src):
    out = []
    try:
        Interpreter(out=out.append).run(src)
        return "".join(line + "\n" for line in out), 0
    except TernError:
        return "".join(line + "\n" for line in out), 1


def native(src, tmp_path):
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    return r.stdout, r.returncode, r.stderr


def same(src, tmp_path):
    out, code, err = native(src, tmp_path)
    assert (out, code) == interpret(src), err
    return out, err


LIBM = """
extern fn cos(x: float) -> float
extern fn atan2(y: double, x: double) -> double
extern "m" { fn floor(x: float) -> float; fn pow(x: float, y: float) -> float }
extern fn strlen(s: str) -> int
extern fn abs(x: int32) -> int32
extern fn labs(x: int) -> int
extern fn toupper(c: int32) -> int32
extern fn isdigit(c: int32) -> bool
extern fn strerror(e: int32) -> str
extern fn getenv(name: str) -> ptr
"""


@pytest.mark.parametrize("body", [
    "print(cos(0.0), cos(1.0), atan2(1.0, 2.0), atan2(-1.0, -1.0))",
    "print(floor(-2.5), pow(2.0, 10.0), pow(9.0, 0.5))",
    'print(strlen("hello"), strlen(""), strlen(tern(1000)))',
    "print(abs(-7), labs(-123456789012), labs(INT_MAX), labs(-INT_MAX))",  # extern abs shadows the builtin
    "print(toupper(97), toupper(65), isdigit(48), isdigit(97))",
    "print(strerror(2))",
    'let p = getenv("PATH")\nprint(ptr_is_null(p), strlen(ptr_str(p)) > 0, ptr_is_null(getenv("TERN_FFI_UNSET_VAR")))',
    "print(ptr_is_null(ptr_null()))",
    # extern calls inside functions, loops and closures
    """
    fn hyp(x, y) { return pow(x * x + y * y, 0.5) }
    let total = 0
    let i = 0
    while i < 10 { total = total + labs(i - 5); i = i + 1 }
    print(hyp(3.0, 4.0), total)
    """,
    """
    fn make(k) {
        fn g(x) { return labs(x - k) }
        return g
    }
    let g = make(10)
    print(g(3), g(30))
    """,
])
def test_libc_libm(body, tmp_path):
    same(LIBM + body, tmp_path)


def test_mixed_register_order(testlib, tmp_path):
    src = f"""
    extern "{testlib}" {{
        fn mix(a: int, b: float, c: int, d: float) -> float
        fn mix8(a: float, b: int, c: float, d: int, e: float, f: int, g: float, h: int) -> float
        fn ilast(a: int, b: int, c: int, d: int, e: int, f: int, g: int, h: int) -> int
        fn int_after_floats(a: float, b: float, c: int) -> int
        fn fsum(a: double, b: float32, c: double) -> double
        fn halve32(x: float32) -> float32
    }}
    fn sq(x) {{ return x * x }}
    print(mix(1, 2.0, 3, 4.0), mix(-5, 0.5, sq(3), 0.25))
    print(mix8(1.0, 2, 3.0, 4, 5.0, 6, 7.0, 8))
    print(ilast(1, 2, 3, 4, 5, 6, 7, sq(3)))
    print(int_after_floats(1.5, 4.0, 10), fsum(1.0, 0.1, 2.0), halve32(3.0), halve32(0.1))
    """
    out, _ = same(src, tmp_path)
    assert out.split("\n")[0] == "1234.0 -4859.75"


@pytest.mark.skipif(target.LINUX, reason="frameworks are macOS-only")
def test_framework(tmp_path):
    src = """
    extern framework "CoreFoundation" fn CFAbsoluteTimeGetCurrent() -> double
    print(CFAbsoluteTimeGetCurrent() > 700000000.0)
    """
    assert same(src, tmp_path)[0] == "true\n"


def test_small_ints_bool_ptr_void(testlib, tmp_path):
    src = f"""
    extern "{testlib}" {{
        fn neg32(x: int32) -> int32
        fn inc8(x: uint8) -> uint8
        fn both(a: bool, b: logic) -> bool
        fn is_pos(x: int) -> logic
        fn edge() -> int
        fn box_new(v: int) -> ptr
        fn box_get(p: ptr) -> int
        fn box_free(p: ptr)
        fn null_ptr() -> ptr
        fn bump(k: int)
        fn count() -> int
    }}
    print(neg32(2147483647), neg32(-5), inc8(0), inc8(255), inc8(41))
    print(both(true, true), both(true, false), is_pos(3), is_pos(-3), edge())
    let b = box_new(-42)
    print(box_get(b), ptr_is_null(b), ptr_is_null(null_ptr()))
    box_free(b)
    bump(3)
    bump(4)
    print(count())
    """
    same(src, tmp_path)


def test_strings_in_and_out(testlib, tmp_path):
    src = f"""
    extern "{testlib}" fn greet(name: str, n: int) -> str
    extern fn strlen(s: cstr) -> int
    let s = greet("tern", 3)
    let t = greet(s, -1)
    print(s, t, strlen(t))
    let i = 0
    while i < 200 {{ s = greet(tern(i), i); i = i + 1 }}
    print(s)
    """
    same(src, tmp_path)


@pytest.mark.parametrize("call, msg", [
    ("big()", "big() returned a value outside the 40-trit int range"),
    ("neg32(2147483648)", "neg32(): argument 1 out of range for int32"),
    ("neg32(-2147483649)", "neg32(): argument 1 out of range for int32"),
    ("inc8(256)", "inc8(): argument 1 out of range for uint8"),
    ("inc8(-1)", "inc8(): argument 1 out of range for uint8"),
    ("both(true, unknown)", "both(): argument 2 is unknown; a C bool needs true or false"),
    ("nullstr()", "nullstr() returned a null string"),
    ("ptr_str(ptr_null())", "ptr_str() of a null pointer"),
])
def test_range_errors(call, msg, testlib, tmp_path):
    src = f"""
    extern "{testlib}" {{
        fn big() -> int
        fn neg32(x: int32) -> int32
        fn inc8(x: uint8) -> uint8
        fn both(a: bool, b: bool) -> bool
        fn nullstr() -> str
    }}
    print("before")
    print("value", {call})
    print("after")
    """
    out, err = same(src, tmp_path)
    assert out == "before\n"
    assert msg in err
    with pytest.raises(TernError, match=msg.replace("(", r"\(").replace(")", r"\)")):
        Interpreter(out=lambda s: None).run(src)


@pytest.mark.parametrize("src, msg", [
    ("extern fn cos(x) -> float", "needs a type"),
    ("extern fn cos(x: real) -> float", "unknown FFI type"),
    ("extern fn cos(x: float) -> real\nprint(1)", "unknown FFI return type"),
    ("extern fn f(a: int, b: int, c: int, d: int, e: int, f: int, g: int, h: int, i: int)", "at most 8"),
    ("extern fn cos(x: float) -> float\nprint(cos(1))", "type mismatch"),
    ("extern fn cos(x: float) -> float\nprint(cos(1.0, 2.0))", "takes 1 arguments"),
    ("extern fn cos(x: float) -> float\nlet f = cos", "can only be called"),
    ("fn g() { extern fn cos(x: float) -> float }", "top level"),
    ("extern fn cos(x: float) -> float\nfn cos(x) { return x }", "already defined"),
    ("extern fn getenv(s: str) -> ptr\nprint(getenv(\"HOME\"))", "print is not defined on ptr"),
])
def test_compile_errors(src, msg):
    with pytest.raises(TernError, match=msg):
        compile_source(src)


def test_interpreter_type_check():
    with pytest.raises(TernError, match=r"cos\(\): argument 1 must be float, got int"):
        Interpreter(out=lambda s: None).run("extern fn cos(x: float) -> float\ncos(1)")
    with pytest.raises(TernError, match="cannot find C function"):
        Interpreter(out=lambda s: None).run("extern fn tern_no_such_function_xyz()")
