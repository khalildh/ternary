"""Standard library: args / env / exit, strings, files, float math, random numbers, time.
Differential: the compiled program's stdout and exit code must equal the interpreter's."""

import math
import os
import random
import struct
import subprocess
import sys
import time

import numpy as np
import pytest

from tern import target
from tern.compiler import build, compile_source
from tern.interp import Interpreter
from tern.runtime import TernError
from tern.stdlib import Rng, TernExit
from ternary.paths import ROOT

pytestmark = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)


def interpret(src, argv=()):
    out = []
    try:
        Interpreter(out=out.append, argv=argv).run(src)
        code = 0
    except TernError:
        code = 1
    except TernExit as e:
        code = e.code & 0xFF
    return "".join(line + "\n" for line in out), code


def native(src, tmp_path, argv=(), env=None):
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run(["perl", "-e", "alarm 20; exec @ARGV", str(exe), *argv], capture_output=True, text=True,
                       timeout=30, env=env)
    return r.stdout, r.returncode


def same(src, tmp_path, argv=()):
    got = native(src, tmp_path, argv)
    assert got == interpret(src, argv)
    return got


# ------------------------------------------------------------ args, env, exit


@pytest.mark.parametrize("argv", [[], ["a"], ["one", "two words", "ünïcödé", ""]])
def test_args(argv, tmp_path):
    src = """
    let a = args()
    print(len(a))
    let i = 0
    while i < len(a) { print(i, a[0 - 0 + i], len(a[i])); i = i + 1 }
    """
    out, code = same(src, tmp_path, argv)
    assert code == 0 and out.splitlines()[0] == str(len(argv))


def test_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TERN_STDLIB_TEST", "välue=1")
    monkeypatch.delenv("TERN_STDLIB_UNSET", raising=False)
    src = """
    print(has_env("TERN_STDLIB_TEST"), env("TERN_STDLIB_TEST"))
    print(has_env("TERN_STDLIB_UNSET"), len(env("TERN_STDLIB_UNSET")))
    """
    out, code = same(src, tmp_path)
    assert out == "true välue=1\nfalse 0\n"


@pytest.mark.parametrize("code", [0, 3, 255, 256 + 7, -1])
def test_exit(code, tmp_path):
    src = f'print("before")\nexit({code})\nprint("after")'
    out, rc = same(src, tmp_path)
    assert out == "before\n" and rc == code & 0xFF


def test_exit_inside_function(tmp_path):
    src = 'fn f(n) { if n > 2 { exit(n) }; print(n); return f(n + 1) }\nf(0)'
    assert same(src, tmp_path) == ("0\n1\n2\n", 3)


def test_cli_args(tmp_path):
    prog = tmp_path / "p.tern"
    prog.write_text('let a = args()\nprint(len(a), join(a, ","))\nexit(len(a))')
    i = subprocess.run([sys.executable, "-m", "tern", str(prog), "x", "y z"], capture_output=True, text=True, cwd=ROOT)
    c = subprocess.run([sys.executable, "-m", "tern.compiler", str(prog), "-o", str(tmp_path / "p"), "--run", "--",
                        "x", "y z"], capture_output=True, text=True, cwd=ROOT)
    assert i.stdout == c.stdout == "2 x,y z\n"
    assert i.returncode == c.returncode == 2


# ------------------------------------------------------------------ strings


STRING_PROGRAMS = {
    "concat_len_index": """
        let s = "héllo" + ", " + "wörld"
        print(s, len(s), s[0], s[1], s[2], len(""))
        let acc = ""
        let i = 0
        while i < 5 { acc = acc + str(i); i = i + 1 }
        print(acc, len(acc))
    """,
    "compare": """
        let xs = ["", "a", "ab", "b", "B", "é", "z", "ab"]
        let i = 0
        while i < len(xs) {
            let j = 0
            while j < len(xs) {
                let a = xs[i]
                let b = xs[j]
                print(a < b, a <= b, a > b, a >= b, a == b, a != b, a <=> b)
                j = j + 1
            }
            i = i + 1
        }
        if "abc" == "ab" + "c" { print("eq") }
        print(match "a" <=> "b" { '-' => "less", '0' => "same", '+' => "more" })
    """,
    "substr": """
        let s = "aé€😀z"
        print(substr(s, 0, 0), substr(s, 0, 1), substr(s, 1, 3), substr(s, 3, 6), substr(s, 6, 10), substr(s, 0, len(s)))
    """,
    "split_join": """
        fn show_list(xs) { return "[" + join(xs, "|") + "]" }
        print(show_list(split("a,b,,c", ",")), show_list(split("", ",")), show_list(split(",", ",")))
        print(show_list(split("a::b::c", "::")), show_list(split("abc", "x")), len(split("a b c", " ")))
        print(join([], ","), join(["x"], ","), join(["a", "b"], ""))
    """,
    "trim_search": """
        print("[" + trim("  hi there \\t\\n") + "]", "[" + trim("") + "]", "[" + trim(" \\r\\n ") + "]")
        print(starts_with("hello", "he"), starts_with("hello", ""), starts_with("he", "hello"))
        print(ends_with("hello", "lo"), ends_with("hello", ""), ends_with("lo", "hello"))
        print(contains("hello", "ell"), contains("hello", "xyz"), contains("", ""))
        print(find("héllo", "l"), find("hello", "z"), find("abc", ""), find("ababab", "bab"))
        print(replace("a-b-c", "-", "+="), replace("aaaa", "aa", "b"), replace("xyz", "q", "r"), replace("", "a", "b"))
    """,
    "parse": """
        print(parse_int("0"), parse_int("-42"), parse_int("+17"), parse_int("0t+-0+"), parse_int("-0t+"))
        print(parse_int("6078832729528464400"), parse_int("-6078832729528464400"), parse_int("007"))
        print(parse_float("1.5"), parse_float("-0.0"), parse_float(".5"), parse_float("5."), parse_float("1e300"))
        print(parse_float("1E-5"), parse_float("+2.5e+3"), parse_float("inf"), parse_float("-Infinity"), parse_float("nan"))
        print(parse_float("0.1") + parse_float("0.2"), parse_float("123456789012345678901234567890"))
    """,
    "chr_ord": """
        print(chr(65), chr(233), chr(8364), chr(128512), ord("A"), ord("é"), ord("€"), ord("😀"))
        print(len(chr(128512)), chr(65) + chr(66))
    """,
    "escapes": """
        let s = "a\\tb\\\\c\\"d\\re"
        print(len(s), s[1], s[3], s[5], s[7])
        print("line1\\nline2")
    """,
    "format": """
        print(format("{} + {} = {}", 1, 2, 1 + 2))
        print(format("{{}} {} {{{}}}", "x", '+'))
        print(format("no placeholders"), format("{}", ""), format("{}{}", true, unknown))
        print(format("{} {} {}", 0.1, parse_float("-1.5e300"), tvec_of(4)))
        print(format("{} {} {}", tfloat(1) / tfloat(3), rational(1, 3), decimal(0.1) + decimal(0.2)))
    """,
    "str_of_everything": """
        fn both(s) { print(s) }
        both(str(42))
        both(str(-0t+))
        both(str('-'))
        both(str(unknown))
        both(str("text"))
        both(str(0.1 + 0.2))
        both(str(tvec([ '+', '0', '-' ])))
        both(str(tfloat(2) / tfloat(3)))
        both(str(rational(-6, 4)))
        both(str(decimal(1) / decimal(3)))
        print(42, -0t+, '-', unknown, "text", 0.1 + 0.2, tvec([ '+', '0', '-' ]), tfloat(2) / tfloat(3), rational(-6, 4), decimal(1) / decimal(3))
    """,
    "generic_str": """
        fn describe(x) { return "<" + str(x) + ">" }
        print(describe(1), describe("s"), describe(true), describe(2.5))
        let words = ["b", "a", "c"]
        let i = 0
        let total = 0
        while i < len(words) { total = total + len(words[i]); i = i + 1 }
        print(total)
    """,
}


@pytest.mark.parametrize("name", list(STRING_PROGRAMS))
def test_strings(name, tmp_path):
    out, code = same(STRING_PROGRAMS[name], tmp_path)
    assert code == 0, out


def test_str_matches_print(tmp_path):
    src = STRING_PROGRAMS["str_of_everything"]
    lines = interpret(src)[0].splitlines()
    assert " ".join(lines[:-1]) == lines[-1]


def test_float_text_matches_print(tmp_path):
    """str(x) for floats (rt_std.c's copy of the repr algorithm) agrees with print (rt.c)."""
    rnd = random.Random(7)
    vals = [0.0, -0.0, 1.0, 0.1, 1e16, 1e15, 9999999999999998.0, 1e-4, 0.00011, 5e-324, 1.7976931348623157e308,
            2.0 ** 52, 2.0 ** 53 + 2, 123456.789, 0.3]
    vals += [struct.unpack("<d", struct.pack("<Q", rnd.getrandbits(64)))[0] for _ in range(150)]
    vals += [rnd.uniform(-1e6, 1e6) for _ in range(100)] + [rnd.random() * 10 ** rnd.randint(-30, 30) for _ in range(100)]
    vals = [v for v in vals if math.isfinite(v)]
    body = "\n".join(f'let x{i} = parse_float("{v!r}")\nprint(x{i}, str(x{i}))' for i, v in enumerate(vals))
    out, code = same(body, tmp_path)
    for line, v in zip(out.splitlines(), vals):
        a, b = line.split()
        assert a == b == repr(v)


# ------------------------------------------------------------------- files


def test_files(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    src = """
    let dir = args()[0]
    let p = dir + "/notes.txt"
    print(file_exists(p))
    write_file(p, "first line\\nsecond, with ünïcode\\n")
    print(file_exists(p), len(read_file(p)))
    append_file(p, "third\\r\\nfourth")
    let lines = read_lines(p)
    print(len(lines))
    let i = 0
    while i < len(lines) { print(i, "[" + lines[i] + "]", len(lines[i])); i = i + 1 }
    write_file(p, "")
    print(len(read_lines(p)), len(read_file(p)))
    append_file(dir + "/new.txt", "made by append")
    print(read_file(dir + "/new.txt"))
    write_file(p, "\\n\\nx\\n")
    print(len(read_lines(p)))
    """
    for k in range(2):  # the interpreter and the compiled program each start from an empty dir
        for f in d.iterdir():
            f.unlink()
        if k == 0:
            want = interpret(src, [str(d)])
        else:
            got = native(src, tmp_path, [str(d)])
    assert got == want and want[1] == 0
    assert "made by append" in want[0]


def test_bytes(tmp_path):
    raw = bytes(range(256)) + b"\x00\xff\n"
    (tmp_path / "in.bin").write_bytes(raw)
    src = """
    let dir = args()[0]
    let b = read_bytes(dir + "/in.bin")
    print(len(b), b[0], b[255], b[256], b[258])
    write_bytes(dir + "/out.bin", b)
    print(len(read_bytes(dir + "/out.bin")))
    write_bytes(dir + "/empty.bin", read_bytes(dir + "/empty_in.bin"))
    print(len(read_bytes(dir + "/empty.bin")))
    """
    (tmp_path / "empty_in.bin").write_bytes(b"")
    want = interpret(src, [str(tmp_path)])
    assert (tmp_path / "out.bin").read_bytes() == raw
    (tmp_path / "out.bin").unlink()
    assert native(src, tmp_path, [str(tmp_path)]) == want
    assert (tmp_path / "out.bin").read_bytes() == raw
    assert want == ("259 0 255 0 10\n259\n0\n", 0)


# -------------------------------------------------------------------- errors


ERRORS = [
    'print("a")\nprint(substr("abc", 1, 4))',
    'print(substr("abc", 2, 1))',
    'print(substr("abc", -1, 1))',
    'print(substr("é", 0, 1))',
    'print(substr("aé", 2, 3))',
    'print("abc"[3])',
    'print("abc"[0 - 1])',
    'print(parse_int(""))',
    'print(parse_int("12a"))',
    'print(parse_int(" 1"))',
    'print(parse_int("1_000"))',
    'print(parse_int("6078832729528464401"))',
    'print(parse_int("-99999999999999999999999999"))',
    'print(parse_int("0t+++++++++++++++++++++++++++++++++++++++++"))',
    'print(parse_int("0t"))',
    'print(parse_int("+"))',
    'print(parse_float(""))',
    'print(parse_float("."))',
    'print(parse_float("1e"))',
    'print(parse_float("1.5.2"))',
    'print(parse_float("0x10"))',
    'print(parse_float(" 1.0"))',
    'print(parse_float("nanx"))',
    'print(format("{} {}", 1))',
    'print(format("{}", 1, 2))',
    'print(format("{", 1))',
    'print(format("}"))',
    'print(chr(0))',
    'print(chr(55296))',
    'print(chr(1114112))',
    'print(ord(""))',
    'print(ord("ab"))',
    'print(len(split("abc", "")))',
    'print(replace("abc", "", "x"))',
    'print(rand_int(5, 1))',
    'print(secure_int(5, 1))',
    'print(len(secure_bytes(-1)))',
    'print(read_file("/nonexistent/dir/file.txt"))',
    'print(len(read_lines("/nonexistent/file.txt")))',
    'write_file("/nonexistent/dir/file.txt", "x")',
    'print(read_bytes("/nonexistent"))',
    'print(1, parse_int("x"))',
    'print("ok", read_file("/nonexistent"))',
]


@pytest.mark.parametrize("src", ERRORS)
def test_errors(src, tmp_path):
    out, code = same(src, tmp_path)
    assert code == 1


def test_file_errors(tmp_path):
    (tmp_path / "bad.txt").write_bytes(b"ok \xff\xfe")
    (tmp_path / "nul.txt").write_bytes(b"a\x00b")
    (tmp_path / "surrogate.txt").write_bytes(b"\xed\xa0\x80")
    (tmp_path / "overlong.txt").write_bytes(b"\xc0\xaf")
    for name in ("bad.txt", "nul.txt", "surrogate.txt", "overlong.txt"):
        src = f'print("start")\nprint(read_file(args()[0] + "/{name}"))'
        assert same(src, tmp_path, [str(tmp_path)]) == ("start\n", 1)
    src = 'write_bytes(args()[0] + "/o.bin", read_bytes(args()[0] + "/bad.txt"))\nprint("ok")'
    assert same(src, tmp_path, [str(tmp_path)]) == ("ok\n", 0)
    src = 'let b = read_bytes(args()[0] + "/bad.txt")\nprint(len(b))'
    assert same(src, tmp_path, [str(tmp_path)]) == ("5\n", 0)


def test_read_bytes_values_are_ints(tmp_path):
    """read_bytes' elements are plain ints: comparisons and arithmetic on them work."""
    (tmp_path / "b.bin").write_bytes(b"\x00\x7f\xff")
    src = 'let b = read_bytes(args()[0])\nlet n = 0\nfor x in b { if x >= 100 { n = n + x } }\nprint(n, b[1] < 128)'
    assert same(src, tmp_path, [str(tmp_path / "b.bin")]) == ("382 true\n", 0)


@pytest.mark.parametrize("src, msg", [
    ('print("a" - "b")', "'-' is not defined on str"),
    ('print("a" * 2)', "type mismatch"),
    ('print("a" & "b")', "'&' is not defined on str"),
    ("print(sqrt(2))", "type mismatch"),
    ("print(min(1, 2.0))", "type mismatch"),
    ('print(abs("x"))', r"abs\(\) is not defined on str"),
    ("fn g(y) { return y }\nprint(str([g]))", r"str\(\) is not defined on fn"),
    ('print(format(1))', "type mismatch"),
    ('print(join([1], ","))', "type mismatch"),
    ("print(rand_int(1))", r"rand_int\(\) takes 2 arguments"),
    ('print(secure_int("a", 2))', "type mismatch"),
    ("print(secure_bytes(1.5))", "type mismatch"),
])
def test_compile_errors(src, msg):
    with pytest.raises(TernError, match=msg):
        compile_source(src)


def test_interpreter_errors():
    for src in ('print("a" - "b")', "print(sqrt(2))", "print(min(1, 2.0))", 'print(abs("x"))'):
        with pytest.raises(TernError):
            Interpreter(out=lambda s: None).run(src)


# ---------------------------------------------------------------------- math


SPECIAL = ["0.0", "-0.0", "inf", "-inf", "nan", "1e-310", "5e-324", "1.7976931348623157e308", "-1.0", "1.0", "0.5",
           "-0.5", "1.5", "2.5", "-2.5", "3.141592653589793", "1e22", "-1e22", "710.0", "-746.0", "1e-8"]


def float_args(seed, n):
    rnd = random.Random(seed)
    vals = SPECIAL + [repr(rnd.uniform(-10, 10)) for _ in range(n)] + [repr(rnd.uniform(-1e3, 1e3)) for _ in range(n)]
    vals += [repr(rnd.random() * 10.0 ** rnd.randint(-300, 300) * rnd.choice([-1, 1])) for _ in range(n)]
    return vals


@pytest.mark.parametrize("fn", ["sqrt", "exp", "log", "sin", "cos", "tan", "floor", "ceil", "round", "abs"])
def test_math1(fn, tmp_path):
    vals = float_args(sum(map(ord, fn)), 40)
    src = "\n".join(f'print({fn}(parse_float("{v}")))' for v in vals)
    out, code = same(src, tmp_path)
    assert code == 0
    if fn in ("sqrt", "exp", "log", "sin", "cos", "tan"):  # where Python doesn't raise, it is Python's math
        for v, line in zip(vals, out.splitlines()):
            try:
                assert line == repr(getattr(math, fn)(float(v)))
            except (ValueError, OverflowError):
                pass


@pytest.mark.parametrize("fn", ["atan2", "pow", "min", "max"])
def test_math2(fn, tmp_path):
    rnd = random.Random(len(fn))
    a = float_args(1, 15)
    pairs = [(x, y) for x in SPECIAL for y in SPECIAL] + [(rnd.choice(a), rnd.choice(a)) for _ in range(200)]
    pairs += [(repr(rnd.uniform(0, 10)), repr(rnd.uniform(-20, 20))) for _ in range(100)]
    src = "\n".join(f'print({fn}(parse_float("{x}"), parse_float("{y}")))' for x, y in pairs)
    out, code = same(src, tmp_path)
    assert code == 0
    if fn in ("atan2", "pow"):
        for (x, y), line in zip(pairs, out.splitlines()):
            try:
                assert line == repr(getattr(math, fn)(float(x), float(y)))
            except (ValueError, OverflowError):
                pass
    if fn == "min":  # Python's min: the second only if strictly smaller (so -0.0 vs 0.0 keeps the first)
        assert out.splitlines()[SPECIAL.index("0.0") * len(SPECIAL) + SPECIAL.index("-0.0")] == "0.0"


def test_math_misc(tmp_path):
    src = """
    print(PI, E, sin(PI), cos(PI), PI * 2.0, round(0.5), round(1.5), round(-0.5), floor(2.0), ceil(-0.0))
    print(abs(-3), abs(3), min(2, -5), max(2, -5), abs(-INT_MAX))
    fn hyp(a, b) { return sqrt(a * a + b * b) }
    print(hyp(3.0, 4.0), pow(2.0, 10.0), exp(log(10.0)), atan2(0.0, -1.0))
    fn pick(a, b) { return min(a, b) }
    print(pick(1, 2), pick(1.5, 0.5))
    let PI = 3
    print(PI + 1)
    """
    out, code = same(src, tmp_path)
    assert code == 0
    assert out.splitlines()[0].startswith("3.141592653589793 2.718281828459045 1.2246467991473532e-16 -1.0")


def test_fixed_point_conversions(tmp_path):
    """The trainers' decimal-option -> fixed-point conversions (examples/hybrid_int_train.tern qround, lr_q,
    set_gain=, lr_min=, elr=) are the same integers interpreted and compiled, and are round(F 2^k): `int()`
    already rounds (ties to even), so the +0.5 of round-half-up needs the floor around it."""
    vals = ["0.1", "0.3", "0.0005", "1e-4", "0.15", "0.05", "0.9", "0.95", "0.01", "0.002", "2.675", "4.35",
            "0.00000762939453125", "0.00002288818359375", "0.00003814697265625",  # exact ties at Q16
            "0.000000029802322387695312500",                                      # an exact tie at Q24
            "0.30000000000000004", "-0.3", "-0.0"]
    src = """
    fn qround(x) { return int(floor(x + 0.5)) }
    let vals = [%s]
    for v in vals {
        let f = parse_float(v)
        print(qround(f * 65536.0), qround(f * 16777216.0), int(f * 65536.0), f)
    }
    """ % ", ".join(f'"{v}"' for v in vals)
    out, code = same(src, tmp_path)
    assert code == 0
    for v, line in zip(vals, out.splitlines()):
        f = float(v)
        q16, q24, rne, shown = line.split()
        assert int(q16) == math.floor(f * 65536.0 + 0.5), v
        assert int(q24) == math.floor(f * 16777216.0 + 0.5), v
        assert int(rne) == round(f * 65536.0), v
        assert shown == repr(f), v


def test_libm_is_python_math():
    """Python's math calls the same libm as the C runtime: spot-check through ctypes."""
    from tern.stdlib import _libm
    rnd = random.Random(3)
    for _ in range(2000):
        x = rnd.uniform(-50, 50)
        for name in ("exp", "sin", "cos", "tan"):
            assert getattr(math, name)(x) == getattr(_libm, name)(x)
        if x > 0:
            assert math.log(x) == _libm.log(x)
        y = rnd.uniform(-5, 5)
        assert math.atan2(x, y) == _libm.atan2(x, y)
        assert math.pow(abs(x), y) == _libm.pow(abs(x), y)


# -------------------------------------------------------------------- random


def test_splitmix_reference():
    """rand_seed(0) seeds xoshiro256** with splitmix64(0)'s first four outputs."""
    r = Rng()
    r.seed(0)
    assert r.st.s[0] == 0xE220A8397B1DCDAF
    assert r.st.s[1] == 0x6E789E6AA1B965F4


@pytest.mark.parametrize("seed", [0, 1, 42, -7, 6078832729528464400])
def test_random_sequences(seed, tmp_path):
    src = f"""
    rand_seed({seed})
    let i = 0
    while i < 50 {{
        print(rand_int(1, 6), rand_int(-1000000, 1000000), rand_int(0, 0), rand_int(-INT_MAX, INT_MAX), rand_float())
        i = i + 1
    }}
    let xs = ["a", "b", "c", "d", "e", "f", "g"]
    shuffle(xs)
    print(join(xs, ""))
    let ns = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    shuffle(ns)
    print(ns[0], ns[1], ns[2], ns[9])
    let empty = []
    push(empty, 1.5)
    shuffle(empty)
    print(empty[0])
    """
    out, code = same(src, tmp_path)
    assert code == 0
    rows = [l.split() for l in out.splitlines()[:50]]
    assert all(1 <= int(r[0]) <= 6 and r[2] == "0" and 0.0 <= float(r[4]) < 1.0 for r in rows)
    assert len({r[1] for r in rows}) > 40


RAND_SRC = """
print(rand_int(0, INT_MAX), rand_int(-INT_MAX, INT_MAX), rand_float())
let xs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
shuffle(xs)
print(xs[0], xs[9])
"""


def no_seed_env():
    return {k: v for k, v in os.environ.items() if k != "TERN_SEED"}


def interpret_env(src, monkeypatch, seed):
    with monkeypatch.context() as m:
        if seed is None:
            m.delenv("TERN_SEED", raising=False)
        else:
            m.setenv("TERN_SEED", seed)
        return interpret(src)


def test_random_os_seeded_by_default(tmp_path, monkeypatch):
    """Without rand_seed and TERN_SEED, every run draws a fresh seed from the OS."""
    a, b = (interpret_env(RAND_SRC, monkeypatch, None) for _ in range(2))
    assert a[1] == b[1] == 0 and a[0] != b[0]
    c, d = (native(RAND_SRC, tmp_path, env=no_seed_env()) for _ in range(2))
    assert c[1] == d[1] == 0 and c[0] != d[0] and c[0] != a[0]


def test_random_tern_seed(tmp_path, monkeypatch):
    """TERN_SEED=5 fixes the default seed: rand_seed(5), in both implementations."""
    want = interpret_env("rand_seed(5)\n" + RAND_SRC, monkeypatch, None)
    assert interpret_env(RAND_SRC, monkeypatch, "5") == want
    assert native(RAND_SRC, tmp_path, env=dict(no_seed_env(), TERN_SEED="5")) == want
    assert interpret_env(RAND_SRC, monkeypatch, "-12") == interpret_env("rand_seed(-12)\n" + RAND_SRC, monkeypatch, None)
    assert interpret_env(RAND_SRC, monkeypatch, "6") != want


def test_random_rand_seed_overrides_tern_seed(tmp_path, monkeypatch):
    src = "rand_seed(1)\n" + RAND_SRC + "rand_seed(1)\n" + RAND_SRC
    want = interpret_env(src, monkeypatch, None)
    lines = want[0].splitlines()
    assert lines[:2] == lines[2:]
    for seed in ("5", "77"):
        assert interpret_env(src, monkeypatch, seed) == want
        assert native(src, tmp_path, env=dict(no_seed_env(), TERN_SEED=seed)) == want
    # reseeding later in the program: the first draw used the default seed, rand_seed(5) restarts
    src = "let a = rand_int(0, 1000000)\nrand_seed(5)\nlet b = rand_int(0, 1000000)\nprint(a == b)\n"
    assert interpret_env(src, monkeypatch, "5") == ("true\n", 0)
    assert native(src, tmp_path, env=dict(no_seed_env(), TERN_SEED="5")) == ("true\n", 0)


@pytest.mark.parametrize("seed", ["x", "1.5", "0x10", "99999999999999999999", "6078832729528464401", " 5"])
def test_random_bad_tern_seed(seed, tmp_path, monkeypatch):
    out, code = interpret_env(RAND_SRC, monkeypatch, seed)
    assert code == 1
    assert native(RAND_SRC, tmp_path, env=dict(no_seed_env(), TERN_SEED=seed)) == (out, code)
    with monkeypatch.context() as m:
        m.setenv("TERN_SEED", seed)
        with pytest.raises(TernError, match="is not an integer seed"):
            Interpreter(out=lambda s: None).run(RAND_SRC)
    # a program that seeds explicitly never reads TERN_SEED
    assert interpret_env("rand_seed(3)\n" + RAND_SRC, monkeypatch, seed)[1] == 0


SECURE_SRC = """
let n = parse_int(args()[0])
let counts = [0, 0, 0, 0, 0, 0]
let lo = INT_MAX
let hi = -INT_MAX
let i = 0
while i < n {
    let v = secure_int(1, 6)
    counts[v - 1] = counts[v - 1] + 1
    let w = secure_int(-INT_MAX, INT_MAX)
    if w < lo { lo = w }
    if w > hi { hi = w }
    i = i + 1
}
print(counts[0], counts[1], counts[2], counts[3], counts[4], counts[5])
print(lo < -INT_MAX / 2, hi > INT_MAX / 2, secure_int(7, 7), secure_int(-3, -3))
let b = secure_bytes(n)
let bc = [0, 0, 0, 0]
let bmin = 255
let bmax = 0
for x in b {
    let k = 0
    if x >= 64 { k = 1 }
    if x >= 128 { k = 2 }
    if x >= 192 { k = 3 }
    bc[k] = bc[k] + 1
    if x < bmin { bmin = x }
    if x > bmax { bmax = x }
}
print(len(b), bmin, bmax, bc[0], bc[1], bc[2], bc[3], len(secure_bytes(0)))
rand_seed(1)
let s1 = secure_int(0, INT_MAX)
rand_seed(1)
print(s1 != secure_int(0, INT_MAX))
"""


def check_secure(out, n):
    lines = out.splitlines()
    counts = [int(x) for x in lines[0].split()]
    assert sum(counts) == n and all(abs(c - n / 6) < n / 12 for c in counts)
    assert lines[1] == "true true 7 -3"
    f = lines[2].split()
    assert int(f[0]) == n and 0 <= int(f[1]) <= 3 and 252 <= int(f[2]) <= 255
    assert all(abs(int(c) - n / 4) < n / 8 for c in f[3:7]) and f[7] == "0"
    assert lines[3] == "true"


def test_secure_random(tmp_path):
    """secure_int / secure_bytes: unseedable OS randomness, so only ranges and rough uniformity."""
    n = 6000
    out, code = interpret(SECURE_SRC, [str(n)])
    assert code == 0, out
    check_secure(out, n)
    out2, code = native(SECURE_SRC, tmp_path, [str(n)])
    assert code == 0, out2
    check_secure(out2, n)
    assert out != out2


def test_secure_random_reference():
    from tern.stdlib import secure_bytes, secure_int
    assert {secure_int(0, 2) for _ in range(300)} == {0, 1, 2}
    big = [secure_int(-10**18, 10**18) for _ in range(200)]
    assert len(set(big)) == 200 and min(big) < -10**17 and max(big) > 10**17
    v = list(secure_bytes(4096).values)
    assert len(v) == 4096 and min(v) >= 0 and max(v) <= 255 and len(set(v)) > 200


def test_random_distribution():
    r = Rng()
    r.seed(123)
    counts = [0] * 6
    for _ in range(60000):
        counts[r.int(1, 6) - 1] += 1
    assert all(9500 < c < 10500 for c in counts)
    fs = [r.float() for _ in range(10000)]
    assert 0.48 < sum(fs) / len(fs) < 0.52


# ---------------------------------------------------------------------- time


def test_time(tmp_path):
    src = """
    let t = now_unix()
    let t0 = clock_ns()
    sleep_ms(30)
    sleep_ms(0)
    sleep_ms(-5)
    let dt = clock_ns() - t0
    print(dt >= 30000000, dt < 2000000000)
    print(t)
    """
    before = int(time.time())
    out, code = same_lines(src, tmp_path, 1)
    lines = out.splitlines()
    assert lines[0] == "true true" and before - 1 <= int(lines[1]) <= int(time.time()) + 1


def same_lines(src, tmp_path, n):
    """Compare only the first n lines (the rest depends on the time)."""
    got, want = native(src, tmp_path), interpret(src)
    assert got[0].splitlines()[:n] == want[0].splitlines()[:n] and got[1] == want[1]
    return got


# ---------------------------------------------------------------- stdout timing

PROGRESS = """
print("first")
sleep_ms(1500)
print("a")
print("b")
print("c")
sleep_ms(1500)
print("end")
"""


def read_progress(cmd, env=None):
    """Run cmd with stdout into a pipe: [(line, seconds before the end of its output)] (it sleeps 1.5 s after
    "first" and after the burst "a b c")."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, env=env)
    got = []
    try:
        for line in p.stdout:
            got.append((line.rstrip("\n"), time.monotonic()))
        end = time.monotonic()
    finally:
        p.wait(timeout=30)
    assert p.returncode == 0
    return [(line, end - t) for line, t in got]


@pytest.mark.parametrize("runner", ["compiled", "interpreted"])
def test_stdout_progress_reaches_a_pipe_before_exit(runner, tmp_path):
    """Into a pipe or a file, a print reaches it while the program runs (tern/rt.c stdout_line; the interpreter:
    tern/__main__.py stdout_print): a lone line at once, a burst's last line within a flusher tick; output unchanged."""
    if runner == "compiled":
        exe = tmp_path / "prog"
        build(PROGRESS, exe)
        cmd = ["perl", "-e", "alarm 20; exec @ARGV", str(exe)]
    else:
        src = tmp_path / "prog.tern"
        src.write_text(PROGRESS)
        cmd = [sys.executable, "-m", "tern", str(src)]
    env = {k: v for k, v in os.environ.items() if k not in ("TERN_LINE_BUFFERED", "TERN_STDOUT_BUFFERED")}
    got = read_progress(cmd, env)
    assert [line for line, _ in got] == ["first", "a", "b", "c", "end"]
    left = dict(got)
    assert left["first"] > 2.0 and left["c"] > 1.0, got  # each well before the program's end
    # TERN_STDOUT_BUFFERED=1: block buffered, everything at exit
    got = read_progress(cmd, {**env, "TERN_STDOUT_BUFFERED": "1"})
    assert [line for line, _ in got] == ["first", "a", "b", "c", "end"] and got[0][1] < 0.5, got


# ------------------------------------------------------------------- examples


def test_forward_example_takes_args():
    src = (ROOT / "examples" / "forward.tern").read_text()
    asm = compile_source(src)
    assert "_rt_args" in asm
    assert 'arg(0, "data/check/forward/model.npz")' in src
