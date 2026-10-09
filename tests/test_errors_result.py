"""Recoverable errors: the `?` operator, the try_ stdlib builtins (Result / Option instead of a
runtime error), unwrap / expect / panic. Differential: the compiled program's stdout and exit
code must equal the interpreter's; static errors must be the same in both where both check them."""

import platform
import shutil
import subprocess

import pytest

from tern.compiler import build, compile_source
from tern.interp import Interpreter
from tern.runtime import TernError

pytestmark = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)


def interpret(src):
    out = []
    try:
        Interpreter(out=out.append).run(src)
        return "".join(line + "\n" for line in out), 0, ""
    except TernError as e:
        return "".join(line + "\n" for line in out), 1, str(e)


def native(src, tmp_path):
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run(["perl", "-e", "alarm 20; exec @ARGV", str(exe)], capture_output=True, text=True, timeout=30)
    return r.stdout, r.returncode, r.stderr


def same(src, tmp_path):
    """Run both; stdout and exit code must agree. Returns (stdout, code, interp error, compiled stderr)."""
    out, code, err = interpret(src)
    nout, ncode, nerr = native(src, tmp_path)
    assert (nout, ncode) == (out, code)
    return out, code, err, nerr


PROPAGATE = """
fn sum_all(strs) {
    let total = 0
    let i = 0
    while i < len(strs) {
        total = total + try_parse_int(strs[i])?
        i = i + 1
    }
    return Ok(total)
}
print(sum_all(["1", "2", "0t+-"]), sum_all(["1", "b", "3"]), sum_all([]))

fn classify(o) {
    let v = match o {
        Some(x) if x > 0 => Some(x)?
        Some(_) => None?
        None => 0
    }
    return Some(v * 2)
}
print(classify(Some(4)), classify(Some(-1)), classify(None))

fn outer(xs) {
    fn inner(s) {
        let n = try_parse_float(s)?
        return Ok(n * 2.0)
    }
    let a = inner(xs[0])
    let b = inner(xs[1])?
    return Ok((a, b))
}
print(outer(["1.5", "2.0"]), outer(["x", "2.0"]), outer(["1.0", "y"]))

fn half(n) { if n % 2 != 0 { return Err(n) }; return Ok(n / 2) }
fn quarter(n) { return Ok(half(half(n)?)?) }
print(quarter(8), quarter(6), quarter(5))

fn first_even(l) {
    let i = 0
    while true {
        let v = try_get(l, i)?
        if v % 2 == 0 { return Some(v) }
        i = i + 1
    }
    return None
}
print(first_even([1, 3, 4, 6]), first_even([1, 3]), first_even([]))

fn tag(e) { return "bad int: " + e }
fn both(a, b) {
    let x = map_err(try_parse_int(a), tag)?
    let y = ok_or(try_find(b, "="), "no =")?
    return Ok(x + y)
}
print(both("40", "ab=c"), both("4x", "="), both("1", "abc"))

fn make_checker(limit) {
    let seen = 0
    fn check(s) {
        let n = try_parse_int(s)?
        if n > limit { return Err("too big: " + s) }
        seen = seen + 1
        return Ok(seen)
    }
    return check
}
let c = make_checker(10)
print(c("3"), c("30"), c("x"), c("4"))

fn lookup(names, key) {
    let i = 0
    while i < len(names) {
        let (k, v) = try_get(names, i)?
        if k == key { return Some(v) }
        i = i + 1
    }
    return None
}
let table = [("a", 1), ("b", 2)]
print(lookup(table, "b"), lookup(table, "z"), unwrap_or(lookup(table, "z"), 0))
"""

PROPAGATE_OUT = """\
Ok(5) Err("parse_int(): cannot parse 'b'") Ok(0)
Some(8) None Some(0)
Ok((Ok(3.0), 4.0)) Ok((Err("parse_float(): cannot parse 'x'"), 4.0)) Err("parse_float(): cannot parse 'y'")
Ok(2) Err(3) Err(5)
Some(4) None None
Ok(42) Err("bad int: parse_int(): cannot parse '4x'") Err("no =")
Ok(1) Err("too big: 30") Err("parse_int(): cannot parse 'x'") Ok(2)
Some(2) None 0
"""


def test_propagation(tmp_path):
    out, code, _, _ = same(PROPAGATE, tmp_path)
    assert (out, code) == (PROPAGATE_OUT, 0)


def test_stdlib_results(tmp_path):
    good = tmp_path / "good.txt"
    good.write_bytes("one\ntwo ü\n\nthree".encode())
    nul = tmp_path / "nul.txt"
    nul.write_bytes(b"a\0b")
    bad = tmp_path / "bad.txt"
    bad.write_bytes(b"\xff\xfe")
    src = f"""
fn show_lines(r) {{
    return match r {{
        Ok(ls) => format("{{}} lines, last {{}}", len(ls), ls[len(ls) - 1])
        Err(e) => e
    }}
}}
fn show_bytes(r) {{ return match r {{ Ok(b) => format("{{}} bytes", len(b)), Err(e) => e }} }}
let ints = ["12", "-0t+-", "+7", "", "1.5", "0t", "6078832729528464400", "6078832729528464401", " 3"]
let i = 0
while i < len(ints) {{
    print(try_parse_int(ints[i]))
    i = i + 1
}}
let fl = ["1.5", "-.5", "1e3", "inf", "x", "1e", ".", ""]
i = 0
while i < len(fl) {{
    print(try_parse_float(fl[i]))
    i = i + 1
}}
print(try_read_file("{good}"))
print(show_lines(try_read_lines("{good}")), show_bytes(try_read_bytes("{good}")))
print(try_read_file("{tmp_path}/missing.txt"))
print(show_lines(try_read_lines("{tmp_path}/missing.txt")), show_bytes(try_read_bytes("{tmp_path}/missing.txt")))
print(try_read_file("{nul}"), show_bytes(try_read_bytes("{nul}")))
print(try_read_file("{bad}"), show_lines(try_read_lines("{bad}")))
print(try_read_file("{tmp_path}"))
print(try_find("hello", "l"), try_find("hello", ""), try_find("hello", "z"), try_find("ü!", "!"))
print(try_get([1, 2], 0), try_get([1, 2], 2), try_get(["a"], -1), unwrap(try_get([[7]], 0))[0])
print(get_env("TERN_SURELY_UNSET_VARIABLE_42"), is_some(get_env("HOME")))
"""
    out, code, _, _ = same(src, tmp_path)
    assert code == 0
    lines = out.splitlines()
    assert lines[:9] == ["Ok(12)", "Ok(-2)", "Ok(7)", "Err(\"parse_int(): cannot parse ''\")",
                         "Err(\"parse_int(): cannot parse '1.5'\")", "Err(\"parse_int(): cannot parse '0t'\")",
                         "Ok(6078832729528464400)", "Err(\"parse_int(): '6078832729528464401' is out of range\")",
                         "Err(\"parse_int(): cannot parse ' 3'\")"]
    assert lines[9:17] == ["Ok(1.5)", "Ok(-0.5)", "Ok(1000.0)", "Ok(inf)", "Err(\"parse_float(): cannot parse 'x'\")",
                           "Err(\"parse_float(): cannot parse '1e'\")", "Err(\"parse_float(): cannot parse '.'\")",
                           "Err(\"parse_float(): cannot parse ''\")"]
    assert "\n".join(lines[17:21]) == 'Ok("one\ntwo ü\n\nthree")'
    assert lines[21] == "4 lines, last three 17 bytes"
    assert f'Err("cannot read {tmp_path}/missing.txt: No such file or directory")' in out
    assert f'Err("{nul}: contains a NUL byte") 3 bytes' in out
    assert f'Err("{bad}: not valid UTF-8") {bad}: not valid UTF-8' in out
    assert f"cannot read {tmp_path}: Is a directory" in out
    assert lines[-3:] == ["Some(2) Some(0) None Some(2)", "Some(1) None None 7", "None true"]


@pytest.mark.parametrize("body, message", [
    ("print(unwrap(Some(1)))\nprint(unwrap(try_get([1], 3)))", "unwrap() on None"),
    ("print(unwrap(Ok(2)))\nprint(unwrap(try_parse_int(\"z\")))", "unwrap() on Err(\"parse_int(): cannot parse 'z'\")"),
    ("print(unwrap(Err((1, \"a\"))))", 'unwrap() on Err((1, "a"))'),
    ("print(expect(Some(3), \"x\"))\nprint(expect(try_find(\"ab\", \"c\"), \"no c in ab\"))", "no c in ab"),
    ("print(expect(Err(5), \"bad input\"))", "bad input"),
    ("fn pick(o) { return match o { Some(x) => x, None => panic(\"empty\") } }\nprint(pick(Some(1)))\nprint(pick(None))",
     "empty"),
    ("print(1)\npanic(format(\"stop at {}\", 2))\nprint(3)", "stop at 2"),
])
def test_failures(body, message, tmp_path):
    out, code, err, nerr = same(body, tmp_path)
    assert code == 1
    assert err.endswith(message)
    assert message in nerr


@pytest.mark.parametrize("src, message", [
    ('fn f(s) {\n    if s == "" { return Err(0) }\n    let n = try_parse_int(s)?\n    return Ok(n)\n}\nprint(f("1"))',
     "'?' on Result[int, str] returns Err(str), so the function must return Result[_, str], not Result[?, int]"),
    ('fn f(s) {\n    let n = try_parse_int(s)?\n    return n\n}\nprint(f("1"))',
     "this function returns Result[?, str] because it uses '?', but this return gives int"),
    ('fn f(s) {\n    return 0\n    let n = try_parse_int(s)?\n}\nprint(f("1"))',
     "'?' on Result[int, str] returns Err(str), so the function must return Result[_, str], not int"),
    ('fn f(l) {\n    let x = try_get(l, 0)?\n    return Ok(x)\n}\nprint(f([1]))',
     "this function returns Option[?] because it uses '?', but this return gives Result[?, ?]"),
    ('fn f(x) {\n    let n = unwrap(x)\n    return n\n}\nprint(f(3))', "2:19: unwrap() needs an Option or Result, got int"),
    ('print(unwrap(5))', "unwrap() needs an Option or Result, got int"),
    ('print(expect(Some(1), 2))', "type mismatch"),
    ('fn g(y) { return y }\nlet r = Ok(1)\nif false { r = Err(g) }\nprint(unwrap(r))',
     "unwrap() (it prints the error value) is not defined on fn"),
])
def test_type_errors(src, message):
    with pytest.raises(TernError, match=None) as e:
        compile_source(src)
    assert message in str(e.value)


@pytest.mark.parametrize("src, message", [
    ('let n = try_parse_int("1")?\nprint(n)', "1:27: '?' outside a function"),
    ('fn f(s) {\n    let n = try_parse_int(s)?\n    print(n)\n}\nf("1")', "2:29: f() uses '?' but never returns a value"),
    ('fn f(l) {\n    parallel for i in 0..2 {\n        let x = try_get(l, i)?\n    }\n    return Some(1)\n}\nprint(f([1]))',
     "3:30: '?' inside a parallel body"),
])
def test_static_errors_in_both(src, message):
    """Placement errors are found before running, by both implementations."""
    out, code, err = interpret(src)
    assert (out, code) == ("", 1) and message in err
    with pytest.raises(TernError) as e:
        compile_source(src)
    assert message in str(e.value)


def test_interp_dynamic_check():
    out, code, err = interpret("fn f(x) {\n    let n = x?\n    return Ok(n)\n}\nprint(f(3))")
    assert code == 1 and "2:14: '?' needs an Option or Result, got int" in err


def test_try_on_closure_returns_from_closure(tmp_path):
    src = """
fn run(items) {
    let errors = []
    fn each(s) {
        let n = try_parse_int(s)?
        return Ok(n * 10)
    }
    let i = 0
    while i < len(items) {
        match each(items[i]) {
            Ok(v) => print("ok", v)
            Err(e) => push(errors, e)
        }
        i = i + 1
    }
    return len(errors)
}
print(run(["1", "q", "2", "r"]))
"""
    out, code, _, _ = same(src, tmp_path)
    assert (out, code) == ("ok 10\nok 20\n2\n", 0)
