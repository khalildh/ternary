"""Sequential `for` loops and `break` / `continue`: compiled output (stdout and exit code) must
equal the interpreter's; static errors are the same in both."""

import os
import platform
import shutil
import subprocess

import pytest

from tern.compiler import build, compile_source
from tern.interp import Interpreter
from tern.runtime import TernError

needs_clang = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)


def interpret(src):
    out = []
    try:
        Interpreter(out=out.append).run(src)
        return "".join(line + "\n" for line in out), 0
    except TernError:
        return "".join(line + "\n" for line in out), 1


def native(src, tmp_path, env=None):
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30, env=env)
    return r.stdout, r.returncode


def same(src, tmp_path):
    want = interpret(src)
    assert native(src, tmp_path) == want
    return want[0].splitlines()


PROGRAMS = {
    "ranges": ("""
for i in 0..4 {
    print(i)
}
for i in 3..3 {
    print("empty")
}
for i in 5..2 {
    print("backwards is empty")
}
for i in -3..0 {
    print(i)
}
let lo = 2
let hi = 4
for i in lo..hi {
    hi = 100
    print(i, hi)
}
fn f(x) {
    print("eval", x)
    return x
}
for i in f(1)..f(3) {
    print(i)
}
for i in INT_MAX - 2..INT_MAX {
    print(i == INT_MAX - 1 | i == INT_MAX - 2)
}
let total = 0
for _ in 0..10 {
    total = total + 1
}
print(total)
for i in 0..3 {
    i = i * 10
    print(i)
}
""", ["0", "1", "2", "3", "-3", "-2", "-1", "2 100", "3 100", "eval 1", "eval 3", "1", "2", "true", "true",
      "10", "0", "10", "20"]),
    "nested_break_continue": ("""
for i in 0..4 {
    if i == 2 {
        continue
    }
    for j in 0..10 {
        if j > i {
            break
        }
        if j == 1 {
            continue
        }
        print(i, j)
    }
}
let n = 0
while n < 100 {
    n = n + 1
    if n % 2 == 0 {
        continue
    }
    if n > 7 {
        break
    }
    print("odd", n)
}
print("n", n)
fn find(xs, v) {
    let at = -1
    let k = 0
    for x in xs {
        if x == v {
            at = k
            break
        }
        k = k + 1
    }
    return at
}
print(find([5, 6, 7], 7), find([5, 6, 7], 9))
fn first_big(xs) {
    for x in xs {
        if x > 10 {
            return x
        }
    }
    return 0
}
print(first_big([1, 20, 30]), first_big([1]))
""", ["0 0", "1 0", "3 0", "3 2", "3 3", "odd 1", "odd 3", "odd 5", "odd 7", "n 9", "2 -1", "20 0"]),
    "break_in_match": ("""
let i = 0
while true {
    i = i + 1
    match i {
        4 => continue
        7 => {
            if i > 6 {
                break
            }
        }
        _ => print("i", i)
    }
    let r = match i {
        5 => { continue }
        _ => i * 2
    }
    print("r", r)
}
for t in [true, unknown, false, true] {
    match t {
        true => print("yes")
        unknown => break
        false => print("no")
    }
}
for k in 0..9 {
    let s = k <=> 4
    match s {
        '-' => continue
        '0' => print("mid", k)
        '+' => break
    }
}
""", ["i 1", "r 2", "i 2", "r 4", "i 3", "r 6", "i 5", "i 6", "r 12", "yes", "mid 4"]),
    "collections": ("""
let xs = [3, 1, 2]
for x in xs {
    push(xs, x * 10)
    print(x)
}
print(len(xs))
let ys = [1, 2, 3]
for y in ys {
    if len(ys) == 3 {
        ys[2] = 99
    }
    print(y)
}
let iv = ints_zeros(3)
iv[0] = -4
iv[2] = 7
for v in iv {
    print(v)
}
let fv = floats_zeros(2)
fv[1] = 2.5
for v in fv {
    print(v * 2.0)
}
for c in "Az!" {
    print(c)
}
for c in "" {
    print("never")
}
let tv = tvec(['+', '0', '-', '+'])
let plus = 0
for t in tv {
    match t {
        '+' => { plus = plus + 1 }
        _ => print(t)
    }
}
print(plus)
let names = ["a", "bb"]
for s in names {
    print(s + "!")
}
let grid = [[1, 2], [3]]
for row in grid {
    for v in row {
        print(v)
    }
}
let e = []
push(e, 1)
for x in [] {
    print("never")
}
""", ["3", "1", "2", "6", "1", "2", "99", "-4", "0", "7", "0.0", "5.0", "65", "122", "33", "'0'", "'-'", "2",
      "a!", "bb!", "1", "2", "3"]),
    "closures": ("""
let fs = []
for i in 0..3 {
    fn get() {
        return i
    }
    push(fs, get)
}
for f in fs {
    print(f())
}
let gs = []
for s in ["x", "y"] {
    fn show() {
        return s + "?"
    }
    push(gs, show)
}
for g in gs {
    print(g())
}
let hs = []
for i in 0..2 {
    fn bump() {
        i = i + 100
        return i
    }
    push(hs, bump)
    print("after", i)
}
print(hs[0](), hs[0](), hs[1]())
fn make(n) {
    let out = []
    for k in 0..n {
        fn kk() {
            return k * k
        }
        push(out, kk)
    }
    return out
}
let ms = make(4)
print(ms[1](), ms[3]())
let w = []
let j = 0
while j < 2 {
    let c = j
    fn wc() {
        return c
    }
    push(w, wc)
    j = j + 1
}
print(w[0](), w[1]())
""", ["0", "1", "2", "x?", "y?", "after 0", "after 1", "100 200 101", "1 9", "0 1"]),
    "in_functions_and_generics": ("""
fn total(xs) {
    let t = 0
    for x in xs {
        t = t + x
    }
    return t
}
fn count(xs) {
    let n = 0
    for _ in xs {
        n = n + 1
    }
    return n
}
print(total([1, 2, 3]), count([true, false]), count(["a"]), count("abcd"))
fn fsum(v) {
    let t = 0.0
    for x in v {
        t = t + x
    }
    return t
}
let fv = floats_zeros(3)
fv[0] = 1.5
print(fsum(fv))
let for = 3
let in = 4
print(for + in)
fn sq(break) {
    return break * break
}
print(sq(5))
""", ["6 2 1 4", "1.5", "7", "25"]),
    "tuple_patterns": ("""
let pairs = [(1, "a"), (2, "b"), (3, "c")]
for (n, s) in pairs {
    if n == 2 {
        continue
    }
    print(n, s)
}
let fs = []
for (n, _) in pairs {
    fn get() {
        return n * 100
    }
    push(fs, get)
}
print(fs[0](), fs[2]())
fn for(x) {
    return x + 1
}
print(for(1))
""", ["1 a", "3 c", "100 300", "2"]),
    "runtime_error_in_loop": ("""
let xs = [1, 2, 0, 4]
for x in xs {
    print(12 / x)
}
""", ["12", "6"]),
}


@needs_clang
@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_differential(name, tmp_path):
    src, want = PROGRAMS[name]
    assert same(src, tmp_path) == want


def test_interpreter_only_values():
    # a list of mixed values the compiler would reject is fine in the interpreter
    out = []
    Interpreter(out=out.append).run("for x in [1, \"a\", true] {\n    print(x)\n}")
    assert out == ["1", "a", "true"]


STATIC_ERRORS = [
    ("break\n", "'break' outside a loop"),
    ("if true {\n    continue\n}\n", "'continue' outside a loop"),
    ("while true {\n    fn f() {\n        break\n    }\n}\n", "cannot leave the function"),
    ("let a = ints_zeros(3)\nparallel for i in 0..3 {\n    if i == 1 {\n        continue\n    }\n    a[i] = i\n}\n",
     "cannot be used in a parallel body"),
    ("print(parallel sum i in 0..3 {\n    break\n    i\n})\n", "cannot be used in a parallel body"),
    ("while true {\n    print(1 + match 1 {\n        _ => { break }\n    })\n}\n", "not inside an expression"),
    ("for i in 0..3 {\n    let xs = [match i {\n        _ => { continue }\n    }]\n}\n", "not inside an expression"),
]


@pytest.mark.parametrize("src,msg", STATIC_ERRORS)
def test_static_errors(src, msg):
    with pytest.raises(TernError, match=msg):
        Interpreter(out=lambda s: None).run(src)
    with pytest.raises(TernError, match=msg):
        compile_source(src)


TYPE_ERRORS = [
    ("for x in 5 {\n    print(x)\n}\n", "cannot iterate over int"),
    ("for i in 0.0..3.0 {\n    print(i)\n}\n", "range start must be an int|float"),
]


@pytest.mark.parametrize("src,msg", TYPE_ERRORS)
def test_type_errors(src, msg):
    with pytest.raises(TernError, match=msg):
        Interpreter(out=lambda s: None).run(src)
    with pytest.raises(TernError):
        compile_source(src)


def test_iterate_error_message():
    with pytest.raises(TernError, match="for: cannot iterate over int"):
        compile_source("for x in 5 {\n    print(x)\n}\n")


def test_jump_inside_while_inside_expression_is_fine():
    out = []
    Interpreter(out=out.append).run("""
for i in 0..3 {
    let v = match i {
        1 => {
            let k = 0
            while true {
                k = k + 1
                if k == 5 {
                    break
                }
            }
            k
        }
        _ => i
    }
    print(v)
}
""")
    assert out == ["0", "5", "2"]


def test_names_stay_contextual():
    out = []
    Interpreter(out=out.append).run("let continue = 2\nlet break = 3\nprint(continue * break)\n"
                                    "fn for(in) {\n    return in + 1\n}\nprint(for(1))")
    assert out == ["6", "2"]


@needs_clang
def test_for_in_parallel_body(tmp_path):
    """A sequential for (with break / continue) inside parallel bodies and reductions, on every path."""
    src = """
let a = ints_zeros(6)
let w = [1, 2, 3, 4]
parallel for i in 0..6 {
    let s = 0
    for j in 0..i {
        if j == 1 {
            continue
        }
        if j == 4 {
            break
        }
        s = s + j
    }
    a[i] = s
}
for v in a {
    print(v)
}
print(parallel sum i in 0..4 {
    let t = 0
    for x in w {
        t = t + x * i
    }
    t
})
let g = ints_zeros(5)
gpu parallel for i in 0..5 {
    let s = 0
    for j in 0..10 {
        if j > i {
            break
        }
        if j == 2 {
            continue
        }
        s = s + j
    }
    g[i] = s
}
for v in g {
    print(v)
}
"""
    want = ["0", "0", "0", "2", "5", "5", "60", "0", "1", "1", "4", "8"]
    out, code = interpret(src)
    assert out.splitlines() == want and code == 0
    for mode in ("seq", "cpu", ""):
        assert native(src, tmp_path, env={**os.environ, "TERN_PARALLEL": mode}) == (out, 0)


def test_parallel_for_over_written_array_is_rejected():
    src = "let a = [1, 2]\nparallel for i in 0..2 {\n    for x in a {\n        a[i] = x\n    }\n}\n"
    with pytest.raises(TernError, match="also read at another index"):
        Interpreter(out=lambda s: None).run(src)
