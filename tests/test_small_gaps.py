"""Small language gaps: the unit literal `()`, multi-line bracketed expressions (newlines inside
( ) / [ ] and after a trailing operator, trailing commas), and short trit vectors.
Differential: compiled output must equal the interpreter's."""

import platform
import shutil
import subprocess
import textwrap

import pytest

from tern.compiler import build
from tern.interp import Interpreter
from tern.lexer import tokenize
from tern.parser import parse
from tern.runtime import TernError

HAS_COMPILER = platform.machine() == "arm64" and platform.system() == "Darwin" and shutil.which("clang")
needs_compiler = pytest.mark.skipif(not HAS_COMPILER, reason="needs clang on Apple Silicon")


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
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    return r.stdout, r.returncode


def same(src, tmp_path, expect=None):
    src = textwrap.dedent(src)
    want = interpret(src)
    assert want[1] == 0, want
    if expect is not None:
        assert want[0] == expect
    if HAS_COMPILER:
        assert native(src, tmp_path) == want
    return want[0]


def fails(src, message):
    with pytest.raises(TernError, match=message):
        Interpreter(out=lambda s: None).run(textwrap.dedent(src))


# ------------------------------------------------------------------ unit literal


UNIT_PROGRAM = """
fn shout(x) {
    print(x)
}
fn early(b) -> () {
    if b {
        return ()
    }
    print("late")
}
fn noop() {
    return ()
}
fn report(n: int) {
    match n <=> 0 {
        '+' => print("pos", n)
        '0' => ()
        '-' => {}
    }
}
fn pick(n: int) -> () {
    return match n > 0 {
        true => shout(n)
        _ => ()
    }
}
let u = shout(1)
let v = match 1 < 2 {
    true => shout(2)
    _ => ()
}
let w: () = ()
let x: unit = ()
match w {
    () => print("unit arm")
}
let r = match x { () => 7 }
print(r)
let () = early(false)
early(true)
noop()
report(5)
report(0)
report(-5)
pick(3)
pick(-3)
let us = [(), u, v]
print(len(us))
let t = ((), 4)
print(t.1)
let f = noop
f()
let k = match () {
    () if 1 < 2 => "guarded"
    _ => "other"
}
print(k)
"""


def test_unit_literal(tmp_path):
    same(UNIT_PROGRAM, tmp_path, "1\n2\nunit arm\n7\nlate\npos 5\n3\n3\n4\nguarded\n")


def test_unit_parses_apart_from_grouping_and_tuples():
    from tern import parser as P
    prog = parse("let a = ()\nlet b = (1)\nlet c = (1, 2)\nlet d = (1, 2,)\nlet e = ((), ())\nf()\n")
    a, b, c, d, e, call = [s.value if hasattr(s, "value") else s for s in prog.stmts]
    assert isinstance(a, P.Literal) and a.value is None
    assert isinstance(b, P.Literal) and b.value == 1
    assert isinstance(c, P.TupleLit) and len(c.items) == 2
    assert isinstance(d, P.TupleLit) and len(d.items) == 2
    assert isinstance(e, P.TupleLit) and all(isinstance(i, P.Literal) and i.value is None for i in e.items)
    assert isinstance(call, P.Call) and call.args == []


def test_unit_errors():
    fails("print((1,))", "a tuple needs at least two items")
    fails("let x: int = ()", "annotated int")
    fails("print(match 3 { () => 1 })", "no match arm for 3")  # compiled: a type error


def test_empty_block(tmp_path):
    same("""
    fn f() {}
    let y = match 1 { 1 => {}, _ => () }
    f()
    while false {}
    print("ok")
    """, tmp_path, "ok\n")


# ------------------------------------------------------------------ multi-line expressions


MULTILINE_PROGRAM = """
type Point = { x: int, y: int }
type Shape =
    | Circle(int)
    | Rect(
        int,
        int,
    )
fn add3(
    a: int,
    b: int,
    c: int,
) -> int {
    return a + b + c
}
fn area(s: Shape) -> int {
    return match s {
        Circle(r) => 3 * r *
            r
        Rect(
            w,
            h,
        ) => w * h
    }
}
let xs = [
    1,
    2,   # a comment inside a list
    3,
]
let ys = [

    4, 5,

    6
]
let nested = [
    [1, 2,],
    [
        3,
        4,
    ],
]
print(len(xs), len(ys), len(nested), nested[1][1])
print(add3(
    1,
    2,
    3,
))
let p = Point {
    x: add3(1,
            1, 1),
    y: 4,
}
print(p.x, p.y)
let q = Point { x: 1, y: 2, }
print(q.x +
      q.y)
let t = (
    "a",
    2,
)
print(t.0, t.1)
let grouped = (
    1 +
    2
) * 3
print(grouped)
let total = xs[0] +
    xs[1] *
    xs[2]
print(total)
let cond = xs[0] < xs[1] &
    xs[1] < xs[2]
print(cond)
let m: list[
    int,
] = []
print(len(m))
print(area(Rect(
    2,
    5,
)), area(Circle(2)))
let label = match xs[0] {
    1 =>
        "one"
    _ => "other"
}
print(label)
let inside = [match xs[1] {
    2 => "two"
    _ => "?"
}, "x"]
print(inside[0], inside[1])
print(max(
    match p.y { 4 => 40, _ => 0 },
    7,
))
let a = 5
let b = a
- 1
print(a, b)
"""


def test_multiline(tmp_path):
    same(MULTILINE_PROGRAM, tmp_path,
         "3 3 2 4\n6\n3 4\n3\na 2\n9\n7\ntrue\n0\n10 12\none\ntwo x\n40\n5 5\n")


def test_block_statements_still_separate(tmp_path):
    same("""
    let n = 3
    if n > 1 {
        print(n)
        print(n + 1)
    }
    fn f(x) {
        let y = x * 2
        print(y)
        return y
    }
    let z = f(
        n,
    )
    print(z)
    let r = match n { 3 => { print("a")
        print("b")
        1 }, _ => 2 }
    print(r)
    """, tmp_path, "3\n4\n6\n6\na\nb\n1\n")


def test_newlines_in_brackets_are_not_tokens():
    kinds = [t.kind for t in tokenize("f(1,\n2)\n[3,\n4]\n{\n}\n")]
    assert kinds.count("newline") == 4  # after f(...), after [...], inside { }, after }
    assert [t.kind for t in tokenize("a +\n\n  b\n")].count("newline") == 1
    assert [t.kind for t in tokenize("f(match x {\n1 => 2\n})\n")].count("newline") == 3  # after {, after 2, after )


def test_multiline_errors():
    fails("let a = 1\nlet x = a\n  + 2\n", "unexpected '\\+'")
    fails("print(1, 2\nlet x = 3\n", "unclosed '\\('")
    fails("let xs = [1, 2\n", "unclosed '\\['")
    fails("let x = 1 +\n", "unexpected 'eof'")
    fails("if true\n{ print(1) }\n", "expected '\\{', got 'newline'")
    fails("f(1,,2)", "unexpected ','")


# ------------------------------------------------------------------ short trit vectors
# Planes are ceil(len / 64) 64-bit words (one allocation for both planes): NEON over pairs of
# words, scalar code for an odd last word. Every op at every boundary size, compiled == interpreted
# (and the GPU loop reads the planes too).

TVEC_SIZES = [0, 1, 63, 64, 65, 127, 128, 129, 1000]

TVEC_PROGRAM = """
fn gen(n, seed0) {
    let xs = []
    let s = seed0
    for i in 0..n {
        s = (s * 1103515245 + 12345) % 2147483648
        push(xs, sign(s % 3))
    }
    return tvec(xs)
}
fn show(v) {
    let h = 0
    for t in v {
        h = (h * 3 + int(t)) % 1000000007
    }
    print(len(v), tvec_count(v, '+'), tvec_count(v, '-'), tvec_count(v, '0'), tvec_all(v), tvec_any(v),
          tvec_int(v), h)
    print(v)
}
let n = NN
let a = gen(n, 7)
let b = gen(n, 99)
show(a)
show(b)
show(a & b)
show(a | b)
show(-a)
show(rot a)
show(rot rot rot a)
show(tvec_zeros(n))
show(rot tvec_zeros(n))
show(rot rot tvec_zeros(n))
show(-(rot tvec_zeros(n)) & a)
print(a == b, a != b, a == a, a != a, (a & b) == (b & a), -(-a) == a, rot rot rot a == a)
print(tvec_dot(a, b), tvec_dot(a, a), tvec_dot(a, -a), tvec_dot(rot tvec_zeros(n), b))
print(parallel sum i in 0..n { int(a[i]) * int(b[i]) })
let c = a
for i in 0..n {
    if i % 3 == 0 {
        c[i] = b[i]
    }
}
show(c)
show(a)
print(c == a, c != a)
if n > 0 {
    let d = a
    d[n - 1] = rot a[n - 1]
    print(d == a, d != a, tvec_get(d, n - 1), a[n - 1])
    let e = a
    e[0] = rot a[0]
    print(e == a, a[0..n] == a)
}
for lo in [0, 1, 63, 64, 65, n / 2, n] {
    if lo <= n {
        show(a[lo..n])
        show(b[0..n - lo])
    }
}
let l = tvec_list(a)
print(len(l), tvec(l) == a)
let out = ints_zeros(n)
gpu parallel for i in 0..n {
    out[i] = int(a[i]) * 3 + int(tvec_get(b, i)) + tvec_len(a)
}
let total = 0
for i in 0..n {
    total = total + out[i] * (i % 7 + 1)
}
print(total)
"""


@pytest.mark.parametrize("n", TVEC_SIZES)
def test_tvec_sizes(n, tmp_path):
    out = same(TVEC_PROGRAM.replace("NN", str(n)), tmp_path)
    assert out.splitlines()[0].startswith(f"{n} ")


@needs_compiler
def test_short_tvec_memory(tmp_path):
    """A 64-trit tvec is one 48-byte block (header, then 8 bytes per plane: 64 with the GC rounding),
    not a header plus two 128-trit-padded planes (112): measured with TERN_GC_STATS."""
    import os
    import re
    src = textwrap.dedent("""
    let k = 0
    let keep = tvec_zeros(64)
    while k < 1000000 {
        keep = tvec_zeros(64)
        k = k + 1
    }
    print(len(keep))
    """)
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60,
                       env={**{k: v for k, v in os.environ.items() if k != "TERN_GC_STRESS"}, "TERN_GC_STATS": "1"})
    assert r.stdout == "64\n"
    mb = int(re.search(r"(\d+) MB allocated", r.stderr).group(1))
    assert mb <= 70, r.stderr  # 64 bytes per tvec (header + planes in one block); 112 before
