"""Optional type annotations (docs/LANGUAGE.md "Type annotations"): `let x: T = ...`,
`fn f[a](x: a, n: int) -> list[a]`. Accepted programs run the same interpreted and compiled;
mismatches are checker errors (tern.check / the compiler) with exact messages and positions; the
interpreter checks the cheap outermost shape at run time."""

import os
import platform
import shutil
import subprocess
import textwrap

import pytest

from tern.compiler import build
from tern.diagnostics import check_source
from tern.interp import Interpreter
from tern.parser import parse
from tern.runtime import TernError

native_only = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)


def interpret(src, path=None):
    out = []
    interp = Interpreter(out=out.append)
    interp.run_file(path) if path else interp.run(textwrap.dedent(src))
    return out


def native(src, tmp_path, path=None):
    exe = tmp_path / "prog"
    if path:
        build(path.read_text(), exe, path)
    else:
        build(textwrap.dedent(src), exe)
    r = subprocess.run(["perl", "-e", "alarm 20; exec @ARGV", str(exe)], capture_output=True, text=True,
                       timeout=60, env=dict(os.environ))
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


def check_error(src):
    """(line, col, message) of the checker's error for src."""
    diags = [d for d in check_source(textwrap.dedent(src).strip() + "\n") if d.severity == "error"]
    assert diags, "expected an error"
    return diags[0].line, diags[0].col, diags[0].message


ACCEPTED = """
type Pair[a, b] = { first: a, second: b }
fn id[a](x: a) -> a { return x }
fn add(a: int, b: int) -> int { return a + b }
fn swap[a, b](p: Pair[a, b]) -> Pair[b, a] { return Pair { first: p.second, second: p.first } }
fn apply(f: fn(int) -> int, x: int) -> int { return f(x) }
fn twice(x) { return x * 2 }
fn found() -> Option[int] { return Some(3) }
fn first[a](xs: list[a], default: a) -> a {
    if len(xs) > 0 {
        return xs[0]
    }
    return default
}
let x: int = add(1, 2)
let names: list[str] = ["a", "b"]
let t: (int, str) = (1, "s")
let q = swap(Pair { first: 1, second: "z" })
print(x, id(5), id("s"), q.first, q.second, apply(twice, 4), unwrap_or(found(), 0))
print(first([3, 4], 0), first([], "none"), names[1], t.1)
let ys: list[_] = [1, 2]
let (p, r): (int, int) = (1, 2)
print(p + r + ys[0])
let tr: trit = '+'
let lg: logic = 1 < 2
let fl: float = 1.5
let v: tvec = tvec_of(5)
let ra: rational = rational(1, 3)
let tf: tfloat = tfloat(2)
let de: decimal = decimal("1.5")
let u: unit = print(tr, lg, fl, tvec_int(v), ra, tf, de)
"""
ACCEPTED_OUT = ["3 5 s z 1 8 3", "3 none b s", "4", "'+' true 1.5 5 1/3 0t+- (=2) 1.5"]

CLOSURES = """
fn make_adder(n: int) -> fn(int) -> int {
    fn add(x: int) -> int { return x + n }
    return add
}
fn compose[a, b, c](f: fn(b) -> c, g: fn(a) -> b) -> fn(a) -> c {
    fn h(x: a) -> c { return f(g(x)) }
    return h
}
fn wrap_all[a](xs: list[a]) -> list[Option[a]] {
    let out: list[Option[a]] = []
    fn one(v: a) -> Option[a] { return Some(v) }
    let i = 0
    while i < len(xs) {
        push(out, one(xs[i]))
        i = i + 1
    }
    return out
}
fn digits(n: int) -> str { return str(n) }
fn size(s: str) -> int { return len(s) }
let add5: fn(int) -> int = make_adder(5)
let ndigits = compose(size, digits)
print(add5(1), ndigits(12345), len(wrap_all([1, 2, 3])), len(wrap_all(["x"])))
fn worker(c: chan[int], n: int) -> int {
    send(c, n * 2)
    return n
}
let c: chan[int] = chan()
let job: task[int] = spawn worker(c, 21)
print(recv(c), join(job))
"""
CLOSURES_OUT = ["6 5 3 1", "42 21"]


def test_parse_annotations():
    prog = parse("fn f[a](x: a, n) -> list[a] { return [x] }\nlet y: (int, fn(str) -> logic) = g\n")
    f, y = prog.stmts
    assert f.tparams == ["a"] and f.anns[1] is None and f.ret_ann.name == "list"
    assert y.ann.items[1].ret.name == "logic"
    plain = parse("fn g(x) { return x }").stmts[0]
    assert plain.anns is None and plain.ret_ann is None and not plain.annotated


def test_accepted_interpreter():
    assert interpret(ACCEPTED) == ACCEPTED_OUT
    assert interpret(CLOSURES) == CLOSURES_OUT


@native_only
def test_accepted_compiled(tmp_path):
    assert native(ACCEPTED, tmp_path) == ACCEPTED_OUT
    assert native(CLOSURES, tmp_path) == CLOSURES_OUT


def test_annotations_guide_inference():
    # an empty list's element type comes from the annotation alone
    assert check_source("let xs: list[float] = []\nprint(len(xs))\n") == []
    assert check_source("fn f(xs: list[int]) -> int { return len(xs) }\nprint(f([]))\n") == []


@pytest.mark.parametrize("src,expected", [
    ('let x: int = "s"', (1, 8, "x is annotated int but its value is str")),
    ('let xs: list[int] = ["a"]', (1, 9, "xs is annotated list[int] but its value is list[str]")),
    ("let (a, b): (int, str) = (1, 2)", (1, 13, "the pattern is annotated (int, str) but its value is (int, int)")),
    ('fn f(x: int) -> int { return x }\nprint(f("s"))',
     (2, 9, "f(): parameter x is annotated int but the argument is str")),
    ("fn f(x: int) -> str { return x }", (1, 30, "f is annotated to return str but returns int")),
    ("fn f() -> int { print(1) }", (1, 11, "f is annotated to return int but has no `return value` statement")),
    ("fn f(g: fn(int) -> int) -> int { return g(1) }\nfn h(s) { return s + \"x\" }\nprint(f(h))",
     (3, 9, "f(): parameter g is annotated fn(int) -> int but the argument is fn(str) -> str")),
    ("fn outer() {\n    fn inner(n: int) { print(n) }\n    inner(1.5)\n}",
     (3, 11, "inner(): parameter n is annotated int but the argument is float")),
    ("let x: foo = 1", (1, 8, "unknown type 'foo' (declare a type parameter as fn f[foo](...))")),
    ("let x: Foo = 1", (1, 8, "unknown type 'Foo'")),
    ("let x: list = []", (1, 8, "type list takes 1 type arguments, got 0")),
    ("let x: int32 = 1", (1, 8, "'int32' is a C type, only valid in extern declarations; use int")),
    ("fn f[int](x: int) { }", (1, 1, "type parameter 'int' must be a lowercase name that is not a type")),
    ("fn f[a, a](x: a) { }", (1, 1, "fn f: repeated type parameter")),
    ("fn f[a](x: a) { fn g[a](y: a) { } }", (1, 17, "type parameter 'a' is already declared by an enclosing function")),
])
def test_rejected(src, expected):
    assert check_error(src) == expected


@pytest.mark.parametrize("src,expected", [
    # declared type parameters are rigid: the body must work for every type
    ("fn id[a](x: a) -> a { return 1 }", (1, 30, "id is annotated to return a but returns int")),
    ("fn pick[a, b](x: a, y: b) -> a { return y }", (1, 41, "pick is annotated to return a but returns b")),
    ("fn inc[a](x: a) -> a { return x + 1 }",
     (1, 33, "type mismatch: a vs int (type parameter a stands for any type the caller chooses, so it cannot be int)")),
    ("fn f[a](x: a) -> a {\n    let y: int = x\n    return y\n}", (2, 12, "y is annotated int but its value is a")),
    ("let seen = []\nfn note[a](x: a) { push(seen, x) }\nnote(1)",
     (2, 1, "note: type parameter a is not generic: the body ties it to a variable outside the function")),
])
def test_rigid_type_parameters(src, expected):
    assert check_error(src) == expected


def test_generic_annotations_stay_generic():
    src = """
    fn pair[a, b](x: a, y: b) -> (a, b) { return (x, y) }
    fn len2[a](xs: list[a]) -> int { return len(xs) }
    fn add[a](x: a, y: a) -> a { return x + y }
    let p = pair(1, "s")
    let q = pair("t", 2.5)
    print(p.0, q.1, len2([1]), len2(["a", "b"]), add(1, 2), add(1.5, 1.0))
    """
    assert check_source(textwrap.dedent(src)) == []
    assert interpret(src) == ["1 2.5 1 2 3 2.5"]
    # operators on a type parameter are checked per use, as for unannotated generic functions
    assert check_error('fn add[a](x: a, y: a) -> a { return x + y }\nprint(add(true, false))')[2] == \
        "'+' is not defined on logic"


def test_partial_and_placeholder_annotations():
    src = """
    fn scale(xs: list[_], k) -> list[int] {
        let out: list[_] = []
        let i = 0
        while i < len(xs) {
            push(out, xs[i] * k)
            i = i + 1
        }
        return out
    }
    let r = scale([1, 2], 3)
    print(r[0], r[1])
    """
    assert check_source(textwrap.dedent(src)) == []
    assert interpret(src) == ["3 6"]


# ------------------------------------------------------------------ interpreter run-time checks


@pytest.mark.parametrize("src,message", [
    ('let x: int = "s"', '1:8: x is annotated int but its value is str'),
    ('fn f(x: int) { print(x) }\nf("s")', "2:2: f(): parameter x is annotated int but the argument is str"),
    ('fn f(x) -> int { return x }\nf("s")', "2:2: f is annotated to return int but returns str"),
    ("let (a, b): (int, str) = (1, 2)", "1:13: the pattern is annotated (int, str) but its value is (int, int)"),
    ("type P = { x: int }\nlet p: Option[int] = P { x: 1 }", "2:8: p is annotated Option[int] but its value is P"),
])
def test_interpreter_checks(src, message):
    with pytest.raises(TernError) as e:
        interpret(src)
    assert str(e.value) == message


def test_interpreter_checks_are_shallow():
    # list elements and function signatures are the checker's job, not the interpreter's
    assert interpret('let xs: list[int] = ["a"]\nprint(len(xs))') == ["1"]
    assert interpret("fn f[a](x: a) -> a { return 1 }\nprint(f(\"s\"))") == ["1"]


# ------------------------------------------------------------------ modules


GEOMETRY = """
type Point = { x: int, y: int }
type Shape = Circle(int) | Square(Point)
fn origin() -> Point { return Point { x: 0, y: 0 } }
fn norm1(p: Point) -> int { return p.x + p.y }
fn wrap[a](v: a) -> Option[a] {
    let o: Option[a] = Some(v)
    return o
}
"""
MAIN = """
import geometry
from geometry import Point, norm1
fn shift(p: geometry.Point, d: int) -> Point { return Point { x: p.x + d, y: p.y } }
let o: geometry.Point = geometry.origin()
let s: geometry.Shape = geometry.Circle(2)
let w: Option[str] = geometry.wrap("k")
print(norm1(shift(o, 5)), unwrap_or(w, "-"))
"""


def modules(tmp_path, main):
    (tmp_path / "geometry.tern").write_text(GEOMETRY)
    path = tmp_path / "main.tern"
    path.write_text(main)
    return path


def test_module_qualified_types(tmp_path):
    path = modules(tmp_path, MAIN)
    assert interpret(None, path) == ["5 k"]
    assert check_source(path.read_text(), str(path)) == []


@native_only
def test_module_qualified_types_compiled(tmp_path):
    path = modules(tmp_path, MAIN)
    assert native(None, tmp_path, path) == ["5 k"]


@pytest.mark.parametrize("main,message", [
    ("import geometry\nlet p: geometry.Pt = 1", "module 'geometry' has no member 'Pt'"),
    ("import geometry\nlet p: geo.Point = 1", "unknown type 'geo.Point'"),
    ("import geometry\nlet p: geometry.Point = 1", "p is annotated geometry.Point but its value is int"),
])
def test_module_type_errors(tmp_path, main, message):
    path = modules(tmp_path, main)
    diags = check_source(main, str(path))
    assert diags and diags[0].message == message


def test_type_parameter_named_like_a_module_member(tmp_path):
    # a type parameter is never renamed to a module member of the same name
    (tmp_path / "util.tern").write_text("let a = 1\nfn id[a](x: a) -> a { return x }\n")
    path = tmp_path / "main.tern"
    path.write_text("from util import id\nprint(id(\"s\"), id(2))\n")
    assert interpret(None, path) == ["s 2"]
    assert check_source(path.read_text(), str(path)) == []


def test_extern_types_use_the_annotation_syntax():
    with pytest.raises(TernError, match=r"unknown FFI type 'list\[int\]'"):
        interpret("extern fn f(x: list[int]) -> int")


def test_hints():
    def hint(src):
        return check_source(src)[0].hint
    assert "stands for whatever type the caller passes" in hint("fn id[a](x: a) -> a { return 1 }\n")
    assert "must work for every type" in hint("fn inc[a](x: a) -> a { return x + 1 }\n")
    assert "strings and numbers don't mix" in hint('let x: int = "s"\n')
    assert "fn f[t](x: t)" in hint("let x: t = 1\n")
    assert "extern boundary" in hint("let x: float32 = 1.0\n")
