"""User-defined data types (records, sum types, tuples), pattern matching and the Option / Result
prelude: interpreter semantics, compiled output and exit code equal to the interpreter's,
exhaustiveness and other static errors (reported identically by both), and GC-relevant programs."""

import os
import re
import subprocess

import pytest

from tern import target
from tern.compiler import build, compile_source
from tern.interp import Interpreter
from tern.runtime import TernError

native_only = pytest.mark.skipif(
    not target.RUNS_COMPILED,
    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)",
)


def interpret(src):
    out = []
    try:
        Interpreter(out=out.append).run(src)
        return "".join(line + "\n" for line in out), 0
    except TernError:
        return "".join(line + "\n" for line in out), 1


def native(src, tmp_path, stress=False):
    exe = tmp_path / "prog"
    build(src, exe)
    env = dict(os.environ, TERN_GC_STRESS="1" if stress else "0")
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(exe)], capture_output=True, text=True,
                       timeout=90, env=env)
    return r.stdout, r.returncode


def run(src):
    out = []
    Interpreter(out=out.append).run(src)
    return out


# ------------------------------------------------------------------ interpreter semantics


def test_records():
    assert run("""
        type Point = { x: int, y: int }
        let p = Point { x: 1, y: 2 }
        let q = Point { y: 5, ..p }
        print(p, q, p.x + q.y)
        print(p == Point { y: 2, x: 1 }, p == q, p != q)
    """) == ["Point { x: 1, y: 2 } Point { x: 1, y: 5 } 6", "true false true"]


def test_sums_and_patterns():
    assert run("""
        type Shape = Circle(float) | Rect(float, float) | Empty
        fn area(s) { return match s { Circle(r) => 3.0 * r * r, Rect(w, h) => w * h, Empty => 0.0 } }
        print(area(Circle(2.0)), area(Rect(2.0, 1.5)), area(Empty), Rect(1.0, 2.0), Empty)
    """) == ["12.0 3.0 0.0 Rect(1.0, 2.0) Empty"]


def test_tuples():
    assert run("""
        fn divmod(a, b) { return (a / b, a % b) }
        let (q, r) = divmod(17, 5)
        let t = (1, "s", '+')
        print(q, r, t, t.1, t.2, (t.0, (q, r)) == (1, (3, 2)))
    """) == ['3 2 (1, "s", \'+\') s \'+\' true']


def test_prelude():
    assert run("""
        fn inc(x) { return x + 1 }
        fn half(x) { if x % 2 == 0 { return Some(x / 2) }; return None }
        print(unwrap_or(Some(3), 0), unwrap_or(None, 7), map_option(Some(1), inc), and_then(Some(3), half))
        print(is_some(None), is_none(None), ok_or(Some(1), "e"), ok_or(None, "e"), result_or(Err("x"), 9))
        print(map_result(Ok(1), inc), map_err(Err(1), inc), and_then_result(Ok(4), half), ok(Err(0)), is_ok(Ok(1)), is_err(Ok(1)))
    """) == ["3 7 Some(2) None", 'false true Ok(1) Err("e") 9', "Ok(2) Err(2) Some(2) None true false"]


def test_get_env(monkeypatch):
    monkeypatch.setenv("TERN_UT_SET", "v")
    monkeypatch.delenv("TERN_UT_UNSET", raising=False)
    assert run('print(get_env("TERN_UT_SET"), get_env("TERN_UT_UNSET"))') == ['Some("v") None']


def test_user_functions_shadow_prelude():
    assert run("""
        fn unwrap_or(o, d) { return 42 }
        print(unwrap_or(Some(1), 2))
    """) == ["42"]


def test_guard_unknown_is_an_error():
    with pytest.raises(TernError, match="condition is unknown"):
        run("print(match 1 { x if unknown => 1, _ => 2 })")


def test_repl_keeps_types():
    out = []
    it = Interpreter(out=out.append)
    it.run("type P = { a: int }")
    it.run("print(P { a: 1 }.a)")
    assert out == ["1"]


# ------------------------------------------------------------------ compiled == interpreted

PROGRAMS = {
    "records": """
        type Point = { x: int, y: int }
        type Line = { from: Point, to: Point, name: str }
        let p = Point { x: 1, y: 2 }
        let l = Line { from: p, to: Point { x: -3, y: 4 }, name: "diag" }
        print(p, l)
        print(l.to.x, l.from.y, l.name, Point { x: 9, ..p }, Line { name: "moved", ..l }.name)
        fn norm1(p) { return abs(p.x) + abs(p.y) }
        print(norm1(l.to), norm1(Point { y: -10, ..l.from }))
        let pts = []
        let i = 0
        while i < 5 { push(pts, Point { x: i, y: i * i }); i = i + 1 }
        let s = 0
        i = 0
        while i < len(pts) { s = s + pts[i].y - pts[i].x; i = i + 1 }
        print(s, pts[4], p == Point { x: 1, y: 2 }, p != Point { x: 1, y: 3 }, l.to == l.to)
    """,
    "generic_records": """
        type Pair[a, b] = { fst: a, snd: b }
        fn swap(p) { return Pair { fst: p.snd, snd: p.fst } }
        fn mk(a, b) { return Pair { fst: a, snd: b } }
        let p = mk(1, "one")
        print(p, swap(p), swap(swap(p)).fst, mk('+', 2.5), mk(mk(1, 2), true))
        print(mk(1, 2) == mk(1, 2), mk(0.5, '-') == mk(0.5, '+'))
    """,
    "record_with_closures": """
        type Counter = { step: int, f: fn(int) -> int }
        fn make(k) { fn add(x) { return x + k }; return Counter { step: k, f: add } }
        let c = make(3)
        print(c.f(10), make(-1).f(c.step), (c.f)(0))
    """,
    "shapes": """
        type Shape = Circle(float) | Rect(float, float) | Empty
        fn area(s) {
            return match s {
                Circle(r) => 3.0 * r * r,
                Rect(w, h) => w * h,
                Empty => 0.0
            }
        }
        let shapes = [Circle(1.0), Rect(2.0, 3.0), Empty, Circle(0.5)]
        let total = 0.0
        let i = 0
        while i < len(shapes) { total = total + area(shapes[i]); i = i + 1 }
        print(total, shapes[1], shapes[2], Circle(1.0) == Circle(1.0), Empty == Empty, Empty != Circle(0.0))
    """,
    "constructors_as_values": """
        type Wrap = W(int) | Two(int, str)
        fn map(xs, f) { let out = []; let i = 0; while i < len(xs) { push(out, f(xs[i])); i = i + 1 }; return out }
        let ws = map([1, 2, 3], W)
        let os = map(["a", "b"], Some)
        let mk = Two
        print(ws[2], os[0], mk(5, "five"), map(ws, Some)[1])
    """,
    "generic_option_result": """
        fn find(xs, p) {
            let i = 0
            while i < len(xs) { if p(xs[i]) { return Some(xs[i]) }; i = i + 1 }
            return None
        }
        fn big(x) { return x > 10 }
        fn neg(t) { return t == '-' }
        fn parse_digit(s) {
            return match s { 0 => Ok(0), 1 => Ok(1), _ => Err("not a digit") }
        }
        fn inc(x) { return x + 1 }
        fn twice(x) { return Some(x * 2) }
        print(find([1, 20, 30], big), find([1, 2], big), find(['+', '-'], neg), unwrap_or(find([5], big), -1))
        print(parse_digit(1), parse_digit(7), map_result(parse_digit(0), inc), result_or(parse_digit(9), -9))
        fn neg_f(x) { return -x }
        print(and_then(Some(4), twice), and_then(None, twice), map_option(Some(1.5), neg_f), ok_or(None, 3))
        let o = Some(Some(3))
        print(o, match o { Some(Some(x)) if x > 2 => x, Some(_) => 0, None => -1 })
        print(Some(1) == Some(1), None == Some(1), Ok(2) == Ok(2), Err(2) == Ok(1))
        print(is_some(get_env("HOME")), get_env("TERN_UT_NEVER_SET_X"))
    """,
    "nested_patterns": """
        type Expr = Num(int) | Add(Expr, Expr) | Mul(Expr, Expr) | Neg(Expr)
        fn eval(e) {
            return match e {
                Num(n) => n,
                Add(a, b) => eval(a) + eval(b),
                Mul(Num(0), _) => 0,
                Mul(a, b) => eval(a) * eval(b),
                Neg(Neg(x)) => eval(x),
                Neg(x) => -eval(x)
            }
        }
        fn simplify(e) {
            return match e {
                Add(Num(0), x) => simplify(x),
                Add(x, Num(0)) => simplify(x),
                Mul(Num(1), x) => simplify(x),
                Add(a, b) => Add(simplify(a), simplify(b)),
                Mul(a, b) => Mul(simplify(a), simplify(b)),
                Neg(Neg(x)) => simplify(x),
                other => other
            }
        }
        let e = Add(Mul(Num(1), Num(7)), Neg(Neg(Add(Num(0), Num(5)))))
        print(eval(e), simplify(e), eval(simplify(e)), simplify(e) == Add(Num(7), Num(5)))
    """,
    "guards_and_literals": """
        fn classify(p) {
            return match p {
                (0, 0) => "origin",
                (x, 0) if x > 0 => "pos x axis",
                (_, 0) => "neg x axis",
                (0, _) => "y axis",
                (x, y) if x == y => "diagonal",
                _ => "elsewhere"
            }
        }
        print(classify((0, 0)), classify((3, 0)), classify((-3, 0)), classify((0, 1)), classify((2, 2)), classify((1, 2)))
        fn tlabel(t, l) {
            return match (t, l) {
                ('+', true) => 1, ('-', false) => -1, ('0', _) => 0, (_, unknown) => 9, _ => 5
            }
        }
        print(tlabel('+', true), tlabel('-', false), tlabel('0', true), tlabel('+', unknown), tlabel('-', true))
        let x = 7
        print(match x { n if n % 2 == 0 => "even", n => "odd" }, match '-' { t => -t })
    """,
    "record_patterns": """
        type P = { x: int, y: int, tag: str }
        fn f(p) {
            return match p {
                P { x: 0, y: 0, .. } => "zero",
                P { x, y: 1, tag } => tag,
                P { x, y, .. } if x > y => "x",
                P { .. } => "other"
            }
        }
        print(f(P { x: 0, y: 0, tag: "a" }), f(P { x: 5, y: 1, tag: "b" }), f(P { x: 5, y: 2, tag: "c" }), f(P { x: 1, y: 2, tag: "d" }))
        let P { x, y: py, .. } = P { x: 10, y: 20, tag: "t" }
        print(x, py)
    """,
    "tuples": """
        fn divmod(a, b) { return (a / b, a % b) }
        let (q, r) = divmod(17, 5)
        let t = (1, "s", '+', 2.5, true)
        print(q, r, t, t.1, t.3, (t.0, (q, r)) == (1, (3, 2)))
        let ((a, b), c) = ((1, 2), 3)
        print(a + b + c)
        let pairs = [(1, "a"), (2, "b")]
        let i = 0
        while i < len(pairs) { let (n, s) = pairs[i]; print(n, s); i = i + 1 }
        fn swap(p) { let (x, y) = p; return (y, x) }
        print(swap((1, "x")), swap(swap(('+', 0.5))), (t.4, t.2) != (true, '+'))
    """,
    "linked_list": """
        type List[a] = Nil | Cons(a, List[a])
        fn range_list(n) { let l = Nil; let i = n; while i > 0 { l = Cons(i, l); i = i - 1 }; return l }
        fn length(l) { let n = 0; let cur = l; let go = true
            while go { match cur { Nil => { go = false }, Cons(_, t) => { n = n + 1; cur = t } } }
            return n }
        fn sum(l) { return match l { Nil => 0, Cons(h, t) => h + sum(t) } }
        fn map(l, f) { return match l { Nil => Nil, Cons(h, t) => Cons(f(h), map(t, f)) } }
        fn rev(l) { let out = Nil; let cur = l; let go = true
            while go { match cur { Nil => { go = false }, Cons(h, t) => { out = Cons(h, out); cur = t } } }
            return out }
        fn sq(x) { return x * x }
        fn str_of(x) { return tern(x) }
        let l = range_list(60)
        print(length(l), sum(l), sum(map(l, sq)), map(range_list(3), str_of), rev(range_list(4)))
        print(range_list(3) == rev(rev(range_list(3))), Cons(1, Nil) == Nil)
    """,
    "trees": """
        type Tree[a] = Leaf | Node(Tree[a], a, Tree[a])
        fn insert(t, v) {
            return match t {
                Leaf => Node(Leaf, v, Leaf),
                Node(l, x, r) if v < x => Node(insert(l, v), x, r),
                Node(l, x, r) if v > x => Node(l, x, insert(r, v)),
                same => same
            }
        }
        fn size(t) { return match t { Leaf => 0, Node(l, _, r) => size(l) + 1 + size(r) } }
        fn depth(t) { return match t { Leaf => 0, Node(l, _, r) => 1 + max(depth(l), depth(r)) } }
        fn walk(t, acc) { match t { Leaf => acc, Node(l, x, r) => { walk(l, acc); push(acc, x); walk(r, acc) } }; return acc }
        let t = Leaf
        let i = 0
        while i < 500 { t = insert(t, (i * 7919) % 1000); i = i + 1 }
        let xs = walk(t, [])
        print(size(t), depth(t), xs[0], xs[len(xs) - 1], len(xs))
        print(insert(insert(insert(Leaf, 2.5), 1.5), 3.5))
    """,
    "closures_capture_pattern_vars": """
        fn adders(o) {
            return match o {
                Some((a, b)) => { fn f(x) { return x + a * b }; f },
                None => { fn g(x) { return x }; g }
            }
        }
        print(adders(Some((2, 3)))(1), adders(None)(1))
        let fs = []
        let i = 0
        while i < 3 {
            match Some(i) { Some(k) => { fn h() { return k * 10 }; push(fs, h) }, None => {} }
            i = i + 1
        }
        print(fs[0](), fs[1](), fs[2]())
    """,
    "globals_from_let_patterns": """
        let (base, name) = (100, "g")
        fn get() { return base + 1 }
        print(get(), name)
    """,
    "matches_in_generic_functions": """
        fn first_or(xs, d) { return match len(xs) { 0 => d, _ => xs[0] } }
        fn pick(o, d) { return match o { Some(x) => x, _ => d } }
        print(pick(Some("s"), "d"), pick(None, 1), pick(Some('+'), '-'), first_or([], 3), first_or(["a"], "b"))
        fn fst(p) { let (a, _) = p; return a }
        print(fst((1, 2)), fst(("x", '+')), fst((Some(1), 0)))
    """,
    "structural_equality": """
        type V = { t: tvec, d: decimal, f: float }
        let a = V { t: tvec(['+', '-']), d: decimal(0.1) + decimal(0.2), f: 0.5 }
        let b = V { t: tvec(['+', '-']), d: decimal(0.3), f: 0.5 }
        print(a == b, a == V { f: 1.0, ..b }, (Some(a), 1) == (Some(b), 1))
        print(Some("x") == Some("x"), ("a", 1) == ("b", 1), Ok("s") != Err("s"))
    """,
    "guard_unknown_runtime_error": """
        print("a")
        print(match (1, 2) { (x, y) if unknown => x, _ => 0 })
    """,
    "unit_type_record_fields_default_int": """
        print(None, Nil2)
        type L2 = Nil2 | One(int)
        print(One(3), [None, Some(1)][1])
    """,
}


@native_only
@pytest.mark.parametrize("name", PROGRAMS)
def test_compiled_matches_interpreter(name, tmp_path):
    src = PROGRAMS[name]
    expected = interpret(src)
    assert native(src, tmp_path) == expected


def test_interpreter_outputs():
    assert interpret(PROGRAMS["nested_patterns"])[0] == "12 Add(Num(7), Num(5)) 12 true\n"
    assert interpret(PROGRAMS["trees"])[0].splitlines()[1] == "Node(Node(Leaf, 1.5, Leaf), 2.5, Node(Leaf, 3.5, Leaf))"


# ------------------------------------------------------------------ GC

GC_PROGRAMS = {
    "list_of_records": """
        type Item = { id: int, name: str, tags: list[int] }
        let items = []
        let i = 0
        while i < 300 {
            push(items, Item { id: i, name: tern(i), tags: [i, i + 1] })
            let junk = Item { id: -i, name: "junk", tags: [] }
            i = i + 1
        }
        let s = 0
        i = 0
        while i < len(items) { s = s + items[i].id + items[i].tags[1]; i = i + 1 }
        print(s, items[299].name, items[7].tags[0])
    """,
    "linked_list_in_loop": """
        type List[a] = Nil | Cons(a, List[a])
        let l = Nil
        let i = 0
        while i < 400 { l = Cons((i, Some(i * 2)), l); let junk = Cons((0, None), Nil); i = i + 1 }
        let s = 0
        let go = true
        while go {
            match l { Nil => { go = false }, Cons((a, Some(b)), t) => { s = s + a + b; l = t }, Cons(_, t) => { l = t } }
        }
        print(s)
    """,
    "tree_in_loop": """
        type Tree = Leaf | Node(Tree, int, Tree)
        fn insert(t, v) {
            return match t {
                Leaf => Node(Leaf, v, Leaf),
                Node(l, x, r) if v < x => Node(insert(l, v), x, r),
                Node(l, x, r) => Node(l, x, insert(r, v))
            }
        }
        fn sum(t) { return match t { Leaf => 0, Node(l, x, r) => sum(l) + x + sum(r) } }
        let t = Leaf
        let i = 0
        while i < 200 { t = insert(t, (i * 37) % 101); i = i + 1 }
        print(sum(t))
    """,
}


@native_only
@pytest.mark.parametrize("name", GC_PROGRAMS)
def test_gc_stress(name, tmp_path):
    src = GC_PROGRAMS[name]
    expected = interpret(src)
    assert expected[1] == 0
    assert native(src, tmp_path, stress=True) == expected


@native_only
def test_long_lists_in_bounded_time(tmp_path):
    src = """
        type List = Nil | Cons(int, List)
        let total = 0
        let round = 0
        while round < 20 {
            let l = Nil
            let i = 0
            while i < 50000 { l = Cons(i, l); i = i + 1 }
            let go = true
            while go { match l { Nil => { go = false }, Cons(h, t) => { total = total + h % 3; l = t } } }
            round = round + 1
        }
        print(total)
    """
    out, code = native(src, tmp_path)
    assert (out, code) == ("20\n", 0)  # balanced i % 3 sums to 0 per cycle; 0 + 1 left over per round


# ------------------------------------------------------------------ static errors, identical in both

STATIC_ERRORS = [
    ("type S = A | B | C\nprint(match A { A => 1, B => 2 })", "non-exhaustive match: missing C"),
    ("print(match Some(1) { Some(x) => x })", "non-exhaustive match: missing None"),
    ("print(match Some(Some(1)) { Some(Some(x)) => x, None => 0 })", "non-exhaustive match: missing Some(None)"),
    ("print(match Some('+') { Some('+') => 1, Some('0') => 0, None => 2 })", "non-exhaustive match: missing Some('-')"),
    ("print(match (1, true) { (_, true) => 1, (_, false) => 0 })", "non-exhaustive match: missing (_, unknown)"),
    ("print(match Some(1) { Some(1) => 1, None => 0 })", "non-exhaustive match: missing Some(_)"),
    ("print(match None { Some(x) if x > 0 => 1, None => 0 })", "non-exhaustive match: missing Some(_)"),
    ("print(match 3 { x if x > 0 => 1, 0 => 0 })", "non-exhaustive match: missing _"),
    ("type P = { a: int, b: logic }\nprint(match P { a: 1, b: true } { P { a, b: true } => a, P { b: false, .. } => 0 })",
     "non-exhaustive match: missing P { a: _, b: unknown }"),
    ("let Some(x) = Some(1)", "refutable pattern in let: missing None"),
    ("let (a, 0) = (1, 2)", "refutable pattern in let: missing (_, _)"),
    ("print(match Some(1) { Some(x) => 1, Ok(y) => 2, _ => 3 })", "match patterns mix Option and Result"),
    ("print(match '+' { '+' => 1, x => 2 })", None),  # a variable covers the other trits
    ("print(match (1, 2) { (a, b) => 1, (a, b, c) => 2 })", "match patterns mix 2-tuples and 3-tuples"),
    ("print(match Some(1) { Sme(x) => 1, _ => 2 })", "unknown constructor 'Sme'"),
    ("print(match Some(1) { Some(x, y) => 1, _ => 2 })", "Some has 1 fields, the pattern gives 2"),
    ("print(match (1, 2) { (x, x) => 1 })", "'x' is bound twice in one pattern"),
    ("let None = 3", "'None' is a constructor and cannot be bound"),
    ("fn f(Some) { return 1 }", "'Some' is a constructor and cannot be bound"),
    ("type P = { a: int, b: int }\nlet P { a } = P { a: 1, b: 2 }", "record pattern P is missing b (add .. to ignore fields)"),
    ("type P = { a: int }\nlet P { c, .. } = P { a: 1 }", "P has no field 'c'"),
    ("type T = A(Foo)", "unknown type 'Foo'"),
    ("type T = A(list)", "type list takes 1 type arguments, got 0"),
    ("type T = A(Option)", "type Option takes 1 type arguments, got 0"),
    ("type Option[a] = X(a)", "type 'Option' is already defined"),
    ("type T = Some(int)", "constructor 'Some' is already defined"),
    ("type T = { a: int, a: int }", "record type T: repeated field"),
    ("type t = A", "type name 't' must start with an uppercase letter"),
    ("fn f() { type T = A }", "type declarations are only allowed at top level"),
]


@pytest.mark.parametrize("src, msg", STATIC_ERRORS)
def test_static_errors_identical(src, msg):
    if msg is None:
        interpret(src)
        compile_source(src)
        return
    out = []
    with pytest.raises(TernError, match=re.escape(msg)):
        Interpreter(out=out.append).run('print("never")\n' + src)
    assert out == []
    with pytest.raises(TernError, match=re.escape(msg)):
        compile_source(src)


def test_static_errors_happen_before_running():
    out = []
    with pytest.raises(TernError, match="non-exhaustive"):
        Interpreter(out=out.append).run('print("x")\nprint(match None { Some(x) => x })')
    assert out == []


# ------------------------------------------------------------------ compile-time type errors

TYPE_ERRORS = [
    ("print(Some(1) == Some(\"a\"))", "type mismatch: int vs str", True),
    ("type P = { x: int }\nprint(P { x: 1.5 })", "type mismatch: float vs int", False),
    ("type P = { x: int }\nprint(P { x: 1, y: 2 })", "P has no field 'y'", True),
    ("type P = { x: int, y: int }\nprint(P { x: 1 })", "P literal is missing y", True),
    ("type P = { x: int }\nprint(P { x: 1 }.y)", "P has no field 'y'", True),
    ("print((1, 2).2)", "tuple index 2 out of range for length 2", True),
    ("type P = { fs: list[fn(int) -> int] }\nprint(P { fs: [] })", "print is not defined on fn(int) -> int (in list[fn(int) -> int])", False),
    ("fn f(x) { return x }\nprint(Some(f) == None)", "'==' is not defined on fn(", False),
    ("print(Some(1) <=> Some(2))", "'<=>' is not defined on Option[int]", True),  # (< on Options is lifted, §23)
    ("print(Some(1, 2))", "Some() takes 1 arguments, got 2", True),
    ("print(match Some(1) { Some(x) => x, None => \"no\" })", "type mismatch", False),
    ("print(match 1 { x if x => 1, _ => 2 })", "condition must be logic, got int", True),
    ("let (a, b) = (1, 2, 3)", "type mismatch: (int, int, int) vs (?, ?)", True),
    ("print(None(1))", "Option[?] is not callable", True),
]


@pytest.mark.parametrize("src, msg, at_run_time", TYPE_ERRORS)
def test_compile_type_errors(src, msg, at_run_time):
    with pytest.raises(TernError, match=re.escape(msg)):
        compile_source(src)
    # the interpreter is dynamically typed: some of these fail when they run, others run
    assert interpret(src)[1] == (1 if at_run_time else 0)
