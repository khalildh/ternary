"""Generic (let-polymorphic) functions and mutual recursion between nested functions in the
compiler: compiled output and exit code must equal the interpreter's."""

import platform
import re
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
        return "".join(line + "\n" for line in out), 0
    except TernError:
        return "".join(line + "\n" for line in out), 1


def native(src, tmp_path):
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run(["perl", "-e", "alarm 20; exec @ARGV", str(exe)], capture_output=True, text=True, timeout=30)
    return r.stdout, r.returncode


PROGRAMS = {
    "identity": """
        fn id(x) { return x }
        print(id(1), id('+'), id("s"), id(2.5), id(0t+-))
        let g = id
        print(g(7), id(id)(5), id(id)("q"), id([1, 2])[1], id(["a"])[0])
    """,
    "twice_and_compose": """
        fn twice(f, x) { return f(f(x)) }
        fn inc(x) { return x + 1 }
        fn neg(t) { return -t }
        fn id(x) { return x }
        print(twice(inc, 5), twice(neg, '+'), twice(id, "z"))
        fn compose(f, g) { fn h(x) { return f(g(x)) }; return h }
        fn tstr(t) { return match t { '+' => "p", '0' => "z", '-' => "m" } }
        print(compose(inc, inc)(1), compose(neg, neg)('-'), compose(tstr, neg)('+'))
        print(twice(compose(inc, inc), 0), compose(id, id)("i"), compose(id, tstr)('-'))
    """,
    "list_helpers": """
        fn map(xs, f) {
            let out = []
            let i = 0
            while i < len(xs) { push(out, f(xs[i])); i = i + 1 }
            return out
        }
        fn filter(xs, keep) {
            let out = []
            let i = 0
            while i < len(xs) { if keep(xs[i]) { push(out, xs[i]) }; i = i + 1 }
            return out
        }
        fn fold(xs, f, acc) {
            let i = 0
            while i < len(xs) { acc = f(acc, xs[i]); i = i + 1 }
            return acc
        }
        fn first(xs) { return xs[0] }
        fn last(xs) { return xs[len(xs) - 1] }
        fn rev(xs) { let out = []; let i = len(xs) - 1; while i >= 0 { push(out, xs[i]); i = i - 1 }; return out }
        fn show_all(xs) { let i = 0; while i < len(xs) { print(" ", xs[i]); i = i + 1 } }
        fn inc(x) { return x + 1 }
        fn add(a, b) { return a + b }
        fn andt(a, b) { return a & b }
        fn pos(x) { return x > 0 }
        fn isp(t) { return t == '+' }
        fn tstr(t) { return match t { '+' => "p", '0' => "z", '-' => "m" } }
        let ints = [3, -1, 4, -1, 5]
        let trits = ['+', '0', '-', '+']
        show_all(map(ints, inc))
        show_all(map(trits, tstr))
        show_all(rev(map(filter(ints, pos), inc)))
        show_all(filter(trits, isp))
        print(fold(ints, add, 0), fold(trits, andt, '+'), fold([1.5, 2.0], add, 0.5))
        print(first(ints), last(trits), first(rev(["a", "b"])), len(map([], inc)), first([[1, 2], [3]])[1])
        let nested = map([[1], [2, 3], []], rev)
        print(len(nested), nested[1][0], first(map([[1.5], [2.5]], rev))[0])
    """,
    "generic_print_and_compare": """
        fn show(label, x) { print(label, x) }
        show("int", 1)
        show("trit", '-')
        show("str", "s")
        show("float", 0.25)
        fn describe(a, b) { return match a <=> b { '-' => "less", '0' => "equal", '+' => "greater" } }
        print(describe(3, 5), describe('+', '-'), describe(1.5, 1.5))
        fn max2(a, b) { if a > b { return a }; return b }
        print(max2(3, 9), max2('0', '-'), max2(2.5, -1.0))
    """,
    "generic_recursion": """
        fn repeat(n, x) { if n == 0 { return [] }; let r = repeat(n - 1, x); push(r, x); return r }
        print(len(repeat(3, "a")), repeat(2, '+')[1], repeat(4, 7)[3])
        fn nth(xs, n) { if n == 0 { return xs[0] }; return nth(xs, n - 1) }
        print(nth([1, 2, 3], 0), nth(["x"], 0))
        fn ping(n, x) { if n == 0 { return x }; return pong(n - 1, x) }
        fn pong(n, x) { if n == 0 { return x }; return ping(n - 1, x) }
        print(ping(5, "str"), ping(4, 2), pong(3, '+'))
        fn count_down(n, f, x) {
            fn go(k, acc) { if k == 0 { return acc }; return go(k - 1, f(acc)) }
            return go(n, x)
        }
        fn inc(x) { return x + 1 }
        fn neg(t) { return -t }
        print(count_down(10, inc, 0), count_down(3, neg, '+'))
    """,
    "generic_closures": """
        fn pair(x) { fn get() { return x }; return get }
        print(pair(1)(), pair("q")(), pair('0')(), pair(2.5)())
        fn make_counter(start, step) {
            let n = start
            fn next() { n = n + step; return n }
            return next
        }
        let ci = make_counter(10, 1)
        let cf = make_counter(1.5, 0.25)
        print(ci(), ci(), cf(), ci(), cf())
        fn const(a) { fn k(b) { return a }; return k }
        print(const(1)("s"), const("t")(2), const('0')('+'))
        fn nest(x) {
            fn inner(y) { fn innermost(z) { return [x, x] }; return innermost(y) }
            return inner(1)[1]
        }
        print(nest("s"), nest('+'), nest(4))
    """,
    "generic_nested_functions": """
        fn outer(prefix) {
            let n = 0
            fn log(x) { n = n + 1; print(prefix, n, x); return x }
            log(1)
            log("two")
            let f = log
            f('-')
            fn rec(k, v) { if k == 0 { return v }; return rec(k - 1, log(v)) }
            print(rec(2, "r"), rec(1, 7), n)
            fn id(x) { return x }
            fn apply(g, x) { return g(x) }
            fn use_log() { let g = log; return [g(1), log(2)] }
            print(id(1), id("two"), apply(id, '0'), apply(log, 5.5), id(log)(1), use_log()[1])
            let gs = [log]
            print(gs[0]("z"), n)
            return log
        }
        let lg = outer("L")
        print(lg(9))
        let lg2 = outer(3)
        print(lg2('+'))
        if 1 > 0 {
            let base = 100
            fn tag(x) { return [base, base] }
            fn both() { let f = tag; return f("s")[0] + tag('+')[1] }
            print(both(), tag(1.5)[0])
            if 1 > 0 { let tag = 5; print(tag) }
            print(tag("x")[1])
        }
    """,
    "globals_in_generics": """
        let total = 0
        fn tally(x) { total = total + 1; return x }
        print(tally(1), tally("a"), total)
        fn id(x) { return x }
        print(id(tally)('+'), total)
        let scale = 3
        fn scaled(f, x) { return f(x) * scale }
        fn inc(x) { return x + 1 }
        print(scaled(inc, 4))
    """,
    "nested_mutual_recursion": """
        fn parity(n) {
            fn is_even(k) { if k == 0 { return true }; return is_odd(k - 1) }
            fn is_odd(k) { if k == 0 { return false }; return is_even(k - 1) }
            return [is_even(n), is_odd(n)]
        }
        let p = parity(10)
        let q = parity(7)
        print(p[0], p[1], q[0], q[1])
        fn collatz(n) {
            let steps = 0
            fn even(k) { steps = steps + 1; return next(k / 2) }
            fn odd(k) { steps = steps + 1; return next(3 * k + 1) }
            fn next(k) { if k == 1 { return steps }; if k % 2 == 0 { return even(k) }; return odd(k) }
            return next(n)
        }
        print(collatz(6), collatz(1))
        fn deep() {
            fn a(k) { fn inner() { return b(k) }; return inner() }
            fn b(k) { if k <= 0 { return "done" }; return a(k - 1) }
            let fs = [a, b]
            print(a(3), fs[1](2))
        }
        deep()
        if 1 > 0 {
            fn ev(k) { if k == 0 { return 1 }; return od(k - 1) }
            fn od(k) { if k == 0 { return 0 }; return ev(k - 1) }
            print(ev(9), od(9))
        }
    """,
    "sibling_called_too_early": """
        fn early() {
            fn a() { return b() + 1 }
            print("before")
            print(a())
            fn b() { return 41 }
            print(a())
        }
        early()
    """,
    "sibling_called_after_definition": """
        fn run() {
            fn a() { return b() + 1 }
            fn b() { return 41 }
            print(a())
        }
        run()
        fn guarded() {
            let i = 0
            let out = []
            while i < 3 {
                fn a() { return b() * 10 }
                if i > 5 { print(a()) }
                fn b() { return i }
                push(out, a())
                i = i + 1
            }
            print(out[0], out[1], out[2])
            if 1 > 0 {
                fn c() { return d }
                let x = 1
                fn d() { return x }
                print(c()())
            }
        }
        guarded()
    """,
    "direct_use_before_fn": """
        if 1 > 0 {
            print("x")
            print(e())
            fn e() { return 2 }
        }
    """,
    "too_early_in_loop": """
        fn run() {
            let i = 0
            while i < 3 {
                fn a() { return b() }
                if i == 2 { print(a()) }
                fn b() { return i }
                print(a())
                i = i + 1
            }
        }
        run()
    """,
    "shadowed_names_keep_outer_binding": """
        fn double(x) { return x * 2 }
        fn run() {
            print(double(5))
            fn double(x) { return x * 3 }
            print(double(5))
            let n = len([1, 2])
            fn len(x) { return 99 }
            print(n, len(0))
        }
        run()
    """,
}


@pytest.mark.parametrize("name", list(PROGRAMS))
def test_generics(name, tmp_path):
    src = PROGRAMS[name]
    assert native(src, tmp_path) == interpret(src)


def test_one_copy_per_instance():
    asm = compile_source("""
        fn id(x) { return x }
        print(id(1), id(2), id("a"), id('+'))
        fn run() { fn k(x) { return x }; print(k(1), k(2.5)) }
        run()
    """)
    assert len(set(re.findall(r"^_f_id_\d+:", asm, re.M))) == 3
    assert len(set(re.findall(r"^_cl\d+_k:", asm, re.M))) == 2


@pytest.mark.parametrize("src, msg", [
    ("fn id(x) { return x }\nprint(id(1) + id(\"s\"))", "type mismatch: int vs str"),
    ("fn twice(f, x) { return f(f(x)) }\nfn inc(x) { return x + 1 }\nprint(twice(inc, \"s\"))", "type mismatch"),
    ("fn show(x) { print(x) }\nshow([1])", r"print is not defined on list\[int\]"),
    ("fn first(xs) { return xs[0] }\nprint(first(5))", "cannot index int"),
    ("fn add(a, b) { return a + b }\nprint(add('+', '-'))", "'\\+' is not defined on trit"),
    ("fn fld(x) { return x.scale }\nprint(fld(1))", "int has no field 'scale'"),
    ("fn self_apply(g) { return g(g) }", "recursive type"),
    ("fn f(g) { return g(1) + g('+') }", "type mismatch"),  # parameters stay monomorphic
    ("fn loop(x) { return loop([x]) }", "recursive type"),  # recursion is monomorphic
    ("fn run() { fn id(x) { return x }; return id(1) + id('+') }", "type mismatch: int vs trit"),
    ("fn run() { fn neg(x) { return -x }; print(neg(\"s\")) }", "'-' is not defined on str"),
    ("fn mk() { let r = []; fn id(x) { return x }; push(r, id(1)); push(r, id(\"s\")) }", "type mismatch"),
    ("fn run() { fn a() { return b() }; fn b() { return \"s\" }; return a() + 1 }\nprint(run())",
     "type mismatch: str vs int"),
    # a function used before its `fn` runs is monomorphic
    ("fn run() { fn a() { return b(1) }; fn b(x) { return x }; print(b(\"s\")) }", "type mismatch"),
    # a function binding that is assigned is a plain (monomorphic) variable
    ("fn run() { fn id(x) { return x }; print(id(1), id(\"s\")); id = id }", "type mismatch"),
    ("fn run() { fn a() { return 1 }; return c() }", "undefined name 'c'"),
])
def test_generic_compile_errors(src, msg):
    with pytest.raises(TernError, match=msg):
        compile_source(src)
