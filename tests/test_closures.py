"""Closures in the compiler: compiled output and exit code must equal the interpreter's."""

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
        return "".join(line + "\n" for line in out), 0
    except TernError:
        return "".join(line + "\n" for line in out), 1


def native(src, tmp_path):
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run(["perl", "-e", "alarm 20; exec @ARGV", str(exe)], capture_output=True, text=True, timeout=30)
    return r.stdout, r.returncode


PROGRAMS = {
    "adder": """
        fn adder(k) { fn add(x) { return x + k }; return add }
        print(adder(5)(10))
        let add3 = adder(3)
        print(add3(1), add3(add3(1)), adder(-1)(0))
    """,
    "counters": """
        fn counter() {
            let n = 0
            fn inc() { n = n + 1; return n }
            return inc
        }
        let c = counter()
        let d = counter()
        print(c(), c(), d(), c(), d())
    """,
    "shared_state": """
        fn pair() {
            let n = 10
            fn get() { return n }
            fn bump(k) { n = n + k }
            bump(5)
            let r = [get(), 0]
            n = 100
            push(r, get())
            bump(1)
            push(r, n)
            return r
        }
        let r = pair()
        print(r[0], r[1], r[2], r[3])
    """,
    "functions_as_values": """
        fn apply(f, x) { return f(x) }
        fn twice(f, x) { return f(f(x)) }
        fn double(x) { return x * 2 }
        fn inc(x) { return x + 1 }
        let g = double
        print(apply(double, 21), twice(inc, 5), g(4), apply(g, -3))
        let ops = [double, inc]
        print(ops[0](7), ops[1](7), twice(ops[0], 3))
    """,
    "closures_in_lists": """
        fn make(n) {
            let fs = []
            let i = 0
            while i < n {
                let j = i
                fn get() { return j * j }
                push(fs, get)
                i = i + 1
            }
            return fs
        }
        let fs = make(4)
        let k = 0
        while k < len(fs) { print(fs[k]()); k = k + 1 }
    """,
    "loop_variable_shared_vs_fresh": """
        fn run() {
            let shared = []
            let fresh = []
            let i = 0
            while i < 3 {
                let j = i
                fn s() { return i }
                fn f() { return j }
                push(shared, s)
                push(fresh, f)
                i = i + 1
            }
            print(shared[0](), shared[1](), shared[2](), fresh[0](), fresh[1](), fresh[2]())
        }
        run()
    """,
    "main_level_loop_closures": """
        let fs = []
        let i = 0
        while i < 3 {
            let j = i * 10
            fn get() { return j + i }
            push(fs, get)
            i = i + 1
        }
        print(fs[0](), fs[1](), fs[2]())
    """,
    "global_capture": """
        let total = 0
        if 1 > 0 {
            fn add(x) { total = total + x; return total }
            add(5)
            add(7)
        }
        print(total)
        fn make() { fn get() { return total }; return get }
        let g = make()
        total = 99
        print(g())
    """,
    "shadowing": """
        fn f() {
            let x = 1
            fn get() { return x }
            if 1 > 0 {
                let x = 50
                print(x, get())
            }
            x = 2
            print(get())
            let x = 3
            print(get(), x)
            return get
        }
        let g = f()
        print(g())
        fn h(x) { fn g(x) { return x * 10 }; return g(x + 1) }
        print(h(4))
    """,
    "param_mutation": """
        fn countdown(n) {
            fn dec() { n = n - 1; return n }
            return dec
        }
        let d = countdown(3)
        print(d(), d(), d(), d())
        fn mut_param(n) {
            fn peek() { return n }
            n = n * 2
            return peek()
        }
        print(mut_param(21))
    """,
    "recursion": """
        fn outer(n) {
            fn fact(k) { if k <= 1 { return 1 }; return k * fact(k - 1) }
            return fact(n)
        }
        print(outer(10), outer(1))
        fn fibs(n) {
            let memo = [0, 1]
            fn fib(k) {
                if k < len(memo) { return memo[k] }
                let v = fib(k - 1) + fib(k - 2)
                push(memo, v)
                return v
            }
            return fib(n)
        }
        print(fibs(60))
        fn rec_value() {
            fn down(k) { if k == 0 { return 0 }; return 1 + down(k - 1) }
            return down
        }
        print(rec_value()(25))
    """,
    "deep_nesting": """
        fn a(x) {
            fn b(y) {
                fn c(z) {
                    fn d(w) { return x * 1000 + y * 100 + z * 10 + w }
                    return d
                }
                return c
            }
            return b
        }
        print(a(1)(2)(3)(4))
        fn acc() {
            let total = 0
            fn level1() {
                fn level2(k) { total = total + k; return total }
                return level2
            }
            let add = level1()
            add(3)
            add(4)
            return total
        }
        print(acc())
    """,
    "curried_and_compose": """
        fn compose(f, g) { fn h(x) { return f(g(x)) }; return h }
        fn inc(x) { return x + 1 }
        fn sq(x) { return x * x }
        let both = compose(sq, inc)
        print(both(3), compose(inc, sq)(3), compose(both, both)(1))
        fn curry3(a) { fn b(x) { fn c(y) { return a - x - y }; return c }; return b }
        print(curry3(100)(10)(1))
    """,
    "other_types": """
        fn kstr(v) { fn get() { return v }; return get }
        fn ktrit(v) { fn get() { return v }; return get }
        fn kfloat(v) { fn get() { return v }; return get }
        fn kint(v) { fn get() { return v }; return get }
        print(kstr("hi")(), ktrit('0')(), kfloat(2.5)(), kint(0t+-)())
        fn flip() {
            let t = '+'
            fn toggle() { t = -t; return t }
            return toggle
        }
        let tg = flip()
        print(tg(), tg(), tg())
        fn scale(k) { fn mul(x) { return x * k }; return mul }
        print(scale(0.5)(3.0))
    """,
    "unit_closures_and_blocks": """
        fn greet(name) {
            fn say() { print("hello", name) }
            say()
            say()
        }
        greet("tern")
        fn pick(t) {
            return match t {
                '+' => { fn p() { return 1 }; p },
                '0' => { fn z() { return 0 }; z },
                '-' => { fn m() { return -1 }; m },
            }
        }
        print(pick('+')(), pick('0')(), pick('-')())
    """,
    "evaluation_order": """
        fn run() {
            let n = 0
            fn bump() { n = n + 1; return n }
            print(n + bump(), n, bump() + n, n * 10 + bump())
            print(n, bump(), n)
        }
        run()
        let m = 0
        fn bm() { m = m + 1; return m }
        let f = bm
        print(m + f(), m)
    """,
    "local_shadows_top_level_function": """
        fn double(x) { return x * 2 }
        fn run() {
            fn double(x) { return x * 3 }
            return double(5)
        }
        print(run(), double(5))
    """,
    "many_args": """
        fn mk(base) {
            fn sum8(a, b, c, d, e, f, g, h) { return base + a + b + c + d + e + f + g + h }
            return sum8
        }
        print(mk(100)(1, 2, 3, 4, 5, 6, 7, 8))
    """,
    "conditions_and_predicates": """
        fn above(k) { fn p(x) { return x > k }; return p }
        fn count(xs, pred) {
            let n = 0
            let i = 0
            while i < len(xs) { if pred(xs[i]) { n = n + 1 }; i = i + 1 }
            return n
        }
        print(count([1, 5, 9, 12, -3], above(4)), count([1, 2], above(10)))
    """,
    "runtime_error_in_closure": """
        fn divider(d) { fn div(x) { return x / d }; return div }
        print(divider(2)(9))
        print(divider(0)(9))
    """,
    "globals_spills_towers": """
        let x = 1
        fn f() { return x }
        print(f())
        let x = 2
        print(f())
        fn uses_j() { let j = 5; return j }
        let hook = f
        fn call_hook() { return hook() }
        if 1 > 0 {
            let j = 7
            fn g() { j = j + 1; return j + x }
            print(g(), g(), j, uses_j())
            hook = g
        }
        print(call_hook(), call_hook())
        fn spill(a) {
            let b1 = 1
            let b2 = 2
            let b3 = 3
            let b4 = 4
            let b5 = 5
            let b6 = 6
            let b7 = 7
            let b8 = 8
            let b9 = 9
            let b10 = 10
            let b11 = 11
            fn sum() { b11 = b11 + 1; return a + b1 + b2 + b3 + b4 + b5 + b6 + b7 + b8 + b9 + b10 + b11 }
            print(sum(), b11)
            return sum
        }
        print(spill(100)())
        fn tower(n) {
            if n == 0 { fn base(v) { return v }; return base }
            let inner = tower(n - 1)
            fn wrap(v) { return inner(v) * 2 + n }
            return wrap
        }
        print(tower(5)(1))
        fn order() {
            let fs = []
            let n = 0
            fn reg(k) { n = n + k; return n }
            push(fs, reg)
            print(fs[0](reg(1)), n)
            let gs = [reg]
            print(gs[0](reg(10)) + n, n)
        }
        order()
    """,
    "unknown_condition_in_closure": """
        fn check(t) { fn go() { if t { print("yes") } }; return go }
        check('+')()
        check('0')()
    """,
}


@pytest.mark.parametrize("name", list(PROGRAMS))
def test_closures(name, tmp_path):
    src = PROGRAMS[name]
    assert native(src, tmp_path) == interpret(src)


@pytest.mark.parametrize("src, msg", [
    ("fn f(x) { return x }\nprint(f)", "print is not defined on fn"),
    ("fn f(x) { return x }\nprint(f(1, 2))", "takes 1 arguments"),
    ("fn mk() { fn g(x) { return x }; return g }\nprint(mk()(1, 2))", r"type mismatch: fn\(int, int\)"),
    ("fn poly(v) { fn get() { return v }; return get }\nprint(poly(1)(), poly(\"s\")())", "type mismatch"),
    ("let x = 1\nprint(x(2))", "int is not callable"),
    ("fn self_apply(g) { return g(g) }", "recursive type"),
    ("fn f(g) { return g(1) + g('+') }", "type mismatch"),
    ("fn f(x) { return x }\nfn g(x) { return x }\nprint(f == g)", "not defined on fn"),
    ("fn mk() { let x = 1; fn get() { return x }; let x = \"s\"; return get }", "type mismatch"),
    ("fn run() { fn a() { return b() }; fn b() { return 1 }; return a() }", "undefined name 'b'"),
    ("fn mk(k) { fn add(x) { return x + k }; return add }\nlet a = mk(1)\nlet b = mk('+')", "type mismatch"),
])
def test_closure_compile_errors(src, msg):
    with pytest.raises(TernError, match=msg):
        compile_source(src)
