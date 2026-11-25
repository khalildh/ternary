"""Differential tests: compiled ARM64 output must equal the interpreter's."""

import random
import subprocess

import pytest

from tern import target
from tern.compiler import build, compile_source
from tern.interp import Interpreter
from tern.runtime import INT_MAX, TernError
from ternary.paths import ROOT

pytestmark = pytest.mark.skipif(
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


def native(src, tmp_path):
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
    return r.stdout, r.returncode


def same(src, tmp_path):
    assert native(src, tmp_path) == interpret(src)


def test_demo_example(tmp_path):
    same((ROOT / "examples" / "demo.tern").read_text(), tmp_path)


@pytest.mark.parametrize("src", [
    # recursion, globals read from functions, early return
    """
    let base = 7
    fn fact(n) { if n <= 1 { return 1 } else { return n * fact(n - 1) } }
    fn add_base(x) { return x + base }
    fn first_neg(a, b, c) {
        if a < 0 { return a }
        if b < 0 { return b }
        return c
    }
    print(fact(20), add_base(5), first_neg(3, -4, 5), first_neg(1, 2, 3))
    """,
    # mutual recursion and many arguments
    """
    fn is_even(n) { if n == 0 { return true } else { return is_odd(n - 1) } }
    fn is_odd(n) { if n == 0 { return false } else { return is_even(n - 1) } }
    fn sum8(a, b, c, d, e, f, g, h) { return a + b + c + d + e + f + g + h }
    print(is_even(10), is_odd(7), is_even(3), sum8(1, 2, 3, 4, 5, 6, 7, 8))
    """,
    # match as an expression, int patterns with a wildcard, blocks as values
    """
    fn name(n) { return match n { 0 => "zero", 1 => "one", -1 => "minus one", _ => "many" } }
    fn clamp(x) { return match x <=> 0 { '-' => -1, '0' => 0, '+' => { let y = 1; y } } }
    print(name(0), name(1), name(-1), name(5), clamp(-9), clamp(0), clamp(9))
    """,
    # shadowing, nested blocks, while with assignment
    """
    let x = 1
    let total = 0
    while x <= 10 {
        let x2 = x * x
        total = total + x2
        x = x + 1
    }
    let x = 0t+-
    print(total, x)
    """,
    # Kleene tables over all trit pairs
    """
    fn show(a, b) { print(a, b, a & b, a | b, -a, rot a, a <=> b, a < b, a == b) }
    fn row(a) { show(a, '-'); show(a, '0'); show(a, '+') }
    row('-'); row('0'); row('+')
    """,
    # builtins
    """
    print(sign(-5), sign(0), sign(9), int('+'), int('-'), abs(-12), min(3, -4), max(3, -4))
    print(tern(0), tern(INT_MAX), tern(-INT_MAX), tern(0t+-0+ & 0t0+-+), tern(rot 0))
    """,
    # runtime errors exit with status 1 after printing earlier output
    "print(1)\nif unknown { print(2) }",
    "print(1)\nif logic(sign(0)) { print(2) }",
    "print(1)\nprint(5 / 0)",
    "print(7 % 0)",
    "print(1 << -1)",
])
def test_programs(src, tmp_path):
    same(src, tmp_path)


def test_fuzz_arithmetic_and_logic(tmp_path):
    rng = random.Random(0)
    edge = [0, 1, -1, 2, -2, 3, -3, 13, -13, INT_MAX, -INT_MAX, INT_MAX - 1, -INT_MAX + 1,
            INT_MAX // 2, -(INT_MAX // 2), 3**20, -(3**20), 2**62, -(2**62)]

    def value():
        return rng.choice(edge) if rng.random() < 0.6 else rng.randint(-INT_MAX, INT_MAX)

    def lit(v):
        return f"({v})" if v >= 0 else f"(0 - {-v})"

    lines = []
    for _ in range(400):
        a, b = value(), value()
        op = rng.choice(["+", "-", "*", "/", "%", "<<", ">>", "&", "|", "<=>", "<", "==", "neg", "rot"])
        if op in ("/", "%") and b == 0:
            b = 7
        if op in ("<<", ">>"):
            lines.append(f"print({lit(a)} {op} {rng.randint(0, 45)})")
        elif op == "neg":
            lines.append(f"print(-{lit(a)})")
        elif op == "rot":
            lines.append(f"print(rot {lit(a)})")
        else:
            lines.append(f"print({lit(a)} {op} {lit(b)})")
    src = "\n".join(lines)
    got, want = native(src, tmp_path), interpret(src)
    assert got[1] == want[1] == 0
    assert len(got[0].splitlines()) == len(want[0].splitlines()) == len(lines)
    for i, (g, w) in enumerate(zip(got[0].splitlines(), want[0].splitlines())):
        assert g == w, f"{lines[i]}: native {g}, interpreter {w}"


@pytest.mark.parametrize("src, msg", [
    ("print(1 + '+')", "type mismatch"),
    ("fn f(x) { return x }\nprint(f)", "print is not defined on fn"),
    ("fn f(x) { return x }\nprint([f])", "not defined on fn"),
    ("let x = 1.5\nprint(x + 1)", "type mismatch: float vs int"),
    ("fn outer() { fn inner() { return 1 }; return inner(2) }", "takes 0 arguments"),
    ("print(-\"s\")", "not defined on str"),
])
def test_compile_errors(src, msg):
    with pytest.raises(TernError, match=msg):
        compile_source(src)


@pytest.mark.parametrize("rows, cols", [(1, 1), (3, 127), (5, 128), (7, 129), (16, 768), (9, 2048), (4, 300)])
def test_neon_matvec_matches_interpreter(rows, cols, tmp_path):
    import numpy as np

    rng = np.random.default_rng(rows * 1000 + cols)
    w = rng.integers(-1, 2, (rows, cols)).astype(np.int8)
    x = rng.integers(-128, 128, cols).astype(np.int8)
    x[: min(4, cols)] = [-128, 127, -128, 127][: min(4, cols)]
    np.save(tmp_path / "w.npy", w)
    np.save(tmp_path / "x.npy", x)
    src = f"""
    let y = matvec(load_trits("{tmp_path}/w.npy"), load_ints("{tmp_path}/x.npy"))
    print(y)
    save_ints("{tmp_path}/y.npy", y)
    """
    out, code = native(src, tmp_path)
    got = np.load(tmp_path / "y.npy")
    assert code == 0 and out == interpret(src)[0]
    assert got.tolist() == (w.astype(np.int64) @ x.astype(np.int64)).tolist()


def test_neon_matvec_errors(tmp_path):
    import numpy as np

    np.save(tmp_path / "w.npy", np.ones((2, 3), np.int8))
    np.save(tmp_path / "x.npy", np.ones(4, np.int8))
    np.save(tmp_path / "big.npy", np.array([1, 200, 3], np.int64))
    for x in ("x", "big"):
        same(f'print(1)\nprint(matvec(load_trits("{tmp_path}/w.npy"), load_ints("{tmp_path}/{x}.npy")))', tmp_path)


# ---- fast paths: register locals, fused conditions, inlined division / shifts by constants

EDGE = [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 13, -13, 14, -14, 499, -499, 500, -500, 501,
        -501, 1000, -1000, 4095, -4096, 4097, INT_MAX, -INT_MAX, INT_MAX - 1, -INT_MAX + 1, INT_MAX // 2,
        -(INT_MAX // 2), 3**20, -(3**20), (3**20 - 1) // 2, -(3**20 - 1) // 2, 3**39, -(3**39), 2**62, -(2**62)]
DIVISORS = [1, -1, 2, -2, 3, -3, 4, -4, 5, 6, -7, 8, 9, 10, -16, 27, 1000, -1000, 4095, 4096, 4097, 8191,
            3**10, 3**20, -(3**21), 2**40, 3**39, INT_MAX, -INT_MAX, INT_MAX - 1]


def lit(v):
    return f"({v})" if v >= 0 else f"(0 - {-v})"


def check_lines(lines, src, tmp_path):
    got, want = native(src, tmp_path), interpret(src)
    assert got[1] == want[1] == 0
    assert len(got[0].splitlines()) == len(want[0].splitlines()) == len(lines)
    for i, (g, w) in enumerate(zip(got[0].splitlines(), want[0].splitlines())):
        assert g == w, f"{lines[i]}: native {g}, interpreter {w}"


def test_fuzz_const_divisors_and_shifts(tmp_path):
    """a / c, a % c, a >> k, a << k with constant right operands and a known only at run time."""
    rng = random.Random(1)
    values = EDGE + [rng.randint(-INT_MAX, INT_MAX) for _ in range(30)] + [rng.randint(-10**6, 10**6) for _ in range(20)]
    divs = "\n".join(f"print(a / {lit(c)}, a % {lit(c)})" for c in DIVISORS)
    shifts = "\n".join(f"print(a >> {k}, a << {k})" for k in (0, 1, 2, 3, 5, 13, 20, 38, 39, 40, 41, 60))
    src = f"fn f(a) {{\n{divs}\n{shifts}\n}}\n" + "\n".join(f"f({lit(v)})" for v in values)
    want = interpret(src)
    assert want[1] == 0
    assert native(src, tmp_path) == want


def test_fuzz_variable_operands(tmp_path):
    """Every operator with both operands in registers, with one constant side, and with a global."""
    rng = random.Random(2)

    def value():
        return rng.choice(EDGE) if rng.random() < 0.6 else rng.randint(-INT_MAX, INT_MAX)

    ops = ["+", "-", "*", "/", "%", "&", "|", "<=>", "<", "<=", ">", ">=", "==", "!="]
    body = []
    for op in ops:
        guard = op in ("/", "%")
        body.append(f"if {'b != 0' if guard else '1 == 1'} {{ print(a {op} b) }}")
        c = rng.choice(EDGE[1:])
        body.append(f"print(a {op} {lit(c)}, {lit(c)} {op} {'a' if not guard else 'c'})")
        body.append(f"print(g {op} a) " if not guard else f"if a != 0 {{ print(g {op} a) }}")
    body.append("print(a << 3, b >> 2, -a, rot a, a + 1, a - 1, a + 4095, a - 4095, a + 4096, 1 - a)")
    calls = [f"g = {lit(value())}\nf({lit(value())}, {lit(value())}, {lit(rng.choice(EDGE[1:]))})" for _ in range(60)]
    calls += [f"g = {lit(v)}\nf({lit(v)}, {lit(w)}, 7)" for v in (INT_MAX, -INT_MAX) for w in (INT_MAX, -INT_MAX, 1, -1, 2)]
    src = "let g = 0\nfn f(a, b, c) {\n" + "\n".join(body) + "\n}\n" + "\n".join(calls)
    want = interpret(src)
    assert want[1] == 0
    assert native(src, tmp_path) == want


@pytest.mark.parametrize("src", [
    # division / modulo by a variable, including ties and signs; zero reports the error
    """
    fn d(a, b) { print(a / b, a % b) }
    d(7, 2); d(-7, 2); d(7, -2); d(-7, -2); d(5, 2); d(-5, 2); d(6, 4); d(-6, 4); d(6, -4); d(7, 4)
    d(9, 6); d(-9, 6); d(15, 10); d(-15, -10); d(INT_MAX, 2); d(-INT_MAX, 3); d(INT_MAX, -INT_MAX)
    d(INT_MAX - 1, INT_MAX); d(3, INT_MAX); d(0, 5)
    d(1, 0)
    """,
    "fn f(a) { print(a % 0) }\nprint(1)\nf(5)",
    "fn f(a, k) { print(a >> k) }\nf(5, 1)\nf(5, -1)",
    "fn f(a) { print(a << 2) }\nf(INT_MAX)\nf(-INT_MAX)\nf(3)\nprint(-1 << -1)",
    # many locals: register allocation spills to the stack; values survive calls and recursion
    """
    fn mix(a, b, c, d, e, f, g, h) {
        let i = a + b
        let j = c * d
        let k = e - f
        let l = g / 2
        let m = h % 3
        let n = i + j + k
        let o = n * 2
        let p = o - l
        let q = p + m
        let r = q + a
        if a > 0 { return mix(a - 1, b, c, d, e, f, g, h) + r }
        return r + i + j + k + l + m + n + o + p + q
    }
    print(mix(3, 1, 2, 3, 4, 5, 6, 7), mix(0, -1, -2, -3, -4, -5, -6, -7))
    """,
    # recursion with registers live across the call and in match arms
    """
    fn fib(n) { return match n <=> 1 { '+' => fib(n - 1) + fib(n - 2), _ => n } }
    fn ack(m, n) {
        if m == 0 { return n + 1 }
        if n == 0 { return ack(m - 1, 1) }
        return ack(m - 1, ack(m, n - 1))
    }
    fn walk(n) {
        let acc = 0
        let i = 0
        while i < n {
            let sq = i * i
            acc = acc + match sq % 3 { 0 => sq, 1 => { let t = sq * 2; t }, _ => -sq }
            if acc > 100 { return acc }
            i = i + 1
        }
        return acc
    }
    print(fib(15), ack(2, 3), walk(5), walk(50))
    """,
    # evaluation order: the right operand assigns the left variable; arguments assign earlier ones
    """
    let g = 1
    fn bump() { g = g + 10; return g }
    fn three(a, b, c) { return a * 100 + b * 10 + c }
    fn f(x) {
        let y = x + match 0 { _ => { x = 5; 1 } }
        let z = g + bump()
        let w = three(x, match 0 { _ => { x = 7; 2 } }, x)
        print(y, z, w, x)
        return three(g, bump(), g)
    }
    print(f(1))
    let m = 4
    let n = m + match 0 { _ => { m = 9; 1 } }
    print(m, n, three(m, match 0 { _ => { m = 2; 3 } }, m))
    """,
    # shadowing and nested scopes with register reuse
    """
    fn f(x) {
        let a = x
        if a > 0 { let b = a * 2; let a = b + 1; print(a, b) } else { let c = -a; print(c) }
        let d = a + 3
        while d > 0 { let e = d % 2; d = d - 1; print(e) }
        return a
    }
    print(f(2), f(-1))
    """,
    # fused conditions: ints, trits, floats, constants on the left, and the unknown error
    """
    fn c(a, b) {
        if a < b { print("lt") } else { print("ge") }
        if 3 > a { print("3>a") }
        if a == b { print("eq") } else if a != b { print("ne") }
        while a >= b { a = a - 2 }
        print(a)
    }
    fn t(x, y) { if x <= y { print("le") } else { print("gt") }; if logic(x) { print("x") } }
    c(1, 2); c(5, 2); c(-3, -3); c(INT_MAX, INT_MAX - 5)
    let h = 0.5
    if h < 1.0 { print("h<") } else { print("not h<") }
    if h != h { print("h!=") } else if h == 0.5 { print("h==") }
    if 1.5 >= 1.5 { print("ge") }
    t('+', '-'); t('-', '0'); t('+', '+')
    t('0', '+')
    """,
    # constant folding keeps the runtime errors and wraps
    "print(INT_MAX + 1, -INT_MAX - 1, INT_MAX * 3, 3 >> 1, 0t+- << 41, 7 / 2, -7 % 3)\nprint(1 / 0)",
])
def test_fast_paths(src, tmp_path):
    same(src, tmp_path)


FLOORDIV_SRC = """
fn fd(a, b) { let q = floordiv(a, b); print(a, b, q, a - b * q) }
fn half(n) { return floordiv(n, 2) }
let xs = [7, -7, 6, -6, 5, -5, 0, 1, -1, INT_MAX, -INT_MAX, INT_MAX - 1, -INT_MAX + 1, 3486784401, -3486784401]
let ds = [1, -1, 2, -2, 3, -3, 4, -4, 7, -7, 4096, -4097, INT_MAX, -INT_MAX, INT_MAX - 1, 3486784401]
for a in xs {
    for b in ds { fd(a, b) }
}
print(floordiv(7, 2), floordiv(-7, 2), floordiv(7, -2), floordiv(-7, -2), half(-7), half(INT_MAX))
let t = tensor([7, -7, 6, -6], "int64")
print(to_ints(floordiv(t, 2)), to_ints(floordiv(-7, tensor([2, -2], "int64"))))
fd(5, 0)
print("not reached")
"""


@pytest.mark.parametrize("compiler", ["ternc", "python"])
def test_int_floordiv(compiler, tmp_path, monkeypatch):
    """floordiv on ints: the floor of a / b (Python's //) with negatives on both sides and the extremes, the
    remainder a - b * q in [0, b) or (b, 0]; b == 0 is the division error; tensor floordiv still dispatches."""
    if compiler == "python":
        monkeypatch.setenv("TERN_COMPILER", "python")
    want = interpret(FLOORDIV_SRC)
    assert want[1] == 1 and want[0].endswith("<ints [-4, 3] len 2>\n"), want
    lines = want[0].splitlines()
    for line in lines[:-2]:
        a, b, q, r = map(int, line.split())
        assert (q, r) == (a // b, a % b)
    assert lines[-2] == "3 -4 -4 3 -4 3039416364764232200"
    assert native(FLOORDIV_SRC, tmp_path) == want


def test_large_stack_frame(tmp_path):
    """Over 4095 bytes of stack slots: the frame size and the far slots' offsets need `#hi, lsl #12`
    (an add/sub immediate has 12 bits)."""
    n = 700
    lets = "\n".join(f"    let v{i} = x + {i}" for i in range(n))
    total = " + ".join(f"v{i}" for i in range(0, n, 7))
    same(f"fn f(x) {{\n{lets}\n    return {total} + v{n - 1}\n}}\nprint(f(1), f(-5))\n", tmp_path)


def test_float_repr_just_below_powers_of_two(tmp_path):
    # repr(2.0 ** -24) is 5.960464477539063e-08; the correctly rounded 16-digit string
    # ...062e-08 does not read back, so the printer must pick the right neighbour.
    same("""
    let x = 1.0
    let k = 0
    while k < 1080 {
        print(1.0 / x, x, -1.0 / x, x * 3.0, 1.0 / (x * 3.0))
        x = x * 2.0
        k = k + 1
    }
    print(0.1 + 0.2, 1.0 / 3.0)
    """, tmp_path)
