"""Differential tests for compiled tfloat / rational / decimal (tern/rt_numbers.c):
the native program's stdout and exit code must equal the interpreter's."""

import platform
import random
import shutil
import subprocess
from fractions import Fraction

import pytest

from tern import numbers
from tern.compiler import build, compile_source
from tern.interp import Interpreter
from tern.runtime import TernError

pytestmark = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)

TYPES = ["tfloat", "rational", "decimal"]


def interpret(src):
    out = []
    try:
        Interpreter(out=out.append).run(src)
        code = 0
    except TernError:
        code = 1
    return "".join(line + "\n" for line in out), code


def native(src, tmp_path):
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(exe)], capture_output=True, text=True)
    return r.stdout, r.returncode


def same(src, tmp_path):
    got, want = native(src, tmp_path), interpret(src)
    assert got[1] == want[1], (got, want)
    for i, (g, w) in enumerate(zip(got[0].splitlines(), want[0].splitlines())):
        assert g == w, f"line {i}: native {g!r} != interpreter {w!r}"
    assert got == want
    return want


def test_examples(tmp_path):
    same("""
    print(rational(1, 3), decimal(0.5), tfloat(3))
    print(tfloat(1) / tfloat(3), tfloat(1) / tfloat(2), tfloat(2) / tfloat(27))
    print(rational(6, -4), rational(1, 3) + rational(1, 6), rational(1, 2) / rational(1, 4))
    print(decimal(0.1) + decimal(0.2) == decimal(0.3), decimal("1.10") + decimal("2.205"))
    print(decimal(1) / decimal(3), decimal(2) / decimal(3), decimal("1e40"), decimal("-0.00000000000012"))
    print(decimal(100), decimal("1e27"), decimal("1e28"), decimal("0.0000000001"), decimal("0.00000000001"))
    print(tfloat("0t+.-"), tfloat("-0t+0"), -tfloat(5), tfloat(0), tfloat(0.25), tfloat(" 0t.0+ "))
    print(rational(decimal("0.1")), rational(0.5), rational("2/6"), rational(tfloat(1) / tfloat(2)))
    print(int(tfloat(7) / tfloat(4)), int(rational(-9, 4)), float(decimal(3) / decimal(4)))
    print(int(tfloat(5) / tfloat(2)), int(rational(5, 2)), int(rational(7, 2)), int(decimal("-2.5")))
    print(int(rational("123456789012345678901234567890")), float(rational(1, 3)), float(7), float(2.5))
    print(tfloat(2) <=> tfloat(3), rational(3, 1) <=> rational(3, 1), decimal(-1) < decimal(1))
    print(decimal("1_000.5e1_0"), rational(" -.5 "), rational("+3E-2"), decimal("5."), tfloat("1/3"))
    print(tfloat(3514213730905), tfloat(0.125), tfloat(1050), tfloat(-0.0001), tfloat(0.00001))
    print(decimal("1000000000000000000000000000.5"), decimal("1000000000000000000000000001.5"))
    print(decimal("-1000000000000000000000000002.5"), decimal("1000000000000000000000000002.50001"))
    print(tfloat(1) / tfloat(4), tfloat(-1) / tfloat(4), tfloat(5) / tfloat(8), decimal(float(2.0 / 16777216.0)))
    let x = tfloat(1)
    let r = rational(1, 1)
    let d = decimal(1)
    let i = 0
    while i < 200 { x = x / tfloat(7); r = r * rational(2, 3) + rational(1, i + 1); d = d * decimal(7) / decimal(3); i = i + 1 }
    print(x, x * x * x, -(x * x * x * x * x))
    print(r)
    print(d, decimal(1) / d)
    print(tfloat("1e400"), tfloat(9) * tfloat(9) * tfloat(9) * tfloat(9))
    """, tmp_path)


def test_functions_conditions_and_match(tmp_path):
    same("""
    fn harmonic(n) {
        let s = rational(0, 1)
        let k = 1
        while k <= n { s = s + rational(1, k); k = k + 1 }
        return s
    }
    fn newton(x, steps) {
        let g = x
        while steps > 0 { g = (g + x / g) / decimal(2); steps = steps - 1 }
        return g
    }
    fn sign_word(t) { return match t <=> tfloat(0) { '-' => "neg", '0' => "zero", '+' => "pos" } }
    print(harmonic(30))
    print(newton(decimal(2), 8), newton(decimal("0.5"), 8))
    print(sign_word(tfloat(-1) / tfloat(3)), sign_word(tfloat(0)), sign_word(tfloat(0.001)))
    if harmonic(4) > rational(2, 1) { print("big") } else { print("small") }
    let a = [rational(1, 2), rational(1, 3)]
    push(a, a[0] + a[1])
    print(a[2], len(a))
    """, tmp_path)


@pytest.mark.parametrize("src", [
    "print(decimal(1)); print(decimal(1) / decimal(0))",
    "print(tfloat(1) / tfloat(0))",
    "print(rational(1, 2) / rational(0, 5))",
    "print(rational(1, 0))",
    'print(decimal("abc"))',
    'print(rational("1/0"))',
    'print(tfloat("0t+2"))',
    'print(tfloat("0t"))',
    'print(tfloat("1.5/2"))',
    'print(decimal("1e"))',
    'print(decimal("1__0"))',
    "print(tfloat(1.0 / 0.0))",
    "print(decimal(0.0 / 0.0))",
    'print(float(decimal("1e400")))',
    'print(float(tfloat("1e308") * tfloat(10)))',
    'print(float(rational("-1e309")))',
])
def test_runtime_errors(src, tmp_path):
    same(src, tmp_path)


@pytest.mark.parametrize("src, msg", [
    ("print(tfloat(1) + 1)", "type mismatch"),
    ("print(rational(1, 2) * decimal(1))", "type mismatch"),
    ("print(tfloat(1) % tfloat(2))", "type mismatch"),
    ("print(rational(1, 2) & rational(1, 2))", "not defined on rational"),
    ("print(rational(1.5, 2))", "type mismatch"),
    ("print(tfloat('+'))", r"tfloat\(\) is not defined on trit"),
    ("print(rot decimal(1))", "not defined on decimal"),
])
def test_compile_errors(src, msg):
    with pytest.raises(TernError, match=msg):
        compile_source(src)


# ------------------------------------------------------------ randomized


def rand_int(rng):
    return rng.choice([0, 1, -1, 2, 3, 9, 10, rng.randint(-50, 50), rng.randint(-10**6, 10**6),
                       rng.randint(-10**18, 10**18), 6078832729528464400, -6078832729528464400])


def rand_float(rng):
    return rng.choice([0.0, -0.0, 0.1, 0.5, 1.5, -2.25, 1e-300, 5e-324, 1.7976931348623157e308,
                       rng.uniform(-1, 1), rng.uniform(-1e6, 1e6), rng.random() * 10.0 ** rng.randint(-40, 40),
                       float(2 ** rng.randint(-1074, 1023)), 2.0 ** rng.randint(-60, 60) * rng.choice([1, -1])])


def rand_text(rng):
    """A string that numbers._parse accepts."""
    sign = rng.choice(["", "-", "+"])
    kind = rng.randrange(4)
    if kind == 0:  # balanced ternary
        whole = "".join(rng.choice("+-0") for _ in range(rng.randint(0, 12)))
        frac = "".join(rng.choice("+-0") for _ in range(rng.randint(0, 12)))
        if not whole + frac:
            whole = "+"
        return rng.choice(["", "-"]) + "0t" + whole + ("." + frac if frac or rng.random() < 0.3 else "")
    digits = lambda n: "".join(rng.choice("0123456789") for _ in range(n))
    if kind == 1:
        return f"{sign}{digits(rng.randint(1, 20))}/{rng.randint(1, 10**12)}"
    if kind == 2:
        return f"{sign}{digits(rng.randint(1, 15))}.{digits(rng.randint(0, 15))}"
    return f"{sign}{digits(rng.randint(1, 8))}e{rng.randint(-60, 60):+d}"


def float_expr(v):
    """A tern expression for the float v (the lexer has no exponent syntax): the exact ratio as a
    rational, converted back with float(), which is exact for a representable value."""
    if v == 0:
        return "(0.0 * -1.0)" if str(v).startswith("-") else "0.0"
    m, d = v.as_integer_ratio()
    return f'float(rational("{m}/{d}"))'


def rand_value(rng, t, depth=0):
    """Source for a random value of type t."""
    choice = rng.randrange(7 if depth < 2 else 4)
    if choice == 0:
        return f"{t}({rand_int(rng)})"
    if choice == 1:
        return f"{t}({float_expr(rand_float(rng))})"
    if choice == 2:
        return f'{t}("{rand_text(rng)}")'
    if choice == 3:
        return f"rational({rand_int(rng)}, {rng.choice([1, 2, 3, 7, 10, 12, 1024, rng.randint(1, 10**9)]) * rng.choice([1, -1])})" \
            if t == "rational" else f"{t}(rational({rand_int(rng)}, {rng.randint(1, 10**12)}))"
    if choice == 4:
        return f"{t}({rand_value(rng, rng.choice(TYPES), depth + 1)})"
    if choice == 5:
        return f"-{rand_value(rng, t, depth + 1)}"
    return f"({rand_value(rng, t, depth + 1)} {rng.choice('+-*')} {rand_value(rng, t, depth + 1)})"


@pytest.mark.parametrize("t", TYPES)
def test_fuzz_ops(t, tmp_path):
    rng = random.Random(f"ops-{t}")
    lines = []
    for i in range(160):
        a, b = rand_value(rng, t), rand_value(rng, t)
        lines.append(f"let a{i} = {a}")
        lines.append(f"let b{i} = {b}")
        lines.append(f"print(a{i}, b{i}, a{i} + b{i}, a{i} - b{i}, a{i} * b{i}, -a{i})")
        lines.append(f"if b{i} != {t}(0) {{ print(a{i} / b{i}, a{i} / b{i} * b{i}) }}")
        lines.append(f"print(a{i} < b{i}, a{i} <= b{i}, a{i} > b{i}, a{i} >= b{i}, a{i} == b{i}, a{i} != b{i},"
                     f" a{i} <=> b{i}, a{i} <=> a{i})")
        # floats are shown through decimal(): rt.c's float printing is checked elsewhere
        lines.append(f"print(int(a{i}), int(b{i}), decimal(float(a{i})), float(a{i}) <=> float(b{i}))")
        lines.append(f"print(tfloat(a{i}), rational(b{i}), decimal(a{i}))")
    out, code = same("\n".join(lines), tmp_path)
    assert code == 0 and out.count("\n") >= len(lines) // 4


def test_fuzz_parse_and_float(tmp_path):
    rng = random.Random("parse")
    lines = []
    for _ in range(300):
        text = rand_text(rng)
        numbers._parse(text, "x")  # the generator only makes valid text
        lines.append(f'print(tfloat("{text}"), rational("{text}"), decimal("{text}"))')
    for _ in range(300):
        f = float_expr(rand_float(rng))
        lines.append(f"print(tfloat({f}), rational({f}), decimal({f}))")
    out, code = same("\n".join(lines), tmp_path)
    assert code == 0 and out.count("\n") >= len(lines) // 4


def test_fuzz_extreme_exponents(tmp_path):
    rng = random.Random("extreme")
    lines = []
    for t in TYPES:
        for j in range(20):
            k = rng.randint(1, 3 if t == "rational" else 8)  # repeated squaring; keep the exact values small
            lines.append(f"let x{t}{j} = {rand_value(rng, t, 2)}")
            lines.append(f"let y{t}{j} = x{t}{j}")
            lines.append(f"let i{t}{j} = 0")
            lines.append(f"while i{t}{j} < {k} {{ x{t}{j} = x{t}{j} * x{t}{j} * {t}(3); i{t}{j} = i{t}{j} + 1 }}")
            x, y = f"x{t}{j}", f"y{t}{j}"
            lines.append(f"print({x}, {x} <=> {y}, -{x}, {x} + {t}(1), {x} + {y})")
            lines.append(f"if {x} != {t}(0) {{ print({t}(1) / {x}, {y} / {x}, {x} / {t}(7)) }}")
    out, code = same("\n".join(lines), tmp_path)
    assert code == 0 and out.count("\n") >= len(lines) // 4
