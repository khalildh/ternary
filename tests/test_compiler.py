"""Differential tests: compiled ARM64 output must equal the interpreter's."""

import platform
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from tern.compiler import build, compile_source
from tern.interp import Interpreter
from tern.runtime import INT_MAX, TernError

pytestmark = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)

ROOT = Path(__file__).resolve().parent.parent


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
    fn is_even(n) { if n == 0 { return '+' } else { return is_odd(n - 1) } }
    fn is_odd(n) { if n == 0 { return '-' } else { return is_even(n - 1) } }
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
    "print(1)\nif '0' { print(2) }",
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
    ("fn f(x) { return x }\nlet g = f", "not values"),
    ("print([1, 2])", "not defined on list"),
    ("let x = 1.5\nprint(x + 1)", "type mismatch: float vs int"),
    ("fn outer() { fn inner() { return 1 } }", "top-level functions only"),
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
