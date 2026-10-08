"""The `logic` truth type (true / unknown / false), separate from numeric trits."""

import platform
import shutil
import subprocess

import pytest

from tern.compiler import build, compile_source
from tern.interp import Interpreter
from tern.runtime import FALSE, NEG, POS, TRUE, UNKNOWN, ZERO, TernError, show

needs_arm64 = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)

LOGIC = {"false": FALSE, "unknown": UNKNOWN, "true": TRUE}
ORDER = [FALSE, UNKNOWN, TRUE]


def run(src):
    out = []
    result = Interpreter(out=out.append).run(src)
    return result, out


def ev(src):
    return run(src)[0]


def interpret(src):
    out = []
    try:
        Interpreter(out=out.append).run(src)
        return "".join(line + "\n" for line in out), 0
    except TernError:
        return "".join(line + "\n" for line in out), 1


def native(src, tmp_path, stderr=False):
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run(["perl", "-e", "alarm 20; exec @ARGV", str(exe)], capture_output=True, text=True, timeout=30)
    return (r.stdout, r.returncode, r.stderr) if stderr else (r.stdout, r.returncode)


# ------------------------------------------------------------ interpreter


def test_literals_and_printing():
    assert [ev(w) for w in LOGIC] == [FALSE, UNKNOWN, TRUE]
    assert run("print(true, false, unknown, [true, unknown])")[1] == ["true false unknown [true, unknown]"]
    assert show(TRUE) == "true" and TRUE != POS and FALSE != NEG and UNKNOWN != ZERO


def test_kleene_tables():
    for a, va in LOGIC.items():
        assert ev(f"-{a}") == ORDER[2 - ORDER.index(va)]
        for b, vb in LOGIC.items():
            assert ev(f"{a} & {b}") == min(va, vb, key=ORDER.index)
            assert ev(f"{a} | {b}") == max(va, vb, key=ORDER.index)
            assert ev(f"{a} == {b}") == (TRUE if va == vb else FALSE)  # value equality, not Kleene
            assert ev(f"{a} != {b}") == (FALSE if va == vb else TRUE)


def test_comparisons_return_logic_spaceship_returns_trit():
    for op, want in (("<", TRUE), ("<=", TRUE), (">", FALSE), (">=", FALSE), ("==", FALSE), ("!=", TRUE)):
        assert ev(f"1 {op} 2") is want
        assert ev(f"'-' {op} '+'") is want
        assert ev(f"1.0 {op} 2.0") is want
        assert ev(f"rational(1, 3) {op} rational(2, 3)") is want
    assert [ev(f"{a} <=> 5") for a in (3, 5, 7)] == [NEG, ZERO, POS]
    assert ev("match 2 <=> 2 { '-' => 1, '0' => 2, '+' => 3 }") == 2
    assert ev("1 < 2 & 3 > 4") is FALSE and ev("1 < 2 | 3 > 4") is TRUE and ev("-(1 < 2)") is FALSE


def test_trit_ops_unchanged():
    assert ev("'+' & '0'") is ZERO and ev("'+' | '-'") is POS and ev("-'+'") is NEG and ev("rot '+'") is NEG
    assert ev("tern(0t+-0+ & 0t0+-+)") == "0t--+"


def test_if_on_comparison_works_and_on_spaceship_is_an_error():
    assert run("let a = 3\nlet b = 3\nif a == b { print(\"eq\") }")[1] == ["eq"]
    with pytest.raises(TernError, match="condition must be logic, got trit"):
        run("let a = 3\nlet b = 3\nif a <=> b { print(\"eq\") }")
    with pytest.raises(TernError, match="condition must be logic, got trit"):
        run("while '+' { 1 }")
    with pytest.raises(TernError, match="condition is unknown; use match"):
        run("if unknown { 1 }")
    with pytest.raises(TernError, match="condition is unknown"):
        run("while logic('0') { 1 }")
    assert ev("if false { 1 } else { 2 }") == 2
    assert run("let i = 0\nwhile i < 3 & true { i = i + 1 }\nprint(i)")[1] == ["3"]


def test_match_on_logic():
    src = """
    fn word(l) { return match l { true => "yes", false => "no", unknown => "maybe" } }
    print(word(1 < 2), word(2 < 1), word(unknown), word(logic('0')))
    print(match unknown { true => 1, _ => 0 })
    """
    assert run(src)[1] == ["yes no maybe maybe", "0"]


@pytest.mark.parametrize("src, msg", [
    ("match true { true => 1, false => 2 }", "missing unknown"),
    ("match true { true => 1 }", "missing false, unknown"),
    ("match true { true => 1, '+' => 2, _ => 3 }", "mix logic and trit"),
])
def test_match_exhaustiveness(src, msg):
    with pytest.raises(TernError, match=msg):
        run(src)


def test_match_logic_patterns_do_not_match_trits():
    with pytest.raises(TernError, match="no match arm"):
        run("match '+' { true => 1, false => 2, unknown => 3 }")


def test_conversions():
    assert [ev(f"logic('{t}')") for t in "-0+"] == [FALSE, UNKNOWN, TRUE]
    assert [ev(f"trit({w})") for w in LOGIC] == [NEG, ZERO, POS]
    assert ev("trit(logic('0'))") is ZERO and ev("logic(trit(true))") is TRUE
    assert ev("logic(sign(-7))") is FALSE


@pytest.mark.parametrize("src, msg", [
    ("true & '+'", "between logic and trit"),
    ("'0' | unknown", "between trit and logic"),
    ("true == '+'", "between logic and trit"),
    ("true + true", "not defined on logic"),
    ("true < false", "not defined on logic"),
    ("true <=> false", "not defined on logic"),
    ("rot true", "needs an int or trit, got logic"),
    ("1 & true", "between int and logic"),
    ("logic(1)", "logic\\(\\) needs a trit, got int"),
    ("logic(true)", "needs a trit, got logic"),
    ("trit('+')", "trit\\(\\) needs a logic value, got trit"),
    ("int(true)", "int\\(\\) got logic"),
    ("tvec([true])", "list of trits"),
])
def test_errors(src, msg):
    with pytest.raises(TernError, match=msg):
        run(src)


def test_tvec_truth_builtins():
    src = """
    let a = tvec(['+', '0', '-'])
    print(tvec_all(a), tvec_any(a), tvec_all(tvec(['+', '0'])), tvec_any(tvec(['-', '0'])))
    print(tvec_all(tvec_zeros(0)), tvec_any(tvec_zeros(0)), a == a, a != a, a[0], tvec_get(a, 2))
    if a == -(-a) & tvec_any(a) { print("ok") }
    """
    assert run(src)[1] == ["false true unknown unknown", "true false true false '+' '-'", "ok"]


# --------------------------------------------------------------- compiler


@pytest.mark.parametrize("src, msg", [
    ("let a = 1\nif a <=> 2 { print(1) }", "condition must be logic, got trit"),
    ("while '+' { print(1) }", "condition must be logic, got trit"),
    ("if 1 { print(1) }", "condition must be logic, got int"),
    ("print(true & '+')", "type mismatch"),
    ("print(true + true)", "'\\+' is not defined on logic"),
    ("print(true < false)", "'<' is not defined on logic"),
    ("print(rot true)", "'rot' is not defined on logic"),
    ("print(logic(true))", "type mismatch"),
    ("print(trit('+'))", "type mismatch"),
    ("print(int(true))", "int\\(\\) is not defined on logic"),
    ("print(match 1 < 2 { true => 1, '+' => 2, _ => 3 })", "mix logic and trit"),
    ("fn f(x) { if x { print(1) } }\nf('+')", "type mismatch"),
])
def test_compile_errors(src, msg):
    with pytest.raises(TernError, match=msg):
        compile_source(src)


PROGRAMS = {
    "kleene_tables": """
        fn show(a, b) { print(a, b, a & b, a | b, -a, a == b, a != b, trit(a), logic(trit(a))) }
        fn row(a) { show(a, false); show(a, unknown); show(a, true) }
        row(false); row(unknown); row(true)
    """,
    "comparisons": """
        fn cmp(a, b) { print(a < b, a <= b, a > b, a >= b, a == b, a != b, a <=> b) }
        cmp(1, 2); cmp(2, 2); cmp(3, 2); cmp('-', '0'); cmp(1.5, 1.5); cmp(tfloat(1), tfloat(2))
        cmp(rational(1, 3), rational(1, 3)); cmp(decimal(0.1) + decimal(0.2), decimal(0.3))
    """,
    "fused_conditions": """
        fn c(a, b) {
            if a == b { print("eq") } else { print("ne") }
            if a != b { print("ne2") }
            if a <= b & b <= a { print("both") }
            if -(a < b) { print("not lt") }
            match a <=> b { '-' => print("lt"), '0' => print("eq3"), '+' => print("gt") }
        }
        c(1, 2); c(2, 2); c(3, 2)
        fn l(x, y) { if x == y { print("same") } else { print("diff") }; if x != y { print("d2") } }
        l(true, true); l(true, false); l(unknown, unknown); l(false, unknown)
        let i = 0
        while i < 5 & -(i == 3) { i = i + 1 }
        print(i)
    """,
    "match_and_conversions": """
        fn word(l) { return match l { true => "yes", false => "no", unknown => "maybe" } }
        fn tw(t) { return word(logic(t)) }
        print(word(1 < 2), word(2 < 1), word(unknown), tw('-'), tw('0'), tw('+'))
        print(trit(1 < 2), trit(unknown), logic(sign(-4)), match false { true => 1, _ => 0 })
    """,
    "generic_logic": """
        fn is_even(n) { if n == 0 { return true }; return is_odd(n - 1) }
        fn is_odd(n) { if n == 0 { return false }; return is_even(n - 1) }
        fn all(xs) { let r = true; let i = 0; while i < len(xs) { r = r & xs[i]; i = i + 1 }; return r }
        fn id(x) { return x }
        print(is_even(10), is_odd(10), all([true, unknown]), all([true, true]), all([unknown, false]))
        print(id(true), id('+'), id(unknown) | id(true))
    """,
    "tvec_truth": """
        let a = tvec(['+', '0', '-'])
        print(tvec_all(a), tvec_any(a), tvec_all(tvec(['+', '0'])), tvec_any(tvec(['-', '0'])))
        print(tvec_all(tvec_zeros(0)), tvec_any(tvec_zeros(0)), a == a, a != a, a[0], tvec_get(a, 2))
        if a == -(-a) & tvec_any(a) { print("ok") }
        if tvec_any(a & -a) { print("unreachable") }
    """,
    "unknown_condition_errors": """
        print(1)
        let x = logic(sign(0))
        if x { print(2) }
    """,
    "unknown_while_errors": """
        let i = 0
        while i < 3 | unknown { print(i); i = i + 1 }
    """,
}


@needs_arm64
@pytest.mark.parametrize("name", list(PROGRAMS))
def test_differential(name, tmp_path):
    src = PROGRAMS[name]
    assert native(src, tmp_path) == interpret(src)


@needs_arm64
def test_compiled_unknown_message(tmp_path):
    out, code, err = native("if logic('0') { print(1) }", tmp_path, stderr=True)
    assert code == 1 and "condition is unknown; use match" in err
