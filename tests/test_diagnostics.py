"""tern.diagnostics / tern.check: positions, carets, fix hints, JSON output."""

import json
import subprocess
import sys

import pytest

from tern import check, diagnostics as D
from tern.interp import Interpreter
from tern.runtime import TernError
from ternary.paths import ROOT


def checked(src):
    """The checker's error diagnostic for src (or None)."""
    errs = [d for d in D.check_source(src) if d.severity == "error"]
    return errs[0] if errs else None


def interp_error(src):
    with pytest.raises(TernError) as e:
        Interpreter(out=lambda _: None).run(src)
    return D.diagnose(e.value, src)


@pytest.mark.parametrize("src,message,hint", [
    ("if 1 <=> 2 { print(1) }", "condition must be logic, got trit", "match a <=> b"),
    ("let n = 1\nif n { print(1) }", "condition must be logic, got int", "n != 0"),
    ("print(1 + 1.5)", "type mismatch: int vs float", "float(n)"),
    ("let x = rational(1, 2)\nprint(x + 1)", "type mismatch: rational vs int", "rational(x)"),
    ("print(logic('+') & '+')", "type mismatch", "logic(t)"),
    ("fn f(x) { return x }\nprint([f])", "print is not defined on fn", "function value"),
    ("fn f(x) { x * 2 }\nprint(f(1))", "print is not defined on unit", "return"),
    ("print(prnt(1))", "undefined name 'prnt'", "did you mean 'print'"),
    ("let total = 0\nprint(totl)", "undefined name 'totl'", "did you mean 'total'"),
    ("print(not true)", "expected ','", None),
    ("let s = 1 // comment", "unexpected '/'", "#"),
    ("print(1.5e3)", "expected ',', got 'e3'", "exponent"),
    ("let x = 1\nx += 1", "unexpected '='", "x = x + 1"),
    ("print(1 && 2)", "'&&' is not defined on int", "logic values only"),
    ("let x = true\n&& false", "unexpected '&&'", "infix"),
    ("print(Some(true) < Some(false))", "'<' is not defined on", "Option"),
    ("let a = 1\nlet x = a\n  + 2", "unexpected '+'", "end of the previous line"),
    ("print(1, 2\nlet x = 3", "unclosed '('", "closing"),
    ("if true\n{ print(1) }", "expected '{', got 'newline'", "same line"),
    ("if true { print(1) }\nelse { print(2) }", "unexpected 'else'", "same line"),
    ("let y = if true { 1 } else { 2 }", "unexpected 'if'", "match"),
    ("print(1 < 2 < 3)", "comparisons don't chain", "&"),
    ("print(match 1 <=> 2 { '-' => 1, '+' => 2 })", "non-exhaustive match: missing '0'", "'0'"),
    ("print(match 1 { 1 => 2 })", "non-exhaustive match on integers", "_"),
    ("print(int(true))", "int() is not defined on logic", "match b"),
    ("print(1 < 2 <=> true)", "comparisons don't chain", None),
    ("print('+' * '+')", "'*' is not defined on trit", "int(t)"),
    ("let x = 3\nfn f(a, b) { return a }\nprint(f(x))", "f() takes 2 arguments, got 1", "exactly"),
    ('print("n = " + 3)', "type mismatch: str vs int", "str(n)"),
    ("print(sqrt(4))", "type mismatch: int vs float", "float(n)"),
    ('print("a\\qb")', "unknown escape", "chr(code)"),
    ("let c = chan()\nsend(c, 1)\nlet r = try_recv(c)\nif r.ok { print(1) }", ".ok may be unknown", "match r.ok"),
    ("let c = chan()\nlet r = try_recv(c)\nprint(r.value)", ".value of a recv result", "true` arm"),
    ("let n = 0\nfn f(c) { send(c, n) }\nn = 1\nlet c = chan()\nlet t = spawn f(c)", "the task would share",
     "spawn argument"),
    ("extern fn labs(x: int) -> int\nlet f = labs", "can only be called", "wrap the call"),
    ("let s = 0\nparallel for i in 0..3 { s = s + i }", "declared outside the loop", "parallel sum"),
    ("let s = \"abc\"\ns[0] = 1", "strings are immutable", "substr"),
])
def test_checker_hints(src, message, hint):
    d = checked(src)
    assert d is not None and d.severity == "error"
    assert message in d.message
    assert d.line is not None and d.col is not None
    if hint is not None:
        assert d.hint and hint in d.hint, d.hint


@pytest.mark.parametrize("src,message,hint", [
    ("let x = unknown\nif x { print(1) }", "condition is unknown", "match"),
    ("let l = [1]\nprint(l[1])", "index 1 out of range", "short-circuit"),
    ("print(1 / 0)", "division by zero", "divisor"),
    ("print(floordiv(7, 0))", "division by zero", "divisor"),
    ("print(floordiv(1.5, 2))", "floordiv() needs two ints or an integer tensor", "floor(x / y)"),
    ("print(logic(1))", "logic() needs a trit", "sign(n)"),
    ("print(1 + 1.5)", "'+' between int and float", "float(n)"),
    ("let i = 0\nfor i { }", "expected end of statement", "lo..hi"),
    ("fn f() {\n    break\n}", "outside a loop", "return"),
    ("for x in 5 {\n    print(x)\n}", "cannot iterate over int", "0..n"),
    ("print(sqrt(4))", "sqrt() got int", "sqrt(4.0)"),
    ('print(format("{} {}", 1))', "format(): more {} than arguments", "one argument per"),
    ('print(parse_int(" 1"))', "cannot parse", "trim"),
    ("let c = chan()\nclose(c)\nsend(c, 1)", "send on a closed channel", "try_recv"),
    ("let c = chan()\nprint(recv(c))", "deadlock", "recv_timeout"),
    ('print(join(["a"]))', "join() needs a task", "separator"),
    ('print(substr("é", 0, 1))', "character boundary", "find()"),
])
def test_interpreter_hints(src, message, hint):
    d = interp_error(src)
    assert message in d.message
    assert d.hint and hint in d.hint, d.hint


@pytest.mark.parametrize("message,hint", [
    # code generation errors (not raised by the checker alone)
    ("f(): the compiler passes at most 8 arguments", "list"),
    ("gpu parallel for: float values are not supported on the GPU (Metal has no f64)", "Metal"),
    ("cannot find C function 'nope'", "extern \"m\""),
])
def test_message_hints(message, hint):
    h = D.hint_for(message)
    assert h and hint in h, h


def test_render_has_caret_and_hint():
    src = "let n = 3\nif n <=> 2 { print(1) }\n"
    d = checked(src)
    text = D.render(d, src, "p.tern")
    lines = text.splitlines()
    assert lines[0] == "p.tern:2:6: error: condition must be logic, got trit"
    assert lines[1].endswith("if n <=> 2 { print(1) }")
    caret = lines[2].index("^") - lines[2].index("|") - 2
    assert caret == 5  # column 6
    assert lines[3].startswith("  hint: ")


def test_unpositioned_errors():
    d = D.diagnose(TernError("division by zero"), "")
    assert (d.line, d.col) == (None, None) and "divisor" in d.hint
    assert D.render(d).startswith("<input>: error: division by zero")


def test_lint_warnings():
    src = "let n = -3\nlet l = [1]\nlet i = 0\nif n % 2 == 1 { print(1) }\nif i < len(l) & l[i] > 0 { print(2) }\n"
    warns = [d for d in D.check_source(src) if d.severity == "warning"]
    assert [w.line for w in warns] == [4, 5]
    assert "n % 2 != 0" in warns[0].hint and "short-circuit" in warns[1].hint
    assert not D.lint('print("x % 2 == 1")  # n % 2 == 1\n')
    assert not D.lint("let l = [1]\nlet i = 0\nif i < len(l) && l[i] > 0 { print(2) }\n")


def test_clean_program_has_no_diagnostics():
    assert D.check_source((ROOT / "examples" / "demo.tern").read_text()) == []


def test_doc_error_examples_all_get_hints():
    """Every error example in docs/LANGUAGE.md gets a hint from the checker or the interpreter."""
    from tests.test_docs import BLOCKS
    for line, tags, src in BLOCKS:
        if "error" not in tags:
            continue
        d = checked(src)
        if d is None or not d.hint:
            try:
                Interpreter(out=lambda _: None).run(src)
                d = None
            except TernError as e:
                d = D.diagnose(e, src)
        assert d is not None and d.hint, f"no hint for the error example at LANGUAGE.md line {line}"


def test_cli_json(tmp_path, capsys):
    bad = tmp_path / "bad.tern"
    bad.write_text("let x = 1\nprint(x + 1.5)\n")
    good = tmp_path / "good.tern"
    good.write_text("print(1)\n")
    assert check.main([str(bad), str(good), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert len(out) == 1
    assert out[0]["file"] == str(bad)
    assert {k: out[0][k] for k in ("line", "col", "severity")} == {"line": 2, "col": 9, "severity": "error"}
    assert "type mismatch" in out[0]["message"] and "float(n)" in out[0]["hint"]
    assert check.main([str(good)]) == 0
    assert "good.tern: ok" in capsys.readouterr().out


def test_cli_module_and_interpreter_main(tmp_path):
    p = tmp_path / "p.tern"
    p.write_text("let l = [1]\nprint(l[3])\n")
    r = subprocess.run([sys.executable, "-m", "tern.check", str(p)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0 and "ok" in r.stdout  # a runtime error: the static check passes
    r = subprocess.run([sys.executable, "-m", "tern", str(p)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 1
    assert f"{p}:2:8: error: index 3 out of range for length 1" in r.stderr
    assert "^" in r.stderr and "hint:" in r.stderr
