"""Short-circuit `&&` / `||` on logic and `< <= > >=` lifted to Option (unknown for None):
the interpreter's output is pinned, the compiler type-checks / generates code for every program,
and where compiled programs run, their output and exit code must equal the interpreter's."""

import subprocess

import pytest

from tern import target
from tern.compiler import build, compile_source
from tern.interp import Interpreter
from tern.runtime import TernError


def interpret(src):
    out = []
    try:
        Interpreter(out=out.append).run(src)
        return "".join(line + "\n" for line in out), 0
    except TernError:
        return "".join(line + "\n" for line in out), 1


PROGRAMS = {
    "kleene_tables": ("""
        let vs = [false, unknown, true]
        for a in vs {
            for b in vs {
                print(a, b, a && b, a || b, (a && b) == (a & b), (a || b) == (a | b))
            }
        }
    """, None),
    "short_circuit": ("""
        let calls = [0]
        fn side(v) {
            calls[0] = calls[0] + 1
            return v
        }
        print(false && side(true), calls[0])
        print(true || side(false), calls[0])
        print(unknown && side(false), calls[0])
        print(unknown || side(true), calls[0])
        print(true && side(unknown), calls[0])
        print(false || side(unknown), calls[0])
        let l = [5, -1]
        let i = 0
        let n = 0
        while i <= len(l) && (i == len(l) || l[i] > 0) {
            n = n + 1
            if i == len(l) { break }
            i = i + 1
        }
        print(n, i)
        i = 2
        if i < len(l) && l[i] > 0 { print("no") } else { print("guarded") }
        if i >= len(l) || l[i] < 0 { print("guarded too") }
    """, "false 0\ntrue 0\nfalse 1\ntrue 2\nunknown 3\nunknown 4\n1 1\nguarded\nguarded too\n"),
    "precedence": ("""
        print(true || false && false, (true || false) && false)
        print(false && true | true, 1 < 2 && 2 < 3, 3 < 2 || 2 == 2)
        let x = true &&
            unknown
        print(x)
        fn both(a, b) { return a && b }
        print(both(true, false), both(true, true))
    """, "true false\nfalse true true\nunknown\nfalse true\n"),
    "option_order": ("""
        let n: Option[int] = None
        print(Some(1) < Some(2), Some(2) <= Some(2), Some(3) > Some(2), Some(1) >= Some(2))
        print(n < Some(1), Some(1) < n, n <= n, n > n, n >= Some(0))
        print(Some(1.5) < Some(2.5), Some("b") > Some("a"), Some('+') > Some('-'))
        print(Some(rational(1, 3)) < Some(rational(1, 2)), Some(Some(1)) < Some(Some(2)), Some(n) < Some(Some(2)))
        print(n == None, Some(1) == Some(1), n != Some(1))
        print(opt_eq(n, None), opt_eq(Some(1), Some(1)), opt_ne(Some(1), Some(2)), opt_ne(n, Some(2)))
        fn lt(a, b) { return a < b }
        print(lt(Some(1), Some(2)), lt(Some(1), n), lt(2, 1), lt("a", "b"))
        let rows = [Some(5), None, Some(12), Some(8)]
        let kept = []
        for r in rows {
            match r > Some(6) && r < Some(10) {
                true => push(kept, r)
                false => {}
                unknown => {}
            }
        }
        print(kept)
    """, "true true true false\nunknown unknown unknown unknown unknown\ntrue true true\n"
         "true true unknown\ntrue true true\nunknown true true unknown\ntrue unknown false true\n[Some(8)]\n"),
    "and_error_left": ("""
        fn f(x) { return x }
        print(f(1) > 0 && f(2) > 0)
        print(1 < 0 || 2 < 0)
    """, "true\nfalse\n"),
}


@pytest.mark.parametrize("name", PROGRAMS)
def test_interpreter(name):
    src, want = PROGRAMS[name]
    out, code = interpret(src)
    assert code == 0
    if want is not None:
        assert out == want


def test_kleene_tables_values():
    out, _ = interpret(PROGRAMS["kleene_tables"][0])
    lines = out.splitlines()
    assert len(lines) == 9 and all(line.endswith("true true") for line in lines)
    assert lines[1] == "false unknown false unknown true true"
    assert lines[4] == "unknown unknown unknown unknown true true"


@pytest.mark.parametrize("name", PROGRAMS)
def test_compiles(name):
    assert compile_source(PROGRAMS[name][0])


@pytest.mark.parametrize("src, message", [
    ("print(1 && 2)", "'&&' is not defined on int"),
    ("print(false || '+')", "'||' is not defined on trit"),
    ("let v = tvec(['+', '-'])\nprint(v && v)", "'&&' is not defined on tvec"),
    ("print(Some(true) < Some(false))", "'<'"),
    ("print(Some(1) <=> Some(2))", "'<=>'"),
    ("print((1, 2) < (1, 3))", "'<'"),
])
def test_errors(src, message):
    with pytest.raises(TernError, match=message):
        Interpreter(out=lambda _: None).run(src)
    with pytest.raises(TernError, match=message):
        compile_source(src)


def test_runtime_error_in_right_side_only_when_evaluated():
    src = "let l = [1]\nlet i = 1\nprint(i < len(l) & l[i] > 0)\n"
    with pytest.raises(TernError, match="out of range"):
        Interpreter(out=lambda _: None).run(src)
    assert interpret(src.replace(" & ", " && ")) == ("false\n", 0)


@pytest.mark.skipif(not target.RUNS_COMPILED,
                    reason="needs clang and an ARM64 target (macOS, or Linux natively or under qemu)")
@pytest.mark.parametrize("name", PROGRAMS)
def test_compiled_matches_interpreter(name, tmp_path):
    src = PROGRAMS[name][0]
    exe = tmp_path / "prog"
    build(src, exe)
    r = subprocess.run(["perl", "-e", "alarm 20; exec @ARGV", str(exe)], capture_output=True, text=True, timeout=30)
    assert (r.stdout, r.returncode) == interpret(src)
