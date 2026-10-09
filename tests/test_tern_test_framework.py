"""tern.test: fn test_*() discovery, assert / assert_eq / assert_ne / fail, isolation of failing
tests, reports with positions, exit status; the interpreter and the compiled runs must report
the same thing."""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ENV = {**os.environ, "PYTHONPATH": str(ROOT)}

compiled_ok = platform.machine() == "arm64" and platform.system() == "Darwin" and shutil.which("clang")
MODES = [[], pytest.param(["--compiled"], marks=pytest.mark.skipif(not compiled_ok, reason="needs clang on Apple Silicon"))]


def run(*args, cwd):
    r = subprocess.run([sys.executable, "-m", "tern.test", *map(str, args)], capture_output=True, text=True,
                       cwd=cwd, timeout=300, env=ENV)
    return r.returncode, r.stdout, r.stderr


DEMO = """\
let counter = [0]
print("top level")
fn bump() {
    counter[0] = counter[0] + 1
    return counter[0]
}
fn test_passes() {
    assert(1 < 2, "math")
    assert_list_eq(sorted([3, 1, 2]), sorted([2, 3, 1]))
}
fn test_eq_fails() {
    print("before the failure")
    assert_eq(bump(), 5)
    print("never printed")
}
fn test_state_is_fresh() { assert_eq(bump(), 1) }
fn test_unknown() { assert(unknown, "is it?") }
fn test_records() {
    assert_eq(Some((1, "a")), Some((1, "b")))
}
fn test_ne() { assert_ne(2 + 2, 4) }
fn test_panic() { panic("gave up") }
fn test_last_passes() { assert_eq(max_of([1, 9, 3]), Some(9)) }
fn test_lists() { assert_list_eq(range(3), [0, 1, 3]) }
fn helper_not_a_test() { panic("not run") }
"""

DEMO_REPORT = """\
demo_test.tern ({mode})
  PASS test_passes
  FAIL test_eq_fails
    demo_test.tern:13:14: assert_eq failed: 1 != 5
    | before the failure
  PASS test_state_is_fresh
  FAIL test_unknown
    demo_test.tern:17:27: assertion failed (the condition is unknown): is it?
  FAIL test_records
    demo_test.tern:19:14: assert_eq failed: Some((1, "a")) != Some((1, "b"))
  FAIL test_ne
    demo_test.tern:21:25: assert_ne failed: both are 4
  FAIL test_panic
    demo_test.tern:22:24: gave up
  PASS test_last_passes
  FAIL test_lists
    demo_test.tern:24:33: assert_list_eq failed: [0, 1, 2] != [0, 1, 3]
== 3 passed, 6 failed in 1 file ({mode}) ==
"""


@pytest.mark.parametrize("mode", MODES)
def test_report(tmp_path, mode):
    (tmp_path / "demo_test.tern").write_text(DEMO)
    code, out, err = run(*mode, "demo_test.tern", cwd=tmp_path)
    name = "compiled" if mode else "interpreter"
    want = DEMO_REPORT.format(mode=name)
    assert (code, out) == (1, want), err


@pytest.mark.parametrize("mode", MODES)
def test_directory_filter_and_status(tmp_path, mode):
    (tmp_path / "suite" / "deep").mkdir(parents=True)
    (tmp_path / "suite" / "test_a.tern").write_text("fn test_one() { assert(true, \"x\") }\nfn test_two() { }\n")
    (tmp_path / "suite" / "deep" / "b_test.tern").write_text("fn test_three() { assert_list_eq(range(3), [0, 1, 2]) }\n")
    (tmp_path / "suite" / "helper.tern").write_text("fn test_never() { panic(\"not a test file\") }\n")
    code, out, err = run(*mode, "suite", cwd=tmp_path)
    assert code == 0, out + err
    assert "PASS test_one" in out and "PASS test_three" in out and "test_never" not in out
    assert out.endswith(f"== 3 passed, 0 failed in 2 files ({'compiled' if mode else 'interpreter'}) ==\n")
    code, out, err = run(*mode, "-k", "two", "suite", cwd=tmp_path)
    assert code == 0 and "PASS test_two" in out and "test_one" not in out, out + err
    # the helper file, given explicitly, is run
    code, out, err = run(*mode, "suite/helper.tern", cwd=tmp_path)
    assert code == 1 and "FAIL test_never" in out


@pytest.mark.parametrize("mode", MODES)
def test_errors_outside_tests(tmp_path, mode):
    (tmp_path / "test_top.tern").write_text("let l = [1]\nprint(l[5])\nfn test_x() { }\n")
    (tmp_path / "test_args.tern").write_text("fn test_x(a) { }\n")
    (tmp_path / "test_type.tern").write_text("fn test_x() { assert(1, \"int\") }\n")
    code, out, _ = run(*mode, "test_top.tern", cwd=tmp_path)
    assert code == 1 and "ERROR before the tests ran:" in out and "index 5 out of range for length 1" in out
    code, out, _ = run(*mode, "test_args.tern", cwd=tmp_path)
    assert code == 1 and "test_args.tern: ERROR test_args.tern:1:1: test function test_x must take no arguments" in out
    code, out, _ = run(*mode, "test_type.tern", cwd=tmp_path)
    assert code == 1 and ("FAIL test_x" in out or "ERROR" in out)
    (tmp_path / "empty").mkdir()
    code, out, err = run(*mode, "empty", cwd=tmp_path)
    assert code == 1 and "no tests found" in err


def test_tern_cli_test_subcommand(tmp_path):
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "test_cli.tern").write_text("fn test_ok() { assert_eq(sum([1, 2]), 3) }\n")
    r = subprocess.run([sys.executable, "-m", "tern", "test", "t"], capture_output=True, text=True, cwd=tmp_path, env=ENV,
                       timeout=120)
    assert r.returncode == 0 and "PASS test_ok" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("mode", MODES)
def test_exit_inside_a_test(tmp_path, mode):
    (tmp_path / "test_exit.tern").write_text("fn test_a() { exit(3) }\nfn test_b() { }\n")
    code, out, _ = run(*mode, "test_exit.tern", cwd=tmp_path)
    assert code == 1 and "FAIL test_a\n    exit(3) called\n  PASS test_b" in out


def test_assert_in_plain_programs(tmp_path):
    """assert works outside tern.test: a positioned runtime error; a program's own assert wins."""
    from tern.interp import Interpreter
    from tern.runtime import TernError
    with pytest.raises(TernError, match=r"^2:7: assertion failed: x is positive$"):
        Interpreter(out=lambda s: None).run("let x = -1\nassert(x > 0, \"x is positive\")\n")
    out = []
    Interpreter(out=out.append).run("fn assert(c, m) { print(\"mine\", m) }\nassert(false, \"ok\")\n")
    assert out == ["mine ok"]
    if compiled_ok:
        from tern.compiler import build
        exe = tmp_path / "prog"
        build("fn assert(c, m) { print(\"mine\", m) }\nassert(false, \"ok\")\nassert_eq(1, 2)\n", exe)
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        assert (r.returncode, r.stdout, r.stderr) == (1, "mine ok\n", "error: 3:10: assert_eq failed: 1 != 2\n")
