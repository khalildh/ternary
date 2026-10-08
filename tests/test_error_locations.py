"""Compiled runtime errors carry the interpreter's source position.

For each failing program the compiled binary's stderr must be `error: ` + the interpreter's
TernError text ("line:col: message", or "file:line:col: message" in an imported module), with
the same stdout and exit status; and `python -m tern.compiler f.tern --run` must print the same
rendered diagnostic (source line, caret, hint) as `python -m tern f.tern`.
"""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tern.compiler import build
from tern.interp import Interpreter
from tern.runtime import TernError

pytestmark = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)

ROOT = Path(__file__).resolve().parent.parent


def interpret(main):
    out = []
    try:
        Interpreter(out=out.append).run_file(str(main))
        return "".join(line + "\n" for line in out), None
    except TernError as e:
        return "".join(line + "\n" for line in out), str(e)


def native(main, **env):
    exe = main.with_suffix("")
    build(main.read_text(), exe, str(main))
    r = subprocess.run([str(exe.resolve())], capture_output=True, text=True, timeout=60, env={**os.environ, **env})
    return r.stdout, r.returncode, r.stderr


def same_error(src, tmp_path, files=None, **env):
    """Compiled stdout / exit status / error text == the interpreter's; returns the error text."""
    for name, text in (files or {}).items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    main = tmp_path / "main.tern"
    main.write_text(src)
    old = os.getcwd()
    os.chdir(tmp_path)  # module paths in messages are relative to the working directory
    try:
        want, err = interpret(Path("main.tern"))
        out, code, stderr = native(Path("main.tern"), **env)
    finally:
        os.chdir(old)
    assert err is not None, "the program must fail"
    assert (out, code, stderr) == (want, 1, f"error: {err}\n")
    return err


CASES = {
    "list index": "let xs = [1, 2, 3]\nprint(xs[1])\nprint(xs[3])\n",
    "index in a function": "fn f(xs, i) {\n    return xs[i] + 1\n}\nprint(f([1], 0))\nprint(f([1], 5))\n",
    "set index": "let xs = [1, 2]\nxs[0] = 5\nxs[2] = 7\n",
    "ints index": "let v = ints_zeros(3)\nprint(v[-1])\n",
    "floats set": "let v = floats_zeros(2)\nv[2] = 1.5\n",
    "str index": 'let s = "abc"\nprint(s[3])\n',
    "tvec get": "let v = tvec(['+', '0'])\nprint(tvec_get(v, 2))\n",
    "int division by zero": "let z = 0\nprint(1 + 7 / z)\n",
    "int modulo by zero": "fn m(a, b) {\n    return a % b\n}\nprint(m(7, 0))\n",
    "constant division by zero": "print(7 / 0)\n",
    "negative shift": "let k = -2\nprint(5 << k)\n",
    "float to int": "let x = 0.0\nprint(int(1.0 / x))\n",
    "unknown if": "let u = unknown\nif u {\n    print(1)\n}\n",
    "unknown while": "let n = 0\nwhile n < 3 & unknown {\n    n = 1\n}\n",
    "unknown in a function": "fn f(c) {\n    if c {\n        return 1\n    }\n    return 0\n}\nprint(f(true))\nprint(f(unknown))\n",
    "parse_int": 'print(parse_int("12"))\nprint(parse_int("1x2"))\n',
    "read_file": 'let s = read_file("/nonexistent/tern-file")\n',
    "split": 'print(len(split("a,b", ",")))\nlet p = split("abc", "")\n',
    "format": 'print(format("{} {}", 1))\n',
    "chr": "print(chr(0))\n",
    "rand_int": "print(rand_int(5, 1))\n",
    "rational zero": "print(rational(1, 0))\n",
    "tfloat parse": 'print(tfloat("abc"))\n',
    "decimal division": 'let z = decimal("0")\nprint(decimal("1") / z)\n',
    "tvec lengths": "let a = tvec(['+'])\nlet b = tvec(['+', '-'])\nprint(a & b)\n",
    "ints_zeros": "let n = -1\nlet v = ints_zeros(n)\n",
    "nested function": "fn outer(n) {\n    fn inner(k) {\n        return 10 / k\n    }\n    return inner(n)\n}\nprint(outer(2))\nprint(outer(0))\n",
    "closure value": "fn mk(d) {\n    fn g(x) {\n        return x / d\n    }\n    return g\n}\nlet h = mk(0)\nprint(h(4))\n",
    "error in print arguments": "let xs = [1]\nprint(1, xs[1])\n",
    "error in a match arm": "let z = 0\nlet t = '+'\nlet r = match t {\n    '+' => 1 / z,\n    _ => 0,\n}\n",
    "deep recursion site": "fn d(n) {\n    if n == 0 {\n        return [1][n + 1]\n    }\n    return d(n - 1)\n}\nprint(d(50))\n",
    "missing return": 'fn f(b) {\n    if b {\n        return "yes"\n    }\n}\nprint(f(true))\nprint(f(false))\n',
    "missing return in a closure": "fn mk() {\n    fn g(n) {\n        if n > 0 {\n            return n\n        }\n    }\n    return g\n}\nlet h = mk()\nprint(h(2))\nprint(h(-2))\n",
    "matvec shape": 'let w = ints_trits(ints_zeros(4), 2)\nprint(len(matvec(w, ints_zeros(3))))\n',
}


@pytest.mark.parametrize("name", list(CASES))
def test_positions(name, tmp_path):
    err = same_error(CASES[name], tmp_path)
    assert err[0].isdigit(), err  # positioned


def test_module_error_names_the_file(tmp_path):
    err = same_error("import lib.util\nprint(util.half(4))\nprint(util.half(0))\n", tmp_path,
                     {"lib/util.tern": "fn half(n) {\n    return 8 / n\n}\n"})
    assert err.startswith("lib/util.tern:2:14: "), err


def test_parallel_loop_error(tmp_path):
    src = "let xs = ints_zeros(100)\nparallel for i in 0..100 {\n    xs[i] = 1000 / (i - 1)\n}\n"
    for mode in ("seq", ""):  # sequential and on GCD worker threads
        assert same_error(src, tmp_path, TERN_PARALLEL=mode).startswith("3:")


def test_parallel_alias_error(tmp_path):
    src = "let a = ints_zeros(4)\nlet b = a\nparallel for i in 0..4 {\n    a[i] = b[i] + 1\n}\n"
    assert same_error(src, tmp_path).startswith("3:1: parallel for")


def test_gpu_loop_error(tmp_path):
    src = "let xs = [0, 0, 0]\ngpu parallel for i in 0..4 {\n    xs[i] = 1\n}\n"
    for mode in ("cpu", ""):  # CPU fallback; on the GPU the failing iteration is re-run on the CPU
        assert same_error(src, tmp_path, TERN_PARALLEL=mode).startswith("3:")


def test_int_literal_out_of_range():
    from tern.compiler import compile_source
    for src in ("print(6078832729528464401)\n", "print(0t" + "+" * 41 + ")\n"):
        with pytest.raises(TernError, match="integer literal .* is out of range"):
            Interpreter(out=lambda _: None).run(src)
        with pytest.raises(TernError, match="1:7: integer literal"):
            compile_source(src)
    out = []
    Interpreter(out=out.append).run("print(-6078832729528464400, 0t" + "+" * 40 + ")\n")
    assert out == ["-6078832729528464400 6078832729528464400"]


def test_task_error(tmp_path):
    src = ("fn work(n) {\n    let xs = [1, 2]\n    return xs[n]\n}\n"
           "let t = spawn work(5)\nprint(join(t))\n")
    assert same_error(src, tmp_path).startswith("3:14: ")


def test_closed_channel(tmp_path):
    src = "let c = chan()\nclose(c)\nsend(c, 1)\n"
    assert same_error(src, tmp_path).startswith("3:")


def cli(*args, cwd):
    return subprocess.run([sys.executable, "-m", *args], capture_output=True, text=True, timeout=120, cwd=cwd,
                          env={**os.environ, "PYTHONPATH": str(ROOT)})


@pytest.mark.parametrize("src, files", [
    ("let xs = [1, 2]\nfn f(i) {\n    return xs[i]\n}\nprint(f(0))\nprint(f(9))\n", {}),
    ("let u = unknown\nif u {\n    print(1)\n}\n", {}),
    ("import util\nprint(util.half(0))\n", {"util.tern": "fn half(n) {\n    return 8 / n\n}\n"}),
])
def test_cli_rendering_matches(src, files, tmp_path):
    """`python -m tern.compiler f --run` prints the interpreter CLI's diagnostic (caret, hint)."""
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    (tmp_path / "f.tern").write_text(src)
    i = cli("tern", "f.tern", cwd=tmp_path)
    c = cli("tern.compiler", "f.tern", "--run", cwd=tmp_path)
    assert i.returncode == c.returncode == 1
    assert (c.stdout, c.stderr) == (i.stdout, i.stderr)
    assert "^" in c.stderr


def test_ffi_range_error(tmp_path):
    src = "extern fn abs(x: int32) -> int32\nprint(abs(-3))\nprint(abs(INT_MAX))\n"
    assert same_error(src, tmp_path).startswith("3:")


@pytest.mark.skipif(not shutil.which("dwarfdump") or not shutil.which("dsymutil"), reason="needs dwarfdump")
def test_debug_line_table(tmp_path):
    """-g: a .dSYM whose line table maps code to tern lines (what lldb uses; docs/debugging.md)."""
    main = tmp_path / "d.tern"
    main.write_text("fn sq(n) {\n    let r = n * n\n    return r\n}\nprint(sq(3))\n")
    exe = tmp_path / "d"
    build(main.read_text(), exe, str(main), debug=True)
    assert subprocess.run([str(exe)], capture_output=True, text=True, timeout=60).stdout == "9\n"
    dump = subprocess.run(["dwarfdump", "--debug-line", str(exe) + ".dSYM"], capture_output=True, text=True).stdout
    rows = {tuple(int(x) for x in line.split()[1:3]) for line in dump.splitlines() if line.startswith("0x")}
    assert {(1, 1), (2, 5), (3, 5), (5, 6)} <= rows, dump
    info = subprocess.run(["dwarfdump", "--debug-info", str(exe) + ".dSYM"], capture_output=True, text=True).stdout
    assert '"f_sq_0"' in info and '"d.tern"' in info
