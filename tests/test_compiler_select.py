"""Which compiler compiles (TERN_COMPILER, tern/compiler.py compiler_choice): ternc by default on macOS arm64,
compiler.py elsewhere, with -g, or with TERN_COMPILER=python. `python -m tern.compiler` and compiler.build() give the
same programs, output, assembly and errors either way; and the shared ternc cache (tern/ternc.py) builds each key
once, however many processes ask at the same time, and keeps the other keys' compilers.

ternc is observed through a spy: a cache entry for this checkout's key whose bin/ternc logs its arguments and runs
the real one.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tern import compiler as C
from tern import ternc as W
from tern.runtime import TernError

ROOT = Path(__file__).resolve().parent.parent
macos = pytest.mark.skipif(not C.ternc_runs(), reason="ternc builds arm64 macOS executables")
ENV = {**os.environ, "TERN_NO_GPU": "1", "PYTHONPATH": str(ROOT)}


# ------------------------------------------------------------------ the selector

@pytest.mark.parametrize("value, debug, runs, want", [
    ("", False, True, "ternc"), ("", True, True, "python"), ("python", False, True, "python"),
    ("ternc", False, True, "ternc"), ("ternc", True, True, "python"), ("", False, False, "python"),
    ("python", False, False, "python"),
])
def test_choice(value, debug, runs, want, monkeypatch):
    monkeypatch.setenv("TERN_COMPILER", value)
    monkeypatch.setattr(C, "ternc_runs", lambda: runs)
    assert C.compiler_choice(debug) == want


def test_choice_errors(monkeypatch):
    monkeypatch.setenv("TERN_COMPILER", "gcc")
    with pytest.raises(SystemExit, match="expected one of ternc, python"):
        C.compiler_choice()
    monkeypatch.setenv("TERN_COMPILER", "ternc")
    monkeypatch.setattr(C, "ternc_runs", lambda: False)
    with pytest.raises(SystemExit, match="arm64 macOS executables only"):
        C.compiler_choice()


# ------------------------------------------------------------------ the spy

@pytest.fixture(scope="module")
def spy(tmp_path_factory):
    """(cache, log): a ternc cache whose entry for this checkout logs each call to log and runs the real ternc."""
    real = W.ensure()
    key = W.build_key()
    cache = tmp_path_factory.mktemp("ternc-cache")
    log = cache / "calls.log"
    (cache / key / "bin").mkdir(parents=True)
    (cache / key / "KEY").write_text(key + "\n")
    exe = cache / key / "bin" / "ternc"
    exe.write_text(f'#!/bin/sh\necho "$@" >> "{log}"\nexec "{real}" "$@"\n')
    exe.chmod(0o755)
    return cache, log


def calls(log):
    return log.read_text().splitlines() if log.exists() else []


# ------------------------------------------------------------------ python -m tern.compiler

PROG = """\
fn fib(n) {
    if n < 2 { return n }
    return fib(n - 1) + fib(n - 2)
}
import json
print(fib(20), args(), unwrap(json.as_str(unwrap(json.parse("\\"ok\\"")))))
exit(2)
"""


def cli(*args, compiler, cache, cwd):
    r = subprocess.run([sys.executable, "-m", "tern.compiler", *map(str, args)], capture_output=True, text=True,
                       cwd=cwd, timeout=300, env={**ENV, "TERN_COMPILER": compiler, "TERNC_CACHE": str(cache)})
    return r.returncode, r.stdout, r.stderr


@macos
@pytest.mark.parametrize("files, args", [
    ({"p.tern": PROG}, ["--run", "--", "a", "b c"]),
    ({"p.tern": PROG}, ["-S"]),
    ({"p.tern": PROG}, ["-o", "out"]),
    ({"p.tern": "let x = 1\nprint(x + \"a\")\n"}, []),                                  # a type error (with a hint)
    ({"p.tern": "import helper\nprint(helper.f(1))\n", "helper.tern": "fn f(x) {\n    return x + true\n}\n"}, []),
    ({"p.tern": "extern fn no_such_c_function(x: int) -> int\nprint(1)\n"}, ["--run"]),
    ({"p.tern": "let xs = [1, 2]\nprint(\"start\")\nprint(xs[5])\n"}, ["--run"]),      # a runtime error
])
def test_cli_same_with_either(files, args, spy, tmp_path):
    cache, log = spy
    for name, src in files.items():
        (tmp_path / name).write_text(src)
    got = {}
    for compiler in ("python", "ternc"):  # in the same directory: the assembly names the files' absolute paths
        before = len(calls(log))
        got[compiler] = cli("p.tern", *args, compiler=compiler, cache=cache, cwd=tmp_path)
        used = calls(log)[before:]
        assert bool(used) == (compiler == "ternc"), used
        if "-o" in args:
            got[compiler] += (subprocess.run([str(tmp_path / "out")], capture_output=True, text=True).stdout,)
            (tmp_path / "out").unlink()
    assert got["ternc"] == got["python"]
    if "--run" in args and "--" in args:
        assert got["ternc"][:2] == (2, '6765 ["a", "b c"] ok\n')


@macos
def test_cli_debug_uses_python(spy, tmp_path):
    cache, log = spy
    (tmp_path / "p.tern").write_text("print(1)\n")
    before = len(calls(log))
    assert cli("p.tern", "-g", compiler="ternc", cache=cache, cwd=tmp_path)[0] == 0
    assert calls(log)[before:] == [] and (tmp_path / "p.dSYM").is_dir()


# ------------------------------------------------------------------ compiler.build()

LIB = "#include <stdint.h>\nint64_t triple(int64_t a) { return 3 * a; }\n"


def extern_program(tmp_path):
    (tmp_path / "t.c").write_text(LIB)
    lib = tmp_path / "libtriple.dylib"
    subprocess.run(["clang", "-dynamiclib", "-o", str(lib), str(tmp_path / "t.c")], check=True)
    return f'extern "{lib}" fn triple(a: int) -> int\nextern "m" fn hypot(x: float, y: float) -> float\n' \
           f'print(triple(14), hypot(3.0, 4.0))\n'


PROGRAMS = {
    "std": lambda _: "import json\nimport sexpr\nprint(sexpr.kind(unwrap(sexpr.parse(\"(a 1)\"))), "
                     "len(unwrap(json.as_list(unwrap(json.parse(\"[1, 2]\"))))))\n",
    "extern": extern_program,
    "fused": lambda _: (ROOT / "tests" / "tc_corpus" / "fused.tern").read_text(),
    "demo": lambda _: (ROOT / "examples" / "demo.tern").read_text(),
}


@macos
@pytest.mark.parametrize("name", PROGRAMS)
@pytest.mark.parametrize("with_path", [False, True])
def test_build_same_with_either(name, with_path, spy, tmp_path, monkeypatch):
    cache, log = spy
    monkeypatch.setattr(W, "CACHE", cache)
    src = PROGRAMS[name](tmp_path)
    path = tmp_path / f"{name}.tern" if with_path else None
    if path:
        path.write_text(src)
    monkeypatch.chdir(tmp_path)
    out = {}
    for compiler in ("python", "ternc"):
        monkeypatch.setenv("TERN_COMPILER", compiler)
        before = len(calls(log))
        asm = C.build(src, tmp_path / compiler, path)
        assert bool(calls(log)[before:]) == (compiler == "ternc")
        assert asm == C.compile_source(src, path)  # the assembly build() returns: compiler.py's, byte for byte
        r = subprocess.run([str(tmp_path / compiler), "x"], capture_output=True, text=True, timeout=60,
                           env={**os.environ, "TERN_NO_GPU": "1"})
        out[compiler] = (r.returncode, r.stdout, r.stderr)
    assert out["ternc"] == out["python"] and out["ternc"][0] == 0
    if name == "fused":
        assert "_fzk" in subprocess.run(["nm", str(tmp_path / "ternc")], capture_output=True, text=True).stdout


@macos
def test_build_text_named_by_path(spy, tmp_path, monkeypatch):
    """build(src, out, path) compiles src, not path's text; path names it and locates its imports."""
    cache, _ = spy
    monkeypatch.setattr(W, "CACHE", cache)
    monkeypatch.setenv("TERN_COMPILER", "ternc")
    (tmp_path / "helper.tern").write_text("fn f(x) { return x * 2 }\n")
    (tmp_path / "main.tern").write_text("print(0)\n")
    src = "import helper\nprint(helper.f(21))\n"
    asm = C.build(src, tmp_path / "m", tmp_path / "main.tern")
    assert asm == C.compile_source(src, tmp_path / "main.tern")
    assert subprocess.run([str(tmp_path / "m")], capture_output=True, text=True).stdout == "42\n"


@macos
@pytest.mark.parametrize("src", [
    "let x = 1\nprint(x + \"a\")\n", "import no_such_module_qq\n", "fn f(x) { return x }\nprint(f(1)\n",
    "extern fn no_such_c_function(x: int) -> int\nprint(1)\n",
])
def test_build_errors_same(src, spy, tmp_path, monkeypatch):
    """ternc rejects it; compiler.py then raises its own TernError (the text and position tests check)."""
    cache, log = spy
    monkeypatch.setattr(W, "CACHE", cache)
    errors = {}
    for compiler in ("python", "ternc"):
        monkeypatch.setenv("TERN_COMPILER", compiler)
        with pytest.raises(TernError) as e:
            C.build(src, tmp_path / "e")
        errors[compiler] = (str(e.value), e.value.pos)
    assert errors["ternc"] == errors["python"]


@macos
def test_ternc_failure_is_reported(tmp_path, monkeypatch):
    """A program compiler.py builds but ternc rejects is a ternc bug: an error, not a silent fallback."""
    fake = tmp_path / "ternc"
    fake.write_text("#!/bin/sh\necho 'ternc: broken' >&2\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setattr(C, "ternc_exe", lambda: fake)
    monkeypatch.setenv("TERN_COMPILER", "ternc")
    with pytest.raises(RuntimeError, match="ternc failed on a program that compiler.py compiles"):
        C.build("print(1)\n", tmp_path / "p")


# ------------------------------------------------------------------ the shared cache

ENSURE = """\
import sys, time
from pathlib import Path
from tern import ternc as W
cache, key, log = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])

def builder(dist, key):
    with open(log, "a") as f:
        f.write(key + "\\n")
    time.sleep(1.0)  # (long enough for the others to find the lock taken)
    (dist / "bin").mkdir(parents=True)
    (dist / "bin" / "ternc").write_text(key)

print(W.ensure(cache=cache, builder=builder, key=key))
"""


def ensure_all(cache, key, log, n):
    procs = [subprocess.Popen([sys.executable, "-c", ENSURE, str(cache), key, str(log)], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, env=ENV) for _ in range(n)]
    outs = [p.communicate(timeout=120) for p in procs]
    assert all(p.returncode == 0 for p in procs), [e for _, e in outs]
    return {o.strip() for o, _ in outs}


def test_concurrent_builds_build_once(tmp_path):
    cache, log = tmp_path / "cache", tmp_path / "log"
    assert ensure_all(cache, "k1", log, 4) == {str(cache / "k1" / "bin" / "ternc")}
    assert log.read_text().splitlines() == ["k1"]
    assert (cache / "k1" / "bin" / "ternc").read_text() == "k1"
    assert sorted(p.name for p in cache.iterdir()) == ["k1", "k1.lock"]  # no temporary directories left


def test_key_change_keeps_others(tmp_path):
    cache, log = tmp_path / "cache", tmp_path / "log"
    ensure_all(cache, "k1", log, 1)
    assert ensure_all(cache, "k2", log, 3) == {str(cache / "k2" / "bin" / "ternc")}
    assert log.read_text().splitlines() == ["k1", "k2"]
    assert (cache / "k1" / "bin" / "ternc").read_text() == "k1"  # the other key's compiler is still there
    ensure_all(cache, "k1", log, 2)
    assert log.read_text().splitlines() == ["k1", "k2"]  # ... and used again without a build


def test_prune_unused(tmp_path):
    cache, log = tmp_path / "cache", tmp_path / "log"
    for k in ("old", "recent"):
        ensure_all(cache, k, log, 1)
    stale = time.time() - W.PRUNE_AGE - 60
    os.utime(cache / "old" / "KEY", (stale, stale))
    ensure_all(cache, "new", log, 1)
    assert not (cache / "old").exists() and (cache / "recent").is_dir() and (cache / "new").is_dir()


def test_bootstrap_stage0_is_python():
    """Building ternc runs compiler.py (stage 0), never the ternc being built (which would wait on its own lock)."""
    src = (ROOT / "scripts" / "bootstrap.py").read_text()
    assert "compiler.python_build(main_tern.read_text()" in src
    assert '"TERN_COMPILER": "python"' in (ROOT / "tern" / "ternc.py").read_text()
