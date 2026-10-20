"""The pre-merge check's machinery: which runs count as compiled code for the GC-stress pass
(tests/conftest.py), and the compiler's cache of linked executables (tern/compiler.py)."""

import platform
import shutil
import subprocess
import sys

import conftest
import pytest

from tern import compiler as C

needs_clang = pytest.mark.skipif(platform.machine() != "arm64" or not shutil.which("clang"),
                                 reason="needs clang on arm64")


def compiled(argv, cwd=None, env=None):
    return conftest._runs_compiled(argv, cwd, env, None)


@needs_clang
def test_classifies_runs(tmp_path):
    exe = tmp_path / "prog"
    C.build("print(1)", exe)
    assert compiled([str(exe)]) and compiled(["./prog"], cwd=tmp_path)  # links the runtime (rt_gc.c)
    shutil.copy(exe, tmp_path / "file")
    assert compiled([str(tmp_path / "file")])  # named like a system tool, but not one
    assert compiled(["perl", "-e", "alarm 5; exec @ARGV", str(exe)])  # launchers count
    assert compiled(["sh", "-c", str(exe)])
    c = tmp_path / "plain.c"
    c.write_text("int main(void) { return 0; }\n")
    subprocess.run(["clang", "-o", str(tmp_path / "plain"), str(c)], check=True)
    assert not compiled([str(tmp_path / "plain")])  # no tern runtime: TERN_GC_STRESS can't matter
    assert not compiled(["clang", "-c", "x.c"]) and not compiled(["git", "status"])
    assert not compiled([sys.executable, "-m", "tern", "prog.tern"])  # the interpreter
    assert not compiled([sys.executable, "-m", "tern", "test", "t"])
    assert compiled([sys.executable, "-m", "tern", "test", "--compiled", "t"])
    assert compiled([sys.executable, "-m", "tern.compiler", "prog.tern", "--run"])
    assert compiled([sys.executable, "-c", "pass"])  # unknown Python: conservatively compiled
    assert compiled([str(tmp_path / "missing")])
    assert not compiled(["/x/bin/ternc", "prog.tern", "-o", "p"]) and compiled(["/x/bin/ternc", "prog.tern", "--run"])


@needs_clang
def test_binary_cache(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.setattr(C, "BINARY_CACHE", cache)
    monkeypatch.delenv("TERN_NO_BINARY_CACHE", raising=False)

    def build_run(src, name):
        C.python_build(src, tmp_path / name)  # (compiler.py's cache: ternc links in-process and has none)
        out = subprocess.run([str(tmp_path / name)], capture_output=True, text=True, timeout=30).stdout
        return out, sorted(p.name for p in cache.iterdir() if not p.name.startswith("."))

    out, first = build_run("print(1 + len(args()))", "a")
    assert out == "1\n" and len(first) == 1
    assert build_run("print(1 + len(args()))", "b") == ("1\n", first)  # a hit
    out, entries = build_run("print(2 + len(args()))", "c")  # other assembly: another entry
    assert out == "2\n" and len(entries) == 2

    asm = C.compile_source("print(1)")
    objs = [str(C.runtime_object(r)) for r in C.RUNTIMES]
    key = C.binary_cache_path(asm, objs, [])
    assert C.binary_cache_path(asm + "\n", objs, []) != key  # any codegen change
    assert C.binary_cache_path(asm, objs[:-1] + ["rt_x-0123456789abcdef.o"], []) != key  # a runtime change
    assert C.binary_cache_path(asm, objs, ["-lz"]) != key
    monkeypatch.setenv("TERN_NO_BINARY_CACHE", "1")
    assert C.binary_cache_path(asm, objs, []) is None
