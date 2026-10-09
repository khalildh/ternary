"""The standard library written in tern (tern/std): the tern code run purely by the interpreter
agrees with the interpreter's Python fast paths and with compiled code; std code is isolated from
user definitions; primitives are not reachable from programs."""

import os
import platform
import shutil
import subprocess

import pytest

from tern import std as STD
from tern.compiler import build, compile_source
from tern.interp import Interpreter
from tern.runtime import TernError

native_only = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)


def interpret(src, fast=True):
    out = []
    old = Interpreter.STD_FAST
    Interpreter.STD_FAST = fast
    try:
        Interpreter(out=out.append).run(src)
    finally:
        Interpreter.STD_FAST = old
    return "".join(line + "\n" for line in out)


PROGRAM = """
let m = map_new()
for i in 0..300 { map_set(m, i * 37 % 101, str(i)) }
for i in 0..300 {
    if i % 3 == 0 { map_remove(m, i * 37 % 101) }
}
let s = set_of([(1, "a"), (2, "b"), (1, "a")])
set_add(s, (3, "héllo"))
print(len(m), map_keys(m)[0], map_values(m)[len(m) - 1], map_get(m, 5), map_get_or(m, 1000, "?"), len(s), set_has(s, (3, "héllo")))
let text = "héllo, wörld, , x,"
let parts = split(text, ", ")
print(len(parts), parts[0], parts[3], join(parts, "|"), replace(text, "l", "L"), find(text, "wö"), find(text, "zz"))
print(trim("  \\t a b \\n"), starts_with(text, "hé"), ends_with(text, "x,"), contains(text, "ö"), try_find(text, "x"))
print(split("aaa", "a")[0] == "", len(split("aaa", "a")), find("abcabc", "c"), replace("abab", "ab", ""))
"""


def test_tern_code_matches_fast_paths():
    assert set(STD.interp_fast()) <= {f"std.{m}.{n}" for m in STD.module_names() for n in ("_find", "_put", "_find_from")}
    want = interpret(PROGRAM)
    assert interpret(PROGRAM, fast=False) == want
    assert want.splitlines()[1].startswith("4 héllo x, héllo|wörld||x,")


STATE = """
let m = map_new()
for i in 0..400 { map_set(m, i * 37 % 211, i) }
for i in 0..400 {
    if i % 3 == 0 { map_remove(m, i * 37 % 211) }
}
for i in 0..100 { map_set(m, i * 5 % 300, -i) }
let s = set_new()
for i in 0..300 { set_add(s, ("k", i % 70)) }
for i in 0..30 { set_remove(s, ("k", i)) }
for i in 0..50 { set_add(s, ("k", i)) }
"""


def test_map_state_matches_fast_paths():
    """The Python _find / _put leave the map record (entries, index words, meta) exactly as the tern code."""
    def state(fast):
        old = Interpreter.STD_FAST
        Interpreter.STD_FAST = fast
        try:
            it = Interpreter(out=lambda line: None)
            it.run(STATE)
        finally:
            Interpreter.STD_FAST = old
        return {name: {f: list(v) for f, v in it.globals.vars[name].rec.fields.items()} for name in ("m", "s")}
    fast = state(True)
    assert state(False) == fast
    assert fast["m"]["meta"][0] == len([h for h in fast["m"]["hashes"] if h >= 0]) > 0


@native_only
def test_compiled_matches(tmp_path):
    exe = tmp_path / "prog"
    build(PROGRAM, exe)
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(exe)], capture_output=True, text=True, timeout=90,
                       env=dict(os.environ, TERN_GC_STRESS="0"))
    assert (r.stdout, r.returncode) == (interpret(PROGRAM), 0)


SHADOW = """
fn len(x) { return 42 }
fn push(l, x) { return 0 }
fn find(s, t) { return -7 }
let m = map_of([("a", 1), ("b", 2)])
map_set(m, "c", 3)
print(len(m), map_keys(m)[2], find("abc", "c"), contains("abc", "c"), split("a,b", ",")[1])
"""


def test_user_definitions_dont_reach_std_code(tmp_path):
    assert interpret(SHADOW) == "42 c -7 true b\n"
    if native_only.args[0]:
        return
    exe = tmp_path / "prog"
    build(SHADOW, exe)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=90)
    assert r.stdout == "42 c -7 true b\n"


@pytest.mark.parametrize("src", ["print(prim.hash(1))", "let x = prim.byte(\"a\", 5)"])
def test_prims_are_private(src):
    with pytest.raises(TernError, match="undefined name 'prim'"):
        Interpreter(out=lambda s: None).run(src)
    with pytest.raises(TernError):
        compile_source(src)


def test_only_used_std_functions_are_compiled():
    asm = compile_source('print(starts_with("ab", "a"))')
    assert "_f_std.strings.starts_with" in asm and "_f_std.strings.split" not in asm and "std.map" not in asm


ERR = 'print(1)\nprint(len(split("abc", "")))'


def test_errors_are_reported_at_the_call(tmp_path):
    with pytest.raises(TernError, match=r"^2:16: split\(\) separator is empty$"):
        Interpreter(out=lambda s: None).run(ERR)
    if native_only.args[0]:
        return
    exe = tmp_path / "prog"
    build(ERR, exe)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=90)
    assert r.returncode == 1 and "2:16: split() separator is empty" in r.stderr
