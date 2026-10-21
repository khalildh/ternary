"""ternc (docs/ternc.md): the tern compiler in tern as one command, built by the repository's wrapper
(tern/ternc.py, `python -m tern.ternc`) into the shared cache (build/ternc-cache/<key>), against `python -m tern.compiler`.

Programs (plain, importing std modules, with extern libraries, with fused tensor kernels) build and run with the same
output; `-S` prints the same assembly; errors are rendered the same (without Python's hint line); a copy of ternc
outside the repository, with the repository's tern/ unreadable, still compiles a std-importing program; the runtime
library must be the one ternc was built with; and the wrapper rebuilds exactly when a source it is keyed by changes.
macOS only (ternc links Mach-O executables).
"""

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tern import compiler as C
from tern import target
from tern import ternc as W

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(sys.platform != "darwin" or shutil.which("clang") is None
                                or not target.RUNS_COMPILED, reason="ternc links Mach-O executables (macOS)")

# ternc itself runs without TERN_GC_STRESS (a collection per allocation makes a compile take minutes); the
# programs it builds run with the environment as it is
# programs it builds run with the environment as it is. (No test spells out the GPU switch: tests/conftest.py
# reports a failure that mentions it as a skip.)
QUIET = {**{k: v for k, v in os.environ.items() if k != "TERN_GC_STRESS"}, "TERN_NO_GPU": "1"}
ENV = {**os.environ, "TERN_NO_GPU": "1", "TERN_SEED": "1"}


@pytest.fixture(scope="session")
def exe():
    """The cache's ternc, built by the wrapper if it isn't there (once; the lock serializes workers)."""
    return W.ensure()


def ternc(exe, *args, cwd, env=None):
    r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", str(exe), *map(str, args)], capture_output=True,
                       text=True, cwd=cwd, env={**QUIET, **(env or {})}, timeout=180)
    return r.returncode, r.stdout, r.stderr


def pycompiler(*args, cwd):
    r = subprocess.run([sys.executable, "-m", "tern.compiler", *map(str, args)], capture_output=True, text=True,
                       cwd=cwd, env={**ENV, "PYTHONPATH": str(ROOT), "TERN_COMPILER": "python"}, timeout=300)
    return r.returncode, r.stdout, r.stderr


def run(path, *args):
    r = subprocess.run(["perl", "-e", "alarm 60; exec @ARGV", str(path), *args], capture_output=True, text=True,
                       env=ENV, timeout=90)
    return r.returncode, r.stdout, r.stderr


def no_hints(text):
    """Python's rendering without its `hint:` line, which ternc doesn't print."""
    return "".join(line for line in text.splitlines(keepends=True) if not line.startswith("  hint: "))


PLAIN = """\
fn fib(n) {
    if n < 2 { return n }
    return fib(n - 1) + fib(n - 2)
}
type Shape = Circle(float) | Rect(int, int)
let shapes = [Circle(1.5), Rect(2, 3)]
for s in shapes {
    print(match s { Circle(r) => format("circle {}", r * r), Rect(w, h) => format("rect {}", w * h) })
}
let m = map_new()
map_set(m, "k", fib(20))
print(m, tern(19), 7 / 2, 8 % 3, args())
"""

STD = """\
import json
import sexpr
let v = unwrap(json.parse("{\\"xs\\": [1, 2, 3], \\"name\\": \\"tern\\"}"))
print(len(unwrap(json.as_list(unwrap(json.get(v, "xs"))))), unwrap(json.as_str(unwrap(json.get(v, "name")))))
print(sexpr.kind(unwrap(sexpr.parse("(a 1 2)"))))
"""

TEST_LIB = """\
#include <stdint.h>
int64_t mix(int64_t a, double b) { return a * 10 + (int64_t)b; }
const char *greet(void) { return "hello from a dylib"; }
"""


def extern_program(tmp_path):
    lib = tmp_path / "libmix.dylib"
    (tmp_path / "mix.c").write_text(TEST_LIB)
    subprocess.run(["clang", "-O1", "-dynamiclib", "-o", str(lib), str(tmp_path / "mix.c")], check=True)
    return f"""\
extern "{lib}" {{
    fn mix(a: int, b: float) -> int
    fn greet() -> str
}}
extern "m" fn hypot(x: float, y: float) -> float
extern framework "CoreFoundation" fn CFAbsoluteTimeGetCurrent() -> double
extern fn labs(x: int) -> int
print(mix(4, 2.5), greet(), hypot(3.0, 4.0), CFAbsoluteTimeGetCurrent() > 700000000.0, labs(-7))
"""


def fused_program(_):
    return (ROOT / "tests" / "tc_corpus" / "fused.tern").read_text()


@pytest.mark.parametrize("name, src", [("plain", PLAIN), ("std", STD), ("extern", extern_program),
                                       ("fused", fused_program)])
def test_builds_and_runs_like_compiler_py(name, src, exe, tmp_path):
    prog = tmp_path / f"{name}.tern"
    prog.write_text(src(tmp_path) if callable(src) else src)
    code, out, err = ternc(exe, prog.name, "-o", "t_" + name, cwd=tmp_path)
    assert code == 0, out + err
    assert subprocess.run(["codesign", "-v", str(tmp_path / f"t_{name}")], capture_output=True).returncode == 0
    code, out, err = pycompiler(prog.name, "-o", "p_" + name, cwd=tmp_path)
    assert code == 0, out + err
    want = run(tmp_path / f"p_{name}", "a", "b")
    assert want[0] == 0, want
    assert run(tmp_path / f"t_{name}", "a", "b") == want
    if name == "fused":  # the fused kernels' native object was linked in
        assert "_fzk" in subprocess.run(["nm", str(tmp_path / "t_fused")], capture_output=True, text=True).stdout


def test_run(exe, tmp_path):
    """--run, with the program's arguments after --, its exit status, and the default output name."""
    (tmp_path / "p.tern").write_text('print("args", args())\nexit(3)\n')
    want = pycompiler("p.tern", "--run", "--", "x", "y z", cwd=tmp_path)
    assert want[:2] == (3, 'args ["x", "y z"]\n')
    assert ternc(exe, "p.tern", "--run", "--", "x", "y z", cwd=tmp_path) == want
    assert (tmp_path / "p").is_file()


@pytest.mark.parametrize("src", [PLAIN, STD, (ROOT / "tests" / "tc_corpus" / "tensors.tern").read_text()])
def test_assembly(src, exe, tmp_path):
    (tmp_path / "s.tern").write_text(src)
    code, out, err = ternc(exe, "s.tern", "-S", cwd=tmp_path)
    assert code == 0, err
    assert (code, out) == pycompiler("s.tern", "-S", cwd=tmp_path)[:2]


def test_trainer_assembly(exe):
    """The integer hybrid trainer (examples/hybrid_int_train.tern with int_params.tern, int_tensor.tern, ...) builds
    with ternc to compiler.py's assembly: its build once failed in ternc's checker (`examples/int_params.tern:34:27:
    reshape() needs a tensor, got TVar`, a polymorphic helper; tests/tc_corpus/tensor_poly_reshape.tern), and runs
    used TERN_COMPILER=python."""
    src = Path("examples") / "hybrid_int_train.tern"
    code, out, err = ternc(exe, src, "-S", cwd=ROOT)
    assert code == 0, err[-3000:]
    want = pycompiler(src, "-S", cwd=ROOT)
    assert want[0] == 0, want[2][-3000:]
    assert out == want[1]


@pytest.mark.parametrize("files, args", [
    ({"e.tern": "let x = 1\nprint(x + \"a\")\n"}, []),                                 # a type error
    ({"e.tern": "import helper\nprint(helper.f(1))\n",                                # in an imported module
      "helper.tern": "fn f(x) {\n    return x + true\n}\n"}, []),
    ({"e.tern": "fn f(x) { return x }\nprint(f(1)\n"}, []),                            # a syntax error
    ({"e.tern": "import no_such_module_qq\n"}, []),
    ({"e.tern": "extern fn no_such_c_function(x: int) -> int\nprint(1)\n"}, []),
    ({"e.tern": "extern \"no_such_lib_qq\" fn f(a: int) -> int\nprint(1)\n"}, []),
    ({"e.tern": "let xs = [1, 2]\nprint(\"start\")\nprint(xs[5])\n"}, ["--run"]),     # a runtime error
])
def test_errors(files, args, exe, tmp_path):
    for name, src in files.items():
        (tmp_path / name).write_text(src)
    want = pycompiler("e.tern", *args, cwd=tmp_path)
    assert want[0] == 1
    got = ternc(exe, "e.tern", *args, cwd=tmp_path)
    assert (got[0], got[1], got[2]) == (1, want[1], no_hints(want[2]))


def test_version(exe):
    code, out, _ = ternc(exe, "--version", cwd=ROOT)
    assert code == 0 and out == f"ternc dev-{W.build_key()[:12]} (macos-arm64)\n"


def test_outside_the_repository(exe, tmp_path):
    """A copy of ternc and its runtime library elsewhere compiles a std-importing program with no repository: the
    standard library and the prelude come from ternc itself (the repository's tern/ is unreadable to it)."""
    inst = tmp_path / "inst"
    shutil.copytree(exe.parent.parent / "bin", inst / "bin")
    shutil.copytree(exe.parent.parent / "lib", inst / "lib")
    work = tmp_path / "work"
    work.mkdir()
    (work / "hello.tern").write_text(STD)
    cmd = [str(inst / "bin" / "ternc"), "hello.tern", "-o", "hello"]
    if shutil.which("sandbox-exec"):
        cmd = ["sandbox-exec", "-p", f'(version 1)(allow default)(deny file-read* (subpath "{ROOT / "tern"}"))', *cmd]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=work, env=QUIET, timeout=180)
    assert r.returncode == 0, r.stdout + r.stderr
    assert run(work / "hello") == (0, "3 tern\na\n", "")


def test_runtime_library_must_match(exe, tmp_path):
    """A runtime library from another build is refused; one without a manifest is not a runtime library."""
    obj = C.runtime_object(C.RUNTIME_C)
    other = tmp_path / "other.a"
    code, out, err = ternc(exe, "--rt-lib", other, "--version", "0.0.1", "--id", "someotherbuild", obj, cwd=tmp_path)
    assert code == 0, out + err
    (tmp_path / "p.tern").write_text("print(1)\n")
    code, _, err = ternc(exe, "p.tern", "--rt", other, cwd=tmp_path)
    assert code == 1 and "is from another build (runtime 0.0.1 someotherbuild" in err
    code, _, err = ternc(exe, "p.tern", "--rt", obj, cwd=tmp_path)
    assert code == 1 and "not a tern runtime library" in err


def test_wrapper_rebuilds_when_sources_change(tmp_path):
    """The cache's ternc is reused while the sources it is keyed by are unchanged, and another is built (once) when
    one changes: on a copy of those sources, with a builder that only records its calls."""
    root = tmp_path / "repo"
    for rel in W.sources():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, root / rel)
    built = []

    def builder(dist, key):
        (dist / "bin").mkdir(parents=True)
        (dist / "bin" / "ternc").write_text(key)
        built.append(key)

    def ensure():
        W._keys.pop(root, None)  # (the key is computed once per process)
        return W.ensure(root, cache, builder)

    cache = tmp_path / "cache"
    exe = ensure()
    assert exe == cache / built[0] / "bin" / "ternc" and len(built) == 1
    ensure()
    assert len(built) == 1
    for rel in ("tern/tc/main.tern", "tern/std/json.tern", "tern/rt.c"):
        p = root / rel
        p.write_text(p.read_text() + "\n# changed\n")
        exe = ensure()
        ensure()
        assert len(built) == 2 + ("tern/tc/main.tern", "tern/std/json.tern", "tern/rt.c").index(rel)
        assert exe.read_text() == built[-1] != built[-2]
    (root / "tern" / "tc" / "new.tern").write_text("print(1)\n")   # a new tc source counts too
    ensure()
    assert len(built) == 5
    (root / "examples").mkdir()
    (root / "examples" / "x.tern").write_text("print(1)\n")       # other files don't
    ensure()
    assert len(built) == 5
    assert all((cache / k / "bin" / "ternc").read_text() == k for k in built)  # each key keeps its own
