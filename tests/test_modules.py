"""Modules and imports (tern/modules.py): multi-file programs, interpreter vs compiler."""

import os
import platform
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tern.compiler import build, compile_source
from tern.interp import Interpreter
from tern.runtime import TernError

ROOT = Path(__file__).resolve().parent.parent
native_ok = pytest.mark.skipif(
    platform.machine() != "arm64" or platform.system() != "Darwin" or not shutil.which("clang"),
    reason="needs clang on Apple Silicon",
)


def write(tmp_path, files):
    for name, src in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(src))
    return tmp_path / "main.tern"


def interpret(main):
    out = []
    try:
        Interpreter(out=out.append).run_file(main)
        return "".join(line + "\n" for line in out), 0
    except TernError:
        return "".join(line + "\n" for line in out), 1


def native(main):
    exe = main.parent / "prog"
    build(main.read_text(), exe, main)
    r = subprocess.run(["perl", "-e", "alarm 20; exec @ARGV", str(exe)], capture_output=True, text=True, timeout=30)
    return r.stdout, r.returncode


def same(tmp_path, files, expected=None):
    main = write(tmp_path, files)
    got = interpret(main)
    if expected is not None:
        assert got == (expected, 0)
    if native_ok.args[0]:  # skip condition true: no native compiler here
        return
    assert native(main) == got


def error(tmp_path, files):
    """The interpreter's and the compiler's error messages for a program that fails to load."""
    main = write(tmp_path, files)
    with pytest.raises(TernError) as ei:
        Interpreter(out=lambda s: None).run_file(main)
    with pytest.raises(TernError) as ec:
        compile_source(main.read_text(), main)
    return str(ei.value), str(ec.value)


GEOMETRY = """
    let scale = 3
    let calls = 0
    fn area(r) {
        calls = calls + 1
        return scale * r * r
    }
    fn _helper() { return 1 }
    fn id(x) { return x }
    fn pair_map(f, xs) {
        let out = []
        let i = 0
        while i < len(xs) {
            push(out, f(xs[i]))
            i = i + 1
        }
        return out
    }
"""


def test_qualified_selective_alias(tmp_path):
    same(tmp_path, {
        "geometry.tern": GEOMETRY,
        "main.tern": """
            import geometry
            import geometry as g
            from geometry import area, scale as k
            print(geometry.area(2), g.area(3), area(1), k)
            print(geometry.calls)
        """,
    }, "12 27 3 3\n3\n")


def test_generic_functions_across_modules(tmp_path):
    same(tmp_path, {
        "geometry.tern": GEOMETRY,
        "main.tern": """
            from geometry import id, pair_map
            print(id(5), id("s"), id('+'), id(true))
            fn neg(x) { return -x }
            fn fn_str(n) { return tern(n) }
            let a = pair_map(neg, [1, 2])
            let b = pair_map(fn_str, [1])
            let c = pair_map(id, ["a", "b"])
            print(a[0], a[1], b[0], c[1], len(c))
        """,
    }, "5 s '+' true\n-1 -2 0t+ b 2\n")


def test_packages_and_init_order(tmp_path):
    # diamond: main -> a -> util.c, main -> b -> util.c; c runs once, first
    same(tmp_path, {
        "util/c.tern": """
            print("c")
            let n = 10
        """,
        "a.tern": """
            import util.c
            print("a", c.n)
            fn get() { return c.n + 1 }
        """,
        "b.tern": """
            from util.c import n
            print("b", n)
        """,
        "main.tern": """
            print("main starts")
            import a
            import b
            import util.c as cc
            print(a.get(), cc.n)
        """,
    }, "c\na 10\nb 10\nmain starts\n11 10\n")


def test_module_state_initialized_once(tmp_path):
    same(tmp_path, {
        "counter.tern": """
            print("counter init")
            let count = 0
            fn bump() {
                count = count + 1
                return count
            }
        """,
        "x.tern": """
            import counter
            let first = counter.bump()
        """,
        "main.tern": """
            import counter
            import x
            from counter import bump
            bump()
            print(x.first, counter.bump(), counter.count)
        """,
    }, "counter init\n1 3 3\n")


def test_namespaces_do_not_leak(tmp_path):
    # the same names in two modules and in main are separate globals, even with different types
    same(tmp_path, {
        "m1.tern": """
            let x = 1
            fn get() { return x }
            fn len(v) { return 99 }
            fn n() { return len([1, 2]) }
        """,
        "m2.tern": """
            let x = "two"
            fn get() { return x }
        """,
        "main.tern": """
            import m1
            import m2
            let x = '+'
            fn get() { return x }
            print(m1.get(), m2.get(), get(), x, len([1, 2]), m1.n())
        """,
    }, "1 two '+' '+' 2 99\n")


def test_locals_shadow_imports(tmp_path):
    same(tmp_path, {
        "geometry.tern": GEOMETRY,
        "main.tern": """
            import geometry
            from geometry import area
            fn f(area) { return area + 1 }
            fn g() {
                let geometry = 5
                return geometry
            }
            fn h() {
                let a = area(1)
                let area = 100
                return a + area
            }
            print(f(1), g(), h(), area(2))
        """,
    }, "2 5 103 12\n")


def test_main_globals_invisible_to_modules(tmp_path):
    msgs = error(tmp_path, {
        "lib.tern": "fn f() {\n    return secret\n}\n",
        "main.tern": "let secret = 1\nimport lib\nprint(lib.f())\n",
    })
    for m in msgs:
        assert m == f"{tmp_path / 'lib.tern'}:2:12: undefined name 'secret'"


def test_import_cycle(tmp_path):
    msgs = error(tmp_path, {
        "a.tern": "import b\nfn f() { return 1 }\n",
        "b.tern": "let x = 1\nimport a\n",
        "main.tern": "import a\n",
    })
    for m in msgs:
        assert m == f"{tmp_path / 'b.tern'}:2:1: import cycle: {tmp_path / 'a.tern'} -> {tmp_path / 'b.tern'} -> {tmp_path / 'a.tern'}"


def test_import_of_main_is_a_cycle(tmp_path):
    msgs = error(tmp_path, {"lib.tern": "import main\n", "main.tern": "import lib\n"})
    for m in msgs:
        assert "import cycle:" in m and m.startswith(str(tmp_path / "lib.tern") + ":1:1:")


def test_missing_module(tmp_path):
    msgs = error(tmp_path, {"lib.tern": "let a = 1\nimport nope.deep\n", "main.tern": "import lib\n"})
    for m in msgs:
        assert m.startswith(f"{tmp_path / 'lib.tern'}:2:1: cannot find module 'nope.deep' (")
    msgs = error(tmp_path, {"main.tern": "\nimport nothere\n"})
    for m in msgs:
        assert m.startswith("2:1: cannot find module 'nothere'")  # main file: line:col, as before


@pytest.mark.parametrize("main, msg", [
    ("from lib import f\nfn f() { return 2 }\n", "2:1: 'f' is already imported in this file; rename one of them"),
    ("import lib\nlet lib = 3\n", "2:1: 'lib' is already imported in this file; rename one of them"),
    ("import lib\nimport other as lib\n", "2:1: 'lib' is already imported in this file"),
    ("from lib import f\nfrom other import f\n", "2:19: 'f' is already imported in this file"),
    ("from lib import g\n", "1:17: module 'lib' has no member 'g'"),
    ("import lib\nprint(lib.g)\n", "2:10: module 'lib' has no member 'g'"),
    ("from lib import _p\n", "1:17: '_p' is private to module 'lib'"),
    ("import lib\nprint(lib._p())\n", "2:10: '_p' is private to module 'lib'"),
    ("import lib\nprint(lib)\n", "2:7: module 'lib' is not a value; use lib.<name>"),
    ("from lib import f\nf = 3\n", "2:1: cannot assign to imported name 'f'; assign it in its module"),
    ("import lib\nlib = 3\n", "2:1: cannot assign to module 'lib'"),
    ("fn g() {\n    import lib\n}\n", "2:5: 'import' is only allowed at the top level of a file"),
])
def test_name_errors(tmp_path, main, msg):
    msgs = error(tmp_path, {
        "lib.tern": "fn f() { return 1 }\nfn _p() { return 0 }\n",
        "other.tern": "fn f() { return 2 }\n",
        "main.tern": main,
    })
    assert msgs == (msg, msg)


def test_same_import_twice_is_fine(tmp_path):
    same(tmp_path, {
        "lib.tern": "fn f() { return 1 }\n",
        "main.tern": "import lib\nimport lib\nfrom lib import f\nfrom lib import (\n    f,\n)\nprint(lib.f() + f())\n",
    }, "2\n")


def test_errors_in_modules_name_the_file(tmp_path):
    files = {
        "lib.tern": "fn add(x) {\n    return x + 1\n}\n",
        "main.tern": "import lib\nprint(lib.add(\"s\"))\n",
    }
    main = write(tmp_path, files)
    with pytest.raises(TernError, match=rf"^{tmp_path / 'lib.tern'}:2:14: '\+' between str and int"):
        Interpreter(out=lambda s: None).run_file(main)
    with pytest.raises(TernError, match="type mismatch: str vs int"):  # (found at the call in main)
        compile_source(main.read_text(), main)
    write(tmp_path, {"lib.tern": "fn bad() {\n    return 1 + \"s\"\n}\nfn add(x) { return x }\n"})
    with pytest.raises(TernError, match=rf"^{tmp_path / 'lib.tern'}:2:14: "):
        compile_source(main.read_text(), main)
    write(tmp_path, {"lib.tern": "let x = 1 +\n"})
    with pytest.raises(TernError, match=rf"^{tmp_path / 'lib.tern'}:1:12: unexpected 'newline'"):
        Interpreter(out=lambda s: None).run_file(main)


def test_runtime_error_exit_code(tmp_path):
    same(tmp_path, {
        "lib.tern": "fn at(xs, i) { return xs[i] }\nprint(\"lib\")\n",
        "main.tern": "import lib\nprint(lib.at([1, 2], 1))\nprint(lib.at([1], 5))\nprint(\"unreached\")\n",
    })


def test_contextual_keywords(tmp_path):
    # import / from / as stay usable as ordinary names
    same(tmp_path, {
        "main.tern": "let import = 1\nlet from = 2\nlet as = 3\nimport = import + from\nprint(import, from, as)\n",
    }, "3 2 3\n")


def test_cli(tmp_path):
    main = write(tmp_path, {
        "lib/util.tern": "fn twice(x) { return x * 2 }\n",
        "main.tern": "import lib.util\nimport extra\nprint(util.twice(extra.k))\n",
        "elsewhere/extra.tern": "let k = 21\n",
    })
    env = {**os.environ, "TERN_PATH": str(tmp_path / "elsewhere")}
    r = subprocess.run([sys.executable, "-m", "tern", str(main)], capture_output=True, text=True,
                       cwd=ROOT, env=env, timeout=60)
    assert (r.stdout, r.returncode) == ("42\n", 0), r.stderr
    if not native_ok.args[0]:
        r = subprocess.run([sys.executable, "-m", "tern.compiler", str(main), "--run"], capture_output=True,
                           text=True, cwd=ROOT, env=env, timeout=120)
        assert (r.stdout, r.returncode) == ("42\n", 0), r.stderr
    # without TERN_PATH: the error names the importing file, relative to the main file as given
    env.pop("TERN_PATH")
    r = subprocess.run([sys.executable, "-m", "tern", "main.tern"], capture_output=True, text=True,
                       cwd=tmp_path, env={**env, "PYTHONPATH": str(ROOT)}, timeout=60)
    assert r.returncode == 1 and r.stderr.startswith("main.tern:2:1: error: cannot find module 'extra'"), r.stderr
    (tmp_path / "lib/util.tern").write_text("fn twice(x) {\n    return x * \"2\"\n}\n")
    (tmp_path / "elsewhere/extra.tern").rename(tmp_path / "extra.tern")
    r = subprocess.run([sys.executable, "-m", "tern", "main.tern"], capture_output=True, text=True,
                       cwd=tmp_path, env={**env, "PYTHONPATH": str(ROOT)}, timeout=60)
    assert r.returncode == 1 and r.stderr.startswith("lib/util.tern:2:14: error: '*' between int and str"), r.stderr


@native_ok
def test_mangled_symbols(tmp_path):
    main = write(tmp_path, {
        "pkg/geo.tern": "let r = 2\nfn area() { return r * r }\nfn id(x) { return x }\n",
        "main.tern": "import pkg.geo\nprint(geo.area(), geo.id(1), geo.id(\"s\"))\n",
    })
    asm = compile_source(main.read_text(), main)
    assert "_f_pkg.geo.area:" in asm
    assert any(line.startswith("_g_pkg.geo.r_") for line in asm.splitlines())
    assert "_f_pkg.geo.id_" in asm  # one instance per type


def test_repl_keeps_modules(tmp_path):
    # one Interpreter (the REPL): a module imported in one chunk is loaded once and stays visible
    write(tmp_path, {"lib.tern": "print(\"lib init\")\nlet n = 1\nfn f() { return n }\n"})
    out = []
    interp = Interpreter(out=out.append)
    interp.run("import lib", tmp_path / "main.tern")
    interp.run("print(lib.f())")
    interp.run("import lib\nfrom lib import n\nprint(n + 1)")
    assert out == ["lib init", "1", "2"]


def test_module_functions_see_later_definitions(tmp_path):
    # a module's functions may use any of its top-level names; recursion and closures work
    same(tmp_path, {
        "lib.tern": """
            fn fact(n) {
                if n <= 1 { return base }
                return n * fact(n - 1)
            }
            let base = 1
            fn adder(k) {
                fn add(x) { return x + k + base }
                return add
            }
        """,
        "main.tern": """
            import lib
            let add2 = lib.adder(2)
            print(lib.fact(5), add2(10))
        """,
    }, "120 13\n")


# ---- interactions with features merged after modules (parallel for, extern, diagnostics)

def test_parallel_for_and_extern_inside_module(tmp_path):
    main = write(tmp_path, {
        "vec.tern": "fn squares(n) {\n    let a = ints_zeros(n)\n    parallel for i in 0..n {\n"
                    "        a[i] = i * i\n    }\n    return a\n}\nextern fn labs(x: int) -> int\n"
                    "fn mag(x) { return labs(x) }\n",
        "main.tern": "import vec\nlet a = vec.squares(5)\nprint(a[4], vec.mag(-7))\n",
    })
    r = subprocess.run([sys.executable, "-m", "tern", str(main)], capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert (r.stdout, r.returncode) == ("16 7\n", 0), r.stderr
    if not native_ok.args[0]:
        r = subprocess.run([sys.executable, "-m", "tern.compiler", str(main), "--run"], capture_output=True,
                           text=True, cwd=ROOT, timeout=120)
        assert (r.stdout, r.returncode) == ("16 7\n", 0), r.stderr


def test_check_reports_errors_in_imported_modules(tmp_path):
    import json
    main = write(tmp_path, {
        "bad.tern": "fn f(x) {\n    if x <=> 1 { return 1 }\n    return 0\n}\n",
        "main.tern": "import bad\nprint(bad.f(2))\n",
    })
    r = subprocess.run([sys.executable, "-m", "tern.check", "--json", str(main)], capture_output=True, text=True,
                       cwd=ROOT, timeout=60)
    (d,) = json.loads(r.stdout)
    assert r.returncode == 1 and d["file"].endswith("bad.tern") and (d["line"], d["col"]) == (2, 10)
    assert "logic" in d["message"] and d["hint"]


def test_spawn_and_channels_inside_module(tmp_path):
    main = write(tmp_path, {
        "work.tern": "fn part(lo, hi, out) {\n    let s = 0\n    let i = lo\n    while i < hi {\n        s = s + i\n"
                     "        i = i + 1\n    }\n    send(out, s)\n}\nfn total(n) {\n    let c = chan()\n"
                     "    let a = spawn part(0, n / 2, c)\n    let b = spawn part(n / 2, n, c)\n"
                     "    let x = recv(c) + recv(c)\n    join(a)\n    join(b)\n    return x\n}\n",
        "main.tern": "import work\nprint(work.total(1000))\n",
    })
    r = subprocess.run([sys.executable, "-m", "tern", str(main)], capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert (r.stdout, r.returncode) == ("499500\n", 0), r.stderr
    if not native_ok.args[0]:
        r = subprocess.run([sys.executable, "-m", "tern.compiler", str(main), "--run"], capture_output=True,
                           text=True, cwd=ROOT, timeout=120)
        assert (r.stdout, r.returncode) == ("499500\n", 0), r.stderr


def test_user_types_across_modules(tmp_path):
    """A type declared in one module, built and matched in another: type and constructor names are
    module members (mangled like functions, printed as declared); pattern variables are locals."""
    same(tmp_path, {
        "shapes.tern": """
            type Shape = Circle(int) | Rect(int, int) | Empty
            type Box[a] = { item: a, count: int }
            let (unit_w, unit_h) = (1, 2)
            fn area(s) { return match s { Circle(r) => 3 * r * r, Rect(w, h) => w * h, Empty => 0 } }
            fn unit() { return Rect(unit_w, unit_h) }
            fn boxed(x) { return Box { item: x, count: 1 } }
        """,
        "main.tern": """
            import shapes
            from shapes import Shape, Circle, Rect, Empty, Box, area
            let r = 5
            fn describe(s) {
                return match s {
                    Circle(r) if r > 2 => "big circle",
                    Circle(_) => "circle",
                    Rect(w, h) if w == h => "square",
                    Rect(_, _) => "rect",
                    Empty => "empty"
                }
            }
            let all = [Circle(1), Rect(2, 2), shapes.unit(), Empty, Circle(r), shapes.Circle(3)]
            let i = 0
            while i < len(all) {
                print(describe(all[i]), area(all[i]), all[i])
                i = i + 1
            }
            let b = shapes.boxed(Some(Circle(2)))
            let Box { item, .. } = Box { count: 2, ..b }
            print(b, item, b.count, shapes.unit_w, r, unwrap_or(item, Empty) == Circle(2))
        """,
    }, "circle 3 Circle(1)\nsquare 4 Rect(2, 2)\nrect 2 Rect(1, 2)\nempty 0 Empty\nbig circle 75 Circle(5)\n"
       "big circle 27 Circle(3)\nBox { item: Some(Circle(2)), count: 1 } Some(Circle(2)) 1 1 5 true\n")


def test_user_type_errors_across_modules(tmp_path):
    msgs = error(tmp_path, {
        "shapes.tern": "type Shape = Circle(int) | Empty\n",
        "main.tern": "from shapes import Shape, Circle\nprint(match Circle(1) { Circle(x) => x })\n",
    })
    for m in msgs:
        assert m.endswith("non-exhaustive match: missing Empty"), m
