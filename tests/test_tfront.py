"""The front end in tern (tern/tc/front.tern, statics.tern; docs/selfhost.md "The front end in tern") against
compiler.load_program: the linked tree (`python -m tern.astdump --linked`'s text) or the same error, and from
source to assembly against `compiler.compile_source`. The tern compiler runs natively (built once per worker);
scripts/tfront_corpus.py runs the whole corpus.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tern import astdump, target
from tern import compiler as C
from tern import ffi
from tern.runtime import TernError

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not target.RUNS_COMPILED, reason="runs the tern compiler natively")


@pytest.fixture(scope="session")
def ternc(tmp_path_factory):
    exe = tmp_path_factory.mktemp("tfront") / "ternc"
    main = ROOT / "tern" / "tc" / "main.tern"
    C.python_build(main.read_text(), exe, str(main))
    return str(exe)


@pytest.fixture(autouse=True)
def c_symbols_resolve(monkeypatch):
    """As in tests/test_tc.py: the tern compiler assumes extern symbols exist (compiler.py looks them up)."""
    monkeypatch.setattr(ffi, "resolve", lambda decl, lib, framework: ffi.check_decl(decl))


def python_linked(path):
    try:
        C.load_program(Path(path).read_text(), str(path))
    except TernError as e:
        return f"ERROR {e}\n"
    return astdump.dump_program(Path(path).read_text(), str(path), linked=True)


def tern_run(ternc, path, *flags, env=None, stress=False):
    """The tern compiler's output. Under TERN_GC_STRESS (a collection per allocation) a run takes seconds even for
    `print(1)` (the prelude's tree is live), so only the small cases (stress=True) inherit it; the others pin it off
    (tests/conftest.py: pinned runs are left out of the stress pass)."""
    env = dict(os.environ if env is None else env)
    if not stress:
        env["TERN_GC_STRESS"] = "0"
    r = subprocess.run(["perl", "-e", "alarm 120; exec @ARGV", ternc, str(path), str(ROOT), str(ROOT), *flags],
                       cwd=ROOT, capture_output=True, text=True, timeout=180, env=env)
    assert r.returncode in (0, 1), r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


def write(tmp_path, files):
    for name, src in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(src))
    return tmp_path / "main.tern"


LIB = {"lib.tern": "fn f() { return 1 }\nfn _p() { return 0 }\n", "other.tern": "fn f() { return 2 }\n"}

# multi-file programs: (name, files); main.tern is the program
PROGRAMS = [
    ("link_order", {
        "a.tern": "import b\nlet x = b.y + 1\nprint(\"a\")\n",
        "b.tern": "import c\nlet y = c.z * 2\nprint(\"b\")\n",
        "c.tern": "let z = 5\nprint(\"c\")\n",
        "d.tern": "import c\nfn w() { return c.z }\n",
        "main.tern": "import d\nimport a\nimport c as cc\nprint(a.x, d.w(), cc.z)\n",
    }),
    ("packages", {
        "shapes/circle.tern": "import shapes.util\nfn area(r) { return util.sq(r) * 3 }\n",
        "shapes/util.tern": "fn sq(x) { return x * x }\n",
        "main.tern": "import shapes.circle as c\nfrom shapes.util import sq as square\nprint(c.area(2), square(3))\n",
    }),
    ("sibling_in_subdir", {  # a module's import resolves next to it first
        "pkg/m.tern": "import helper\nfn g() { return helper.h() }\n",
        "pkg/helper.tern": "fn h() { return 7 }\n",
        "helper.tern": "fn h() { return 8 }\n",
        "main.tern": "import pkg.m\nimport helper\nprint(m.g(), helper.h())\n",
    }),
    ("std_module", {"main.tern": "import json\nprint(json.parse(\"[1, 2]\"))\n"}),
    ("scopes_and_shadowing", {
        "lib.tern": """
            let n = 3
            fn f(x) { return x + n }
            fn g(n) {
                fn inner(f) { return f + n }
                let r = match Some(n) { Some(n) => n, None => 0 }
                for f in 0..2 { r = r + f }
                return inner(r) + f(1)
            }
            type T = A(int) | B
            fn t(v) { return match v { A(k) if k > n => k, A(_) => 0, B => -1 } }
            let (p, q) = (1, 2)
            fn pq() { return p + q }
            n = 4
        """,
        "main.tern": "import lib\nfrom lib import A, B, T\nfn h(v: T) -> int { return lib.t(v) }\n"
                     "print(lib.g(1), h(A(9)), lib.pq(), lib.n, len(\"abc\"), lib.f(map([1], len)[0]))\n",
    }),
    ("builtin_values", {
        "lib.tern": "fn apply(f, x) { return f(x) }\nfn ab() { return apply(abs, -3) }\n",
        "main.tern": "import lib\nlet xs = map([[1], [2, 3]], len)\nprint(lib.ab(), lib.apply(str, 4), xs)\n",
    }),
    ("annotations_across_modules", {
        "shapes.tern": "type Box[a] = { item: a, count: int }\nfn boxed[t](x: t) -> Box[t] { return Box { item: x, count: 1 } }\n",
        "main.tern": "import shapes\nlet b: shapes.Box[int] = shapes.boxed(3)\nprint(b.item)\n",
    }),
    ("gpu_and_parallel_in_module", {
        "k.tern": "gpu fn twice(x: int64) -> int64 { return x + x }\n"
                  "gpu kernel dbl(a: buf[int64]) group 64 { let i = gid(); a[i] = twice(a[i]) }\n"
                  "fn run(xs) { parallel for i in 0..len(xs) { xs[i] = xs[i] + 1 }; return xs }\n",
        "main.tern": "import k\nprint(k.run([1, 2]))\n",
    }),
    ("same_import_twice", {
        "lib.tern": "fn f() { return 1 }\n",
        "main.tern": "import lib\nimport lib\nfrom lib import f\nfrom lib import (\n    f,\n)\nprint(lib.f() + f())\n",
    }),
    ("main_defines_prelude_and_std_names", {
        "lib.tern": "fn split(s) { return [s] }\n",
        "main.tern": "import lib\nfn sort(l) { return l }\nlet m = map_new()\nmap_set(m, 1, 2)\n"
                     "print(sort([2, 1]), lib.split(\"a b\"), split(\"a b\", \" \"), len(m))\n",
    }),
    # errors: tern/modules.py
    ("cycle", {"a.tern": "import b\nfn f() { return 1 }\n", "b.tern": "let x = 1\nimport a\n", "main.tern": "import a\n"}),
    ("import_main_cycle", {"lib.tern": "import main\n", "main.tern": "import lib\n"}),
    ("missing_in_module", {"lib.tern": "let a = 1\nimport nope.deep\n", "main.tern": "import lib\n"}),
    ("missing_in_main", {"main.tern": "\nimport nothere\n"}),
    ("undefined_in_module", {"lib.tern": "fn f() {\n    return secret\n}\n", "main.tern": "import lib\n"}),
    ("syntax_error_in_module", {"lib.tern": "let x = 1 +)\n", "main.tern": "import lib\n"}),
    *[(f"name_error_{i}", {**LIB, "main.tern": src}) for i, src in enumerate([
        "from lib import f\nfn f() { return 2 }\n",
        "import lib\nlet lib = 3\n",
        "import lib\nimport other as lib\n",
        "from lib import f\nfrom other import f\n",
        "from lib import g\n",
        "import lib\nprint(lib.g)\n",
        "from lib import _p\n",
        "import lib\nprint(lib._p())\n",
        "import lib\nprint(lib)\n",
        "from lib import f\nf = 3\n",
        "import lib\nlib = 3\n",
        "import lib\nlet x: lib.Nope = 1\n",
        "import lib\nlet x: lib._P = 1\n",
        "import lib\nlet x: nolib.T = 1\n",
    ])],
    # errors: datatypes.check_program, in a module and in the main file
    ("nonexhaustive_across_modules", {
        "shapes.tern": "type Shape = Circle(int) | Empty\n",
        "main.tern": "from shapes import Shape, Circle\nprint(match Circle(1) { Circle(x) => x })\n",
    }),
    ("nonexhaustive_in_module", {
        "lib.tern": "type R = { a: int, b: (int, logic) }\n"
                    "fn f(r) { return match r { R { a: 1, b: (_, true) } => 1, R { b: (2, _), .. } => 2 } }\n",
        "main.tern": "import lib\n",
    }),
    ("refutable_let_in_module", {"lib.tern": "let Some(x) = Some(1)\n", "main.tern": "import lib\n"}),
    ("try_outside_fn_in_module", {"lib.tern": "let x = Some(1)?\n", "main.tern": "import lib\n"}),
    ("annotation_in_module", {"lib.tern": "fn f(x: Nope) { return x }\n", "main.tern": "import lib\n"}),
    ("type_decl_in_module", {"lib.tern": "type T = { a: int, a: int }\n", "main.tern": "import lib\n"}),
    # equations { ... } (tern/std/tequations.tern): in the main file, in a module (its names resolved), std tlogic
    ("equations", {"main.tern": "let P = zeros(\"trit\", [3, 3])\nP[0][1] = '+'\nlet k = 2\nequations {\n"
                                "    A[x, z] max= P[x, z]\n    A[x, z] max= A[x, y] P[y, z]\n    S[i] = P[i, j] * k\n"
                                "    Q(Alice, Bob)\n    R(x) :- Q(x, y)\n    R(x)?\n    grad S wrt P\n}\nprint(A, dP)\n"}),
    ("equations_in_module", {
        "rel.tern": "fn scale(t, f) { return t * f }\nlet W = tensor([1.0, 2.0], \"float64\")\nequations {\n"
                    "    Y[i] = scale(W[i], 3.0) W[i]\n    Z = W[i] W[i]\n    grad Z wrt W\n    Y?\n}\n",
        "main.tern": "import rel\nprint(rel.Y, rel.Z, rel.dW)\n",
    }),
    ("equations_tlogic", {"main.tern": "import tlogic\nlet T = tensor([[1.0, 2.0], [2.0, 4.0]], \"float64\")\n"
                                       "print(shape(tlogic.tucker2(T, 1, 1, 3).0))\n"}),
    ("equations_error_in_module", {"lib.tern": "let A = zeros(\"int8\", [2, 2])\nequations {\n    B[i, k] = A[i, j]\n}\n",
                                   "main.tern": "import lib\n"}),
    # theorems (tern/std/prove.tern's check_program): proved, false, unprovable, in a module
    ("theorem_proved", {"main.tern": "fn sum_to(n) {\n    let s = 0\n    for i in 0..n {\n"
                                     "        invariant 2 * s == i * i - i\n        s = s + i\n    }\n    return s\n}\n"
                                     "theorem gauss(n) {\n    requires n >= 0\n    ensures 2 * sum_to(n) == n * n - n\n}\n"
                                     "print(sum_to(10))\n"}),
    ("theorem_false", {"main.tern": "fn sq(n) { return n * n + 1 }\ntheorem t(n) {\n    ensures sq(n) == n * n\n}\n"}),
    ("theorem_unprovable", {"main.tern": "fn f(n) {\n    let s = 0\n    let i = 0\n    while i < n {\n"
                                         "        s = s + i\n        i = i + 1\n    }\n    return s\n}\n"
                                         "theorem t(n) {\n    requires n >= 0\n    ensures f(n) == f(n) + 0 * n\n}\n"}),
    ("theorem_in_module", {"lib.tern": "fn g(x) {\n    if x > 3 { return x }\n    return 0\n}\n"
                                       "theorem t(x) {\n    requires x > 0\n    ensures g(x) == x\n}\n",
                           "main.tern": "import lib\nprint(lib.g(5))\n"}),
]

# single-file check_program errors (the main file: line:col only)
ERRORS = [
    "type t = A | B\n",
    "type T = A | B\ntype U = B | C\n",
    "type T[a, a] = A(a)\n",
    "type T = A(Nope)\n",
    "type T = A(list)\n",
    "type Option = X\n",
    "type T = A(int, map[int])\n",
    "let x: int64 = 1\n",
    "let x: ptr = 1\n",
    "let x: foo = 1\n",
    "let x: tensor[int8] = 1\n",
    "let x: tensor[int9, 2] = 1\n",
    "let x: tensor[int8, 7] = 1\n",
    "let x: tensor[q32, 1] = 1\n",
    "let x: 5 = 1\n",
    "fn f[T](x) { return x }\n",
    "fn f[a](x) { fn g[a](y) { return y }\n return x }\n",
    "fn f[a, a](x) { return x }\n",
    "type P = { x: int }\nfn f[P](x) { return x }\n",
    "let None = 1\n",
    "fn f(Some) { return 1 }\n",
    "type P = { x: int, y: int }\nlet p = P { x: 1, y: 2 }\nprint(match p { P { x } => x })\n",
    "type P = { x: int }\nprint(match P { x: 1 } { P { z: 1 } => 1, _ => 2 })\n",
    "type P = { x: int }\nprint(match P { x: 1 } { P(1) => 1, _ => 2 })\n",
    "print(match Some(1) { Nope(x) => x, _ => 0 })\n",
    "print(match Some(1) { Some(x, y) => x, _ => 0 })\n",
    "print(match Some(1) { Some(x) => x, 3 => 0, _ => 1 })\n",
    "print(match (1, 2) { (x, x) => x })\n",
    "print(match (Some(1), '+') { (Some(_), '-') => 1, (None, _) => 2 })\n",
    "print(match (true, Ok(1)) { (true, Ok(_)) => 1, (_, Err(_)) => 2, (false, _) if true => 3 })\n",
    "print(match [1] { x if len(x) > 0 => 1 })\n",
    "let (a, Some(b)) = (1, Some(2))\n",
    "fn f() { let x = Some(1)? }\n",
    "fn f() { parallel for i in 0..3 { let y = Some(i)? } \nreturn Some(1) }\n",
]


def check_same(ternc, main, env=None, stress=False):
    want = python_linked(main)
    got = tern_run(ternc, main, "--linked", env=env, stress=stress)
    assert got == want


@pytest.mark.parametrize("name, files", PROGRAMS, ids=[p[0] for p in PROGRAMS])
def test_linked_programs(ternc, tmp_path, name, files):
    check_same(ternc, write(tmp_path, files), stress=name.startswith("name_error"))


@pytest.mark.parametrize("src", ERRORS, ids=[f"error{i}" for i in range(len(ERRORS))])
def test_static_check_errors(ternc, tmp_path, src):
    main = write(tmp_path, {"main.tern": src})
    want = python_linked(main)
    assert want.startswith("ERROR"), want
    assert tern_run(ternc, main, "--linked", stress=True) == want


def test_tern_path(ternc, tmp_path, monkeypatch):
    """TERN_PATH's directories are searched after the main file's, before the standard library."""
    files = {"main.tern": "import extra\nimport json\nprint(extra.v, json.parse(\"1\"))\n",
             "lib/extra.tern": "let v = 5\n"}
    main = write(tmp_path / "prog", {"main.tern": files["main.tern"]})
    write(tmp_path, {"lib/extra.tern": files["lib/extra.tern"]})
    monkeypatch.setenv("TERN_PATH", str(tmp_path / "lib"))
    check_same(ternc, main, env=dict(os.environ))
    monkeypatch.delenv("TERN_PATH")
    assert python_linked(main).startswith("ERROR 1:1: cannot find module 'extra'")
    check_same(ternc, main, env=dict(os.environ))


def test_relative_main_path(ternc):
    """The main file given relative to the current directory (display paths and module prefixes keep it)."""
    for rel in ["examples/wire/vmc_demo.tern", "tests/tc_corpus/imports.tern"]:
        if (ROOT / rel).exists():
            check_same(ternc, rel)


# source to assembly: the tern compiler with no AST dump against compiler.compile_source
E2E = ["tests/tc_corpus/imports.tern", "tests/tc_corpus/maps.tern", "tests/tc_corpus/prelude.tern",
       "tests/tc_corpus/strings.tern", "examples/demo.tern", "examples/concurrency.tern",
       "tests/tc_corpus/errors/" + sorted(os.listdir(ROOT / "tests/tc_corpus/errors"))[0]]

# source to assembly with an equations block (scalars only: no tensors) and with theorems, proved or not
E2E_SRC = {
    "scalar_equations": "let x = 3\nlet y = 4\nequations {\n    Z = x * x + y * y\n    H = Z / 5 - 2\n    H?\n}\n"
                        "print(Z)\n",
    "theorem_proved": "fn twice(n) { return n + n }\ntheorem t(n) {\n    ensures twice(n) == 2 * n\n}\nprint(twice(4))\n",
    "theorem_false": "fn twice(n) { return n + n + 1 }\ntheorem t(n) {\n    ensures twice(n) == 2 * n\n}\n",
}


@pytest.mark.parametrize("name", list(E2E_SRC))
def test_source_to_assembly_equations_theorems(ternc, tmp_path, name):
    path = write(tmp_path, {"main.tern": E2E_SRC[name]})
    try:
        want = C.compile_source(path.read_text(), str(path))
    except TernError as e:
        want = f"ERROR {e}\n"
    assert want.startswith("ERROR") == (name == "theorem_false"), want
    assert tern_run(ternc, path) == want


@pytest.mark.parametrize("rel", E2E, ids=[Path(p).stem for p in E2E])
def test_source_to_assembly(ternc, rel):
    path = ROOT / rel
    try:
        want = C.compile_source(path.read_text(), str(path))
    except TernError as e:
        want = f"ERROR {e}\n"
    assert tern_run(ternc, path) == want


def test_tables_are_current():
    """tern/tc/fronttab.tern is generated from the Python builtin tables."""
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_tfront_tables.py"), "--check"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
