"""The tern compiler written in tern (tern/tc, docs/selfhost.md track 3) against tern/compiler.py.

Every corpus program compiles to byte-identical assembly (`python -m tern.compiler -S`), and every
program of the error corpus fails with the same error message and position. The tern compiler runs
in the interpreter here (slowly: a few seconds per small program), on the linked AST dump
(tern/astdump.py --linked).
"""

import os
import subprocess
import sys

import pytest

from tern import astdump
from tern import compiler as C
from tern import ffi, gpuk, gpuk_ptx
from tern.runtime import TernError
from ternary.paths import ROOT

CORPUS = ROOT / "tests" / "tc_corpus"
# programs whose assembly must be identical: the corpus, and examples covering whole programs
EXAMPLES = ["demo", "algorithms/golay", "algorithms/quicksort3", "bitlinear", "forward", "forward_int", "int_decode",
            "concurrency", "algorithms/wildcard_match", "parallel"]
PROGRAMS = sorted(CORPUS.glob("*.tern")) + [ROOT / "examples" / f"{e}.tern" for e in EXAMPLES]
ERRORS = sorted((CORPUS / "errors").glob("*.tern"))
# gpu kernel programs covering tern/gpuk_ptx.py: every operation, sync code (divergent collectives, early exits),
# matrices; the PTX compiler.py embeds on Linux (the corpus's launches check it there, in test_same_assembly)
PTX_PROGRAMS = [ROOT / "tests" / "gpu_kernels.tern", ROOT / "tests" / "gpu_ptx_paths.tern", ROOT / "tern" / "gpu" / "imma.tern"]


@pytest.fixture(autouse=True)
def c_symbols_resolve(monkeypatch):
    """compiler.py looks up the C symbols of extern declarations while checking (tern/ffi.py); the
    tern compiler can't, and assumes they exist, as they do on a Mac (this container has no libSystem)."""
    monkeypatch.setattr(ffi, "resolve", lambda decl, lib, framework: ffi.check_decl(decl))


def python_compiler(path):
    """compiler.py's assembly for the file, or `ERROR <message>` (the TernError's text)."""
    try:
        return C.compile_source(path.read_text(), str(path))
    except TernError as e:
        return f"ERROR {e}\n"


def tern_compiler(path, tmp_path):
    """The tern compiler's output for the file (run in the interpreter), and its exit status."""
    ast = tmp_path / f"{path.stem}.ast"
    ast.write_text(astdump.dump_program(path.read_text(), str(path), linked=True))
    r = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "tern" / "tc" / "main.tern"), str(ast), str(path),
                        os.getcwd(), str(ROOT)], capture_output=True, text=True, timeout=600)
    return r.stdout, r.returncode, r.stderr


@pytest.mark.parametrize("path", PROGRAMS, ids=[p.stem for p in PROGRAMS])
def test_same_assembly(path, tmp_path):
    want = python_compiler(path)
    assert not want.startswith("ERROR"), want
    got, code, err = tern_compiler(path, tmp_path)
    assert code == 0, got + err[-3000:]
    assert got == want


@pytest.mark.parametrize("path", ERRORS, ids=[p.stem for p in ERRORS])
def test_same_error(path, tmp_path):
    want = python_compiler(path)
    assert want.startswith("ERROR"), "an error-corpus program must not compile"
    got, code, err = tern_compiler(path, tmp_path)
    assert code == 1, got + err[-3000:]
    assert got == want


@pytest.mark.parametrize("path", PTX_PROGRAMS, ids=[p.stem for p in PTX_PROGRAMS])
def test_same_ptx(path, tmp_path):
    """`--ptx`: the program's gpu kernels as PTX (tern/tc/ptx.tern), the text of tern/gpuk_ptx.py, on any target."""
    want = gpuk_ptx.source(gpuk.check(gpuk.program_funcs(C.load_program(path.read_text(), str(path)))), prefix="tk_")
    ast = tmp_path / f"{path.stem}.ast"
    ast.write_text(astdump.dump_program(path.read_text(), str(path), linked=True))
    r = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "tern" / "tc" / "main.tern"), str(ast), str(path),
                        os.getcwd(), str(ROOT), "--ptx"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert r.stdout == want


def test_reader_matches_sexpr(tmp_path):
    """The tern compiler reads the dump with its own reader (ast.read_sx, fewer interpreted steps per
    byte); it gives the same SX tree as the shared reader, std/sexpr.tern."""
    path = CORPUS / "strings.tern"  # string escapes; float atoms; :invariant / :decreases markers
    for p in (path, CORPUS / "floats.tern", CORPUS / "invariant.tern"):
        ast = tmp_path / f"{p.stem}.ast"
        ast.write_text(astdump.dump_program(p.read_text(), str(p), linked=True))
        r = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "tern" / "tc" / "main.tern"), str(ast), "--reader"],
                           capture_output=True, text=True, timeout=600)
        assert r.stdout.strip() == "SAME", r.stdout + r.stderr


def test_unsupported_is_reported(tmp_path):
    """A construct the tern compiler does not cover: UNSUPPORTED, exit status 2 (not wrong code)."""
    src = tmp_path / "matmul.tern"  # (compiler.py crashes on it: tensor_types.tensor_rule unpacks a None)
    src.write_text('print(zeros("int64", [2]) @ 3)\n')
    got, code, _ = tern_compiler(src, tmp_path)
    assert code == 2 and got.startswith("UNSUPPORTED '@' with a scalar operand"), got


def test_compiler_type_checks():
    """The tern compiler itself passes the Python compiler's checker and code generation (the first
    step of the bootstrap: compiled natively, it then compiles itself)."""
    r = subprocess.run([sys.executable, "-m", "tern.check", str(ROOT / "tern" / "tc" / "main.tern")],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stdout + r.stderr
