"""The ANE prototype (docs/ane.md "Prototype"): examples/ane/ane_scores.tern computes the attention score product
n_q . n_k (levels -4..4, DH 96) on the Apple Neural Engine through the Core ML shim examples/ane/ane_shim.m, and
checks it against tern's own int64 `@`: bit-identical, interpreted and compiled. Skips without macOS on Apple
Silicon, Core ML, clang, or a Neural Engine that Core ML's compute plan places the product on."""

import ctypes
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tern.compiler import build
from tern.interp import Interpreter

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples" / "ane"
MODEL = EX / "scores_h8_q512_k2048.mlpackage"

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64" or shutil.which("clang") is None
    or not Path("/System/Library/Frameworks/CoreML.framework").exists(),
    reason="needs macOS on Apple Silicon with Core ML and clang")


@pytest.fixture(scope="module")
def shim(tmp_path_factory):
    d = tmp_path_factory.mktemp("ane")
    lib = d / "libane_shim.dylib"
    r = subprocess.run(["clang", "-fobjc-arc", "-dynamiclib", "-O2", "-framework", "Foundation", "-framework",
                        "CoreML", "-framework", "CoreVideo", "-install_name", str(lib), "-o", str(lib),
                        str(EX / "ane_shim.m")], capture_output=True, text=True)
    if r.returncode:
        pytest.skip(f"the shim does not build here: {r.stderr[-400:]}")
    c = ctypes.CDLL(str(lib))
    c.ane_plan_count.restype = ctypes.c_int64
    c.ane_plan_count.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.c_int64]
    c.ane_error.restype = ctypes.c_char_p
    n = c.ane_plan_count(str(MODEL).encode(), 0, 2)
    if n < 0:
        pytest.skip(f"no Core ML compute plan: {c.ane_error().decode()}")
    if n == 0:
        pytest.skip("Core ML places the score product off the Neural Engine here (no ANE?)")
    return lib, d


def program(lib, tmp):
    src = (EX / "ane_scores.tern").read_text()
    for old, new in [('"build/ane/libane_shim.dylib"', f'"{lib}"'),
                     ('"examples/ane/scores_h8_q512_k2048.mlpackage"', f'"{MODEL}"'),
                     ('_ => "build/ane" }', f'_ => "{tmp}" }}')]:
        assert old in src
        src = src.replace(old, new)
    return src


def test_scores_interpreted(shim):
    lib, d = shim
    out = []
    Interpreter(out=out.append).run(program(lib, d))
    text = "\n".join(out)
    assert "ops on the Neural Engine: 1 elsewhere: 0" in text, text
    assert "not exact: 0 different from tern's @: 0" in text, text
    assert "max |d|: 1536" in text and "ANE scores bit-identical" in text, text


def test_scores_compiled(shim, tmp_path):
    lib, d = shim
    exe = tmp_path / "ane_scores"
    build(program(lib, d), exe)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ANE scores bit-identical" in r.stdout
    out = []
    Interpreter(out=out.append).run(program(lib, d))
    assert r.stdout == "".join(line + "\n" for line in out)
