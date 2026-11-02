"""The WebAssembly target (docs/wasm.md), step 1: the C runtime built for wasm64 with Emscripten.

tests/wasm_rt_smoke.c runs on the runtime built natively and built for WebAssembly (under Node 24+), and both print the
same lines: the collector (a chain kept across collections, which on WebAssembly run only at tern safepoints),
integer and packed-trit products (SIMDe on WebAssembly SIMD), rand32, a saturating cast. Skipped without the
toolchain (tern/wasm.py `available`: Emscripten, SIMDe headers, Node 24+).
"""

import subprocess

import pytest

from tern import compiler, target, wasm

why = wasm.available()
needs_wasm = pytest.mark.skipif(why is not None, reason=f"WebAssembly toolchain: {why}")
SMOKE = "tests/wasm_rt_smoke.c"


def native_output(tmp_path):
    exe = tmp_path / "smoke_native"
    objs = [str(compiler.runtime_object(r)) for r in compiler.RUNTIMES]
    subprocess.run(target.cc("-O2", "-o", str(exe), SMOKE, *objs, *target.LINK_FLAGS), check=True)
    p = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr
    return p.stdout


@needs_wasm
@pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs a target that runs compiled programs (the native side)")
def test_runtime_smoke_matches_native(tmp_path):
    js = wasm.link([SMOKE], tmp_path / "smoke.js")
    code, out, err = wasm.run(js)
    assert code == 0, err
    assert "gc chain 20000 " in out and "gc chain again ok" in out
    assert out == native_output(tmp_path)


@needs_wasm
def test_runtime_smoke_gc_stress(tmp_path):
    """TERN_GC_STRESS=1: a collection is due at every allocation, and runs at the next safepoint."""
    js = wasm.link([SMOKE], tmp_path / "smoke.js")
    p = subprocess.run([wasm.node(), str(js)], capture_output=True, text=True, timeout=600,
                       env={"TERN_GC_STRESS": "1", "PATH": "/usr/bin:/bin"})
    assert p.returncode == 0, p.stderr
    assert "gc chain 20000 " in p.stdout and "gc chain again ok" in p.stdout
