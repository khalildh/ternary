"""tern/gpuk_ptx.py: every gpu kernel program in the repo compiles to PTX that ptxas accepts (sm_90), and
the emitted module follows docs/cuda.md's ABI (entry names, parameters, .reqntid).

ptxas comes from NVIDIA's nvidia-cuda-nvcc-cu12 wheel (or a CUDA toolkit); the ptxas tests are skipped
without it. Whether the PTX computes what the simulation does is tests/test_gpu_ptx.py's job (ptxsim).
"""

import re
import shutil
import subprocess

import pytest

from tern import gpuk, gpuk_ptx
from tern import parser as P
from tern.compiler import load_program
from ternary.paths import ROOT

PTXAS = shutil.which("ptxas")
needs_ptxas = pytest.mark.skipif(PTXAS is None, reason="ptxas is not on PATH")


DEFINES = re.compile(r"^\s*gpu (kernel|fn)\b", re.M)


def kernel_files():
    """tern/gpu/*.tern, the tests' and examples' programs defining gpu kernels, and the examples importing
    such a module (the linked program holds its kernels under `module.name`)."""
    files = sorted((ROOT / "tern" / "gpu").glob("*.tern"))
    files += [f for f in sorted((ROOT / "tests").glob("gpu_*.tern")) if DEFINES.search(f.read_text())]
    examples = sorted((ROOT / "examples").rglob("*.tern"))
    mods = {f.stem for f in examples if DEFINES.search(f.read_text())}
    imports = re.compile(r"^\s*(import|from)\s+(" + "|".join(sorted(mods)) + r")\b", re.M)
    files += [f for f in examples if f.stem in mods or imports.search(f.read_text())]
    return [f.relative_to(ROOT).as_posix() for f in files]


def doc_blocks():
    """(line, source) of the ```tern blocks of docs/LANGUAGE.md that define gpu kernels and check."""
    out, lines, i = [], (ROOT / "docs" / "LANGUAGE.md").read_text().splitlines(), 0
    while i < len(lines):
        m = re.match(r"^```tern\b(.*)$", lines[i])
        if m:
            start, body = i + 1, []
            i += 1
            while not lines[i].startswith("```"):
                body.append(lines[i])
                i += 1
            src = "\n".join(body) + "\n"
            if re.search(r"^\s*gpu (kernel|fn)\b", src, re.M) and "error" not in m.group(1).split():
                out.append((start, src))
        i += 1
    return out


def program(src, path=None):
    """The checked gpu program of a tern source (parsed and linked with its imports, as the compiler does)."""
    funcs = gpuk.program_funcs(load_program(src, path))
    return gpuk.check(funcs) if funcs else None


def ptxas(text, tmp_path, name="k.ptx"):
    f = tmp_path / name
    f.write_text(text)
    r = subprocess.run([PTXAS, "-arch=sm_90", "-o", "/dev/null", str(f)], capture_output=True, text=True)
    assert r.returncode == 0, f"ptxas rejects {f}:\n{r.stderr[:4000]}"


@needs_ptxas
@pytest.mark.parametrize("rel", kernel_files())
def test_ptxas_accepts(rel, tmp_path, monkeypatch):
    monkeypatch.setenv("TERN_PATH", str(ROOT / "examples"))  # (tests/gpu_mma.tern imports examples' modules)
    path = ROOT / rel
    prog = program(path.read_text(), str(path))
    if prog is None:
        pytest.skip("no gpu kernels")
    ptxas(gpuk_ptx.source(prog, prefix="tk_", path=str(path)), tmp_path)


@needs_ptxas
@pytest.mark.parametrize("line,src", doc_blocks(), ids=lambda v: str(v) if isinstance(v, int) else "")
def test_ptxas_accepts_docs(line, src, tmp_path):
    ptxas(gpuk_ptx.source(program(src), prefix="tk_"), tmp_path)


@needs_ptxas
@pytest.mark.parametrize("rel", [f.relative_to(ROOT).as_posix() for f in sorted((ROOT / "tern" / "gpu").glob("*.tern"))])
def test_compile_file(rel, tmp_path):
    """The ahead-of-time path (python -m tern.gpuk_ptx file.tern)."""
    ptxas(gpuk_ptx.compile_file(ROOT / rel), tmp_path)


def test_programs_found():
    files = kernel_files()
    assert "tests/gpu_kernels.tern" in files and "examples/hybrid_int_kernels.tern" in files
    assert len(doc_blocks()) >= 3


# ---------------------------------------------------------------- the ABI (docs/cuda.md)

ABI = """
gpu fn twice(v: int64) -> int64 { return v * 2 }
gpu kernel k_one(a: buf[int64], b: buf[float16], n: uint32, s: int64, u: uint64, i: int32, f: float32,
                 c: buf[atomic_uint32]) group [32, 2] {
    let t = global_id()
    if t < n { a[t] = twice(s) + int64(i) + int64(u) + int64(f) }
}
gpu kernel plain(x: buf[int8]) group 100 {
    x[local_index()] = int8(1)
}
"""


def abi_ptx(prefix="tk_"):
    prog = gpuk.check(gpuk.program_funcs(P.parse(ABI)))
    return gpuk_ptx.source(prog, prefix=prefix)


def entry(text, name):
    m = re.search(r"\.visible \.entry " + re.escape(name) + r"\((.*?)\)\n(\.reqntid [^\n]*)\n\{", text, re.S)
    assert m, f"no entry {name}"
    params = [p.strip() for p in m.group(1).split(",") if p.strip()]
    return params, m.group(2)


def test_module_header():
    text = abi_ptx()
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("//")]
    assert lines[:3] == [".version 7.8", ".target sm_90", ".address_size 64"]


def test_entry_names_and_params():
    text = abi_ptx()
    # ... then the three logical grid extents, which the kernel unpacks group_id / grid_groups from: the
    # launch is one dimensional, because CUDA takes only 65535 blocks on axes 1 and 2 (tern/gpuk_ptx.py).
    GRID = [".u32", ".u32", ".u32"]
    params, req = entry(text, "tk_k_one")
    assert [p.split()[1] for p in params] == [".u64", ".u64", ".u32", ".s64", ".u64", ".s32", ".f32",
                                              ".u64"] + GRID
    assert [p.split()[2] for p in params[-3:]] == ["tk_k_one_grid_x", "tk_k_one_grid_y", "tk_k_one_grid_z"]
    assert all(p.startswith(".param ") for p in params)
    assert req == ".reqntid 32, 2, 1"
    params, req = entry(text, "tk_plain")
    assert [p.split()[1] for p in params] == [".u64"] + GRID and req == ".reqntid 100, 1, 1"
    assert "twice" not in re.findall(r"\.entry (\S+)\(", text)  # gpu fns are inlined
    assert re.findall(r"\.entry (\S+)\(", abi_ptx(prefix="")) == ["k_one", "plain"]


def test_no_collectives_without_simd_ops():
    """A kernel without simdgroup operations is plain branching code (any threadgroup size)."""
    text = abi_ptx()
    assert "shfl" not in text and "vote" not in text


@needs_ptxas
def test_abi_ptxas(tmp_path):
    ptxas(abi_ptx(), tmp_path)


def test_sync_code_masks():
    """Collectives use the full membermask in sync code, where branches are warp-uniform votes."""
    src = """
gpu kernel r(a: buf[int64], out: buf[int64], n: uint32) group 64 {
    let i = global_id()
    if i >= n { return }
    if simd_any(a[i] > 0) { out[i] = simd_sum(a[i]) }
}
"""
    text = gpuk_ptx.source(gpuk.check(gpuk.program_funcs(P.parse(src))))
    assert "shfl.sync.bfly.b32" in text and "vote.sync.any.pred" in text
    for ln in text.splitlines():
        if "shfl.sync" in ln or "vote.sync" in ln:
            assert ln.rstrip(";").endswith("0xffffffff") and not ln.strip().startswith("@")


def test_paths_program_runs_in_the_interpreter():
    """tests/gpu_ptx_paths.tern is a valid program for the simulation (the reference for ptxsim)."""
    from tern.interp import Interpreter
    out = []
    Interpreter(out=out.append).run_file(str(ROOT / "tests" / "gpu_ptx_paths.tern"))
    assert len(out) > 200 and any(line.startswith("C ") for line in out)
