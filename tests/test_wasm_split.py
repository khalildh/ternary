"""Chunk edges preserve machine flags, calls, callbacks, tensors and GC roots."""
import pytest
import shutil
import subprocess
from tern import wasm
from tern.wasm_split import split_units
from test_wasm import interpret, on_wasm, wasm_cases


def test_split_budget_validation():
    for budget in (-1, 1, 1048577):
        with pytest.raises(ValueError, match="TERN_WASM_SPLIT_BYTES"):
            split_units([], budget)


@pytest.mark.parametrize("resume", [49, 160001])
def test_chunk_edges_and_resume_tables(tmp_path, resume):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("requires a C compiler")
    # Explicit flags live across chunk boundaries, forward/backward edges, and
    # fallthrough. Exercise both a dense resume table with a hole and a sparse one.
    padding = "/*" + " boundary padding " * 80 + "*/\n"
    body = f'''U tw_flow(U e_) {{
    int fN=0, fZ=0, fC=0, fV=0;
    switch (e_) {{
    case 0: break;
    case 17: goto L_resume;
    case {resume}: goto L_check;
    default: rt_wasm_bad_call((I)e_);
    }}
F_:
    ENTER();
    fN=1; fC=3;
{padding}L_loop:;
    X(0)++; fZ=X(0)>=7;
    goto L_check;
{padding}L_check:;
    if (fZ) {{ X(2)=fN; X(3)=fC; return 0; }}
{padding}L_step:;
    fN=-1; X(1)+=3; goto L_loop;
{padding}L_resume:;
    fZ=1; fC=9; goto L_check;
}}
'''
    split = split_units([("flow.c", body)], 1024)[0][1]
    assert "_part" in split
    prelude = '''#include <stdint.h>
#include <stdlib.h>
#include <assert.h>
#include <string.h>
typedef uint64_t U; typedef int64_t I;
static I registers[4];
#define X(i) registers[i]
#define ENTER() ((void)0)
void rt_wasm_bad_call(I target) { (void)target; exit(77); }
'''
    harness = f'''
int main(int argc, char **argv) {{
 if (argc>1) {{ tw_flow(strtoull(argv[1],0,10)); return 0; }}
 U entries[]={{0,17,{resume}}};
 for(int i=0;i<3;i++) for(int seed=0;seed<4;seed++) {{
  I expected[4]; memset(registers,0,sizeof registers); registers[0]=seed;
  U want=baseline(entries[i]); memcpy(expected,registers,sizeof expected);
  memset(registers,0,sizeof registers); registers[0]=seed;
  assert(tw_flow(entries[i])==want);
  assert(!memcmp(registers,expected,sizeof expected));
 }}
 return 0;
}}
'''
    source = tmp_path / "edges.c"
    source.write_text(prelude + body.replace("tw_flow", "baseline") + split + harness)
    executable = tmp_path / "edges"
    subprocess.run([cc, "-O2", str(source), "-o", str(executable)], check=True)
    subprocess.run([str(executable)], check=True)
    for invalid in (1, 33, resume+16):
        assert subprocess.run([str(executable), str(invalid)]).returncode == 77


@pytest.mark.skipif(wasm.available() is not None, reason="requires Emscripten/SIMDe/Node")
@pytest.mark.parametrize("case", ["compares", "arith", "calls", "floats", "callbacks", "tensors", "allocations"])
def test_split_matches_interpreter(monkeypatch, tmp_path, case):
    monkeypatch.setenv("TERN_WASM_SPLIT_BYTES", "1024")
    monkeypatch.setenv("TERN_WASM_PTHREADS", "0")
    src = wasm_cases()[case]
    env = {"TERN_GC_STRESS": "1"} if case == "allocations" else None
    out, code, err = on_wasm(src, tmp_path, bits=32, env=env)
    assert (out, code) == interpret(src), err


@pytest.mark.skipif(wasm.available() is not None, reason="requires Emscripten/SIMDe/Node")
def test_split_gpu_suspensions(monkeypatch, tmp_path):
    from test_wasm_mobile import test_portable_tensor_products_without_subgroups
    monkeypatch.setenv("TERN_WASM_SPLIT_BYTES", "1024")
    monkeypatch.setenv("TERN_WASM_PTHREADS", "0")
    test_portable_tensor_products_without_subgroups(monkeypatch, tmp_path)
