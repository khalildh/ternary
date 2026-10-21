"""gpu kernels (`gpu kernel` / `gpu fn`, docs/LANGUAGE.md §32; tern/gpuk.py, tern/gpuk_sim.py,
tern/gpuk_msl.py, tern/rt_gpu_lang.m rt_gpuk_launch):

- every operation on edge values (wrapping arithmetic of every width, floor division by 0 and of
  MIN by -1, shifts by any amount, conversions, float32 ops, simdgroup reductions / shuffles in
  uniform and divergent control flow, atomics, threadgroup memory with barriers, 2-d grids, local
  arrays, loops with break / continue, simdgroup matrices with plain / transposed loads from device
  and threadgroup memory, flushes and stores): the interpreter's simulation == the compiled Metal;
- what the GPU leaves undefined is an error in the simulation (races, divergent barriers, inactive
  lanes, the matrix exactness rule, ranges);
- the static rules, the same in the interpreter and the compiler.
"""

import os
import subprocess

import pytest

from tern.compiler import build, compile_source
from tern.interp import Interpreter
from tern.runtime import TernError

from test_parallel import interpret, needs_gpu

from ternary.paths import ROOT


def run_interp(path):
    out = []
    Interpreter(out=out.append).run_file(str(path))
    return "".join(line + "\n" for line in out)


def test_kernels_interpreter_equals_metal(tmp_path):
    needs_gpu()
    src = ROOT / "tests" / "gpu_kernels.tern"
    want = run_interp(src)
    assert want.count("\n") > 230 and "mats" in want
    exe = tmp_path / "gk"
    build(src.read_text(), exe, str(src))
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120,
                       env={**os.environ, "TERN_GPU_LOG": "1"})
    assert r.returncode == 0, r.stderr
    assert r.stdout == want
    assert "gpu: kernel mats_k" in r.stderr


SMALL = """
gpu kernel k(x: buf[int64], n: uint32) group 32 {
    let i = global_id()
    if i < n { x[i] = x[i] * 3 }
}
"""


def both(src, tmp_path):
    """The interpreter's and the compiled program's output and error message."""
    out, err = interpret(src)
    exe = tmp_path / "prog"
    try:
        build(src, exe)
    except TernError as e:
        return out, err, None, str(e)
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    return out, err, r.stdout, r.stderr.strip().removeprefix("error: ") if r.returncode else None


def test_launch_basics(tmp_path):
    needs_gpu()
    src = SMALL + """
let x = tensor([1, -2, 3], "int64")
launch(k, 1, x, 3)
launch(k, [1, 1], x, 2)
launch(k, 0, x, 3)
launch(k, [2, 0, 1], x, 3)
print(x)
"""
    out, err, cout, cerr = both(src, tmp_path)
    assert err is None and cerr is None, (err, cerr)
    assert out == cout == "<tensor int64 [3]: [9, -18, 9]>\n"


@pytest.mark.parametrize("call,msg", [
    ("launch(k, 1, x, -1)", "launch k: n = -1 does not fit uint32"),
    ("launch(k, -1, x, 3)", "launch k: groups is an int or a list of 1 to 3 ints >= 0"),
    ("launch(k, [1, 1, 1, 1], x, 3)", "launch k: groups is an int or a list of 1 to 3 ints >= 0"),
    ('launch(k, 1, transpose(reshape(tensor([1, 2, 3, 4, 5, 6], "int64"), [2, 3])), 3)', "launch k: x must be contiguous"),
])
def test_launch_errors(tmp_path, call, msg):
    needs_gpu()
    src = SMALL + f'let x = tensor([1, -2, 3], "int64")\n{call}\n'
    out, err, cout, cerr = both(src, tmp_path)
    assert err is not None and msg in err, err
    assert cerr is not None and msg in cerr, cerr


@pytest.mark.parametrize("call,msg", [
    ('launch(k, 1, tensor([1], "int8"), 3)', "launch k: x is buf[int64], which takes a tensor of dtype int64, got "
                                            "tensor[int8, 1]"),
    ("launch(k, 1, x)", "launch: kernel k takes 2 arguments after the groups, got 1"),
    ("launch(x, 1, x)", "launch: the first argument must be a gpu kernel"),
    ("k(x, 3)", "k is a gpu kernel: run it with launch(k, groups, ...)"),
    ('launch(k, "a", x, 3)', "launch k: groups is an int or a list of 1 to 3 ints >= 0"),
])
def test_launch_type_errors(tmp_path, call, msg):
    src = SMALL + f'let x = tensor([1, -2, 3], "int64")\n{call}\n'
    out, err = interpret(src)
    assert err is not None and msg in err, err
    with pytest.raises(TernError) as e:
        compile_source(src)
    assert msg in str(e.value)


# ---------------------------------------------------------------- static rules (interpreter == compiler)

RULES = [
    ("let y = x[i] / 2", "integer / is not defined in a gpu kernel"),
    ("let y = x[i] % 2", "% is not defined in a gpu kernel"),
    ("let y = x[i] << 2", "<< is a ternary shift in tern: in a gpu kernel use bit_shl"),
    ("let y = x[i] + i", "+: operand types differ (int64 and uint32)"),
    ("let y: uint32 = 4294967296", "the literal 4294967296 does not fit uint32"),
    ("let y = x[i] + 1.5", "a float literal where int64 is expected"),
    ("let y = float32(x[i]) * 2", "an int literal where float32 is expected: write 2.0"),
    ("let y = print(1)", "print() is not available in a gpu kernel"),
    ('if i < n { let s = shared("int64", 4) }', "shared arrays are declared at the top level of a kernel"),
    ("n = 3", "cannot assign to 'n' (a parameter: copy it into a let first)"),
    ("let y = unknown", "unknown is not a value in a gpu kernel"),
    ("let y = mat_elem(mat_zeros(), 2)", "mat_elem(m, e): e is a literal 0 or 1"),
    ("if x[i] { }", "a condition must be logic, got int64"),
    ("let y = z", "undefined name 'z'"),
]


@pytest.mark.parametrize("stmt,msg", RULES)
def test_static_rules(stmt, msg):
    src = f"""
gpu kernel k(x: buf[int64], n: uint32) group 32 {{
    let i = global_id()
    {stmt}
}}
print("ran")
"""
    out, err = interpret(src)
    assert out == "" and err is not None and msg in err, (out, err)
    with pytest.raises(TernError) as e:
        compile_source(src)
    assert msg in str(e.value)


@pytest.mark.parametrize("src,msg", [
    ("gpu fn f(a: int64) -> int64 { return f(a) }\ngpu kernel k(x: buf[int64]) group 32 { x[0] = f(1) }",
     "f() -> f() is recursive"),
    ("gpu kernel k(x: buf[int64]) group 48 { x[0] = simd_sum(x[0]) }",
     "simdgroup operations need threadgroups of whole simdgroups (a multiple of 32 threads), got 48"),
    ("gpu kernel k(x: buf[int64]) group 2048 { }", "at most 1024 threads per threadgroup"),
    ("gpu kernel k(x: int) group 32 { }", "parameter types are int64 uint64 int32 uint32 float32"),
    ("gpu kernel k(x: buf[int64]) { }", "expected `group N`"),
    ("fn f() { gpu kernel k(x: buf[int64]) group 32 { } }", "'gpu kernel' is only allowed at the top level"),
])
def test_declaration_rules(src, msg):
    out, err = interpret(src)
    assert err is not None and msg in err, err
    with pytest.raises(TernError) as e:
        compile_source(src)
    assert msg in str(e.value)


# ---------------------------------------------------------------- undefined GPU behavior is an error (simulation)

UNDEFINED = [
    # a tree reduction without the barrier after the first write
    ("""gpu kernel k(x: buf[int64]) group 64 {
    let sh = shared("int64", 64)
    let t = local_index()
    sh[t] = x[t]
    if t < 32 { sh[t] = sh[t] + sh[t + 32] }
    barrier()
    if t == 0 { x[0] = sh[0] }
}""", "race: reads sh[32], written by thread 32 since the last barrier"),
    ("""gpu kernel k(x: buf[int64]) group 64 {
    let sh = shared("int64", 64)
    let t = local_index()
    sh[t] = x[t]
    barrier()
    let v = sh[63 - t]
    sh[t] = v
}""", "race: writes sh[0], read by thread 63 since the last barrier"),
    ("""gpu kernel k(x: buf[int64]) group 64 {
    let sh = shared("int64", 64)
    sh[0] = x[local_index()]
}""", "race: several threads write sh[0] at once"),
    ("""gpu kernel k(x: buf[int64]) group 64 {
    let sh = shared("int64", 64)
    x[local_index()] = sh[local_index()]
}""", "reads sh[0] before any thread wrote it"),
    ("""gpu kernel k(x: buf[int64]) group 64 {
    if local_index() < 10 { barrier() }
}""", "barrier in divergent control flow"),
    ("""gpu kernel k(x: buf[int64]) group 64 {
    if local_index() < 10 { return }
    barrier()
}""", "barrier after some threads of the threadgroup returned"),
    ("""gpu kernel k(x: buf[int64]) group 64 {
    if local_index() < 10 { x[local_index()] = simd_sum(x[local_index()]) }
}""", "simd_sum of 64-bit values needs every lane of the simdgroup active"),
    ("""gpu kernel k(x: buf[int64]) group 64 {
    if local_index() < 10 { x[local_index()] = int64(simd_shuffle_xor(int32(local_index()), 16)) }
}""", "a shuffle reads an inactive lane"),
    ("""gpu kernel k(x: buf[int64]) group 64 {
    x[0] = x[local_index()]
}""", "race: writes x[0], read by thread 0 in this launch"),
    ("""gpu kernel k(x: buf[int64]) group 64 {
    let t = local_index()
    x[t] = 1
    x[0] = x[63 - t] + 0
}""", "race: reads x[63], written by thread 63 in this launch"),
    ("""gpu kernel k(x: buf[int64]) group 64 {
    x[local_index() + 60] = 1
}""", "index 64 out of range for x (length 64)"),
    ("""gpu kernel k(x: buf[int64]) group 64 {
    x[local_index()] = int64(float32(x[local_index()]) * 1000000000000000000000.0)
}""", "int64(x): 1.0000000200408773e+21 is out of range"),
    ("""gpu kernel k(x: buf[int64], h: buf[float16]) group 32 {
    let c = mat_zeros()
    let a = mat_load(h, 0, 8)
    let k = 0
    while k < 3 {
        c = mat_mma(a, a, c)
        k = k + 1
    }
    x[lane_id()] = int64(mat_elem(c, 0))
}""", "mat_mma: the float accumulator could leave the exact range: sum |a b| + |c| reaches 33554432 > 2^24"),
    ("""gpu kernel k(x: buf[int64], h: buf[float16]) group 64 {
    if simd_id() == 0 & lane_id() < 16 { let a = mat_load(h, 0, 8) }
}""", "mat_load in divergent control flow"),
    ("""gpu kernel k(x: buf[int64], h: buf[float16]) group 32 {
    let F = shared("float32", 64)
    mat_store(mat_zeros(), F, 0, 8)
    x[lane_id()] = int64(F[lane_id()])
}""", "race: reads F[1], written by thread 0 since the last barrier"),
    ("""gpu kernel k(x: buf[int64]) group 64 {
    let c = shared("atomic_uint32", 1)
    if local_index() == 0 { atomic_store(c, 0, uint32(0)) }
    barrier()
    atomic_add(c, 0, uint32(1))
    x[local_index()] = int64(atomic_load(c, 0))
}""", "race: atomic_load on c[0], which another thread stores or updates atomically since the last barrier"),
    ("""gpu kernel k(x: buf[int64]) group 64 {
    let c = shared("atomic_uint32", 1)
    atomic_add(c, 0, uint32(1))
}""", "atomic_add on c[0] before any thread stored it"),
    ("""gpu kernel k(x: buf[int64]) group 64 {
    let c = shared("atomic_uint32", 1)
    atomic_store(c, 0, uint32(local_index()))
}""", "race: atomic_store on c[0]"),
]


@pytest.mark.parametrize("kernel,msg", UNDEFINED)
def test_undefined_behavior_is_an_error(kernel, msg):
    params = "x, h" if "h: buf" in kernel else "x"
    src = kernel + f"""
let x = zeros("int64", [64])
for i in 0..64 {{ x[i] = i }}
let h = zeros("int16", [64])
gpu kernel fill(h: buf[float16]) group 64 {{ h[local_index()] = float16(float32(2048.0)) }}
launch(fill, 1, h)
launch(k, 1, {params})
print("ran")
"""
    out, err = interpret(src)
    assert err is not None and msg in err, err


FAILS = """
gpu fn half_of(a: int64) -> int64 {
    if a < 0 { gpu_fail(uint32(10) - uint32(a)) }
    return bit_shr(a, 1)
}
gpu fn quarter(a: int64) -> int64 { return half_of(half_of(a)) }
gpu kernel q(x: buf[int64], n: uint32) group 32 {
    let i = global_id()
    if i < n { x[i] = quarter(x[i]) }
}
gpu kernel plain(x: buf[int64], n: uint32) group 32 {
    let i = global_id()
    if i < n { x[i] = x[i] + 1 }
}
"""


@pytest.mark.parametrize("batch", [False, True])
def test_gpu_fail(tmp_path, batch):
    """gpu_fail: no effect while no thread calls it; else the launch is an error naming the kernel and the largest
    code, in the simulation (at the launch's end) and compiled (at the next wait: after the launch, or at the GPU
    batch's end, before what follows it), and the PTX traps."""
    needs_gpu()
    b0, b1 = ("gpu_batch_begin()\n", "gpu_batch_end()\n") if batch else ("", "")
    src = FAILS + f"""let x = tensor([8, 12, 16], "int64")
{b0}launch(q, 1, x, 3)
launch(plain, 1, x, 3)
{b1}print(x)
let y = tensor([8, -1, -5, 4], "int64")
{b0}launch(q, 1, y, 4)
{b1}print("not reached", y)
"""
    out, err, cout, cerr = both(src, tmp_path)
    msg = "gpu kernel q: gpu_fail(15) (a broken precondition: no exact result)"
    assert out == cout == "<tensor int64 [3]: [3, 4, 5]>\n", (out, cout)
    assert err is not None and msg in err, err
    assert cerr is not None and msg in cerr, cerr
    from tern import gpuk, gpuk_msl, gpuk_ptx
    from tern import parser as P
    prog = gpuk.check(gpuk.program_funcs(P.parse(FAILS, "f.tern")))
    assert prog.fns["q"].fails and prog.fns["quarter"].fails and not prog.fns["plain"].fails
    msl = gpuk_msl.source(prog)
    assert msl.count("device atomic_uint *_ferr [[buffer(30)]]") == 1     # (q's; plain takes no status words)
    assert "trap;" in gpuk_ptx.source(prog, prefix="tk_")


def test_gpu_fail_rules():
    many = ", ".join(f"b{i}: buf[int64]" for i in range(31))
    for src, msg in [
            ("gpu kernel k(x: buf[int64]) group 32 { gpu_fail(x[0]) }", "gpu_fail(code): the code is a uint32"),
            ("gpu kernel k(x: buf[int64]) group 32 { gpu_fail() }", "gpu_fail(code): wrong number of arguments"),
            (f"gpu kernel k({many}) group 32 {{ gpu_fail(1) }}",
             "a kernel that can call gpu_fail has at most 30 buffers and runs of scalars (buffer index 30 holds its "
             "status words), got 31")]:
        out, err = interpret(src + "\nprint(1)\n")
        assert err is not None and msg in err, err
        with pytest.raises(TernError) as e:
            compile_source(src)
        assert msg in str(e.value)


def test_kernels_in_modules(tmp_path):
    """A kernel imported from a module (its gpu fns stay private to gpu code: the host's rshr is the builtin)."""
    needs_gpu()
    (tmp_path / "kmod.tern").write_text("""
gpu fn rshr(v: int64, s: int64) -> int64 { return bit_shr(v + bit_shl(int64(1), s - 1), s) }
gpu kernel halve(x: buf[int64], n: uint32) group 32 {
    let i = global_id()
    if i < n { x[i] = rshr(x[i], 1) }
}
""")
    main = tmp_path / "main.tern"
    main.write_text("""from kmod import halve
let x = tensor([5, -5, 7], "int64")
launch(halve, 1, x, 3)
print(x, rshr(tensor([5], "int64"), 1))
""")
    out = []
    Interpreter(out=out.append).run_file(str(main))
    assert out == ["<tensor int64 [3]: [3, -2, 4]> <tensor int64 [1]: [3]>"]
    exe = tmp_path / "main"
    build(main.read_text(), exe, str(main))
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert r.stdout.splitlines() == out, r.stderr


def test_check_cli_reports_kernel_errors(tmp_path):
    p = tmp_path / "k.tern"
    p.write_text("gpu kernel k(x: buf[int64]) group 32 {\n    x[0] = x[1] % 3\n}\n")
    r = subprocess.run(["uv", "run", "python", "-m", "tern.check", str(p)], capture_output=True, text=True,
                       cwd=ROOT, timeout=120)
    assert r.returncode != 0
    assert "% is not defined in a gpu kernel" in r.stdout + r.stderr
    assert "rem(a, b)" in r.stdout + r.stderr  # the hint
