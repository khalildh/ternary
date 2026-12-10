"""The WebAssembly target (docs/wasm.md): the C runtime built for wasm64 with Emscripten, and tern programs translated
from the compiler's ARM64 assembly to C (tern/wasm.py) and linked with it, run under Node 24+.

- tests/wasm_rt_smoke.c prints the same lines on the runtime built natively and for WebAssembly: the collector, integer
  and packed-trit products (SIMDe on WebAssembly SIMD), rand32, a saturating cast.
- Programs print what the interpreter prints: tests/test_x86.py's cases (flags, arithmetic, calls, floats) and
  WebAssembly's own risks (loop bodies and printers called back from C, closures, error positions, deep recursion,
  collections at safepoints under TERN_GC_STRESS).
- The crowd-training tool (examples/crowd_tool.tern) gives the native build's bytes for a training job.
- The 32-bit build (bits=32: wasm64 code lowered to wasm32, for Safari and iPhones) passes the same tests, and its
  memory is 32-bit.

Skipped without the toolchain (tern/wasm.py `available`: Emscripten, SIMDe headers, Node 24+).
"""

import os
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
    p = subprocess.run([str(exe)], capture_output=True, check=False, text=True, timeout=300)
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
    p = subprocess.run([wasm.node(), str(js)], capture_output=True, check=False, text=True, timeout=600,
                       env={"TERN_GC_STRESS": "1", "PATH": "/usr/bin:/bin"})
    assert p.returncode == 0, p.stderr
    assert "gc chain 20000 " in p.stdout and "gc chain again ok" in p.stdout


# ------------------------------------------------------------------ programs

def interpret(src):
    """The interpreter's output and exit status, run with a deep stack (as `python -m tern` runs programs: the
    "calls" case recurses 100,000 deep)."""
    import threading

    from tern.interp import Interpreter
    from tern.runtime import TernError
    out, res = [], []

    def go():
        try:
            Interpreter(out=out.append).run(src)
            res.append(0)
        except TernError:
            res.append(1)

    old = threading.stack_size(512 << 20)
    try:
        t = threading.Thread(target=go)
        t.start()
        t.join()
    finally:
        threading.stack_size(old)
    return "".join(line + "\n" for line in out), res[0]


def on_wasm(src, tmp_path, env=None, bits=64):
    p = tmp_path / "prog.tern"
    p.write_text(src)
    js = wasm.build(src, tmp_path / "prog.js", path=p, bits=bits)
    r = subprocess.run([wasm.node(), str(js)], capture_output=True, check=False, text=True, timeout=600,
                       env={"PATH": "/usr/bin:/bin", **(env or {})})
    return r.stdout, r.returncode, r.stderr


@needs_wasm
@pytest.mark.parametrize("bits", [64, 32])
def test_libc_realpath_allocated_result_and_missing_path(tmp_path, bits):
    """Checkpoint metadata resolves paths and releases libc-owned buffers."""
    src = '''
extern {
    fn realpath(path: str, resolved: ptr) -> ptr
    fn free(p: ptr)
}
let resolved = realpath(".", ptr_null())
assert(-ptr_is_null(resolved), "existing directory resolves")
let absolute = ptr_str(resolved)
assert(starts_with(absolute, "/"), "resolved path is absolute")
free(resolved)
let missing = realpath("/tern-wasm-missing-checkpoint-parent/child", ptr_null())
assert(ptr_is_null(missing), "missing path returns null")
free(missing)
print("realpath allocation and failure passed")
'''
    out, code, err = on_wasm(src, tmp_path, bits=bits)
    assert code == 0, err
    assert out == "realpath allocation and failure passed\n"


def wasm_cases():
    from tests.test_x86 import CASES
    cases = dict(CASES)
    # no tasks on WebAssembly (one thread): the x86 case without its spawn
    cases["calls"] = CASES["calls"].replace("let t = spawn f7(1, 2, 3, 4, 5, 6, 7)", "let t = f7(1, 2, 3, 4, 5, 6, 7)") \
                                   .replace("join(t)", "t").replace("rec(100000)", "rec(5000)")
    # (the interpreter's own stack ends before 100,000 nested calls: test_deep_recursion runs that depth)
    cases.update({
        # C calling tern code: parallel-loop bodies and reductions (tern/rt_par.c through rt_wasm_call), printers
        # (rt_show_via), function values (closures)
        "callbacks": """
            type P = { x: int, y: str }
            let a = ints_zeros(100)
            parallel for i in 0..100 { a[i] = i * i }
            let s = parallel sum i in 0..100 { a[i] }
            fn twice(f, x) { return f(f(x)) }
            fn inc(x) { return x + 1 }
            let k = 7
            fn addk(x) { return x + k }
            print(s, a[99], twice(inc, 5), twice(addk, 1), format("{} {}", P { x: 1, y: "a" }, [P { x: 2, y: "b" }]))
            let xs = [5, 3, 9, 1]
            fn rev(p, q) { return q <=> p }
            sort_by(xs, rev)
            print(xs, str((1, "t")), map(xs, inc))
        """,
        # many allocations across function calls and loops: collections at the safepoints (function entries, loop
        # back-edges) must keep every live value (in the register file, the tern stack, the globals)
        "allocations": """
            fn build(n) {
                let out = []
                for i in 0..n { push(out, [str(i), format("{}", i * 3)]) }
                return out
            }
            let keep = build(2000)
            let total = 0
            for r in 0..30 {
                let tmp = build(300)
                total = total + len(tmp) + len(keep[r * 50][1]) + len(tmp[r][0])
            }
            print(total, keep[1999], len(keep))
        """,
        "tensors": """
            let w = cast(tensor([[1, 0, -1], [0, 1, 1], [-1, -1, 0], [1, 1, 1]], "trit"), "ptrit")
            let x = tensor([[3, 4, 5, 6], [-1, 2, -3, 4]], "int8")
            let y = x @ w
            print(y, tsum(cast(y, "int64")), rand32([2, 3], 7, 1))
        """,
    })
    return cases


BITS = [64, 32]  # (32: the 32-bit build)


@needs_wasm
@pytest.mark.parametrize("bits", BITS)
@pytest.mark.parametrize("name", sorted(wasm_cases()))
def test_programs_match_the_interpreter(name, bits, tmp_path):
    src = wasm_cases()[name]
    out, code, err = on_wasm(src, tmp_path, bits=bits)
    assert (out, code) == interpret(src), err


def synthetic_signatures(asm):
    """A signature table for the runtime symbols the assembly uses, without the runtime's objects: every symbol it
    calls or takes the address of and doesn't define is a function of eight int64s returning one (both translators get
    the same table, so their texts must still be the same)."""
    import re
    defined = set(re.findall(r"^\s*([A-Za-z_.$][\w.$]*):", asm, re.M))
    used = set(re.findall(r"\b(?:bl|b)\s+(_[A-Za-z]\w*)", asm)) | set(re.findall(r"(_[A-Za-z]\w*)@(?:GOT)?PAGE\b", asm))
    return {s[1:]: (("i64",) * 8, ("i64",)) for s in used - defined}


@pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs a target that runs compiled programs (the translator)")
def test_tern_translator_matches_python():
    """tern/tc/wasm.tern (the translator the builds use) writes the same C files as its reference, tern/wasm.py's
    to_c_units, byte for byte: the cases above, the crowd tool, and a program with gpu kernels."""
    from ternary.paths import ROOT
    progs = [(src, None) for src in wasm_cases().values()]
    for rel in ("examples/crowd_tool.tern", "tests/wasm_gpu_batch.tern"):
        progs.append(((ROOT / rel).read_text(), ROOT / rel))
    funcs = None
    if why is None:
        funcs, _ = wasm.runtime_symbols()
    for src, path in progs:
        asm = wasm.assembly(src, path)
        f = funcs or synthetic_signatures(asm)
        ref = wasm.to_c_units(asm, f, set())
        got = wasm.to_c_units_tern(asm, f)
        assert [n for n, _ in got] == [n for n, _ in ref]
        for (n, a), (_, b) in zip(got, ref):
            assert a == b, f"{path}: {n} differs"


@needs_wasm
@pytest.mark.parametrize("bits", BITS)
def test_gc_stress(bits, tmp_path):
    src = wasm_cases()["allocations"]
    out, code, err = on_wasm(src, tmp_path, env={"TERN_GC_STRESS": "1"}, bits=bits)
    assert (out, code) == interpret(src), err


def memory_index_bits(path):
    """32 or 64: the address width of a linked program's memory (its imported memory's limits flags)."""
    from tern.wasm import _uleb
    b = path.read_bytes()
    i = 8
    while i < len(b):
        sid, n = b[i], None
        n, j = _uleb(b, i + 1)
        if sid == 2:  # imports: module, name, kind, then the type
            cnt, k = _uleb(b, j)
            for _ in range(cnt):
                for _ in range(2):
                    ln, k = _uleb(b, k)
                    k += ln
                kind = b[k]
                k += 1
                if kind == 2:
                    return 64 if b[k] & 4 else 32
                if kind == 0:
                    _, k = _uleb(b, k)
                elif kind == 1:
                    k = wasm._limits(b, k + 1)
                elif kind == 3:
                    k += 2
                else:
                    raise ValueError(f"import kind {kind}")
        i = j + n
    raise ValueError("no imported memory")


@needs_wasm
def test_wasm32_memory(tmp_path):
    """The 32-bit build's memory has 32-bit addresses (an engine without memory64 runs it), capped at MAX_MB32; the
    default build's is 64-bit. Neither needs anything else changed: the C stays wasm64 (Binaryen lowers it)."""
    for bits in BITS:
        d = tmp_path / str(bits)
        d.mkdir()
        wasm.build('print("hi")', d / "p.js", bits=bits)
        assert memory_index_bits(d / "p.wasm") == bits
        assert ("Suspending" in (d / "p.js").read_text()) == (bits == 64)  # (JSPI: only the 64-bit build)


@needs_wasm
@pytest.mark.parametrize("bits", BITS)
def test_runtime_error_position(bits, tmp_path):
    src = "fn f(xs) {\n    return xs[5]\n}\nprint(1)\nprint(f([1, 2]))\n"
    out, code, err = on_wasm(src, tmp_path, bits=bits)
    assert out == "1\n" and code == 1
    assert "error: 2:14: index 5 out of range for length 2" in err, err  # (the line and column of xs[5], as native)


@needs_wasm
@pytest.mark.parametrize("bits", BITS)
def test_deep_recursion(bits, tmp_path):
    """Tern calls don't use WebAssembly's call stack (a function returns its callee to tern_run's loop), so recursion
    goes as deep as natively (100,000 calls, as tests/test_x86.py's "calls" case); deeper ends with the native build's message."""
    src = "fn rec(n) { if n == 0 { return 0 }; return 1 + rec(n - 1) }\nprint(rec(100000))\n"
    out, code, err = on_wasm(src, tmp_path, bits=bits)
    assert (out, code) == ("100000\n", 0), err
    src = "fn r(n) { return 1 + r(n + 1) }\nprint(r(0))\n"
    out, code, err = on_wasm(src, tmp_path, bits=bits)
    assert code == 1 and "stack overflow (recursion too deep)" in err, err


@needs_wasm
@pytest.mark.skipif(not target.RUNS_COMPILED, reason="needs a target that runs compiled programs (the native side)")
@pytest.mark.parametrize("bits", BITS)
def test_crowd_job_matches_native(bits, tmp_path):
    """A training job (crowd_tool replay) on WebAssembly gives the native tool's bytes, so a coordinator can verify a
    browser's result by replaying it natively (docs/crowd_training.md)."""
    import numpy as np

    from tern.compiler import build
    from ternary.paths import ROOT
    rng = np.random.default_rng(0)
    proj = rng.standard_normal((784, 10))
    for name, n in (("tr", 300), ("te", 100)):
        x = rng.integers(0, 128, (n, 784)).astype(np.int8)
        np.save(tmp_path / f"x{name}.npy", x)
        np.save(tmp_path / f"y{name}.npy", np.argmax(x.astype(np.float64) @ proj, 1).astype(np.int64))
    prog = ROOT / "examples" / "crowd_tool.tern"
    js = wasm.build(prog.read_text(), tmp_path / "crowd_tool.js", path=prog, bits=bits)
    exe = tmp_path / "crowd_tool"
    build(prog.read_text(), str(exe), prog)
    subprocess.run([str(exe), "init", "2", "32", "32", "5", "3", str(tmp_path / "c0.txt")], check=True)
    (tmp_path / "job.txt").write_text("steps 6\ndseed 11\nuseed 12\nt0 0\ntotal 60\n")
    args = ["replay", str(tmp_path / "c0.txt"), str(tmp_path / "job.txt"), str(tmp_path)]
    subprocess.run([str(exe), *args, str(tmp_path / "native.txt")], check=True)
    r = subprocess.run([wasm.node(), str(js), *args, str(tmp_path / "wasm.txt")], capture_output=True, check=False, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "wasm.txt").read_bytes() == (tmp_path / "native.txt").read_bytes()


# ------------------------------------------------------------------ WebGPU

CHROMIUM_WEBGPU = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=swiftshader",
                   "--use-webgpu-adapter=swiftshader"]  # (SwiftShader: a software Vulkan, so this runs without a GPU)


def node_playwright():
    import shutil
    node = shutil.which("node")
    if not node:
        return None
    r = subprocess.run([node, "-e", "require('playwright')"], capture_output=True, check=False, timeout=60)
    return node if r.returncode == 0 else None


def in_chromium(tmp_path, js, calls):
    """Load js (an env="web" build in tmp_path, or a plain script) in headless Chromium on SwiftShader's WebGPU, served
    cross-origin isolated, and run each of calls (JavaScript expressions, on runIt for a build) in turn: their
    results, from JSON."""
    import json
    import threading
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    from ternary.paths import ROOT

    node = node_playwright()
    if node is None:
        pytest.skip("needs Node.js with playwright (and its Chromium)")
    (tmp_path / "page.html").write_text(f"""<!doctype html><script src="{js}"></script><script>
window.runIt = async (useGpu, env) => {{
  const lines = [], errs = [];
  const mod = await TernProgram({{noInitialRun: true, print: t => lines.push(t), printErr: t => errs.push(t),
                                 tern_env: env || {{}}}});
  const gpu = useGpu ? await mod.ternGPU.init() : false;
  let code;
  try {{ code = await mod.callMain([]); }} catch (e) {{ code = String(e); }}
  return {{code, gpu, reason: mod.ternGPU.reason, calls: mod.ternGPU.calls, launches: mod.ternGPU.launches || 0,
          subgroups: mod.ternGPU.subgroupSizes, out: lines.join('\\n') + '\\n', err: errs.join('\\n')}};
}};
</script>""")

    class H(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(tmp_path), **k)

        def end_headers(self):  # cross-origin isolated: the runtime's threads
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
            super().end_headers()

        def log_message(self, *a):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    script = tmp_path / "drive.js"
    script.write_text(f"""
const {{ chromium }} = require('playwright');
(async () => {{
  const b = await chromium.launch({{args: {json.dumps(CHROMIUM_WEBGPU)}, timeout: 120000,
                                    executablePath: {json.dumps(os.environ.get("TERN_CHROMIUM") or None)} || undefined}});
  const p = await b.newPage();
  await p.goto('http://127.0.0.1:{port}/page.html');
  const out = [];
  for (const c of {json.dumps(calls)}) out.push(await p.evaluate(c));
  console.log(JSON.stringify(out));
  await b.close();
}})();
""")
    try:
        r = subprocess.run([node, str(script)], capture_output=True, check=False, text=True, timeout=900, cwd=ROOT)
        assert r.returncode == 0, r.stderr[-2000:]
        return json.loads(r.stdout.strip().splitlines()[-1])
    finally:
        httpd.shutdown()


@needs_wasm
def test_webgpu_matmuls(tmp_path):
    """Integer matmuls on WebGPU (tern/wasm_webgpu.js, through JSPI) give the CPU's int64 results, bit for bit."""
    from ternary.paths import ROOT

    prog = ROOT / "tests" / "wasm_gpu_mm.tern"
    wasm.build(prog.read_text(), tmp_path / "mm.js", path=prog, env="web")
    env = "{TERN_WEBGPU_MIN: '0'}"
    g, c = in_chromium(tmp_path, "mm.js", [f"runIt(true, {env})", f"runIt(false, {env})"])
    if not g["gpu"]:
        pytest.skip(f"no WebGPU device in this Chromium: {g['reason']}")
    assert g["code"] == 0 and c["code"] == 0
    assert g["calls"] >= 19 and c["calls"] == 0, g["calls"]  # (every product went to the GPU: int8, trits, int64 limbs)
    assert g["out"] == c["out"] == interpret(prog.read_text())[0]


@needs_wasm
def test_webgpu_softfloat(tmp_path):
    """The WGSL prelude's soft floats (tern/gpuk_wgsl.py: float32 as its bits, every operation in integers) give
    IEEE 754 binary32 results bit for bit, on any device: + - * / sqrt, float16 rounding and bits, compares, min / max,
    conversions to and from 32- and 64-bit integers, on random and edge-case bit patterns (tests/webgpu_softfloat.js:
    JavaScript's IEEE arithmetic is the reference); / and sqrt also with the device's estimates spoiled."""
    import shutil

    from tern import gpuk_wgsl
    from ternary.paths import ROOT

    (tmp_path / "prelude.wgsl").write_text(gpuk_wgsl.PRELUDE)
    # / and sqrt start from the device's float estimate: exact anyway when it is off a little (the correction steps)
    # or a lot (the fallback loops), as a device outside WGSL's 2.5 ulp would be
    div_est = "var q = u32(fa / fb * bitcast<f32>((127u + s) << 23u));"
    sqrt_est = "var q = u32(sqrt(fm) * 47453132.0);"
    assert div_est in gpuk_wgsl.PRELUDE and sqrt_est in gpuk_wgsl.PRELUDE
    for name, f in (("off_little", "1.00003"), ("off_lot", "1.5")):
        (tmp_path / f"{name}.wgsl").write_text(gpuk_wgsl.PRELUDE.replace(div_est, div_est.replace("fa / fb", f"fa / fb * {f}"))
                                               .replace(sqrt_est, sqrt_est.replace("47453132.0", f"47453132.0 * {f}")))
    shutil.copy(ROOT / "tests" / "webgpu_softfloat.js", tmp_path / "sf.js")
    res = in_chromium(tmp_path, "sf.js", ["softfloat(100000, 1)", "softfloat(100000, 2)",
                                          "softfloat(30000, 3, 'off_little.wgsl')", "softfloat(30000, 4, 'off_lot.wgsl')"])
    if res[0].get("nogpu"):
        pytest.skip("no WebGPU device in this Chromium")
    for r in res:
        assert not r.get("errs"), r["errs"]
        assert r["nf"] == 0, r["fails"]


def immh_wg_cases(rng):
    """immh_wg launches with their numpy results: [{name, A, B (half bits, two per u32), C0, R, RA, CE, RK (int64 as
    word pairs), scal (the launch's scalar words), grid, want (C), sat (SAT[0], SAT[1])}]: every mode, beta, a K split,
    the pair code's limb rows (kp) and its one-pass values (|A| <= 2025), saturation."""
    import numpy as np

    p64 = lambda x: -(-x // 64) * 64
    w64 = lambda v: [int(v) & 0xffffffff, (int(v) >> 32) & 0xffffffff]
    lim31 = 2147483647

    def rshr(v, s):
        s = np.asarray(s, np.int64)
        return np.where(s > 0, (v + (np.int64(1) << np.maximum(s - 1, 0))) >> s, v)

    def half_words(a):
        b = a.astype(np.float16).view(np.uint16).ravel()
        return (np.append(b, 0) if len(b) % 2 else b).view(np.uint32).tolist()

    def case(name, M, N, K, mode, beta, sp, kc, s1=0, s2=0, lim=0, kp=0, bk=None, hi=127, rk=(2, 30)):
        bk = bk or K
        A8, B8 = rng.integers(-hi, hi + 1, (M, K)), rng.integers(-127, 128, (bk, N))
        lda, ldb = (2 * kp if kp else p64(K)), p64(N)
        A = np.zeros((p64(M), lda))
        A[:M, :K] = A8
        B = np.zeros((p64(bk), ldb))
        B[:bk, :N] = B8
        Bk = np.concatenate([B8, np.zeros((kp - bk, N), int)] * 2) if kp else B8   # row k of the product's B
        RA, CE, RK = rng.integers(1, 1 << 20, M), rng.integers(1, 1 << 20, N), rng.integers(*rk, M)
        R = rng.integers(-2_000_000_000, 2_000_000_000, M * N * sp)
        C, sat = R.copy() if beta else np.zeros(M * N * sp, np.int64), [0, 0]
        for z in range(sp):
            k0, k1 = z * kc * 8, min(-(-K // 8) * 8, (z + 1) * kc * 8)
            a = A8[:, k0:k1] @ Bk[k0:k1] if k0 < K else np.zeros((M, N), np.int64)
            if mode == 0:
                C[z * M * N:(z + 1) * M * N] = a.ravel()
                continue
            j = 1 if mode == 1 else 0
            y = rshr(a * rshr(RA[:, None] * CE[None, :], s1), s2) if mode == 1 else rshr(a * RA[:, None], 40 - RK[:, None])
            bound = lim if mode == 1 else lim31
            sat[j] += int((abs(y) > bound).sum())
            y = np.clip(y, -bound, bound)
            if beta:
                y = R[:M * N].reshape(M, N) + y
                sat[j] += int((abs(y) > lim31).sum())
                y = np.clip(y, -lim31, lim31)
            C[:M * N] = y.ravel()
        return dict(name=name, A=half_words(A), B=half_words(B), C0=C.tolist() if beta else [0] * (M * N * sp),
                    R=R.astype(np.int32).tolist(), RA=[x for v in RA for x in w64(v)], CE=[x for v in CE for x in w64(v)],
                    RK=[x for v in RK for x in w64(v)],
                    scal=[M, N, K, kp, mode, beta, kc, *w64(s1), *w64(s2), *w64(lim), lda, ldb, 0, N, 1, M * N, 128],
                    grid=[p64(N) // 64, p64(M) // 64, sp], want=C.astype(np.int32).tolist(), sat=sat)

    return [case("mode0", 70, 72, 1100, 0, 0, 1, 138), case("mode0 split", 70, 72, 1100, 0, 0, 3, 47),
            case("mode1", 70, 72, 1100, 1, 0, 1, 138, s1=20, s2=22, lim=30000),
            case("mode1 beta", 70, 72, 1100, 1, 1, 1, 138, s1=20, s2=6, lim=2_000_000_000),
            case("mode2", 70, 72, 1100, 2, 0, 1, 138, rk=(30, 38)), case("mode2 beta", 70, 72, 1100, 2, 1, 1, 138, rk=(30, 38)),
            case("limbs", 70, 72, 128, 0, 0, 1, 16, kp=64, bk=40), case("pair code", 130, 200, 520, 0, 0, 1, 65, hi=2025)]


def test_webgpu_immh_wg(tmp_path):
    """examples/hybrid_int_kernels.tern immh_wg (the GEMM tern/wasm_webgpu.js runs in immh's place with TERN_WEBGPU_WG=1,
    or where immh's subgroups can't run) as WGSL on a WebGPU device (SwiftShader here) equals numpy's integers: outputs
    and saturation counts (tests/webgpu_immh_wg.js). tests/test_hybrid_int.py checks it against immh in the simulation."""
    import json
    import shutil

    import numpy as np

    from tern import gpuk_wgsl
    from ternary.paths import ROOT

    got = {}

    def hook(prog):
        got["src"] = gpuk_wgsl.source(prog, prefix="tk_")
        return got["src"]

    saved, path = compiler.GPU_SOURCE, os.environ.get("TERN_PATH")
    compiler.GPU_SOURCE, os.environ["TERN_PATH"] = hook, str(ROOT / "examples")
    try:
        prog = ROOT / "tests" / "hybrid_int_gemm_wg_check.tern"
        compiler.compile_source(prog.read_text(), path=prog)
    finally:
        compiler.GPU_SOURCE = saved
        if path is None:
            del os.environ["TERN_PATH"]
        else:
            os.environ["TERN_PATH"] = path
    mod = next(p for p in got["src"].split("//#tern-module ") if p.startswith("tk_hybrid_int_kernels_immh_wg\n"))
    assert " simd=0 " in mod.splitlines()[1]
    (tmp_path / "immh_wg.wgsl").write_text("// " + mod)
    cases = immh_wg_cases(np.random.default_rng(3))
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    shutil.copy(ROOT / "tests" / "webgpu_immh_wg.js", tmp_path / "wg.js")
    res = in_chromium(tmp_path, "wg.js", ["immhWg('immh_wg.wgsl', 'cases.json')"])[0]
    if res[0].get("nogpu"):
        pytest.skip("no WebGPU device in this Chromium")
    assert not res[0].get("error"), res[0]["error"]
    assert [r["name"] for r in res] == [c["name"] for c in cases]
    for r in res:
        assert r["bad"] is None and r["sat"] == r["want_sat"], r
    assert all(r["sat"] != [0, 0] for r in res if r["name"].startswith(("mode1", "mode2")))


KERNEL_PROGRAMS = {"wasm_gpu_kernels.tern": None, "gpu_kernels.tern": "simd", "gpu_ptx_paths.tern": "ctl"}
# (the kernel with simd_* operations in each)

LANES = """
gpu kernel lanes(a: buf[int64], out: buf[int64]) group 64 {
    let i = global_id()
    out[i] = simd_sum(a[i])
}
let a = zeros("int64", [64])
for i in 0..64 { a[i] = i * 3 - 7 }
let out = zeros("int64", [64])
launch(lanes, 1, a, out)
print(out)
"""


@needs_wasm
@pytest.mark.parametrize("name", sorted(KERNEL_PROGRAMS))
def test_webgpu_gpu_kernels(name, tmp_path):
    """tern's `gpu kernel`s on WebGPU (tern/gpuk_wgsl.py's WGSL: 64-bit integers as pairs of u32, soft floats, narrow
    buffers through atomics, matrices in integers) print the interpreter's output, bit for bit. A kernel with simd_*
    operations needs 32-lane subgroups: on another device (SwiftShader's are 4) its launch must fail with the
    runtime's message, and the program is checked without it."""
    import re

    from ternary.paths import ROOT

    path = ROOT / "tests" / name
    src = path.read_text()
    k = KERNEL_PROGRAMS[name]
    probe = tmp_path / "probe"
    probe.mkdir()
    wasm.build(LANES, probe / "lanes.js", env="web")
    (s,) = in_chromium(probe, "lanes.js", ["runIt(true)"])
    if not s["gpu"]:
        pytest.skip(f"no WebGPU device in this Chromium: {s['reason']}")
    lanes32 = s["subgroups"] == "32..32"
    if lanes32:
        assert s["code"] == 0 and s["out"] == interpret(LANES)[0], s["err"][-2000:]
    else:
        assert s["code"] != 0 and "launch lanes: its simdgroup operations need subgroups of exactly 32 lanes" in s["err"]
        if k:  # without that kernel's launch and the prints of its results
            lines = src.split("\n")
            at = next(i for i, ln in enumerate(lines) if re.match(rf"launch\({k}\b", ln))
            end = at + 1
            while end < len(lines) and re.match(r"(for .*\{ )?print\(", lines[end]):
                end += 1
            src = "\n".join(lines[:at] + lines[end:])
    wasm.build(src, tmp_path / "k.js", path=path, env="web")
    (g,) = in_chromium(tmp_path, "k.js", ["runIt(true)"])
    assert g["code"] == 0, g["err"][-2000:]
    assert g["launches"] >= 4
    assert g["out"] == interpret(src)[0]


@needs_wasm
def test_webgpu_batches(tmp_path):
    """gpu kernel launches in GPU batches on WebGPU (tern/rt_wasm.c, tern/wasm_webgpu.js: device copies of the tensors
    reused across a batch's launches, one wait at its end): chains, views beside their whole tensor, the read and write
    barriers inside a batch, narrow views at odd offsets, a 10-buffer kernel (and its packed module, forced), launches
    outside batches; device copies dropped at each batch's end, and kept across batches (TERN_GPU_RESIDENT=1). The
    interpreter's output, bit for bit."""
    from ternary.paths import ROOT

    path = ROOT / "tests" / "wasm_gpu_batch.tern"
    src = path.read_text()
    wasm.build(src, tmp_path / "b.js", path=path, env="web")
    runs = in_chromium(tmp_path, "b.js", ["runIt(true)", "runIt(true, {TERN_GPU_RESIDENT: '1'})",
                                           "runIt(true, {TERN_WEBGPU_PACK: '1'})",
                                           "runIt(true, {TERN_GPU_RESIDENT: '1', TERN_WEBGPU_PACK: '1'})"])
    if not runs[0]["gpu"]:
        pytest.skip(f"no WebGPU device in this Chromium: {runs[0]['reason']}")
    want = interpret(src)[0]
    for r in runs:
        assert r["code"] == 0, r["err"][-2000:]
        assert r["launches"] >= 25
        assert r["out"] == want
