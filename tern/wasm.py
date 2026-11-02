"""The WebAssembly target (docs/wasm.md): wasm64 (64-bit memory, so the C runtime's structs have the layout the
compiled code expects), built with Emscripten, run by browsers and Node 24+.

Step 1, here: the C runtime built for wasm64 (`runtime_objects`) and linked with C code (`link`). The translator from
the compilers' ARM64 assembly to WebAssembly, as tern/x86.py does for x86-64, comes next; tern/rt_wasm.c already
holds its side of the runtime (the register file, the trampolines C calls tern code through, rt_call_closure).

Toolchain: TERN_EMCC (default /opt/emsdk/install/emscripten/emcc) with EM_CONFIG / TERN_EM_CONFIG
(default /opt/emsdk/em_config), and TERN_WASM_NODE (default: the first of /opt/node24/bin/node, `node`) to run
programs. SIMDe (/usr/include/simde, or TERN_SIMDE_INCLUDE: the directory holding simde/) gives the NEON kernels
their WebAssembly SIMD versions.
"""

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
EMCC = os.environ.get("TERN_EMCC", "/opt/emsdk/install/emscripten/emcc")
EM_CONFIG = os.environ.get("TERN_EM_CONFIG", os.environ.get("EM_CONFIG", "/opt/emsdk/em_config"))
CACHE = Path(os.environ.get("TERN_RUNTIME_CACHE", Path(tempfile.gettempdir()) / "tern-runtime-cache")) / "wasm64"

# the runtime for WebAssembly: Linux's (no Metal: rt_nogpu.c; CUDA and the page-locked heap find no driver) without rt_x86.c, plus
# rt_wasm.c
RUNTIME = ["rt.c", "rt_tvec.c", "rt_numbers.c", "rt_gc.c", "rt_train.c", "rt_int.c", "rt_par.c", "rt_ffi.c",
           "rt_conc.c", "rt_std.c", "rt_dp.c", "rt_int_params.c", "rt_int_step.c", "rt_tensor.c", "rt_tensor_gpu.c",
           "rt_nogpu.c", "rt_cuda.c", "rt_pinheap.c", "rt_wasm.c"]
CFLAGS = ["-sMEMORY64=1", "-msimd128", "-O2", "-fsigned-char"]
LINK_FLAGS = ["-sMEMORY64=1", "-sALLOW_MEMORY_GROWTH=1", "-sMAXIMUM_MEMORY=16GB", "-sSTACK_SIZE=8MB",
              "-sEXIT_RUNTIME=1", "-sENVIRONMENT=node,web,worker", "-sDEFAULT_LIBRARY_FUNCS_TO_INCLUDE=$ENV",
              "--pre-js", str(HERE / "wasm_pre.js"), "-lm"]


def node():
    """A Node.js that runs wasm64 (24 or later), or None."""
    for n in (os.environ.get("TERN_WASM_NODE"), "/opt/node24/bin/node", shutil.which("node")):
        if n and Path(n).exists():
            try:
                v = subprocess.run([n, "--version"], capture_output=True, text=True, timeout=30).stdout
                if int(v.strip().lstrip("v").split(".")[0]) >= 24:
                    return n
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
    return None


def simde_include():
    """A directory holding simde/ and nothing of the host's libc (the host's /usr/include must not be on the path)."""
    d = os.environ.get("TERN_SIMDE_INCLUDE")
    if d:
        return d
    src = Path("/usr/include/simde")
    if not src.is_dir():
        return None
    inc = CACHE / "simde-include"
    inc.mkdir(parents=True, exist_ok=True)
    link = inc / "simde"
    if not link.exists():
        link.symlink_to(src)
    return str(inc)


def available():
    """Why the WebAssembly target can't build or run here, or None if it can."""
    if not Path(EMCC).exists():
        return f"no Emscripten at {EMCC} (TERN_EMCC)"
    if not Path(EM_CONFIG).exists():
        return f"no Emscripten config at {EM_CONFIG} (TERN_EM_CONFIG)"
    if simde_include() is None:
        return "no SIMDe headers (apt install libsimde-dev, or TERN_SIMDE_INCLUDE)"
    if node() is None:
        return "no Node.js 24+ (TERN_WASM_NODE) to run wasm64"
    return None


def _env():
    return {**os.environ, "EM_CONFIG": EM_CONFIG}


def emcc(*args):
    subprocess.run([EMCC, *map(str, args)], check=True, env=_env())


def _emcc_version():
    return subprocess.run([EMCC, "--version"], capture_output=True, text=True, env=_env()).stdout.split("\n")[0]


def runtime_objects():
    """The runtime's objects for wasm64, cached by a hash of each source (with its includes), the flags and emcc."""
    from .compiler import local_includes

    flags = CFLAGS + ["-isystem", simde_include()]
    ver = _emcc_version()
    out = []
    for name in RUNTIME:
        src = HERE / name
        deps = b"".join(d.read_bytes() for d in sorted(local_includes(src)))
        key = hashlib.sha256(src.read_bytes() + deps + " ".join(flags).encode() + ver.encode()).hexdigest()[:16]
        obj = CACHE / f"{src.stem}-{key}.o"
        if not obj.exists():
            CACHE.mkdir(parents=True, exist_ok=True)
            tmp = obj.with_name(f"{obj.name}.{os.getpid()}.tmp")
            emcc(*flags, "-c", "-o", tmp, src)
            os.replace(tmp, obj)
        out.append(obj)
    return out


def link(sources, out, extra=()):
    """C sources (or objects) linked with the runtime into out (.js + .wasm, or .html / .mjs by out's suffix)."""
    objs = []
    for s in map(Path, sources):
        if s.suffix == ".c":
            o = Path(out).with_name(s.stem + ".wasm.o")
            emcc(*CFLAGS, "-isystem", simde_include(), "-c", "-o", o, s)
            objs.append(o)
        else:
            objs.append(s)
    emcc(*objs, *runtime_objects(), *LINK_FLAGS, *extra, "-o", out)
    return Path(out)


def run(js, *args, timeout=600):
    """Run a linked program (its .js) under Node: (exit code, stdout, stderr)."""
    p = subprocess.run([node(), str(js), *map(str, args)], capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr
