"""The WebAssembly target (docs/wasm.md): wasm64 (64-bit memory, so the C runtime's structs have the layout the
compiled code expects), built with Emscripten, run by browsers and Node 24+.

The C runtime is built for wasm64 (`runtime_objects`). A tern program is compiled to ARM64 assembly by the compiler,
translated to C here (`to_c`, as tern/x86.py translates it to x86-64), and the C is linked with the runtime by
Emscripten (`build`, `link`). tern/rt_wasm.c holds the runtime's side: the register file, the tern stack, the
trampolines C calls tern code through.

    uv run python -m tern.wasm prog.tern --run [args]     # build prog.js + prog.wasm next to prog.tern, run under Node
    uv run python -m tern.wasm prog.tern --web -o out.js  # for a browser page (in-memory files, TernProgram())

Toolchain: TERN_EMCC (default /opt/emsdk/install/emscripten/emcc) with EM_CONFIG / TERN_EM_CONFIG
(default /opt/emsdk/em_config), and TERN_WASM_NODE (default: the first of /opt/node24/bin/node, `node`) to run
programs. SIMDe (/usr/include/simde, or TERN_SIMDE_INCLUDE: the directory holding simde/) gives the NEON kernels
their WebAssembly SIMD versions.
"""

import hashlib
import os
import re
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
# TERN_WASM_OPT: the optimization level (default -O3); a big program (one dispatcher function, e.g. 29 MB of C for
# examples/hybrid_int_train.tern) can take hours at -O3, -O1 minutes
CFLAGS = ["-sMEMORY64=1", "-msimd128", os.environ.get("TERN_WASM_OPT", "-O3"), "-fsigned-char", "-pthread",
          "-Wno-pass-failed"]
LINK_FLAGS = ["-sMEMORY64=1", "-pthread", "-sPTHREAD_POOL_SIZE=8", "-sDEFAULT_PTHREAD_STACK_SIZE=2MB", "-sINITIAL_MEMORY=64MB", "-sALLOW_MEMORY_GROWTH=1", "-sMAXIMUM_MEMORY=16GB", "-sSTACK_SIZE=8MB",
              "-sEXIT_RUNTIME=1", "-sDEFAULT_LIBRARY_FUNCS_TO_INCLUDE=$ENV,$UTF8ToString,$stringToUTF8",
              "-sJSPI=1", "--pre-js", str(HERE / "wasm_pre.js"), "--pre-js", str(HERE / "wasm_webgpu.js"), "-lm"]
# (JSPI: the runtime waits for WebGPU's promises, tern/wasm_webgpu.js; Chrome 137+, Node 24)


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
    if os.environ.get("TERN_WASM_HEAP_MB"):  # the collector's heap (tern/rt_gc.c RT_WASM_HEAP_MB, default 512)
        flags += [f"-DRT_WASM_HEAP_MB={int(os.environ['TERN_WASM_HEAP_MB'])}"]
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


# where a linked program runs: "node" reads and writes the real file system (tests, tools); "web" (a browser page or
# worker) has Emscripten's in-memory file system, which the page fills and reads
ENV_FLAGS = {"node": ["-sENVIRONMENT=node", "-sNODERAWFS=1"], "web": ["-sENVIRONMENT=web,worker", "-sMODULARIZE=1", "-sEXIT_RUNTIME=0",
                                                                      "-sEXPORT_NAME=TernProgram", "-sINVOKE_RUN=0",
                                                                      "-sEXPORTED_RUNTIME_METHODS=FS,callMain",
                                                                      # Emscripten's default list plus mainScriptUrlOrBlob and wasmBinary
                                                                      # (train_worker.js gives it: the pthreads' script),
                                                                      # which Emscripten >= 5 no longer accepts by default
                                                                      "-sINCOMING_MODULE_JS_API=ENVIRONMENT,arguments,"
                                                                      "canvas,dynamicLibraries,elementPointerLock,"
                                                                      "instantiateWasm,locateFile,monitorRunDependencies,"
                                                                      "noExitRuntime,noInitialRun,onAbort,onExit,"
                                                                      "onRuntimeInitialized,postRun,preInit,preRun,print,"
                                                                      "printErr,setStatus,statusMessage,stderr,stdin,stdout,"
                                                                      "thisProgram,wasm,websocket,mainScriptUrlOrBlob,wasmBinary,"
                                                                      "wasmMemory"]}


def link(sources, out, extra=(), env="node", cflags=()):
    """C sources (or objects) linked with the runtime into out (.js + .wasm)."""
    objs = []
    for s in map(Path, sources):
        if s.suffix == ".c":
            o = Path(out).with_name(s.stem + ".wasm.o")
            emcc(*CFLAGS, *cflags, "-isystem", simde_include(), "-c", "-o", o, s)
            objs.append(o)
        else:
            objs.append(s)
    emcc(*objs, *runtime_objects(), *LINK_FLAGS, *ENV_FLAGS[env], *extra, "-o", out)
    return Path(out)


def run(js, *args, timeout=600):
    """Run a linked program (its .js) under Node: (exit code, stdout, stderr)."""
    p = subprocess.run([node(), str(js), *map(str, args)], capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


# ------------------------------------------------------------------ the runtime's signatures, from its objects

VALTYPE = {0x7F: "i32", 0x7E: "i64", 0x7D: "f32", 0x7C: "f64", 0x7B: "v128"}


def _uleb(b, i):
    r = s = 0
    while True:
        x = b[i]
        i += 1
        r |= (x & 0x7F) << s
        s += 7
        if x < 0x80:
            return r, i


def _limits(b, i):
    flags = b[i]
    _, i = _uleb(b, i + 1)
    if flags & 1:
        _, i = _uleb(b, i)
    return i


def object_symbols(path):
    """A WebAssembly object's defined (non-local) symbols: ({function name: (params, results)}, {data names})."""
    b = Path(path).read_bytes()
    if b[:4] != b"\0asm":
        raise ValueError(f"{path}: not a WebAssembly object")
    types, imported, defined, funcs, data = [], [], [], {}, set()
    i = 8
    while i < len(b):
        sid = b[i]
        size, i = _uleb(b, i + 1)
        end = i + size
        if sid == 1:  # types
            n, j = _uleb(b, i)
            for _ in range(n):
                assert b[j] == 0x60
                np_, j = _uleb(b, j + 1)
                params = tuple(VALTYPE[b[j + k]] for k in range(np_))
                j += np_
                nr, j = _uleb(b, j)
                results = tuple(VALTYPE[b[j + k]] for k in range(nr))
                j += nr
                types.append((params, results))
        elif sid == 2:  # imports
            n, j = _uleb(b, i)
            for _ in range(n):
                for _ in range(2):  # module, field
                    ln, j = _uleb(b, j)
                    j += ln
                kind = b[j]
                j += 1
                if kind == 0:
                    t, j = _uleb(b, j)
                    imported.append(t)
                elif kind == 1:
                    j = _limits(b, j + 1)
                elif kind == 2:
                    j = _limits(b, j)
                elif kind == 3:
                    j += 2
                elif kind == 4:
                    _, j = _uleb(b, j + 1)
        elif sid == 3:  # functions
            n, j = _uleb(b, i)
            for _ in range(n):
                t, j = _uleb(b, j)
                defined.append(t)
        elif sid == 0:  # custom: the linking section's symbol table
            ln, j = _uleb(b, i)
            name = b[j:j + ln].decode()
            j += ln
            if name == "linking":
                _, j = _uleb(b, j)  # version
                while j < end:
                    sub = b[j]
                    sz, j = _uleb(b, j + 1)
                    send = j + sz
                    if sub == 8:  # WASM_SYMBOL_TABLE
                        n, k = _uleb(b, j)
                        for _ in range(n):
                            kind = b[k]
                            flags, k = _uleb(b, k + 1)
                            undefined, explicit, local = flags & 0x10, flags & 0x40, flags & 0x02
                            if kind in (0, 2, 4, 5):
                                idx, k = _uleb(b, k)
                                nm = None
                                if not undefined or explicit:
                                    ln2, k = _uleb(b, k)
                                    nm = b[k:k + ln2].decode()
                                    k += ln2
                                if kind == 0 and not undefined and not local and nm:
                                    funcs[nm] = types[defined[idx - len(imported)]]
                            elif kind == 1:
                                ln2, k = _uleb(b, k)
                                nm = b[k:k + ln2].decode()
                                k += ln2
                                if not undefined:
                                    for _ in range(3):
                                        _, k = _uleb(b, k)
                                    if not local:
                                        data.add(nm)
                            elif kind == 3:
                                _, k = _uleb(b, k)
                    j = send
        i = end
    return funcs, data


def runtime_symbols():
    """{function: (params, results)} and {data symbols} of the whole runtime (tern/rt_wasm.c's included)."""
    funcs, data = {}, set()
    for o in runtime_objects():
        f, d = object_symbols(o)
        funcs.update(f)
        data |= d
    funcs.update({k: v for k, v in LIBC_FUNCS.items() if k not in funcs})
    return funcs, data


# C library functions that programs declare themselves with extern "C" (tern/ffi.py): Emscripten's libc has them
LIBC_FUNCS = {"setenv": (("i64", "i64", "i32"), ("i32",)), "mkdir": (("i64", "i32"), ("i32",)),
              "rename": (("i64", "i64"), ("i32",)), "rmdir": (("i64",), ("i32",)), "remove": (("i64",), ("i32",))}


# ------------------------------------------------------------------ the translation: ARM64 assembly -> C

CTYPE = {"i32": "int32_t", "i64": "int64_t", "f32": "float", "f64": "double"}


def mangle(s):
    """A C identifier part for an assembly symbol: letters and digits as they are, _ doubled, others _xHH."""
    return "".join(c if c.isalnum() else "__" if c == "_" else f"_x{ord(c):02x}" for c in s)


def _ival(s):
    s = s.strip()
    return int(s, 0) if not s.startswith("-") else -int(s[1:], 0)


def _imm(s):
    s = s.strip()
    if not s.startswith("#"):
        raise ValueError(f"immediate {s!r}")
    return _ival(s[1:])


def _unescape(s):
    """The bytes of an assembler string literal's body (GNU as escapes)."""
    out, i = bytearray(), 0
    simple = {"n": 10, "t": 9, "r": 13, "b": 8, "f": 12, '"': 34, "\\": 92, "'": 39}
    raw = s.encode()
    while i < len(raw):
        c = raw[i]
        if c != 92:
            out.append(c)
            i += 1
            continue
        e = chr(raw[i + 1])
        if e in simple:
            out.append(simple[e])
            i += 2
        elif e == "x":
            j = i + 2
            while j < len(raw) and chr(raw[j]) in "0123456789abcdefABCDEF":
                j += 1
            out.append(int(raw[i + 2:j], 16) & 255)
            i = j
        elif e in "01234567":
            j = i + 1
            while j < len(raw) and j < i + 4 and chr(raw[j]) in "01234567":
                j += 1
            out.append(int(raw[i + 1:j], 8) & 255)
            i = j
        else:
            raise ValueError(f"string escape \\{e}")
    return bytes(out)


COND = {"eq": "fZ", "ne": "!fZ", "hs": "fC", "cs": "fC", "lo": "!fC", "cc": "!fC", "mi": "fN", "pl": "!fN",
        "vs": "fV", "vc": "!fV", "hi": "(fC && !fZ)", "ls": "(!fC || fZ)", "ge": "(fN == fV)", "lt": "(fN != fV)",
        "gt": "(!fZ && fN == fV)", "le": "(fZ || fN != fV)", "al": "1"}
INV = {"eq": "ne", "ne": "eq", "hs": "lo", "lo": "hs", "cs": "cc", "cc": "cs", "mi": "pl", "pl": "mi", "vs": "vc",
       "vc": "vs", "hi": "ls", "ls": "hi", "ge": "lt", "lt": "ge", "gt": "le", "le": "gt"}

PRELUDE = r"""// Generated by tern/wasm.py from the compiler's ARM64 assembly: one C function per tern function, the ARM registers
// in tern/rt_wasm.c's register file (x31 is the tern stack's sp), NZCV in locals. docs/wasm.md.
#include <stdint.h>
#include <string.h>
#include <math.h>
typedef uint64_t U;
typedef int64_t I;
extern int64_t tern_wr[];
extern uint64_t tern_wv[];
extern volatile int rt_gc_stop;
extern const char *tern_stack_limit;
void rt_gc_safepoint(void);
void rt_wasm_overflow(void);
int64_t rt_wasm_stack_top(void);
void rt_wasm_bad_call(int64_t target);
#define TERN_FN_TAG ((U)0x7e57 << 48)  // a tern function's address: TERN_FN_TAG | its index (tern/rt_wasm.c)
#define X(n) tern_wr[n]
#define LD(T, a) ({ T t_; memcpy(&t_, (const void *)(uintptr_t)(a), sizeof t_); t_; })
#define ST(T, a, v) ({ T t_ = (T)(v); memcpy((void *)(uintptr_t)(a), &t_, sizeof t_); })
static inline double GD(int n) { double d; memcpy(&d, &tern_wv[2 * n], 8); return d; }
static inline void SD(int n, double d) { memcpy(&tern_wv[2 * n], &d, 8); tern_wv[2 * n + 1] = 0; }
static inline float GS(int n) { float f; memcpy(&f, &tern_wv[2 * n], 4); return f; }
static inline void SS(int n, float f) { tern_wv[2 * n] = 0; tern_wv[2 * n + 1] = 0; memcpy(&tern_wv[2 * n], &f, 4); }
static inline I sdiv64(I a, I b) { return b == 0 ? 0 : (a == INT64_MIN && b == -1) ? a : a / b; }
static inline int32_t sdiv32(int32_t a, int32_t b) { return b == 0 ? 0 : (a == INT32_MIN && b == -1) ? a : a / b; }
static inline U udiv64(U a, U b) { return b == 0 ? 0 : a / b; }
static inline I fcvtzs64(double d) { return d != d ? 0 : d >= 9223372036854775807.0 ? INT64_MAX : d <= -9223372036854775808.0 ? INT64_MIN : (I)d; }
#define ENTER() do { \
    if (__builtin_expect((const char *)(uintptr_t)X(31) < tern_stack_limit, 0)) rt_wasm_overflow(); \
    if (__builtin_expect(rt_gc_stop, 0)) rt_gc_safepoint(); } while (0)
"""


class ToC:
    """One program's translation (to_c)."""

    def __init__(self, asm, funcs, data_syms):
        from .x86 import parse
        self.cfuncs, self.cdata = funcs, data_syms
        self.fzk = "\n".join(l[len("// FZK "):] for l in asm.splitlines() if l.startswith("// FZK "))
        # the functions the fused kernels' C defines (data refers to them: the runtime calls them by pointer)
        self.fzk_funcs = set(re.findall(r"^\w[\w \t*]*?\b(\w+)\s*\([^;]*\)\s*\{", self.fzk, re.M))
        self.lines = self._clean(parse(asm))
        self.out = []
        self.site = {}  # code label referenced as a return address -> its id

    @staticmethod
    def _clean(lines):
        """Without the DWARF sections and the NEON matvec kernel (tern/rt_matvec_c.h has it in C)."""
        kept, dropping, i = [], False, 0
        while i < len(lines):
            ln = lines[i]
            st = ln.text.strip()
            if ln.kind == "dir":
                if st.startswith(".section __DWARF"):
                    dropping = True
                elif st.startswith((".section", ".text", ".data", ".const", ".cstring")):
                    dropping = False
                if st == ".globl _tern_matvec_kernel":
                    j = i
                    while not (lines[j].kind == "label" and lines[j].label == "Lmv_next"):
                        j += 1
                    while not (lines[j].kind == "ins" and lines[j].op == "ret"):
                        j += 1
                    i = j + 1
                    continue
            if not dropping:
                kept.append(ln)
            i += 1
        return kept

    # -- sections: text (functions) and data (blocks)

    def split(self):
        globl, text = set(), True
        self.functions = []      # [(symbol, [lines])]
        self.label_fn = {}       # code label -> function symbol
        self.blocks = []         # [{name, align, items: [('b', bytes) | ('r', size, sym, addend)], labels}]
        self.data_label = {}     # data label -> (block index, offset)
        cur_fn, blk, pending_align = None, None, 0
        # functions start at the C-visible labels and at every label a bl calls (shared stubs like Lerr_unknown)
        called = {ln.args[0] for ln in self.lines if ln.kind == "ins" and ln.op == "bl"}
        for ln in self.lines:
            st = ln.text.strip()
            if ln.kind == "dir":
                if st.startswith(".globl"):
                    globl.add(st.split()[1])
                    continue
                if st == ".text" or st.startswith(".section __TEXT,__text"):
                    text = True
                    continue
                if st.startswith((".section", ".data", ".const", ".cstring")):
                    text, blk = False, None
                    continue
                if text:
                    continue  # .loc, .file, .p2align in code
                if st.startswith((".p2align", ".align", ".balign")):
                    a = _ival(st.split()[1].rstrip(","))
                    n = a if not st.startswith(".balign") else max(a.bit_length() - 1, 0)
                    if blk is None:
                        pending_align = max(pending_align, n)
                    else:
                        self._align(blk, n)
                    continue
                if blk is None:
                    blk = self._new_block(None, pending_align)
                    pending_align = 0
                self._data(blk, st)
            elif ln.kind == "label":
                lab = ln.label
                if text:
                    if lab.startswith("_") or lab in called:
                        cur_fn = lab
                        self.functions.append((lab, []))
                    if cur_fn is not None:
                        self.label_fn[lab] = cur_fn
                        self.functions[-1][1].append(ln)
                    continue
                if blk is None or lab in globl:
                    blk = self._new_block(lab if lab in globl else None, pending_align)
                    pending_align = 0
                self.data_label[lab] = (len(self.blocks) - 1, self._size(blk))
            else:
                if not text:
                    raise ValueError(f"instruction in a data section: {st!r}")
                if cur_fn is None:
                    raise ValueError(f"code outside a function: {st!r}")
                self.functions[-1][1].append(ln)
        self.fn_names = {sym for sym, _ in self.functions}

    def _new_block(self, gname, align):
        blk = {"name": gname, "align": max(align, 4), "items": []}
        self.blocks.append(blk)
        return blk

    @staticmethod
    def _size(blk):
        return sum(len(it[1]) if it[0] == "b" else it[1] for it in blk["items"])

    def _align(self, blk, n):
        blk["align"] = max(blk["align"], n)
        pad = -self._size(blk) % (1 << n)
        if pad:
            blk["items"].append(("b", bytes(pad)))

    def _data(self, blk, st):
        d, _, rest = st.partition(" ")
        rest = rest.strip()
        width = {".quad": 8, ".8byte": 8, ".long": 4, ".4byte": 4, ".int": 4, ".short": 2, ".2byte": 2, ".hword": 2,
                 ".byte": 1}.get(d)
        if width:
            from .x86 import split_args
            for v in split_args(rest):
                v = v.strip()
                if re.match(r"^-?(0x[0-9a-fA-F]+|\d+)$", v):
                    blk["items"].append(("b", (_ival(v) & ((1 << (8 * width)) - 1)).to_bytes(width, "little")))
                else:
                    m = re.match(r"^([_A-Za-z.$][\w.$]*)\s*(?:([+-])\s*(\d+|0x[0-9a-fA-F]+))?$", v)
                    if not m or width != 8:
                        raise ValueError(f"data value {v!r} in {d}")
                    add = _ival(m[3]) * (-1 if m[2] == "-" else 1) if m[2] else 0
                    blk["items"].append(("r", 8, m[1], add))
        elif d in (".asciz", ".ascii", ".string"):
            m = re.match(r'^"(.*)"$', rest, re.S)
            b = _unescape(m[1])
            blk["items"].append(("b", b + (b"\0" if d != ".ascii" else b"")))
        elif d in (".space", ".zero", ".skip"):
            blk["items"].append(("b", bytes(_ival(rest.split(",")[0]))))
        elif d == ".double":
            import struct
            for v in rest.split(","):
                blk["items"].append(("b", struct.pack("<d", float(v))))
        else:
            raise ValueError(f"data directive {st!r}")

    # -- names and addresses

    def fname(self, sym):
        return "tw_" + mangle(sym[1:] if sym.startswith("_") else sym)

    @staticmethod
    def cname(sym):
        return sym[1:] if sym.startswith("_") else sym

    def block_name(self, k):
        return self.blocks[k]["name"] and self.cname(self.blocks[k]["name"]) or f"tern_d{k}"

    def site_id(self, label):
        if label not in self.site:
            self.site[label] = 16 * (len(self.site) + 1) + 1  # small and odd: never a valid object address
        return self.site[label]

    def addr(self, sym, add=0):
        """A C expression (uintptr_t) for the address of sym + add."""
        a = f" + {add}" if add else ""
        if sym in self.data_label:
            k, off = self.data_label[sym]
            return f"((uintptr_t)&{self.block_name(k)} + {off}{a})"
        if sym in self.fn_names:
            if add:
                raise ValueError(f"offset from a function: {sym}+{add}")
            return f"((uintptr_t)(TERN_FN_TAG | {self.fid[sym]}))"
        if sym in self.label_fn:  # a code label: a return address
            return f"((uintptr_t){self.site_id(sym)})"
        c = self.cname(sym)
        if c in self.fzk_funcs:
            return f"((uintptr_t){c}{a})"
        if c in self.cfuncs:
            self.need_c.add(c)
            return f"((uintptr_t){c}{a})"
        self.need_data.add(c)
        return f"((uintptr_t){c}{a})"

    # -- registers and operands

    @staticmethod
    def greg(r):
        """(index, bits) of a general register; index None for the zero register."""
        if r in ("xzr", "wzr"):
            return None, 64 if r[0] == "x" else 32
        if r == "sp":
            return 31, 64
        if r == "wsp":
            return 31, 32
        m = re.match(r"^([xw])(\d+)$", r)
        if not m:
            raise ValueError(f"register {r!r}")
        return int(m[2]), 64 if m[1] == "x" else 32

    def rd(self, r):
        """r's value as U (a w register zero-extended)."""
        n, bits = self.greg(r)
        if n is None:
            return "(U)0"
        return f"(U)X({n})" if bits == 64 else f"(U)(uint32_t)X({n})"

    def wr(self, r, expr):
        n, bits = self.greg(r)
        if n is None:
            return f"(void)({expr});"
        return f"X({n}) = (I)(U)({expr});" if bits == 64 else f"X({n}) = (I)(uint32_t)({expr});"

    def op2(self, args, bits):
        """The second operand (register, shifted / extended register, immediate) as U."""
        a = args[0]
        if a.startswith("#"):
            v = _imm(a)
            if len(args) > 1:
                m = re.match(r"^lsl #(\d+)$", args[1].strip())
                v <<= int(m[1])
            return f"(U){v & ((1 << 64) - 1)}ULL"
        if "@PAGEOFF" in a:
            return "(U)0"
        x = self.rd(a)
        if len(args) == 1:
            return x
        m = re.match(r"^(lsl|lsr|asr|sxtw|uxtw|sxth|sxtb|uxth|uxtb)(?: #(\d+))?$", args[1].strip())
        if not m:
            raise ValueError(f"operand {args}")
        k = int(m[2] or 0)
        kind = m[1]
        if kind == "lsl":
            return f"({x} << {k})"
        if kind == "lsr":
            return f"({x} >> {k})" if bits == 64 else f"((U)(uint32_t){x} >> {k})"
        if kind == "asr":
            return f"(U)((I){x} >> {k})" if bits == 64 else f"(U)(uint32_t)((int32_t)(uint32_t){x} >> {k})"
        ext = {"sxtw": "(U)(I)(int32_t)", "uxtw": "(U)(uint32_t)", "sxth": "(U)(I)(int16_t)", "sxtb": "(U)(I)(int8_t)",
               "uxth": "(U)(uint16_t)", "uxtb": "(U)(uint8_t)"}[kind]
        return f"(({ext}{x}) << {k})"

    def mask(self, expr, bits):
        return expr if bits == 64 else f"(U)(uint32_t)({expr})"

    def flags_sub(self, a, b, bits, res="r_"):
        t = "U" if bits == 64 else "uint32_t"
        sb = 63 if bits == 64 else 31
        return (f"{{ {t} a_ = ({t})({a}), b_ = ({t})({b}), {res} = a_ - b_; fN = ({res} >> {sb}) & 1; fZ = {res} == 0; "
                f"fC = a_ >= b_; fV = ((a_ ^ b_) & (a_ ^ {res})) >> {sb} & 1;")

    def flags_add(self, a, b, bits, res="r_"):
        t = "U" if bits == 64 else "uint32_t"
        sb = 63 if bits == 64 else 31
        return (f"{{ {t} a_ = ({t})({a}), b_ = ({t})({b}), {res} = a_ + b_; fN = ({res} >> {sb}) & 1; fZ = {res} == 0; "
                f"fC = {res} < a_; fV = (~(a_ ^ b_) & (a_ ^ {res})) >> {sb} & 1;")

    # -- memory operands

    def mem(self, op):
        """(address expression, statement before, statement after) for an ARM address operand."""
        m = re.match(r"^\[([^\]]*)\](!?)(?:, #(-?\w+))?$", op)
        if not m:
            raise ValueError(f"address {op!r}")
        parts = [p.strip() for p in m[1].split(",")]
        base = self.rd(parts[0]) if parts[0] != "sp" else "(U)X(31)"
        bn = 31 if parts[0] == "sp" else self.greg(parts[0])[0]
        off = "0"
        if len(parts) >= 2:
            p = parts[1]
            if p.startswith("#"):
                off = f"(U){_imm(p)}"
            elif "@PAGEOFF" in p:
                off = "0"
            else:
                idx = self.rd(p)
                sh = 0
                if len(parts) == 3:
                    sm = re.match(r"^(lsl|sxtw|uxtw)(?: #(\d))?$", parts[2])
                    if not sm:
                        raise ValueError(f"address {op!r}")
                    if sm[1] == "sxtw":
                        idx = f"(U)(I)(int32_t){idx}"
                    elif sm[1] == "uxtw":
                        idx = f"(U)(uint32_t){idx}"
                    sh = int(sm[2] or 0)
                off = f"({idx} << {sh})"
        # (the address is a_, computed from the base before any writeback; ARM forbids writeback to a loaded register)
        if m[2] == "!":  # pre-index: access base + off, then base = base + off
            return f"({base} + {off})", "", f"X({bn}) = (I)a_;"
        if m[3] is not None:  # post-index: access base, then base = base + imm
            return base, f"U nb_ = {base} + (U){_ival(m[3])};", f"X({bn}) = (I)nb_;"
        return f"({base} + {off})", "", ""

    # -- the translation

    def run(self):
        self.need_c, self.need_data = set(), set()
        self.split()
        self.fid = {sym: k for k, (sym, _) in enumerate(self.functions)}
        self.returns = []  # (site id, label) of every tern call's return point
        self.nsyn = 0
        bodies = []
        for sym, lines in self.functions:
            bodies.append(self.function(sym, lines))
        data_defs = self.data_defs()
        out = [PRELUDE]
        if self.fzk:
            out.append("// ---- the fused kernels (tern/fzk.py)\n" + self.fzk)
        out.append("// ---- the runtime's functions and data the code uses")
        for c in sorted(self.need_c):
            params, results = self.cfuncs[c]
            ps = ", ".join(CTYPE[p] for p in params) or "void"
            r = CTYPE[results[0]] if results else "void"
            out.append(f"{r} {c}({ps});")
        for c in sorted(self.need_data):
            out.append(f"extern char {c}[];")
        out += data_defs
        # The tern code is one function: a call is a goto (the return point's id in x30) and ret a switch on x30, so
        # tern frames live only on the tern stack (WebAssembly's own call stack is small: it would cap recursion).
        # Entered with a function id (TERN_FN_TAG | k) from main and from C (tern_enter: rt_wasm.c's trampolines).
        out.append("static void tern_run(U fid) {\n    int fN = 0, fZ = 0, fC = 0, fV = 0;\n"
                   "    (void)fN, (void)fZ, (void)fC, (void)fV;\nENTRY:\n    switch (fid) {")
        out += [f"    case TERN_FN_TAG | {k}: goto F_{k};" for k in range(len(self.functions))]
        out.append("    default: rt_wasm_bad_call((I)fid);\n    }\nRET:\n    switch ((U)X(30)) {\n    case 0: return;")
        out += [f"    case {sid}: goto {lab};" for sid, lab in self.returns]
        out.append("    default: rt_wasm_bad_call(X(30));\n    }")
        out += bodies
        out.append("}\n\nvoid tern_enter(int64_t fid) { tern_run((U)fid); }\n")
        out.append(f"int main(int argc, char **argv) {{\n    X(31) = rt_wasm_stack_top();\n    X(29) = 0, X(30) = 0;\n"
                   f"    X(0) = argc, X(1) = (I)(uintptr_t)argv;\n    tern_run(TERN_FN_TAG | {self.fid['_main']});\n"
                   "    return (int)X(0);\n}\n")
        return "\n".join(out) + "\n"

    def data_defs(self):
        decls, defs = [], []
        for k, blk in enumerate(self.blocks):
            name = self.block_name(k)
            fields, inits = [], []
            for j, it in enumerate(blk["items"]):
                if it[0] == "b":
                    if not it[1]:
                        continue
                    fields.append(f"uint8_t f{j}[{len(it[1])}];")
                    inits.append("{" + ",".join(str(x) for x in it[1]) + "}")
                else:
                    _, size, sym, add = it
                    fields.append(f"uintptr_t f{j};")
                    inits.append(self.addr(sym, add))
            if not fields:
                fields, inits = ["uint8_t f0[1];"], ["{0}"]
            st = "static " if blk["name"] is None else ""
            decls.append(f"struct __attribute__((packed)) {name}_t {{ {' '.join(fields)} }};")
            decls.append(f"{st}struct {name}_t {name} __attribute__((aligned({1 << blk['align']})));")
            defs.append(f"{st}struct {name}_t {name} __attribute__((aligned({1 << blk['align']}))) = {{ {', '.join(inits)} }};")
        return ["// ---- data"] + decls + defs

    def function(self, sym, lines):
        self.cur = sym
        body = [f"F_{self.fid[sym]}:  // {sym}", "    ENTER();"]
        i = 0
        while i < len(lines):
            ln = lines[i]
            if ln.kind == "label":
                if ln.label != sym:
                    body.append(f"L_{mangle(ln.label)}:;")
                i += 1
                continue
            try:
                stmts, used = self.ins(ln, lines, i)
            except ValueError as ex:
                raise ValueError(f"wasm: cannot translate {ln.text.strip()!r} in {sym}: {ex}") from None
            body += ["    " + s for s in stmts]
            i += used
        return "\n".join(body)

    def jump(self, label):
        if label in self.fn_names:  # a tail call: x30 stays the caller's return point
            return f"goto F_{self.fid[label]};"
        if label in self.label_fn:
            return f"goto L_{mangle(label)};"
        if self.cname(label) in self.cfuncs:  # a tail call to C: call it, then return
            return self.call_sym(label, None) + " goto RET;"
        raise ValueError(f"branch to {label!r}: not a label of the program")

    def return_point(self, lines, i):
        """(site id, C label) where a call at lines[i] returns: the Lpc label after it, or a new one."""
        site = self._site(lines, i)
        if site:
            return self.site_id(site), f"L_{mangle(site)}", None
        self.nsyn += 1
        lab = f"Lwret{self.nsyn}"
        return self.site_id(lab), f"L_{lab}", f"L_{lab}:;"

    def call_sym(self, sym, site):
        """A call to a C function (the return address, for error positions, in x30)."""
        sid = f"X(30) = {self.site_id(site)}; " if site else "X(30) = 0; "
        c = self.cname(sym)
        if c not in self.cfuncs:
            raise ValueError(f"call to {sym}: not a tern function nor in the runtime")
        self.need_c.add(c)
        params, results = self.cfuncs[c]
        args, ngr, nfr, stk = [], 0, 0, 0
        for p in params:
            if p in ("i32", "i64"):
                if ngr < 8:
                    args.append(f"({CTYPE[p]})X({ngr})")
                    ngr += 1
                    continue
            elif p in ("f32", "f64"):
                if nfr < 8:
                    args.append(f"G{'D' if p == 'f64' else 'S'}({nfr})")
                    nfr += 1
                    continue
            else:
                raise ValueError(f"{c}: parameter type {p}")
            size = 4 if p in ("i32", "f32") else 8  # Apple ARM64: stack arguments at their natural size
            stk = (stk + size - 1) // size * size
            args.append(f"LD({CTYPE[p]}, (U)X(31) + {stk})")
            stk += size
        call = f"{c}({', '.join(args)})"
        if not results:
            return f"{sid}{call};"
        r = results[0]
        if r in ("i32", "i64"):
            return f"{sid}X(0) = (I){call};"
        if r == "f64":
            return f"{sid}SD(0, {call});"
        if r == "f32":
            return f"{sid}SS(0, {call});"
        raise ValueError(f"{c}: result type {r}")

    def ins(self, ln, lines, i):
        op, a = ln.op, ln.args
        h = getattr(self, "i_" + op.replace(".", "_"), None)
        if h is None:
            if op.startswith("b."):
                return [f"if ({COND[op[2:]]}) {self.jump(a[0])}"], 1
            raise ValueError("unknown instruction")
        r = h(a, lines, i)
        if isinstance(r, tuple):
            return r
        return (r if isinstance(r, list) else [r]), 1

    # moves
    def i_mov(self, a, lines, i):
        d, s = a
        if s.startswith("#"):
            return self.wr(d, f"(U){_imm(s) & ((1 << 64) - 1)}ULL")
        if d in ("sp", "wsp") or s in ("sp", "wsp"):
            return f"X({31 if d in ('sp', 'wsp') else self.greg(d)[0]}) = X({31 if s in ('sp', 'wsp') else self.greg(s)[0]});"
        if d[0] in "dsv" or s[0] in "dsv":
            return self.i_fmov(a, lines, i)
        return self.wr(d, self.rd(s))

    def _shift(self, a):
        return int(re.match(r"^lsl #(\d+)$", a[2].strip())[1]) if len(a) > 2 else 0

    def i_movz(self, a, lines, i):
        return self.wr(a[0], f"(U){_imm(a[1]) << self._shift(a)}ULL")

    def i_movn(self, a, lines, i):
        return self.wr(a[0], f"~(U){_imm(a[1]) << self._shift(a)}ULL")

    def i_movk(self, a, lines, i):
        k = self._shift(a)
        return self.wr(a[0], f"({self.rd(a[0])} & ~((U)0xffff << {k})) | ((U){_imm(a[1])} << {k})")

    def i_adrp(self, a, lines, i):
        d, s = a
        m = re.match(r"^([_A-Za-z.$][\w.$]*)@(PAGE|GOTPAGE)$", s)
        if not m:
            raise ValueError("adrp form")
        if m[2] == "GOTPAGE":  # the following ldr ...@GOTPAGEOFF loads the address itself
            return self.wr(d, f"(U){self.addr(m[1])}")
        return self.wr(d, f"(U){self.addr(m[1])}")

    def i_adr(self, a, lines, i):
        return self.wr(a[0], f"(U){self.addr(a[1])}")

    # arithmetic and logic
    def _alu(self, a, fmt):
        d = a[0]
        bits = self.greg(d)[1] if d not in ("sp",) else 64
        x = self.rd(a[1]) if a[1] != "sp" else "(U)X(31)"
        y = self.op2(a[2:], bits)
        e = fmt.format(x=x, y=y)
        if d == "sp":
            return f"X(31) = (I)(U)({e});"
        return self.wr(d, e)

    def i_add(self, a, lines, i):
        return self._alu(a, "{x} + {y}")

    def i_sub(self, a, lines, i):
        return self._alu(a, "{x} - {y}")

    def i_and(self, a, lines, i):
        return self._alu(a, "{x} & {y}")

    def i_orr(self, a, lines, i):
        return self._alu(a, "{x} | {y}")

    def i_eor(self, a, lines, i):
        return self._alu(a, "{x} ^ {y}")

    def i_bic(self, a, lines, i):
        return self._alu(a, "{x} & ~{y}")

    def i_orn(self, a, lines, i):
        return self._alu(a, "{x} | ~{y}")

    def i_mvn(self, a, lines, i):
        bits = self.greg(a[0])[1]
        return self.wr(a[0], f"~{self.op2(a[1:], bits)}")

    def i_mul(self, a, lines, i):
        return self.wr(a[0], f"{self.rd(a[1])} * {self.rd(a[2])}")

    def i_madd(self, a, lines, i):
        return self.wr(a[0], f"{self.rd(a[3])} + {self.rd(a[1])} * {self.rd(a[2])}")

    def i_msub(self, a, lines, i):
        return self.wr(a[0], f"{self.rd(a[3])} - {self.rd(a[1])} * {self.rd(a[2])}")

    def i_smulh(self, a, lines, i):
        return self.wr(a[0], f"(U)(I)(((__int128)(I){self.rd(a[1])} * (__int128)(I){self.rd(a[2])}) >> 64)")

    def i_umulh(self, a, lines, i):
        return self.wr(a[0], f"(U)(((unsigned __int128){self.rd(a[1])} * {self.rd(a[2])}) >> 64)")

    def i_sdiv(self, a, lines, i):
        if self.greg(a[0])[1] == 32:
            return self.wr(a[0], f"(U)(uint32_t)sdiv32((int32_t){self.rd(a[1])}, (int32_t){self.rd(a[2])})")
        return self.wr(a[0], f"(U)sdiv64((I){self.rd(a[1])}, (I){self.rd(a[2])})")

    def i_udiv(self, a, lines, i):
        return self.wr(a[0], f"udiv64({self.rd(a[1])}, {self.rd(a[2])})")

    def i_neg(self, a, lines, i):
        bits = self.greg(a[0])[1]
        return self.wr(a[0], f"(U)0 - {self.op2(a[1:], bits)}")

    def _sh(self, a, kind):
        d, s, amt = a
        bits = self.greg(d)[1]
        x = self.rd(s)
        k = f"{_imm(amt) % bits}" if amt.startswith("#") else f"({self.rd(amt)} % {bits})"
        if kind == "lsl":
            return self.wr(d, f"{x} << {k}")
        if kind == "lsr":
            return self.wr(d, f"{x} >> {k}")
        if bits == 64:
            return self.wr(d, f"(U)((I){x} >> {k})")
        return self.wr(d, f"(U)(uint32_t)((int32_t)(uint32_t){x} >> {k})")

    def i_lsl(self, a, lines, i):
        return self._sh(a, "lsl")

    def i_lsr(self, a, lines, i):
        return self._sh(a, "lsr")

    def i_asr(self, a, lines, i):
        return self._sh(a, "asr")

    def i_sxtw(self, a, lines, i):
        return self.wr(a[0], f"(U)(I)(int32_t){self.rd(a[1])}")

    def i_sxth(self, a, lines, i):
        return self.wr(a[0], f"(U)(I)(int16_t){self.rd(a[1])}")

    def i_sxtb(self, a, lines, i):
        return self.wr(a[0], f"(U)(I)(int8_t){self.rd(a[1])}")

    def i_uxtb(self, a, lines, i):
        return self.wr(a[0], f"(U)(uint8_t){self.rd(a[1])}")

    def i_uxth(self, a, lines, i):
        return self.wr(a[0], f"(U)(uint16_t){self.rd(a[1])}")

    # flags
    def i_cmp(self, a, lines, i):
        bits = self.greg(a[0])[1]
        return self.flags_sub(self.rd(a[0]), self.op2(a[1:], bits), bits) + " }"

    def i_cmn(self, a, lines, i):
        bits = self.greg(a[0])[1]
        return self.flags_add(self.rd(a[0]), self.op2(a[1:], bits), bits) + " }"

    def i_tst(self, a, lines, i):
        bits = self.greg(a[0])[1]
        t = "U" if bits == 64 else "uint32_t"
        sb = bits - 1
        return f"{{ {t} r_ = ({t})({self.rd(a[0])} & {self.op2(a[1:], bits)}); fN = (r_ >> {sb}) & 1; fZ = r_ == 0; fC = 0; fV = 0; }}"

    def i_subs(self, a, lines, i):
        bits = self.greg(a[0])[1]
        return self.flags_sub(self.rd(a[1]), self.op2(a[2:], bits), bits) + " " + self.wr(a[0], "r_") + " }"

    def i_adds(self, a, lines, i):
        bits = self.greg(a[0])[1]
        return self.flags_add(self.rd(a[1]), self.op2(a[2:], bits), bits) + " " + self.wr(a[0], "r_") + " }"

    def i_ands(self, a, lines, i):
        bits = self.greg(a[0])[1]
        t = "U" if bits == 64 else "uint32_t"
        return (f"{{ {t} r_ = ({t})({self.rd(a[1])} & {self.op2(a[2:], bits)}); fN = (r_ >> {bits - 1}) & 1; fZ = r_ == 0; "
                f"fC = 0; fV = 0; {self.wr(a[0], 'r_')} }}")

    def _ccmp(self, a, add):
        x, y, nzcv, cond = a
        bits = self.greg(x)[1]
        v = _imm(nzcv)
        f = (self.flags_add if add else self.flags_sub)(self.rd(x), self.op2([y], bits), bits) + " }"
        return f"if ({COND[cond]}) {f} else {{ fN = {v >> 3 & 1}; fZ = {v >> 2 & 1}; fC = {v >> 1 & 1}; fV = {v & 1}; }}"

    def i_ccmn(self, a, lines, i):
        return self._ccmp(a, True)

    def i_ccmp(self, a, lines, i):
        return self._ccmp(a, False)

    def i_fcmp(self, a, lines, i):
        x = self.fval(a[0])
        y = "0.0" if a[1].startswith("#") else self.fval(a[1])
        return (f"{{ double a_ = {x}, b_ = {y}; if (a_ != a_ || b_ != b_) {{ fN = 0; fZ = 0; fC = 1; fV = 1; }} "
                f"else {{ fN = a_ < b_; fZ = a_ == b_; fC = a_ >= b_; fV = 0; }} }}")

    def i_cset(self, a, lines, i):
        return self.wr(a[0], f"(U)({COND[a[1]]} ? 1 : 0)")

    def i_csetm(self, a, lines, i):
        return self.wr(a[0], f"({COND[a[1]]} ? ~(U)0 : (U)0)")

    def i_csel(self, a, lines, i):
        return self.wr(a[0], f"({COND[a[3]]} ? {self.rd(a[1])} : {self.rd(a[2])})")

    def i_csinc(self, a, lines, i):
        return self.wr(a[0], f"({COND[a[3]]} ? {self.rd(a[1])} : {self.rd(a[2])} + 1)")

    def i_csinv(self, a, lines, i):
        return self.wr(a[0], f"({COND[a[3]]} ? {self.rd(a[1])} : ~{self.rd(a[2])})")

    def i_csneg(self, a, lines, i):
        return self.wr(a[0], f"({COND[a[3]]} ? {self.rd(a[1])} : (U)0 - {self.rd(a[2])})")

    def i_cneg(self, a, lines, i):
        return self.wr(a[0], f"({COND[a[2]]} ? (U)0 - {self.rd(a[1])} : {self.rd(a[1])})")

    def i_cinc(self, a, lines, i):
        return self.wr(a[0], f"({COND[a[2]]} ? {self.rd(a[1])} + 1 : {self.rd(a[1])})")

    # branches and calls
    def i_b(self, a, lines, i):
        return self.jump(a[0])

    def i_cbz(self, a, lines, i):
        return f"if ({self.rd(a[0])} == 0) {self.jump(a[1])}"

    def i_cbnz(self, a, lines, i):
        return f"if ({self.rd(a[0])} != 0) {self.jump(a[1])}"

    def i_tbz(self, a, lines, i):
        return f"if ((({self.rd(a[0])} >> {_imm(a[1])}) & 1) == 0) {self.jump(a[2])}"

    def i_tbnz(self, a, lines, i):
        return f"if ((({self.rd(a[0])} >> {_imm(a[1])}) & 1) != 0) {self.jump(a[2])}"

    @staticmethod
    def _site(lines, i):
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        return nxt.label if nxt is not None and nxt.kind == "label" and nxt.label.startswith("Lpc") else None

    def i_bl(self, a, lines, i):
        sym = a[0]
        if sym in self.fn_names:
            sid, lab, syn = self.return_point(lines, i)
            self.returns.append((sid, lab))
            return [f"X(30) = {sid}; goto F_{self.fid[sym]};"] + ([syn] if syn else [])
        return self.call_sym(sym, self._site(lines, i))

    def i_blr(self, a, lines, i):
        sid, lab, syn = self.return_point(lines, i)
        self.returns.append((sid, lab))
        return [f"X(30) = {sid}; fid = (U)X({self.greg(a[0])[0]}); goto ENTRY;"] + ([syn] if syn else [])

    def i_ret(self, a, lines, i):
        return "goto RET;"

    def i_brk(self, a, lines, i):
        return "__builtin_trap();"

    def i_nop(self, a, lines, i):
        return ";"

    # loads and stores
    LOADS = {"ldr": None, "ldur": None, "ldrb": ("uint8_t", False), "ldurb": ("uint8_t", False),
             "ldrsb": ("int8_t", True), "ldrh": ("uint16_t", False), "ldurh": ("uint16_t", False),
             "ldrsh": ("int16_t", True), "ldrsw": ("int32_t", True)}
    STORES = {"str": None, "stur": None, "strb": "uint8_t", "sturb": "uint8_t", "strh": "uint16_t", "sturh": "uint16_t"}

    def ins_mem(self, op, a):
        if op in self.LOADS:
            return self.load(op, a)
        return self.store(op, a)

    def load(self, op, a):
        d, m = a[0], a[1] if len(a) == 2 else ", ".join(a[1:])
        if re.search(r"@GOTPAGEOFF", m):  # ldr xN, [xM, sym@GOTPAGEOFF]: xM already holds sym's address
            return self.wr(d, self.rd(re.match(r"^\[(\w+)", m)[1]))
        addr, pre, post = self.mem(m)
        spec = self.LOADS[op]
        if d[0] in "dsq":
            v = int(d[1:])
            if d[0] == "d":
                st = f"tern_wv[{2 * v}] = LD(U, a_); tern_wv[{2 * v + 1}] = 0;"
            elif d[0] == "s":
                st = f"tern_wv[{2 * v}] = LD(uint32_t, a_); tern_wv[{2 * v + 1}] = 0;"
            else:
                st = f"tern_wv[{2 * v}] = LD(U, a_); tern_wv[{2 * v + 1}] = LD(U, a_ + 8);"
        else:
            bits = self.greg(d)[1]
            if spec is None:
                t = "U" if bits == 64 else "uint32_t"
                st = self.wr(d, f"(U)LD({t}, a_)")
            else:
                t, signed = spec
                v = f"(U)(I)LD({t}, a_)" if signed else f"(U)LD({t}, a_)"
                st = self.wr(d, v)
        return f"{{ {pre} U a_ = {addr}; {st} {post} }}"

    def store(self, op, a):
        s, m = a[0], a[1] if len(a) == 2 else ", ".join(a[1:])
        addr, pre, post = self.mem(m)
        spec = self.STORES[op]
        if s[0] in "dsq":
            v = int(s[1:])
            if s[0] == "d":
                st = f"ST(U, a_, tern_wv[{2 * v}]);"
            elif s[0] == "s":
                st = f"ST(uint32_t, a_, tern_wv[{2 * v}]);"
            else:
                st = f"ST(U, a_, tern_wv[{2 * v}]); ST(U, a_ + 8, tern_wv[{2 * v + 1}]);"
        else:
            bits = self.greg(s)[1]
            t = spec or ("U" if bits == 64 else "uint32_t")
            st = f"ST({t}, a_, {self.rd(s)});"
        return f"{{ {pre} U a_ = {addr}; {st} {post} }}"

    def pair(self, op, a):
        r1, r2, m = a[0], a[1], a[2] if len(a) == 3 else ", ".join(a[2:])
        addr, pre, post = self.mem(m)
        if r1[0] in "dsq":
            size = {"d": 8, "s": 4, "q": 16}[r1[0]]
            sub = self.load if op == "ldp" else self.store
            one = sub("ldr" if op == "ldp" else "str", [r1, "[a_]"])
            two = sub("ldr" if op == "ldp" else "str", [r2, f"[a_, #{size}]"])
            return f"{{ {pre} U a_ = {addr}; {one} {two} {post} }}"
        bits = self.greg(r1)[1]
        size, t = (8, "U") if bits == 64 else (4, "uint32_t")
        if op == "ldp":
            body = f"U v1_ = LD({t}, a_), v2_ = LD({t}, a_ + {size}); {self.wr(r1, 'v1_')} {self.wr(r2, 'v2_')}"
        else:
            body = f"ST({t}, a_, {self.rd(r1)}); ST({t}, a_ + {size}, {self.rd(r2)});"
        return f"{{ {pre} U a_ = {addr}; {body} {post} }}"

    def i_ldp(self, a, lines, i):
        return self.pair("ldp", a)

    def i_stp(self, a, lines, i):
        return self.pair("stp", a)

    # floats (d / s registers: the low bits of v)
    def fval(self, r):
        if r[0] == "d":
            return f"GD({int(r[1:])})"
        if r[0] == "s":
            return f"(double)GS({int(r[1:])})"
        raise ValueError(f"float register {r!r}")

    def fset(self, r, expr):
        if r[0] == "d":
            return f"SD({int(r[1:])}, {expr});"
        if r[0] == "s":
            return f"SS({int(r[1:])}, (float)({expr}));"
        raise ValueError(f"float register {r!r}")

    def i_fmov(self, a, lines, i):
        d, s = a
        if s.startswith("#"):
            return self.fset(d, repr(float(s[1:])))
        if d[0] in "ds" and s[0] in "xw":
            v = int(d[1:])
            return f"tern_wv[{2 * v}] = {self.rd(s)}; tern_wv[{2 * v + 1}] = 0;"
        if d[0] in "xw" and s[0] in "ds":
            v = int(s[1:])
            return self.wr(d, f"(U)tern_wv[{2 * v}]")
        if d[0] == s[0] and d[0] in "ds":
            return f"tern_wv[{2 * int(d[1:])}] = tern_wv[{2 * int(s[1:])}]; tern_wv[{2 * int(d[1:]) + 1}] = 0;"
        raise ValueError("fmov form")

    def i_scvtf(self, a, lines, i):
        d, s = a
        bits = self.greg(s)[1]
        v = f"(double)(I){self.rd(s)}" if bits == 64 else f"(double)(int32_t){self.rd(s)}"
        return self.fset(d, v)

    def i_ucvtf(self, a, lines, i):
        return self.fset(a[0], f"(double){self.rd(a[1])}")

    def i_fcvtzs(self, a, lines, i):
        return self.wr(a[0], f"(U)fcvtzs64({self.fval(a[1])})")

    def _fbin(self, a, op):
        return self.fset(a[0], f"{self.fval(a[1])} {op} {self.fval(a[2])}")

    def i_fadd(self, a, lines, i):
        return self._fbin(a, "+")

    def i_fsub(self, a, lines, i):
        return self._fbin(a, "-")

    def i_fmul(self, a, lines, i):
        return self._fbin(a, "*")

    def i_fdiv(self, a, lines, i):
        return self._fbin(a, "/")

    def i_fsqrt(self, a, lines, i):
        return self.fset(a[0], f"sqrt({self.fval(a[1])})")

    def i_fneg(self, a, lines, i):
        return self.fset(a[0], f"-{self.fval(a[1])}")

    def i_fabs(self, a, lines, i):
        return self.fset(a[0], f"fabs({self.fval(a[1])})")

    def i_frintm(self, a, lines, i):
        return self.fset(a[0], f"floor({self.fval(a[1])})")

    def i_frintp(self, a, lines, i):
        return self.fset(a[0], f"ceil({self.fval(a[1])})")

    def i_frintn(self, a, lines, i):
        return self.fset(a[0], f"nearbyint({self.fval(a[1])})")

    def i_frintz(self, a, lines, i):
        return self.fset(a[0], f"trunc({self.fval(a[1])})")

    def i_fcvt(self, a, lines, i):
        return self.fset(a[0], self.fval(a[1]))

    def i_fcsel(self, a, lines, i):
        return self.fset(a[0], f"({COND[a[3]]} ? {self.fval(a[1])} : {self.fval(a[2])})")


for _op in list(ToC.LOADS) + list(ToC.STORES):
    setattr(ToC, "i_" + _op, (lambda op: lambda self, a, lines, i: self.ins_mem(op, a))(_op))


def to_c(asm, funcs=None, data_syms=None):
    """The C translation of the compiler's ARM64 (Mach-O) assembly text, for linking with the wasm64 runtime."""
    if funcs is None:
        funcs, data_syms = runtime_symbols()
    return ToC(asm, funcs, data_syms).run()


# ------------------------------------------------------------------ the translation in units: one C function per tern
# function, in several files compiled in parallel

UNIT_BYTES = 1 << 20  # a unit of functions is cut once its C reaches this size

UNIT_PRELUDE = PRELUDE.replace("one C function per tern function, the ARM registers\n// in",
                               "one C function per tern function (docs/wasm.md),\n// the ARM registers in") + r"""// a function's C returns where the tern code goes next (tern_run): a function's id, a resume point's id, 0 (to C)
static inline U tern_ind(U t) { if ((t >> 48) != 0x7e57) rt_wasm_bad_call((I)t); return t; }
"""


class ToCUnits(ToC):
    """The translation as several C files (to_c_units): each tern function (each function of the assembly) is one C
    function `U f(U e)`, which runs until the tern code calls, returns or tail-calls, and returns where it goes next to
    a driver loop (tern_run): TERN_FN_TAG | k enters function k, a resume point's id (a call's return point, or a
    label another function branches to) re-enters its function there through a switch on e, 0 returns to C. So
    WebAssembly's call stack stays flat and tern frames live only on the tern stack, as with one function for the
    whole program (ToC), and clang optimizes each function on its own."""

    def site_id(self, label, owner=None):
        if label not in self.site:
            sid = super().site_id(label)
            self.site_owner[sid] = owner or self.label_fn[label]
        return self.site[label]

    def addr(self, sym, add=0):
        if sym in self.data_label:
            self.need_blocks.add(self.data_label[sym][0])
        elif sym not in self.fn_names and sym not in self.label_fn and self.cname(sym) in self.fzk_funcs:
            if self.cur is not None:
                raise ValueError(f"a fused kernel's address in code: {sym}")
        return super().addr(sym, add)

    def run(self):
        """[(file name, C text)]: the main file (data, fused kernels, the driver, main), then the units of functions."""
        self.need_c, self.need_data = set(), set()
        self.split()
        self.fid = {sym: k for k, (sym, _) in enumerate(self.functions)}
        self.site_owner = {}  # resume point id -> its function's symbol
        self.nsyn = 0
        self.cur = None
        units, cur = [], None
        for k, (sym, lines) in enumerate(self.functions):
            if cur is None:
                cur = {"c": set(), "data": set(), "blocks": set(), "funcs": [], "size": 0}
                units.append(cur)
            self.need_c, self.need_data, self.need_blocks = cur["c"], cur["data"], cur["blocks"]
            body = self.function(sym, lines)
            cur["funcs"].append((sym, body))
            cur["size"] += len(body)
            if cur["size"] >= UNIT_BYTES:
                cur = None
        self.cur = None
        self.need_c, self.need_data, self.need_blocks = set(), set(), set()
        data_defs = self.data_defs()
        entries = {}
        for sid in sorted(self.site_owner):
            entries.setdefault(self.site_owner[sid], []).append(sid)
        labels = {sid: lab for lab, sid in self.site.items()}
        files = [("main.c", self.main_file(data_defs))]
        for n, u in enumerate(units):
            out = [UNIT_PRELUDE]
            out += self.decls(u["c"], u["data"])
            out += [f"extern char {self.block_name(k)}[];" for k in sorted(u["blocks"])]
            for sym, body in u["funcs"]:
                out.append(self.wrap(sym, body, [(sid, labels[sid]) for sid in entries.get(sym, [])]))
            files.append((f"u{n}.c", "\n".join(out) + "\n"))
        return files

    def decls(self, need_c, need_data):
        out = []
        for c in sorted(need_c):
            params, results = self.cfuncs[c]
            ps = ", ".join(CTYPE[p] for p in params) or "void"
            r = CTYPE[results[0]] if results else "void"
            out.append(f"{r} {c}({ps});")
        for c in sorted(need_data):
            out.append(f"extern char {c}[];")
        return out

    def main_file(self, data_defs):
        out = [UNIT_PRELUDE]
        if self.fzk:
            out.append("// ---- the fused kernels (tern/fzk.py)\n" + self.fzk)
        out.append("// ---- the runtime's functions and data the data use")
        out += self.decls(self.need_c, self.need_data)
        out += data_defs
        nf, ns = len(self.functions), len(self.site)
        out.append("// ---- the tern functions (one C function each, in the other files), and the driver")
        out += [f"U {self.fname(sym)}(U);" for sym, _ in self.functions]
        out.append("typedef U (*tern_fn_t)(U);")
        out.append("static tern_fn_t const tern_fns[] = {\n" +
                   "".join(f"    {self.fname(sym)},\n" for sym, _ in self.functions) + "};")
        owners = [self.site_owner[16 * (j + 1) + 1] for j in range(ns)]
        out.append("static tern_fn_t const tern_sites[] = {  // resume point 16 (j + 1) + 1 -> its function\n" +
                   "".join(f"    {self.fname(s)},\n" for s in owners) + "    0};")
        out.append(f"static void tern_run(U next) {{\n"
                   f"    while (next) {{\n"
                   f"        if ((next >> 48) == 0x7e57) {{\n"
                   f"            U k = next & 0xffffffffffffULL;\n"
                   f"            if (k >= {nf}) rt_wasm_bad_call((I)next);\n"
                   f"            next = tern_fns[k](0);\n"
                   f"        }} else {{\n"
                   f"            U j = (next >> 4) - 1;\n"
                   f"            if ((next & 15) != 1 || j >= {ns}) rt_wasm_bad_call((I)next);\n"
                   f"            next = tern_sites[j](next);\n"
                   f"        }}\n    }}\n}}\n")
        out.append("void tern_enter(int64_t fid) { tern_run((U)fid); }\n")
        out.append(f"int main(int argc, char **argv) {{\n    X(31) = rt_wasm_stack_top();\n    X(29) = 0, X(30) = 0;\n"
                   f"    X(0) = argc, X(1) = (I)(uintptr_t)argv;\n    tern_run(TERN_FN_TAG | {self.fid['_main']});\n"
                   "    return (int)X(0);\n}\n")
        return "\n".join(out) + "\n"

    def wrap(self, sym, body, entries):
        k = self.fid[sym]
        nxt = f"return (U)(TERN_FN_TAG | {k + 1});" if k + 1 < len(self.functions) else "rt_wasm_bad_call(0); return 0;"
        out = [f"U {self.fname(sym)}(U e_) {{  // {sym}", "    int fN = 0, fZ = 0, fC = 0, fV = 0;",
               "    (void)fN, (void)fZ, (void)fC, (void)fV;", "    switch (e_) {", "    case 0: break;"]
        out += [f"    case {sid}: goto L_{mangle(lab)};" for sid, lab in entries]
        out += ["    default: rt_wasm_bad_call((I)e_);", "    }", "F_:", "    ENTER();", body,
                f"    {nxt}  // (falls into the next function)", "}"]
        return "\n".join(out)

    def function(self, sym, lines):
        self.cur = sym
        body = []
        i = 0
        while i < len(lines):
            ln = lines[i]
            if ln.kind == "label":
                if ln.label != sym:
                    body.append(f"L_{mangle(ln.label)}:;")
                i += 1
                continue
            try:
                stmts, used = self.ins(ln, lines, i)
            except ValueError as ex:
                raise ValueError(f"wasm: cannot translate {ln.text.strip()!r} in {sym}: {ex}") from None
            body += ["    " + s for s in stmts]
            i += used
        return "\n".join(body)

    def jump(self, label):
        if label in self.fn_names:  # a tail call: x30 stays the caller's return point
            return "goto F_;" if label == self.cur else f"return (U)(TERN_FN_TAG | {self.fid[label]});"
        if label in self.label_fn:
            if self.label_fn[label] == self.cur:
                return f"goto L_{mangle(label)};"
            return f"return {self.site_id(label)};"  # into another function: a resume point
        if self.cname(label) in self.cfuncs:  # a tail call to C: call it, then return
            return self.call_sym(label, None) + " return (U)X(30);"
        raise ValueError(f"branch to {label!r}: not a label of the program")

    def return_point(self, lines, i):
        site = self._site(lines, i)
        if site:
            return self.site_id(site), None
        self.nsyn += 1
        lab = f"Lwret{self.nsyn}"
        return self.site_id(lab, self.cur), f"L_{lab}:;"

    def i_bl(self, a, lines, i):
        sym = a[0]
        if sym in self.fn_names:
            sid, syn = self.return_point(lines, i)
            return [f"X(30) = {sid}; return (U)(TERN_FN_TAG | {self.fid[sym]});"] + ([syn] if syn else [])
        return self.call_sym(sym, self._site(lines, i))

    def i_blr(self, a, lines, i):
        sid, syn = self.return_point(lines, i)
        return [f"X(30) = {sid}; return tern_ind((U)X({self.greg(a[0])[0]}));"] + ([syn] if syn else [])

    def i_ret(self, a, lines, i):
        return "return (U)X(30);"

    def data_defs(self):
        """As ToC's, with each run of bytes one field, written as a string literal ({0} when all zero): clang reads a
        string far faster than a list of numbers (the trainer's strings are megabytes)."""
        decls, defs = [], []
        for k, blk in enumerate(self.blocks):
            name = self.block_name(k)
            items = []
            for it in blk["items"]:
                if it[0] == "b":
                    if not it[1]:
                        continue
                    if items and items[-1][0] == "b":
                        items[-1] = ("b", items[-1][1] + it[1])
                        continue
                items.append(it)
            fields, inits = [], []
            for j, it in enumerate(items):
                if it[0] == "b":
                    fields.append(f"uint8_t f{j}[{len(it[1])}];")
                    inits.append("{0}" if not any(it[1]) else c_string(it[1]))
                else:
                    _, size, sym, add = it
                    fields.append(f"uintptr_t f{j};")
                    inits.append(self.addr(sym, add))
            if not fields:
                fields, inits = ["uint8_t f0[1];"], ["{0}"]
            decls.append(f"struct __attribute__((packed)) {name}_t {{ {' '.join(fields)} }};")
            decls.append(f"extern struct {name}_t {name};")
            defs.append(f"struct {name}_t {name} __attribute__((aligned({1 << blk['align']}))) = {{ {', '.join(inits)} }};")
        return ["// ---- data"] + decls + defs


def c_string(b):
    """A C string literal of exactly the bytes b (no terminating NUL counted: it initializes a uint8_t[len(b)]), in
    pieces of at most 100 bytes on lines of their own."""
    parts, cur, n = [], [], 0
    for x in b:
        if x in (34, 92, 63) or not 32 <= x < 127:
            cur.append(f"\\{x:03o}")
        else:
            cur.append(chr(x))
        n += 1
        if n == 100:
            parts.append('"' + "".join(cur) + '"')
            cur, n = [], 0
    if cur:
        parts.append('"' + "".join(cur) + '"')
    return "\n".join(parts)


def sigs_text(funcs):
    """The runtime's signatures for tern/tc/wasmc.tern: `F name params results` per function (types joined by commas,
    - for none)."""
    return "".join(f"F {k} {','.join(p) or '-'} {','.join(r) or '-'}\n" for k, (p, r) in sorted(funcs.items()))


def translator():
    """The translator written in tern (tern/tc/wasmc.tern) as an executable, built once per change of its sources (and
    of the compiler and runtime it is built with: ternc's build key) into CACHE/wasmc."""
    import fcntl
    import sys
    from . import compiler, ternc
    choice = compiler.compiler_choice()
    h = hashlib.sha256(f"{choice}\0{ternc.build_key()}\0".encode())
    if choice == "python":
        for p in sorted(HERE.glob("*.py")):
            h.update(p.read_bytes())
    d = CACHE / "wasmc" / h.hexdigest()[:20]
    exe = d / "wasmc"
    if exe.exists():
        return exe
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not exe.exists():
            print(f"wasm: building the translator {exe}", file=sys.stderr)
            src = HERE / "tc" / "wasmc.tern"
            tmp = d / f"wasmc.{os.getpid()}"
            compiler.build(src.read_text(), str(tmp), src)
            os.replace(tmp, exe)
    return exe


def to_c_units_tern(asm, funcs=None, exe=None):
    """to_c_units by the translator written in tern (translator()): the same files, byte for byte."""
    if funcs is None:
        funcs, _ = runtime_symbols()
    exe = exe or translator()
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        (t / "prog.s").write_text(asm)
        (t / "sigs.txt").write_text(sigs_text(funcs))
        (t / "out").mkdir()
        p = subprocess.run([str(exe), str(t / "prog.s"), str(t / "sigs.txt"), str(t / "out")], capture_output=True,
                           text=True)
        if p.returncode != 0 or p.stdout.startswith("ERROR"):
            raise ValueError(f"wasm: the translator failed: {(p.stdout + p.stderr).strip()[-2000:]}")
        return [(n, (t / "out" / n).read_text()) for n in p.stdout.split()]


def to_c_units(asm, funcs=None, data_syms=None):
    """The translation as [(file name, C text)] (ToCUnits): main.c, then u0.c, u1.c, ... of the functions."""
    if funcs is None:
        funcs, data_syms = runtime_symbols()
    return ToCUnits(asm, funcs, data_syms).run()


def translate(asm):
    """[(file name, C text)] of the assembly, by TERN_WASM_TRANSLATOR: "tern" (the default: tern/tc/wasm.tern,
    to_c_units_tern), "python" (to_c_units, its reference: the same files) or "one" (to_c: the whole program as one C
    function, the first translator)."""
    how = os.environ.get("TERN_WASM_TRANSLATOR", "tern")
    if how == "one":
        return [("prog.c", to_c(asm))]
    if how == "python":
        return to_c_units(asm)
    if how == "tern":
        return to_c_units_tern(asm)
    raise SystemExit(f"TERN_WASM_TRANSLATOR={how}: expected tern, python or one")


def jobs():
    """How many C files are compiled at once: TERN_WASM_JOBS (default 4; the machine may be shared)."""
    return max(1, int(os.environ.get("TERN_WASM_JOBS", "4")))


UNIT_FLAGS = ["-Wno-unused-label", "-Wno-parentheses-equality"]


def compile_units(files, njobs=None):
    """The objects of the translated C files, compiled njobs at a time (jobs()) and cached by a hash of each file's
    text, the flags and emcc's version (CACHE/units): a rebuild compiles only the files that changed."""
    from concurrent.futures import ThreadPoolExecutor
    flags = CFLAGS + UNIT_FLAGS + ["-isystem", simde_include()]
    ver = _emcc_version()
    d = CACHE / "units"
    d.mkdir(parents=True, exist_ok=True)
    todo, objs = [], []
    for name, text in files:
        key = hashlib.sha256(text.encode() + " ".join(flags).encode() + ver.encode()).hexdigest()[:20]
        obj = d / f"{Path(name).stem}-{key}.o"
        objs.append(obj)
        if not obj.exists():
            todo.append((name, text, obj))

    def one(job):
        name, text, obj = job
        c = obj.with_name(f"{obj.stem}.{os.getpid()}.c")
        tmp = obj.with_name(f"{obj.name}.{os.getpid()}.tmp")
        c.write_text(text)
        try:
            emcc(*flags, "-c", "-o", tmp, c)
            os.replace(tmp, obj)
        finally:
            c.unlink(missing_ok=True)
            tmp.unlink(missing_ok=True)

    todo.sort(key=lambda j: -len(j[1]))  # the biggest first: they finish last
    with ThreadPoolExecutor(njobs or jobs()) as ex:
        list(ex.map(one, todo))
    return objs


def build(src, out, path=None, keep_c=False, env="node"):
    """A tern program compiled (compiler.py's assembly), translated to C, and linked with the runtime into out
    (out.js + out.wasm) for env ("node" or "web": ENV_FLAGS). Returns out. keep_c: the C files stay in out.tern-c/."""
    from . import compiler, gpuk_wgsl
    saved = compiler.GPU_SOURCE
    compiler.GPU_SOURCE = lambda prog: gpuk_wgsl.source(prog, prefix="tk_")  # (gpu kernels: WGSL for WebGPU)
    try:
        asm = compiler.compile_source(src, path=path)
    finally:
        compiler.GPU_SOURCE = saved
    if isinstance(asm, tuple):
        asm = asm[0]
    out = Path(out)
    files = translate(asm)
    if keep_c:
        d = out.with_suffix(".tern-c")
        d.mkdir(parents=True, exist_ok=True)
        for name, text in files:
            (d / name).write_text(text)
    objs = compile_units(files)
    emcc(*objs, *runtime_objects(), *LINK_FLAGS, *ENV_FLAGS[env], "-o", out)
    return out


def main(argv=None):
    import argparse
    import sys
    ap = argparse.ArgumentParser(description="Compile a tern program to WebAssembly (docs/wasm.md).")
    ap.add_argument("file")
    ap.add_argument("-o", "--output", help="the program's .js (with its .wasm next to it); default: next to the source")
    ap.add_argument("--run", action="store_true", help="run it under Node after building")
    ap.add_argument("--keep-c", action="store_true", help="keep the translated C (in out.tern-c/)")
    ap.add_argument("--web", action="store_true", help="for a browser page (in-memory files, TernProgram()) instead of Node")
    ap.add_argument("args", nargs="*")
    a = ap.parse_args(argv)
    why = available()
    if why:
        sys.exit(f"wasm: {why}")
    p = Path(a.file)
    out = Path(a.output) if a.output else p.with_suffix(".js")
    build(p.read_text(), out, path=p, keep_c=a.keep_c, env="web" if a.web else "node")
    if a.run:
        code, so, se = run(out, *a.args)
        sys.stdout.write(so)
        sys.stderr.write(se)
        sys.exit(code)


if __name__ == "__main__":
    main()
