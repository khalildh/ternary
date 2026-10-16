"""C foreign function interface: the type table shared by the compiler and the interpreter, and
the interpreter's calls through ctypes. Unsafe by nature: tern trusts the declaration.

    extern fn cos(x: float) -> float                      # libSystem (libc + libm) on macOS
    extern "z" fn zlibVersion() -> str                     # -lz / libz.dylib
    extern "/path/libfoo.dylib" { fn mix(a: int, b: float) -> float }
    extern framework "Accelerate" fn cblas_ddot(...)       # -framework Accelerate

The compiler emits `bl _name` with the AAPCS64 registers (x0.. for integers / pointers, d0.. for
doubles, numbered independently) and the conversions below; the interpreter does the same
conversions and checks around a ctypes call, so a program behaves the same in both.
"""

import ctypes
import ctypes.util
import sys

from .runtime import FALSE, INT_MAX, TRUE, Logic, TernError

# declaration type -> (tern type, C kind)
TYPES = {
    "int": ("int", "i64"), "int64": ("int", "i64"), "int32": ("int", "i32"), "uint8": ("int", "u8"),
    "float": ("float", "f64"), "double": ("float", "f64"), "float32": ("float", "f32"),
    "bool": ("logic", "bool"), "logic": ("logic", "bool"),
    "str": ("str", "cstr"), "cstr": ("str", "cstr"),
    "ptr": ("ptr", "ptr"),
}
FLOAT_KINDS = ("f64", "f32")
MAX_ARGS = 8  # every argument in a register: no stack arguments, no varargs
RANGES = {"i32": (-2**31, 2**31 - 1), "u8": (0, 255)}
KIND_NAMES = {"i32": "int32", "u8": "uint8"}


# -- error messages (the compiled code reports the same ones)
def arg_range_msg(name, i, kind):
    return f"{name}(): argument {i + 1} out of range for {KIND_NAMES[kind]}"


def arg_unknown_msg(name, i):
    return f"{name}(): argument {i + 1} is unknown; a C bool needs true or false"


def ret_range_msg(name):
    return f"{name}() returned a value outside the 40-trit int range"


def ret_null_msg(name):
    return f"{name}() returned a null string"


PTR_STR_NULL = "ptr_str() of a null pointer"


class Ptr:
    """An opaque C pointer: only passed back to C (and ptr_is_null / ptr_str)."""
    __slots__ = ("addr",)

    def __init__(self, addr):
        self.addr = addr or 0

    def __repr__(self):
        return f"<ptr 0x{self.addr:x}>"


def check_decl(decl):
    """Errors in an extern declaration that both implementations report."""
    for p, t in decl.params:
        if t not in TYPES:
            raise TernError(f"{decl.name}(): unknown FFI type {t!r} for {p!r}", decl.pos)
    if decl.ret is not None and decl.ret not in TYPES:
        raise TernError(f"{decl.name}(): unknown FFI return type {decl.ret!r}", decl.pos)
    if len(decl.params) > MAX_ARGS:
        raise TernError(f"{decl.name}(): extern functions take at most {MAX_ARGS} arguments", decl.pos)


def link_flags(prog):
    """clang flags for the libraries / frameworks a program's extern declarations name."""
    flags = []
    for s in prog.stmts:
        if type(s).__name__ != "Extern" or s.lib is None:
            continue
        if s.framework:
            new = ["-framework", s.lib]
        elif "/" in s.lib or s.lib.endswith((".dylib", ".so", ".a")):
            new = [s.lib]
        else:
            new = [f"-l{s.lib}"]
        if not any(flags[i:i + len(new)] == new for i in range(len(flags))):
            flags += new
    return flags


# -- interpreter
CTYPES = {"i64": ctypes.c_int64, "i32": ctypes.c_int32, "u8": ctypes.c_uint8, "f64": ctypes.c_double,
          "f32": ctypes.c_float, "bool": ctypes.c_bool, "cstr": ctypes.c_char_p, "ptr": ctypes.c_void_p}
_libs = {}


LIBSYSTEM = "/usr/lib/libSystem.B.dylib"  # what a compiled program links when no library is named


class _Libs:
    """Several libraries searched in order (Linux's default: the C library, then libm)."""

    def __init__(self, libs):
        self.libs = libs

    def __getattr__(self, name):
        for lib in self.libs:
            try:
                return getattr(lib, name)
            except AttributeError:
                pass
        raise AttributeError(name)


def load_library(lib, framework, pos=None):
    key = (lib, framework)
    if key not in _libs:
        if lib is None and sys.platform != "darwin":  # (a compiled program links libc and -lm)
            _libs[key] = _Libs([ctypes.CDLL(ctypes.util.find_library(n) or f"lib{n}.so.6") for n in ("c", "m")])
            return _libs[key]
        if lib is None:
            names = [LIBSYSTEM]
        elif framework and sys.platform != "darwin":
            raise TernError(f"extern framework {lib!r}: frameworks exist on macOS only", pos)
        elif framework:
            names = [f"/System/Library/Frameworks/{lib}.framework/{lib}"]
        elif "/" in lib or lib.endswith((".dylib", ".so")):
            names = [lib]
        else:
            names = [ctypes.util.find_library(lib), f"lib{lib}.dylib", f"lib{lib}.so", lib]
        for n in names:
            if n is None:
                continue
            try:
                _libs[key] = ctypes.CDLL(n)
                break
            except OSError:
                pass
        else:
            raise TernError(f"cannot load library {lib!r}", pos)
    return _libs[key]


def resolve(decl, lib, framework):
    """The ctypes function for an extern declaration. Both implementations call this before the
    program runs (the compiler while type-checking), so a missing library or symbol is an error at
    its declaration whether or not the function is ever called."""
    check_decl(decl)
    try:
        return getattr(load_library(lib, framework, decl.pos), decl.name)
    except AttributeError:
        raise TernError(f"cannot find C function {decl.name!r}", decl.pos) from None


def _type_name(v):
    from .interp import type_name
    return type_name(v)


def bind(decl, lib, framework):
    """A Python callable for an extern declaration, with the compiler's conversions and checks."""
    name = decl.name
    cfn = resolve(decl, lib, framework)
    kinds = [TYPES[t][1] for _, t in decl.params]
    cfn.argtypes = [CTYPES[k] for k in kinds]
    rkind = None if decl.ret is None else TYPES[decl.ret][1]
    cfn.restype = None if rkind is None else ctypes.c_void_p if rkind == "cstr" else CTYPES[rkind]
    want = [TYPES[t][0] for _, t in decl.params]

    def call(*args):
        if len(args) != len(kinds):
            raise TernError(f"{name}() takes {len(kinds)} arguments, got {len(args)}")
        cargs = []
        for i, (v, k, w) in enumerate(zip(args, kinds, want)):
            ok = {"int": type(v) is int, "float": type(v) is float, "logic": isinstance(v, Logic),
                  "str": isinstance(v, str), "ptr": isinstance(v, Ptr)}[w]
            if not ok:
                raise TernError(f"{name}(): argument {i + 1} must be {w}, got {_type_name(v)}")
            if k in RANGES and not RANGES[k][0] <= v <= RANGES[k][1]:
                raise TernError(arg_range_msg(name, i, k))
            if k == "bool":
                if v.v == 0:
                    raise TernError(arg_unknown_msg(name, i))
                v = v.v > 0
            elif k == "cstr":
                v = v.encode()
            elif k == "ptr":
                v = v.addr
            cargs.append(v)
        r = cfn(*cargs)
        if rkind is None:
            return None
        if rkind == "i64" and not -INT_MAX <= r <= INT_MAX:
            raise TernError(ret_range_msg(name))
        if rkind == "bool":
            return TRUE if r else FALSE
        if rkind == "cstr":
            if not r:
                raise TernError(ret_null_msg(name))
            return ctypes.string_at(r).decode("utf-8", errors="replace")
        if rkind == "ptr":
            return Ptr(r)
        return r

    call.__name__ = name
    return call


def _ptr_is_null(p):
    if not isinstance(p, Ptr):
        raise TernError(f"ptr_is_null() needs a ptr, got {_type_name(p)}")
    return TRUE if p.addr == 0 else FALSE


def _ptr_str(p):
    if not isinstance(p, Ptr):
        raise TernError(f"ptr_str() needs a ptr, got {_type_name(p)}")
    if p.addr == 0:
        raise TernError(PTR_STR_NULL)
    return ctypes.string_at(p.addr).decode("utf-8", errors="replace")


BUILTINS = {"ptr_null": lambda: Ptr(0), "ptr_is_null": _ptr_is_null, "ptr_str": _ptr_str}
