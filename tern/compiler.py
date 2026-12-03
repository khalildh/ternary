"""Compile the integer/trit core of tern to ARM64 assembly (Apple Silicon).

    uv run python -m tern.compiler examples/demo.tern --run
    uv run python -m tern.compiler prog.tern -S        # print the assembly
    uv run python -m tern.compiler prog.tern --run -- a b c   # args() == ["a", "b", "c"]

build() and this command line compile with ternc (tern/tc, docs/ternc.md: the compiler written in tern, which gives
this file's assembly byte for byte) where it runs, macOS on arm64, and with this file otherwise; TERN_COMPILER=python
or -g (a debug build) selects this file (compiler_choice). compile_source is always this file: the reference.

Encodings chosen per value:
- int:  one 64-bit register holding the 40-trit balanced value. + - * are inlined
        with an overflow/range check; only results that leave the 40-trit range
        call the C runtime (tern/rt.c) to wrap. Negation never overflows (the
        range is symmetric), so it is a single `neg`.
- trit: a register holding -1 / 0 / +1. min/max are cmp + csel, negate is neg,
        comparisons are cmp + cset.
- logic: the same -1 / 0 / +1 register as a trit (false / unknown / true); the two are
        distinct only to the type checker. Comparisons produce logic, `if` / `while` need it. Trit-wise logic on whole ints goes through
        the (p, n) bit planes in the runtime.
- str:  a pointer to a NUL-terminated UTF-8 C string (literals, tern(), the stdlib in tern/rt_std.c).

- float: an f64 carried as raw bits in the same 64-bit slot; arithmetic moves it
        into d registers (fadd / fmul / fcmp ...).
- lists, float vectors / matrices and records: pointers to runtime structs;
        a field access is one load at a fixed offset (RECORDS below).
- trits / ints: pointers to a packed (p, n) trit matrix and an int64 vector in
        the runtime. matvec runs a NEON kernel the compiler emits (see
        tern/kernels.py): AND + CNT over 128 trits per instruction, no multiplies.

- parallel for: the body is outlined as body(ctx, i) over a snapshot of the outside variables
        it reads and run by rt_par_for (tern/rt_par.c, GCD); `gpu parallel for` also embeds
        a Metal kernel translated by tern/msl.py, run by tern/rt_gpu_lang.m. See par_for and
        the README ("Data-parallel loops").

Supported: int, trit, str, float, list, the model's records, trits, ints and
float vectors; let / assignment; functions and closures; return,
if / else, while, match; and the builtins used by examples/forward.tern. Not yet:
float-vector-by-scalar ops. tfloat / rational / decimal are pointers to num_t
structs in tern/rt_numbers.c (arbitrary precision; every op calls the runtime).

- fn:   a pointer to a heap closure {code pointer, captured boxes...}; a call through a
        value passes it in x15 and does `blr`. Variables a nested function captures live
        in 8-byte heap boxes (fresh per execution of their `let`, so per loop iteration),
        shared by every closure and the defining scope. Top-level functions are called
        directly; used as values they are static closures.
        Functions are generic (let-polymorphism): a function's type is generalized once its
        definition group is solved (top level: a strongly connected component of the call
        graph; nested: an SCC of the block's nested functions, checked once all of its `fn`s and
        callees are) and instantiated at each use. Code is monomorphized:
        one copy per distinct instance (_f_name_N / _clN_name), since print, +, indexing ...
        lower per type. A generic nested function's closure holds only its boxes; a call names
        the instance directly (bl, closure in x15) and a use as a value copies the closure with
        that instance's code pointer. Parameters and recursive uses stay monomorphic.
        A nested function may call a sibling defined later in its block: the sibling's binding
        exists (as 0) from the start of the block, and a use that can run before its `fn` checks
        for 0 and fails with "undefined name", as in the interpreter.
- tasks: `spawn f(args)` calls rt_spawn (tern/rt_conc.c: one pthread per task) with the closure
        and arguments; chan[T] / task[T] / opt[T] are pointers to runtime structs. The checker
        enforces that tasks share nothing mutable (check_spawns, check_sendable; looking
        through the declared field types of user types) and that a recv result's `unknown` is
        handled (r.ok only as a match subject, r.value only in its true arm). Mutable values
        crossing a task boundary are copied by the runtime following a static copy descriptor
        per concrete type (CodeGen.copy_desc), which also re-checks generic code per instance.
        Programs that spawn lock stdout per print and poll the GC's stop flag in loops.
"""

import argparse
import functools
import itertools
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import datatypes as D
from . import gpuk
from . import gpuk_msl
from . import msl
from . import parallel
from . import ffi
from . import target
from . import fzk
from . import parser as P
from . import std as STD
from . import ranges as R
from . import tensor_types as TTY
from .kernels import MATVEC_KERNEL
from .modules import Linker
from .runtime import INT_MAX, TernError

RUNTIME_C = Path(__file__).with_name("rt.c")
RUNTIME_TVEC_C = Path(__file__).with_name("rt_tvec.c")  # packed trit vectors (NEON)
RUNTIME_NUMBERS_C = Path(__file__).with_name("rt_numbers.c")  # tfloat / rational / decimal (bignum)
RUNTIME_GC_C = Path(__file__).with_name("rt_gc.c")  # garbage collector: rt_alloc and friends
RUNTIME_TRAIN_C = Path(__file__).with_name("rt_train.c")  # backward kernels, integer trit update
RUNTIME_INT_C = Path(__file__).with_name("rt_int.c")  # integer-only forward pass (tern/intref.py)
RUNTIME_INT_STEP_C = Path(__file__).with_name("rt_int_step.c")  # float-free trainer support (tern/intops_step.py)
RUNTIME_INT_PARAMS_C = Path(__file__).with_name("rt_int_params.c")  # integer update of non-ternary params
RUNTIME_FFI_C = Path(__file__).with_name("rt_ffi.c")  # C FFI helpers (tern/ffi.py)
RUNTIME_STD_C = Path(__file__).with_name("rt_std.c")  # stdlib: args, strings, files, math, random, time
RUNTIME_DP_C = Path(__file__).with_name("rt_dp.c")  # data-parallel BitLinear training step (tern/dp.py)
RUNTIME_IC_C = Path(__file__).with_name("rt_ic.c")  # the Interaction Calculus reducer (tern/ic_native.py, docs/ic.md)
RUNTIME_METAL_M = Path(__file__).with_name("rt_metal.m")  # GPU matmul via Metal (lazy; tern/metal/*.metal)
RUNTIME_CONC_C = Path(__file__).with_name("rt_conc.c")  # tasks (threads) and channels
RUNTIME_TENSOR_C = Path(__file__).with_name("rt_tensor.c")  # tensor[dtype, rank] (tern/tensor.py, tensor_types.py)
RUNTIME_TENSOR_GPU_C = Path(__file__).with_name("rt_tensor_gpu.c")  # fused GPU primitives on tensors (tern/tgpu.py)

INT, TRIT, STR, UNIT = "int", "trit", "str", "unit"
LOGIC = "logic"  # Kleene truth value; same -1 / 0 / +1 register encoding as a trit
TRITS, INTS = "trits", "ints"  # packed trit matrix, int vector (pointers to runtime structs)
FLOAT, FVEC, FMAT = "float", "floats", "fmatrix"  # f64 (raw bits in a slot), float vector / matrix
TVEC = "tvec"  # packed (p, n) trit vector: pointer to a tvec_t in tern/rt_tvec.c
TFLOAT, RATIONAL, DECIMAL = "tfloat", "rational", "decimal"  # pointers to a num_t in tern/rt_numbers.c
NUMS = (TFLOAT, RATIONAL, DECIMAL)
NUM_KIND = {TFLOAT: 0, RATIONAL: 1, DECIMAL: 2}  # num_t.kind
PTR = "ptr"  # an opaque C pointer from an extern function (tern/ffi.py)


# Mutable kinds: values of these types (and records, sum values and tuples holding them) are
# deep-copied when they cross a task boundary, and a spawned function may not capture them.
MUTABLE_KINDS = ("list", INTS, FVEC, "map", "set")
COPIED_THROUGH = ("list", "map", "set", "adt", "tup")  # compound kinds whose contents are copied with them


def ListT(elem):
    return ("list", elem)


# concurrency (tern/rt_conc.c): chan[T] a channel, task[T] a task handle, opt[T] the result of
# try_recv / recv_timeout ({ok: logic, value: T}). Like list[T], one element type.
CONTAINERS = ("list", "chan", "task", "opt", "set")


def MapT(key, val):
    """map[k, v] and set[k]: pointers to the std record Map[k, v] (tern/std/map.tern)."""
    return ("map", key, val)


MAPPY = ("map", "set")
# map / set builtins (Checker.map_call, CodeGen.map_call; the interpreter's are in tern/maps.py)
MAP_ARITY = {"map_new": 0, "set_new": 0, "map_of": 1, "set_of": 1, "map_set": 3, "map_get": 2, "map_get_or": 3,
             "map_has": 2, "map_remove": 2, "map_keys": 1, "map_values": 1, "map_items": 1,
             "set_add": 2, "set_has": 2, "set_remove": 2, "set_items": 1}
HASHABLE = ("int", "trit", "logic", "str", "adt", "tup")  # key types (Checker.check_hashable)


def ChanT(elem):
    return ("chan", elem)


def FnT(params, ret):
    """A function value: a pointer to a closure {code, captured boxes...}."""
    return ("fn", tuple(params), ret)


# Record types produced by builtins. Field order must match the C structs in tern/rt.c.
RECORDS = {
    "bitlinear": [("w", TRITS), ("scale", FLOAT)],
    "quant": [("ints", INTS), ("scale", FLOAT)],
    "layer": [("attn_norm", FVEC), ("q", "bitlinear"), ("k", "bitlinear"), ("v", "bitlinear"),
              ("o", "bitlinear"), ("attn_subln", FVEC), ("mlp_norm", FVEC), ("gate", "bitlinear"),
              ("up", "bitlinear"), ("down", "bitlinear"), ("mlp_subln", FVEC)],
    "model": [("embed", FMAT), ("norm", FVEC), ("n_heads", INT), ("layers", ListT("layer"))],
    # integer-only forward pass (tern/rt_int.c); "i8mat" is the opaque int8 embedding / head
    "iquant": [("ints", INTS), ("scale", INT)],
    "ibitlinear": [("w", TRITS), ("scale", INT), ("shift", INT), ("bits", INT)],
    "ilayer": [("attn_norm", INTS), ("q", "ibitlinear"), ("k", "ibitlinear"), ("v", "ibitlinear"),
               ("o", "ibitlinear"), ("attn_subln", INTS), ("mlp_norm", INTS), ("gate", "ibitlinear"),
               ("up", "ibitlinear"), ("down", "ibitlinear"), ("mlp_subln", INTS)],
    "imodel": [("n_heads", INT), ("layers", ListT("ilayer")), ("norm", INTS), ("rope", INTS), ("silu", INTS),
               ("embed", "i8mat")],
    # three ints (iembed_get: {a: int8 values, b: row scales})
    "igrads": [("a", INTS), ("b", INTS), ("c", INTS)],
    # tensor-typed entry points of the fused GPU primitives (tern/rt_tensor_gpu.c, tern/tgpu.py)
    "tglu": [("gate", "tensor[int16, 2]"), ("up", "tensor[int16, 2]"), ("g", "tensor[int32, 2]")],
    "tlinb": [("dx", "tensor[int64, 2]"), ("dw", INTS), ("sat", INT)],
    "tattn": [("out", "tensor[int32, 2]"), ("mx", "tensor[int32, 2]"), ("sum", "tensor[int64, 2]")],
    "tattnb": [("dq", "tensor[int32, 2]"), ("dk", "tensor[int32, 2]"), ("dv", "tensor[int32, 2]"), ("sat", INT)],
    "tloss": [("loss", "tensor[int64, 1]"), ("lmx", "tensor[int64, 1]"), ("lsum", "tensor[int64, 1]"),
              ("dlogits", "tensor[int64, 2]")],
    "theadb": [("dh", "tensor[int32, 2]"), ("de", "tensor[int64, 2]"), ("sat", INT)],
    "tnorm": [("q", "tensor[int8, 2]"), ("a", "tensor[int64, 1]"), ("rms", "tensor[int64, 1]"),
              ("q64", "tensor[int64, 2]")],
    "tnormb": [("dx", "tensor[int32, 2]"), ("dg", "tensor[int64, 1]")],
    "tglub": [("dgate", "tensor[int32, 2]"), ("dup", "tensor[int32, 2]")],
    # the data-parallel BitLinear gradients (tern/rt_dp.c, tern/dp.py)
    "tdpg": [("dx", "tensor[int64, 2]"), ("g", "tensor[int64, 2]")],
}
FLOAT_CONSTS = {"PI": 3.141592653589793, "E": 2.718281828459045}  # math.pi, math.e
# stdlib builtins checked and lowered per argument type (tern/stdlib.py, tern/rt_std.c)
STD_POLY = {"str", "format", "shuffle", "abs", "min", "max", "pop"}
PRINTABLE = (INT, TRIT, LOGIC, STR, TRITS, INTS, FLOAT, FVEC, FMAT, TVEC, *NUMS)
# what print / str / format take: the above, and user types, tuples, lists, maps and sets of them
# (every component printable too: Checker.deep_allow; CodeGen.print_helper)
PRINTABLE_KINDS = (*PRINTABLE, "adt", "tup", "list", "map", "set", "tensor")
DEEP_KINDS = ("adt", "tup", "list", "map", "set")  # kinds whose components Checker.deep_allow checks
# GF(3) and the trit algebra on two trits (x0, x1; -1 / 0 / +1) -> x0, inline (tern/tvec.py); the tvec_<name>
# versions are plane ops in tern/rt_tvec.c
_GF3_WRAP = ["cmp x0, #1", "sub x2, x0, #3", "csel x0, x2, x0, gt",  # +2 -> -1
             "cmn x0, #1", "add x2, x0, #3", "csel x0, x2, x0, lt"]  # -2 -> +1
TRIT_OPS = {
    "gf3_add": ["add x0, x0, x1", *_GF3_WRAP],
    "gf3_sub": ["sub x0, x0, x1", *_GF3_WRAP],
    "gf3_mul": ["mul x0, x0, x1"],
    "consensus": ["cmp x0, x1", "csel x0, x0, xzr, eq"],
    # saturating sum = sign(a + b) on -2..2
    "accept": ["add x0, x0, x1", "cmp x0, #0", "cset x1, gt", "csetm x2, lt", "orr x0, x1, x2"],
}
# stdlib builtins with fixed signatures; each lowers to `bl _rt_<name>` unless CodeGen.INLINE has it
STD_BUILTINS = {
    "args": ([], ListT(STR)), "env": ([STR], STR), "has_env": ([STR], LOGIC), "exit": ([INT], UNIT),
    "substr": ([STR, INT, INT], STR), "split": ([STR, STR], ListT(STR)), "join": ([ListT(STR), STR], STR),
    "trim": ([STR], STR), "starts_with": ([STR, STR], LOGIC), "ends_with": ([STR, STR], LOGIC),
    "contains": ([STR, STR], LOGIC), "find": ([STR, STR], INT), "replace": ([STR, STR, STR], STR),
    "parse_int": ([STR], INT), "parse_float": ([STR], FLOAT), "chr": ([INT], STR), "ord": ([STR], INT),
    "read_file": ([STR], STR), "write_file": ([STR, STR], UNIT), "append_file": ([STR, STR], UNIT),
    "read_lines": ([STR], ListT(STR)), "file_exists": ([STR], LOGIC),
    "read_bytes": ([STR], INTS), "write_bytes": ([STR, INTS], UNIT),
    "file_size": ([STR], INT), "read_bytes_at": ([STR, INT, INT], INTS), "append_bytes": ([STR, INTS], UNIT),
    "bytes_str": ([INTS], STR), "str_bytes": ([STR], INTS),
    **{f: ([FLOAT], FLOAT) for f in ("sqrt", "exp", "log", "sin", "cos", "tan", "floor", "ceil", "round")},
    "atan2": ([FLOAT, FLOAT], FLOAT), "pow": ([FLOAT, FLOAT], FLOAT),
    "rand_seed": ([INT], UNIT), "rand_int": ([INT, INT], INT), "rand_float": ([], FLOAT),
    "secure_int": ([INT, INT], INT), "secure_bytes": ([INT], INTS),
    "now_unix": ([], INT), "sleep_ms": ([INT], UNIT),
    "on_error": ([FnT([STR], UNIT)], UNIT),
}
# the prelude's Option / Result (tern/datatypes.py): Some / Ok are tag 0, None / Err tag 1
def OptionT(t):
    return ("adt", "Option", (t,))


def ResultT(t, e):
    return ("adt", "Result", (t, e))


# non-failing variants of stdlib builtins (tern/rt_std.c): Err(message) / None instead of an error
STD_BUILTINS.update({
    "try_parse_int": ([STR], ResultT(INT, STR)), "try_parse_float": ([STR], ResultT(FLOAT, STR)),
    "try_read_file": ([STR], ResultT(STR, STR)), "try_read_lines": ([STR], ResultT(ListT(STR), STR)),
    "try_read_bytes": ([STR], ResultT(INTS, STR)), "try_find": ([STR, STR], OptionT(INT)),
    # stdin by lines, TCP connections (tern/std/http.tern)
    "read_line": ([], OptionT(STR)), "tcp_connect": ([STR, INT, INT], ResultT(INT, STR)),
    "tcp_send": ([INT, INTS], ResultT(INT, STR)), "tcp_recv": ([INT, INT], ResultT(INTS, STR)),
    "tcp_close": ([INT], UNIT),
})
# Option / Result builtins checked per argument type (Checker.result_call, CodeGen.result_call)
RESULT_BUILTINS = {"try_get": 2, "unwrap": 1, "expect": 2, "panic": 1}
ARITH_OPS = {"+": (INT, FLOAT, FVEC, *NUMS, "tensor", STR), "-": (INT, FLOAT, FVEC, *NUMS, "tensor"),
             "*": (INT, FLOAT, FVEC, *NUMS, "tensor"), "/": (INT, FLOAT, FVEC, *NUMS, "tensor"),
             "&": (INT, TRIT, LOGIC, TVEC, "tensor"), "|": (INT, TRIT, LOGIC, TVEC, "tensor")}  # operand kinds
ORDERED = (INT, TRIT, FLOAT, STR, *NUMS)  # kinds with < <= > >= <=>
ORDERED_OPTION = (*ORDERED, "adt")  # < <= > >= also on Option[ordered], lifted (unknown if either is None)
ORDER_HELPERS = {"<": "olt", "<=": "ole", ">": "ogt", ">=": "oge"}  # DataGen.order_helper per op
ORDER_OPS = {v: k for k, v in ORDER_HELPERS.items()}
CONDS = {"<": "lt", "<=": "le", ">": "gt", ">=": "ge", "==": "eq", "!=": "ne"}


# ------------------------------------------------------------- types


class TVar:
    """A type variable. A rigid one (rigid: its name) is a declared type parameter of an annotated
    function (fn f[a](x: a) -> a) while that function's body is checked: it unifies only with
    unbound flexible variables, so the body cannot fix it to a particular type."""
    rigid = None  # the type parameter's name while rigid
    name = None  # the type parameter's name, for messages

    def __init__(self, rigid=None):
        self.ref = None
        if rigid is not None:
            self.rigid = self.name = rigid


def find(t):
    while isinstance(t, TVar) and t.ref is not None:
        t = t.ref
    return t


def kind(t):
    """'list' for list types, 'tensor' for tensor types, else the ground type (or a TVar if unresolved)."""
    t = find(t)
    if isinstance(t, str) and t.startswith("tensor["):
        return "tensor"
    return t[0] if isinstance(t, tuple) else t


def comps(t):
    """Component types of a compound type: list[e] (and the other CONTAINERS), fn(...) -> r,
    ("adt", name, args), ("tup", items)."""
    if t[0] in CONTAINERS:
        return [t[1]]
    if t[0] == "fn":
        return [*t[1], t[2]]
    if t[0] == "map":
        return [t[1], t[2]]
    return list(t[-1])


def remake(t, cs):
    if t[0] in CONTAINERS:
        return (t[0], cs[0])
    if t[0] == "fn":
        return FnT(cs[:-1], cs[-1])
    if t[0] == "map":
        return MapT(cs[0], cs[1])
    if t[0] == "adt":
        return ("adt", t[1], tuple(cs))
    return ("tup", tuple(cs))


def show_type(t):
    t = find(t)
    if isinstance(t, TVar):
        return t.name or "?"
    if isinstance(t, tuple) and t[0] == "adt":
        return t[1] + (f"[{', '.join(show_type(a) for a in t[2])}]" if t[2] else "")
    if isinstance(t, tuple) and t[0] == "tup":
        return f"({', '.join(show_type(a) for a in t[1])})"
    if isinstance(t, tuple) and t[0] == "fn":
        return f"fn({', '.join(show_type(p) for p in t[1])}) -> {show_type(t[2])}"
    if isinstance(t, tuple) and t[0] == "map":
        return f"map[{show_type(t[1])}, {show_type(t[2])}]"
    return f"{t[0]}[{show_type(t[1])}]" if isinstance(t, tuple) else t


def occurs(v, t):
    t = find(t)
    if t is v:
        return True
    if isinstance(t, tuple):
        return any(occurs(v, c) for c in comps(t))
    return False


def ftv(t, acc):
    """Add the unresolved type variables of t to the ordered dict acc."""
    t = find(t)
    if isinstance(t, TVar):
        acc.setdefault(t)
    elif isinstance(t, tuple):
        for c in comps(t):
            ftv(c, acc)
    return acc


def subst(t, m):
    """t with the type variables in m replaced."""
    t = find(t)
    if isinstance(t, TVar):
        return m.get(t, t)
    if isinstance(t, tuple):
        return remake(t, [subst(c, m) for c in comps(t)])
    return t


class Scheme:
    """A generalized function type: for all qvars, type, provided the constraints hold.
    qvars are every type variable of the definition group's body that the environment does not
    fix, so one instance (a value per qvar) determines the type of every node in the body."""

    def __init__(self, qvars, type_, constraints):
        self.qvars, self.type, self.constraints = qvars, type_, constraints


class Checker(TTY.TensorChecker):
    """Unification-based inference with let-polymorphism: a function's type is generalized once
    its definition group (a strongly connected component of the call graph of the top-level
    functions, or of a block's nested functions) is solved, and instantiated afresh at every use. The code generator
    emits one specialized copy per distinct instance."""

    BUILTINS = {
        "tern": ([INT], STR), "sign": ([INT], TRIT),
        # digits of ints, parts of tfloats (tern/rt_numbers.c, tern/numbers.py); each lowers to `bl _rt_<name>`
        "trit_at": ([INT, INT], TRIT), "with_trit": ([INT, INT, TRIT], INT), "trit_weight": ([INT], INT),
        "trit_len": ([INT], INT), "tfloat_parts": ([TFLOAT], ("tup", (INT, INT))), "tfloat_from_parts": ([INT, INT], TFLOAT),
        "load_trits": ([STR], TRITS), "load_ints": ([STR], INTS),
        "matvec": ([TRITS, INTS], INTS), "clock_ns": ([], INT),
        # batched products on CPU or GPU (tern/rt_metal.m): ints hold T vectors back to back
        **{f"matmul{s}": ([TRITS, INTS], INTS) for s in ("", "_cpu", "_gpu", "_t", "_t_cpu", "_t_gpu")},
        "load_model": ([STR], "model"), "row": ([FMAT, INT], FVEC), "fmatvec": ([FMAT, FVEC], FVEC),
        "rmsnorm": ([FVEC, FVEC], FVEC), "quantize": ([FVEC], "quant"), "rescale": ([INTS, FLOAT], FVEC),
        "rope": ([FVEC, INT, INT], FVEC), "silu": ([FVEC], FVEC), "argmax": ([FVEC], INT),
        "attend": ([FVEC, ListT(FVEC), ListT(FVEC), INT], FVEC), "save_floats": ([STR, ListT(FVEC)], UNIT),
        # tvec (tern/rt_tvec.c); each lowers to `bl _rt_<name>`
        "tvec": ([ListT(TRIT)], TVEC), "tvec_of": ([INT], TVEC), "tvec_zeros": ([INT], TVEC),
        "tvec_get": ([TVEC, INT], TRIT), "tvec_len": ([TVEC], INT), "tvec_list": ([TVEC], ListT(TRIT)),
        "tvec_int": ([TVEC], INT), "tvec_count": ([TVEC, TRIT], INT), "tvec_all": ([TVEC], LOGIC),
        "tvec_dot": ([TVEC, TVEC], INT),
        "tvec_any": ([TVEC], LOGIC),
        "tvec_hamming": ([TVEC, TVEC], INT), "tvec_agree": ([TVEC, TVEC], INT), "tvec_sum": ([TVEC], INT),
        "tvec_find": ([TVEC, TRIT], INT), "tvec_concat": ([TVEC, TVEC], TVEC), "tvec_repeat": ([TVEC, INT], TVEC),
        "tvec_reverse": ([TVEC], TVEC), "tvec_rotl": ([TVEC, INT], TVEC), "tvec_rotr": ([TVEC, INT], TVEC),
        # GF(3) and the trit algebra: inline on trits (TRIT_OPS), plane ops on tvecs (rt_tvec.c)
        **{f: ([TRIT, TRIT], TRIT) for f in TRIT_OPS},
        **{f"tvec_{f}": ([TVEC, TVEC], TVEC) for f in TRIT_OPS},
        "tvec_matches": ([TVEC, TVEC], LOGIC),
        "ints_zeros": ([INT], INTS), "floats_zeros": ([INT], FVEC),  # tern/rt_par.c
        "logic": ([TRIT], LOGIC), "trit": ([LOGIC], TRIT),  # conversions: no code, same encoding
        # binary bit operations on ints (tern/rt_par.c; parallel- and GPU-safe)
        **{f"bit_{op}": ([INT, INT], INT) for op in ("and", "or", "xor", "shl", "shr")},
        # backward kernels and the integer trit update (tern/rt_train.c, tern/trainops.py)
        "matvec_batch": ([TRITS, INTS], INTS), "transpose_trits": ([TRITS], TRITS),
        "matvec_t": ([TRITS, INTS], INTS), "outer_acc": ([TRITS, INTS, INTS], INTS),
        "outer_acc8": ([INTS, INTS, INT], INTS),
        # GPU batches (tern/rt_gpu_batch.m): queue the batch-aware builtins into one command buffer
        "gpu_batch_begin": ([], UNIT), "gpu_batch_end": ([], UNIT),
        "trits_ints": ([TRITS], INTS),
        "train_bench": ([INT, INT, INT, INT, INT], INT),
        # data-parallel BitLinear gradients: dX and the reduced G (tern/rt_dp.c, tern/dp.py)
        **{f"bitlinear_grad_dp{g}": (["tensor[ptrit, 2]", "tensor[trit, 2]", "tensor[int64, 1]", "tensor[int8, 2]", INT],
                                     "tdpg") for g in ("", "_gpu")},
        "ints_trits": ([INTS, INT], TRITS),
        # the Interaction Calculus reducer (tern/rt_ic.c, tern/ic_native.py): a status code
        "ic_reduce_native": (["tensor[int64, 1]"] * 7, INT), "ic_collapse_native": (["tensor[int64, 1]"] * 4, INT),
        "ic_lane_run": (["tensor[int64, 1]"] * 3, INT), "ic_mdd_run": (["tensor[int64, 1]"] * 3, INT),
        # integer-only forward pass (tern/rt_int.c); each lowers to `bl _rt_<name>`
        "load_imodel": ([STR], "imodel"), "iembed": (["imodel", INT], INTS), "inorm": ([INTS, INTS], "iquant"),
        "irescale": ([INTS, INT, INT, INT], INTS), "irope": ([INTS, INT, INT, INTS], INTS),
        "iattend": ([INTS, ListT(INTS), ListT(INTS), INT], INTS), "isilu": ([INTS, INTS], INTS),
        "imul": ([INTS, INTS, INT], INTS), "iadd": ([INTS, INTS], INTS), "ihead": (["imodel", "iquant"], INTS),
        "iargmax": ([INTS], INT), "save_int_rows": ([STR, ListT(INTS)], UNIT),
        # float-free trainer support (tern/rt_int_step.c, tern/intops_step.py); each lowers to `bl _rt_<name>`
        "save_ragged": ([STR, ListT(INTS)], UNIT), "isat_count": ([], INT),
        "load_u16": ([STR, INT, INT], INTS), "u16_len": ([STR], INT), "idot": ([INTS, INTS, INT], INT),
        "iupd_embed": (["imodel", INTS, INT, INT, INT], INT), "iupd_gain": ([INTS, INTS, INT], INT),
        "iupd_scale": (["ibitlinear", INT, INT], INT), "save_imodel": ([STR, "imodel"], INT),
        "iembed_get": (["imodel"], "igrads"),
        "iembed_put": (["imodel", INTS, INTS], INT), "iset_scale": (["ibitlinear", INT], INT),
        # the fused GPU primitives on tensors (tern/rt_tensor_gpu.c, tern/tgpu.py): "not done" = 0 rows
        "tgpu_bitlinear": (["ibitlinear", "tensor[int64, 2]", "tensor[int64, 1]"], "tensor[int16, 2]"),
        "tgpu_bitlinear_res": (["ibitlinear", "tensor[int64, 2]", "tensor[int64, 1]", "tensor[int32, 2]"],
                               "tensor[int32, 2]"),
        "tgpu_bitlinear_glu": (["ibitlinear", "ibitlinear", "tensor[int64, 2]", "tensor[int64, 1]", "tensor[int64, 1]",
                                INT], "tglu"),
        "tgpu_bitlinear_bwd": (["ibitlinear", "tensor[int32, 2]", "tensor[int64, 2]", "tensor[int64, 1]", INT, INT, INT,
                                "tensor[int64, 2]"], "tlinb"),
        "tgpu_attend": (["tensor[int16, 2]", "tensor[int16, 2]", "tensor[int16, 2]", INT, INT], "tattn"),
        "tgpu_attn_bwd": (["tensor[int16, 2]", "tensor[int16, 2]", "tensor[int16, 2]", "tensor[int32, 2]", INT, INT],
                          "tattnb"),
        "tgpu_head_loss": (["tensor[int8, 2]", "tensor[int64, 1]", "tensor[int64, 2]", "tensor[int64, 1]",
                            "tensor[int64, 1]"], "tloss"),
        "tgpu_head_bwd": (["tensor[int8, 2]", "tensor[int64, 1]", "tensor[int64, 2]", "tensor[int64, 1]",
                           "tensor[int64, 2]"], "theadb"),
        # ... and the iops.metal kernels, only inside a GPU batch (gpu_batch_begin / gpu_batch_end)
        "tgpu_norm": (["tensor[int32, 2]", "tensor[int64, 1]"], "tnorm"),
        "tgpu_norm_bwd": (["tensor[int32, 2]", "tensor[int64, 1]", "tensor[int32, 2]"], "tnormb"),
        "tgpu_rope": (["tensor[int16, 2]", "tensor[int64, 3]", INT, INT], "tensor[int16, 2]"),
        "tgpu_rope_bwd": (["tensor[int32, 2]", "tensor[int64, 3]", INT, INT], "tensor[int32, 2]"),
        "tgpu_addc": (["tensor[int32, 2]", "tensor[int32, 2]"], "tensor[int32, 2]"),
        "tgpu_glu_bwd": (["tensor[int16, 2]", "tensor[int16, 2]", "tensor[int32, 2]", "tensor[int64, 1]",
                          "tensor[int64, 1]", INT, INT], "tglub"),
        "tgpu_idot": ([INTS, INT, "tensor[int32, 2]", "tensor[int32, 2]", INT], INT),
        "tgpu_idot16": ([INTS, INT, "tensor[int32, 2]", "tensor[int16, 2]", INT], INT),
        "tgpu_sat32": (["tensor[int64, 2]"], "tensor[int32, 2]"),
        "tgpu_trit_update": (["tensor[ptrit, 2]", "tensor[int8, 2]", INTS, INTS, INTS, INT], INT),
        # integer update of the non-ternary parameters (tern/rt_int_params.c, tern/intops_params.py)
        "pstate": ([INT, INT], INTS), "param_update": ([INTS, INTS, INTS, INTS, INTS, INTS], INT),
        # C FFI (tern/ffi.py): opaque pointers
        "ptr_null": ([], PTR), "ptr_is_null": ([PTR], LOGIC), "ptr_str": ([PTR], STR),
        **STD_BUILTINS,  # args, strings, files, math, random, time (tern/rt_std.c)
    }
    POLYMORPHIC = {"int", "len", "push", "save_ints", "float", *NUMS, *STD_POLY, *RESULT_BUILTINS}  # checked and lowered per argument type
    CONC = {"chan": "_rt_chan_new", "send": "_rt_chan_send", "recv": "_rt_chan_recv", "try_recv": "_rt_chan_try_recv",
            "recv_timeout": "_rt_chan_recv_timeout", "close": "_rt_chan_close", "join": "_rt_task_join"}
    POLYMORPHIC |= set(CONC) | set(MAP_ARITY)

    def __init__(self):
        self.types = {}  # id(expr node) -> type
        self.funcs = {}  # name -> (params, ret, node)
        self.externs = {}  # name -> P.ExternFn: C functions (tern/ffi.py)
        self.gpu_prog = None  # the program's gpu kernels and fns (tern/gpuk.py)
        # constraints on types not known yet, as data so a generic function's can be copied per
        # instance: (kind, types, extra, pos, what); kind "allow" checks the kind of types[0]
        # against extra at the end, the others ("index", "field", "ints") wait for types[0]
        self.deferred = []
        self.pending = []
        self.ret = None
        self.rets = []  # return types of the functions being checked
        self.scopes = []
        # closures: every binding has a key (id of its Let / Func node, or (id(func), i) for a
        # parameter); bindings captured by a nested function live in heap boxes
        self.defs = []  # parallel to scopes: name -> binding key
        self.frames = []  # enclosing functions: (index of their first scope, captures or None)
        self.boxed = set()  # binding keys captured by some nested function
        self.alias = {}  # id(Let/Func) re-binding a name in the same scope -> the earlier key
        self.relets = []  # (key, old type, new type, pos)
        self.captures = {}  # id(nested Func) -> captured names, in closure-slot order
        self.nested = []  # nested Func nodes
        # polymorphism
        self.schemes = {}  # id(Func) -> Scheme, for every generalized function (qvars may be empty)
        self.insts = {}  # id(Name node) naming a function -> (Func node, {qvar: type} or None = same instance)
        # builtin calls bound to a std tern function (tern/std): (Call node, std function name,
        # argument types, result type); instantiated after inference (Checker.bind_std) into insts
        self.std_calls = []
        self.fn_bindings = {}  # binding key -> nested Func node, for functions that may be generalized
        self.parent = {}  # id(Func) -> the enclosing Func node, or None
        self.fstack = []  # Func nodes being checked, innermost last
        self.type_log = []  # every type given to a node or an instance, in order
        self.all_qvars = set()
        self.blocks = []  # per enclosing block: (names bound more than once in it, names assigned in it)
        # nested functions that call a sibling defined later in the same block
        self.undefined = set()  # ids of Funcs pre-declared at block entry whose `fn` has not run yet
        self.forward_decl = set()  # ids of those Funcs referenced before their `fn` (codegen pre-binds them)
        self.forward_refs = {}  # id(Name node) -> name: may run before the `fn`, so checked at run time
        self.unchecked = set()  # ids of pre-declared Funcs whose definition group is not checked yet
        self.group = set()  # ids of the Funcs of the definition group being checked
        self.premature = set()  # ids of pre-declared Funcs used before their group was checked (monomorphic)
        self.global_vars = {}  # top-level `let` names -> one type, shared by functions and main
        self.used_globals = set()
        # user-defined types (tern/datatypes.py): name -> (param TVars, fields or None, variants or None),
        # field types written over the param TVars (templates: always instantiated with subst)
        self.decl_types = {}
        self.ctor_info = {}  # constructor name -> (type name, tag)
        self.par_infos = {}  # id(ParFor) -> parallel.ParInfo
        # tasks (spawn): what a spawned function can reach, to check that it shares nothing mutable
        self.uses_tasks = False
        self.spawns = []  # (spawned Func node, pos, Spawn node)
        self.spawn_generic = {}  # id(Spawn node) -> [(target, name, type with type variables, via)]: see check_spawns
        self.cap_keys = {}  # id(nested Func) -> {captured name: binding key}
        self.key_types = {}  # binding key -> type
        self.func_of_key = {}  # binding key of a `fn` statement -> its Func node
        self.assigned_keys = set()  # binding keys assigned (`x = ...`) or re-bound after their `let`
        self.global_uses = {}  # id(Func) -> global names it (or a function nested in it) reads or writes
        self.top_uses = {}  # id(Func) -> top-level functions it (or a function nested in it) names
        self.global_funcs = {}  # main-level `fn` names -> Func node
        self.mutable_globals = set()  # global names assigned or re-bound
        self.sendable_checks = []  # (type, pos, what): values that cross a task boundary
        self.ok_subjects = set()  # ids of `r.ok` Field nodes that are a match subject
        self.proven = []  # names r inside the true arm of `match r.ok`
        # annotations: the type parameters in scope (name -> TVar, rigid while their function is checked)
        self.tyvars = {}
        self.fn_tyvars = {}  # id(annotated Func) -> its type parameters (and its enclosing functions')
        self.pretyped = {}  # id(argument node) -> its type, checked before the call's own rules ran

    # -- types
    def unify(self, a, b, pos):
        a, b = find(a), find(b)
        if a is b:
            return
        if isinstance(a, TVar) or isinstance(b, TVar):
            v, t = (a, b) if isinstance(a, TVar) else (b, a)
            if v.rigid and isinstance(t, TVar) and not t.rigid:
                v, t = t, v
            if v.rigid:
                other = f"type parameter {t.rigid}" if isinstance(t, TVar) else show_type(t)
                raise TernError(f"type mismatch: {v.rigid} vs {show_type(t)} (type parameter {v.rigid} stands for "
                                f"any type the caller chooses, so it cannot be {other})", pos)
            if occurs(v, t):
                raise TernError(f"recursive type: {show_type(t)}", pos)
            v.ref = t
        elif isinstance(a, tuple) and isinstance(b, tuple) and a[0] == b[0] == "fn":
            if len(a[1]) != len(b[1]):
                raise TernError(f"type mismatch: {show_type(a)} vs {show_type(b)}", pos)
            for x, y in zip(a[1], b[1]):
                self.unify(x, y, pos)
            self.unify(a[2], b[2], pos)
        elif isinstance(a, tuple) and isinstance(b, tuple) and a[0] == b[0] == "map":
            self.unify(a[1], b[1], pos)
            self.unify(a[2], b[2], pos)
        elif isinstance(a, tuple) and isinstance(b, tuple) and a[0] == b[0] and a[0] in ("adt", "tup"):
            if a[0] == "adt" and a[1] != b[1] or len(a[-1]) != len(b[-1]):
                raise TernError(f"type mismatch: {show_type(a)} vs {show_type(b)}", pos)
            for x, y in zip(a[-1], b[-1]):
                self.unify(x, y, pos)
        elif isinstance(a, tuple) and isinstance(b, tuple) and a[0] == b[0]:
            self.unify(a[1], b[1], pos)
        elif a != b:
            raise TernError(f"type mismatch: {show_type(a)} vs {show_type(b)}", pos)

    def allow(self, t, allowed, pos, what):
        self.deferred.append(("allow", (t,), allowed, pos, what))

    def gpu_kernel(self, name):
        return bool(self.gpu_prog) and name in self.gpu_prog.fns and self.gpu_prog.fns[name].kernel

    def launch(self, args, pos):
        """launch(kernel, groups, args...): a gpu kernel (tern/gpuk.py) on groups threadgroups (an int or a
        list of 1..3 ints); buffers take tensors of the matching dtype, scalars ints / floats."""
        if not args or not isinstance(args[0], P.Name) or not self.gpu_kernel(args[0].name) or self.bound(args[0].name):
            got = f" ({args[0].name} is not one)" if args and isinstance(args[0], P.Name) else ""
            raise TernError(f"launch: the first argument must be a gpu kernel{got}", pos)
        fn = self.gpu_prog.fns[args[0].name]
        if len(args) < 2:
            raise TernError(f"launch {fn.name}: give the threadgroups: launch({fn.name}, groups, ...)", pos)
        self.when_known("gpuk_groups", (self.expr(args[1]),), fn.name, args[1].pos, "launch")
        if len(args) - 2 != len(fn.params):
            raise TernError(f"launch: kernel {fn.name} takes {len(fn.params)} arguments after the groups, got "
                            f"{len(args) - 2}", pos)
        for a, (p, t) in zip(args[2:], fn.params):
            at = self.expr(a)
            if isinstance(t, gpuk.Buf):
                ok = gpuk.TENSOR_FOR[t.elem]
                self.when_known("gpuk_buf", (at,), (ok, f"launch {fn.name}: {p} is {gpuk.show(t)}, which takes a tensor "
                                                     f"of dtype {' or '.join(ok)}"), a.pos, "launch")
            else:
                self.unify(at, FLOAT if t == "float32" else INT, a.pos)
        return UNIT

    def when_known(self, kind_, ts, extra, pos, what):
        """Apply a constraint on ts[0] now if its type is known, else once it becomes known."""
        c = (kind_, ts, extra, pos, what)
        if not self.attempt(c):
            self.pending.append(c)

    def attempt(self, c):
        kind_, ts, extra, pos, what = c
        if kind_ == "done":  # (TensorChecker.solve_in_place)
            return True
        if kind_ == "tensor":
            return self.tensor_attempt(c)
        if kind_ in ("try", "unwrap"):
            return self.attempt_result(kind_, ts, pos, what)
        t = find(ts[0])
        if isinstance(t, TVar):
            return False
        if kind_ == "gpuk_buf":
            info = TTY.tinfo(t)
            if info is None or info[0] not in extra[0]:
                raise TernError(f"{extra[1]}, got {show_type(t)}", pos)
            return True
        if kind_ == "gpuk_groups":
            if isinstance(t, tuple) and t[0] == "list":
                self.unify(t[1], INT, pos)
            elif t != INT:
                raise TernError(f"launch {extra}: groups is an int or a list of 1 to 3 ints >= 0 (threadgroups per axis), "
                                f"got {show_type(t)}", pos)
            return True
        if kind_ == "index":
            if TTY.is_tensor(t):  # rank 1: an element; else a view of one fewer dimension
                d, r = TTY.tinfo(t)
                self.unify(ts[1], TTY.elem(d) if r == 1 else TTY.TensorT(d, r - 1), pos)
            elif isinstance(t, tuple) and t[0] == "list":
                self.unify(ts[1], t[1], pos)
            elif t == INTS:
                self.unify(ts[1], INT, pos)
            elif t == TVEC:
                if extra == "set-expr":  # v[i] = t rebinds a variable (value semantics)
                    raise TernError("tvec element assignment needs a variable: v[i] = t", pos)
                self.unify(ts[1], TRIT, pos)
            elif t == FVEC:
                self.unify(ts[1], FLOAT, pos)
            elif t == STR:  # the UTF-8 byte at i
                if extra in ("set", "set-expr"):
                    raise TernError("strings are immutable; element assignment is not supported", pos)
                self.unify(ts[1], INT, pos)
            else:
                raise TernError(f"cannot index {show_type(t)}", pos)
        elif kind_ == "slice":  # obj[lo..hi]: the same type
            if (isinstance(t, tuple) and t[0] == "list") or t in (INTS, FVEC, TVEC, STR) or TTY.is_tensor(t):
                self.unify(ts[1], t, pos)
            else:
                raise TernError(f"cannot slice {show_type(t)}", pos)
        elif kind_ == "iter":  # for x in collection: x's type
            if isinstance(t, tuple) and t[0] == "list":
                self.unify(ts[1], t[1], pos)
            elif t in (INTS, STR):  # (a string's elements are its UTF-8 bytes)
                self.unify(ts[1], INT, pos)
            elif t == TVEC:
                self.unify(ts[1], TRIT, pos)
            elif t == FVEC:
                self.unify(ts[1], FLOAT, pos)
            else:
                raise TernError(f"for: cannot iterate over {show_type(t)} (a list, ints, floats, tvec or str; "
                                f"or a range lo..hi)", pos)
        elif kind_ == "tindex":
            if not (isinstance(t, tuple) and t[0] == "tup"):
                raise TernError(f"cannot take .{extra} of {show_type(t)}", pos)
            if extra >= len(t[1]):
                raise TernError(f"tuple index {extra} out of range for length {len(t[1])}", pos)
            self.unify(ts[1], t[1][extra], pos)
        elif kind_ == "field" and isinstance(t, tuple) and t[0] == "adt" and self.decl_types[t[1]][1] is not None:
            fields = dict(self.field_types(t))
            if extra[0] not in fields:
                raise TernError(f"{show_type(t)} has no field {extra[0]!r}", pos)
            self.unify(ts[1], fields[extra[0]], pos)
        elif kind_ == "field":
            name, ctx = extra
            if isinstance(t, tuple) and t[0] == "opt":  # try_recv / recv_timeout result
                if name == "ok" and not ctx:
                    raise TernError("a recv result's .ok may be unknown: use it as a match subject, "
                                    "match r.ok { true => ..., unknown => ..., false => ... }", pos)
                if name == "value" and not ctx:
                    raise TernError(".value of a recv result is only available in the true arm of "
                                    "match r.ok (r a variable)", pos)
                if name not in ("ok", "value"):
                    raise TernError(f"{show_type(t)} has no field {name!r}", pos)
                self.unify(ts[1], LOGIC if name == "ok" else t[1], pos)
                return True
            fields = dict(RECORDS.get(t, []) if isinstance(t, str) else [])
            if name not in fields:
                raise TernError(f"{show_type(t)} has no field {name!r}", pos)
            self.unify(ts[1], fields[name], pos)
        elif kind_ == "ints":
            if isinstance(t, tuple) and t[0] == "list":
                self.unify(t[1], INT, pos)
            elif t != INTS:
                raise TernError(f"save_ints() needs ints or a list of int, got {show_type(t)}", pos)
        return True

    def attempt_result(self, kind_, ts, pos, what):
        """`x?` (ts: x, the function's return type, the result) and unwrap / expect (ts: x, the
        result) once x is known to be an Option or a Result. For `?` an unknown x takes the
        shape of the function's return type when that is known."""
        t = find(ts[0])
        if isinstance(t, TVar) and kind_ == "try":
            r = find(ts[1])
            if isinstance(r, tuple) and r[0] == "adt" and r[1] in ("Option", "Result"):
                self.unify(t, OptionT(TVar()) if r[1] == "Option" else ResultT(TVar(), TVar()), pos)
                t = find(t)
            elif r == LOGIC:
                self.unify(t, LOGIC, pos)
                t = LOGIC
        if isinstance(t, TVar):
            return False
        if kind_ == "try" and t == LOGIC:  # true / false -> itself; unknown is returned from the function
            self.unify(ts[-1], LOGIC, pos)
            r = show_type(find(ts[1]))
            try:
                self.unify(ts[1], LOGIC, pos)
            except TernError:
                raise TernError(f"'?' on logic returns unknown, so the function must return logic, not {r}",
                                pos) from None
            return True
        if not (isinstance(t, tuple) and t[0] == "adt" and t[1] in ("Option", "Result")):
            choices = "an Option, a Result or logic" if kind_ == "try" else "an Option or Result"
            raise TernError(f"{what} needs {choices}, got {show_type(t)}", pos)
        self.unify(ts[-1], t[2][0], pos)
        if kind_ == "unwrap":
            if t[1] == "Result" and what == "unwrap()":  # its error message shows the Err value
                self.allow(t[2][1], PRINTABLE_KINDS, pos, "unwrap() (it prints the error value)")
            return True
        if t[1] == "Option":
            want, why = OptionT(TVar()), "returns None, so the function must return an Option"
        else:
            want = ResultT(TVar(), t[2][1])
            why = f"returns Err({show_type(t[2][1])}), so the function must return Result[_, {show_type(t[2][1])}]"
        r = show_type(find(ts[1]))
        try:
            self.unify(ts[1], want, pos)
        except TernError:
            raise TernError(f"'?' on {show_type(t)} {why}, not {r}", pos) from None
        return True

    def solve(self, start=0):
        """Apply the pending constraints from index start on that have become decidable."""
        progress = True
        while progress:
            progress, rest = False, self.pending[:start]
            for c in self.pending[start:]:
                if self.attempt(c):
                    progress = True
                else:
                    rest.append(c)
            self.pending = rest

    def log(self, t):
        self.type_log.append(t)
        return t

    # -- generalization
    def mark(self):
        return len(self.pending), len(self.deferred), len(self.type_log), len(self.relets)

    def env_vars(self, mark, exclude=None, group=()):
        """Type variables the environment of a definition fixes (they must not be generalized)."""
        acc = {}
        for scope in self.scopes:
            for name, t in scope.items():
                if exclude and (id(scope), name) in exclude:
                    continue
                if isinstance(t, Scheme):
                    acc.update((v, None) for v in ftv(t.type, {}) if v not in t.qvars)
                else:
                    ftv(t, acc)
        for params, ret, node in self.funcs.values():
            if id(node) not in self.schemes and all(node is not g for g in group):
                ftv(FnT(params, ret), acc)
        for t in self.rets:
            ftv(t, acc)
        for c in itertools.chain(itertools.islice(self.pending, mark[0]), itertools.islice(self.deferred, mark[1])):
            for t in c[1]:
                ftv(t, acc)
        return acc

    def generalize(self, nodes, fntypes, mark, exclude=None):
        """Solve what the group's own constraints decide, then quantify every type variable of
        its body that the environment does not fix."""
        for key, old, new, pos in self.relets[mark[3]:]:  # a captured binding keeps one type
            if key in self.boxed:
                self.unify(old, new, pos)
        self.solve(mark[0])
        env = self.env_vars(mark, exclude, nodes)
        self.determined(env, self.pending[mark[0]:])
        free = {}  # variables of the body's types (and of the instances it uses) the environment leaves free
        for t in [*fntypes, *self.type_log[mark[2]:]]:
            ftv(t, free)
        free = {v: None for v in free if v not in env and v not in self.all_qvars}
        # quantify those reachable from the signature through unsolved constraints; the others
        # cannot vary between instances (they default to int)
        reach = {v: None for t in fntypes for v in ftv(t, {}) if v in free}
        cons = [[v for t in c[1] for v in ftv(t, {})] for c in self.pending[mark[0]:] + self.deferred[mark[1]:]]
        grew = True
        while grew:
            grew = False
            for vs in cons:
                if any(v in reach for v in vs):
                    for v in vs:
                        if v in free and v not in reach:
                            reach[v], grew = None, True
        qvars = [v for v in free if v in reach]
        qset = set(qvars)
        self.all_qvars |= qset

        def mine(c):
            return any(v in qset for t in c[1] for v in ftv(t, {}))
        constraints = [c for c in self.pending[mark[0]:] + self.deferred[mark[1]:] if mine(c)]
        # (in place: copying the prefixes per group made checking quadratic in the program's constraints)
        self.pending[mark[0]:] = [c for c in self.pending[mark[0]:] if not mine(c)]
        self.deferred[mark[1]:] = [c for c in self.deferred[mark[1]:] if not mine(c)]
        for node, t in zip(nodes, fntypes):
            self.schemes[id(node)] = Scheme(qvars, t, constraints)
        return qvars

    def instantiate(self, node, fnode, scheme):
        """A fresh instance of a generic function at a use (node: the Name naming it)."""
        m = {v: TVar() for v in scheme.qvars}
        for v in m.values():
            self.log(v)
        self.insts[id(node)] = (fnode, m)
        for kind_, ts, extra, pos, what in scheme.constraints:
            c = (kind_, tuple(subst(t, m) for t in ts), extra, pos, what)
            if kind_ in ("allow", "hash"):
                self.deferred.append(c)
            elif not self.attempt(c):
                self.pending.append(c)
        return subst(scheme.type, m)

    def top_ref(self, name, node):
        """The type of a use of top-level function name."""
        params, ret, fnode = self.funcs[name]
        for f in self.fstack:
            self.top_uses.setdefault(id(f), set()).add(name)
        scheme = self.schemes.get(id(fnode))
        if scheme is None:  # in its own definition group: monomorphic
            self.insts[id(node)] = (fnode, None)
            return FnT(params, ret)
        return self.instantiate(node, fnode, scheme)

    # -- program
    def program(self, prog):
        self.declare_types([s for s in prog.stmts if isinstance(s, P.TypeDecl)])
        for s in prog.stmts:
            if isinstance(s, P.LetPat):
                for v in D.pattern_vars(s.pattern):
                    self.global_vars.setdefault(v.name, TVar())
        for s in prog.stmts:
            for decl in s.fns if isinstance(s, P.Extern) else []:
                ffi.resolve(decl, s.lib, s.framework)  # a missing library / C symbol: error at the declaration, as interpreted
                if decl.name in self.externs or decl.name in ("print", "INT_MAX"):
                    raise TernError(f"{decl.name!r} is already defined", decl.pos)
                self.externs[decl.name] = decl
        gfuncs = [s for s in prog.stmts if isinstance(s, P.GpuFunc)]
        self.gpu_prog = gpuk.check(gfuncs) if gfuncs else None  # gpu kernels (tern/gpuk.py): before anything else
        for s in gfuncs:  # kernels are host names; gpu fns only gpu code sees
            if [g.name for g in gfuncs].count(s.name) > 1 or s.kernel and (s.name in self.externs or s.name in (
                    "print", "INT_MAX")):
                raise TernError(f"{s.name!r} is already defined", s.pos)
        for s in prog.stmts:
            if isinstance(s, P.Func):
                if s.name in self.funcs or s.name in self.externs or s.name in ("print", "INT_MAX") or (
                        self.gpu_kernel(s.name)):  # user functions may shadow other builtins
                    raise TernError(f"{s.name!r} is already defined", s.pos)
                ft = self.fn_type(s)
                self.funcs[s.name] = (list(ft[1]), ft[2], s)
                self.parent[id(s)] = None
        for s in prog.stmts:  # globals functions may read: one type per name
            if isinstance(s, P.Let) and s.name not in self.global_vars:
                self.global_vars[s.name] = TVar()
        for group in self.call_groups():  # callees before callers
            mark = self.mark()
            for node in group:
                params, ret, _ = self.funcs[node.name]
                self.scopes, self.ret, self.rets = [self.global_vars, dict(zip(node.params, params))], ret, [ret]
                self.defs = [{}, {p: (id(node), i) for i, p in enumerate(node.params)}]
                self.key_types.update({(id(node), i): t for i, t in enumerate(params)})
                self.frames, self.fstack = [(1, None)], [node]
                self.tyvars = self.fn_tyvars.get(id(node), {})
                self.block(node.body)
                self.no_return(node, ret)
                self.tyvars = {}
            self.scopes, self.ret, self.rets, self.fstack = [self.global_vars], None, [], []
            self.generalize(group, [FnT(*self.funcs[n.name][:2]) for n in group], mark)
            self.release(group)
        self.scopes, self.defs, self.frames = [{}], [{}], [(0, None)]
        for s in prog.stmts:
            if not isinstance(s, (P.Func, P.Extern, P.GpuFunc)):
                self.stmt(s)
        for key, old, new, pos in self.relets:  # a captured binding keeps one type
            if key in self.boxed:
                self.unify(old, new, pos)
        self.solve()
        self.default_arith()
        if self.pending:
            raise TernError(f"cannot infer the type for {self.pending[0][4]}", self.pending[0][3])
        self.bind_std()
        self.solve()
        for kind_, (t,), allowed, pos, what in self.deferred:
            if kind_ == "hash":
                self.check_hashable(t, pos, what, None, set())
                continue
            k = kind(t)
            if allowed is ORDERED_OPTION:  # < <= > >= on Option[T], T ordered (or Option again): lifted
                whole = t
                while k == "adt" and find(t)[1] == "Option":
                    t = find(t)[2][0]
                    k = kind(t)
                if not isinstance(k, TVar) and k not in ORDERED:
                    raise TernError(f"{what} is not defined on {show_type(whole)}", pos)
                continue
            if not isinstance(k, TVar) and k not in allowed:
                raise TernError(f"{what} is not defined on {show_type(t)}", pos)
            if k in ("adt", "tup") or allowed is PRINTABLE_KINDS and k in DEEP_KINDS:  # print / ==: every component too
                self.deep_allow(t, allowed, pos, what, set())

        for t, pos, what in self.sendable_checks:
            self.check_sendable(t, pos, what)
        self.check_spawns()

    # -- tasks
    def deep_contains(self, t, ks, pos=None, through=None):
        """Does type t have a component of a kind in ks anywhere inside: through list / chan / fn /
        tuple components and through the declared field types of user types (substituted with the
        type's arguments), recursive types included? Unresolved type variables count as nothing.
        through: only look inside compound types of these kinds (None: all)."""
        seen, stack = set(), [t]
        while stack:
            t = find(stack.pop())
            k = t[0] if isinstance(t, tuple) else t
            if isinstance(k, str) and k in ks:
                return True
            if not isinstance(t, tuple) or through is not None and k not in through:
                continue
            if t[0] in ("adt", "tup"):
                key = show_type(t)
                if key in seen:
                    continue
                seen.add(key)
                if len(seen) > 2000:
                    raise TernError(f"the type {show_type(t)} is too deeply nested to cross a task boundary", pos)
                stack += self.components(t)
            else:
                stack += comps(t)
        return False

    def check_sendable(self, t, pos, what):
        """A value crossing a task boundary (spawn argument, message, task result) must hold no
        function (closures could carry shared boxes) and no recv result, at any depth."""
        if self.deep_contains(t, ("fn",), pos):
            raise TernError(f"{what} cannot hold a function ({show_type(t)}): tasks share no closures", pos)
        if self.deep_contains(t, ("opt",), pos):
            raise TernError(f"{what} cannot hold a recv result ({show_type(t)}): send its value", pos)

    def share_reason(self, assigned, t, pos=None):
        """Why a spawned task may not capture a variable (None if it may)."""
        if assigned:
            return "the mutable variable"
        inside = COPIED_THROUGH  # a channel or task handle is shared safely, whatever it carries
        if t is not None and self.deep_contains(t, ("list",), pos, inside):
            return "the list"
        for k in ("map", "set"):
            if t is not None and self.deep_contains(t, (k,), pos, inside):
                return f"the {k}"
        if t is not None and self.deep_contains(t, MUTABLE_KINDS, pos, inside):
            return "the mutable vector"
        if t is not None and self.deep_contains(t, ("fn",), pos, inside):
            return "the function value"
        return None

    def check_spawns(self):
        """A spawned task shares nothing mutable with the rest of the program: the spawned function,
        and every named function it can reach, may only capture or read variables that are never
        assigned and hold no list and no function value (lists cross task boundaries by copy, as
        arguments, messages or results). Channels and task handles are safe to share."""
        for target, pos, node in self.spawns:
            seen, stack = set(), [target]
            while stack:
                f = stack.pop()
                if id(f) in seen:
                    continue
                seen.add(id(f))
                found = []
                for name, key in self.cap_keys.get(id(f), {}).items():
                    if key in self.func_of_key and key not in self.assigned_keys:
                        stack.append(self.func_of_key[key])
                    else:
                        found.append((name, key in self.assigned_keys, self.key_types.get(key)))
                for name in self.global_uses.get(id(f), ()):
                    if name in self.global_funcs and name not in self.mutable_globals:
                        stack.append(self.global_funcs[name])
                    else:
                        found.append((name, name in self.mutable_globals, self.global_vars.get(name)))
                stack += [self.funcs[n][2] for n in self.top_uses.get(id(f), ())]
                for name, assigned, t in found:
                    via = "" if f is target else f" (through {f.name}())"
                    reason = self.share_reason(assigned, t, pos)
                    if reason:
                        raise TernError(self.share_message(target, reason, name, via), pos)
                    if t is not None and ftv(t, {}):  # generic: checked again per instance by CodeGen
                        self.spawn_generic.setdefault(id(node), []).append((target, name, t, via))

    @staticmethod
    def share_message(target, reason, name, via):
        return (f"spawn {target.name}(): the task would share {reason} {name!r}{via} with "
                "the code that spawned it; pass it as an argument or send it on a channel")

    def spawn(self, node):
        call, pos = node.call, node.pos
        func = call.func
        self.uses_tasks = True
        target = None
        if isinstance(func, P.Name):
            for j in range(len(self.scopes) - 1, -1, -1):
                if func.name in self.scopes[j]:
                    key = self.defs[j].get(func.name) if j < len(self.defs) else None
                    target = self.func_of_key.get(key) if key not in self.assigned_keys else None
                    if j == 0 and func.name in self.global_funcs:
                        target = self.global_funcs[func.name]
                    break
            else:
                if func.name in self.funcs:
                    target = self.funcs[func.name][2]
        if target is None:
            raise TernError("spawn needs a function named by a fn statement: spawn f(args)", pos)
        if len(call.args) > 8:  # rt_spawn takes the arguments in x0..x7, like every compiled call
            raise TernError(f"{target.name}(): the compiler passes at most 8 arguments", call.args[8].pos)
        t = self.expr(call)
        for a in call.args:
            self.sendable_checks.append((self.types[id(a)], a.pos, "a spawn argument"))
        self.sendable_checks.append((t, pos, "a task result"))
        self.spawns.append((target, pos, node))
        return ("task", t)

    def conc_call(self, name, args, pos):
        """chan(), send(c, v), recv(c), try_recv(c), recv_timeout(c, ms), close(c), join(t).
        `join` with two arguments is the standard library's string join(parts, sep) instead."""
        if name == "join" and len(args) == 2:
            params, ret = self.BUILTINS["join"]
            for a, p in zip(args, params):
                self.unify(self.expr(a), p, a.pos)
            return ret
        arity = {"chan": 0, "send": 2, "recv": 1, "try_recv": 1, "recv_timeout": 2, "close": 1, "join": 1}[name]
        if len(args) != arity:
            raise TernError(f"{name}() takes {arity} argument{'s' if arity != 1 else ''}, got {len(args)}", pos)
        ts = [self.expr(a) for a in args]
        elem = TVar()
        if name == "chan":
            return ChanT(elem)
        if name == "join":
            self.unify(ts[0], ("task", elem), args[0].pos)
            return elem
        self.unify(ts[0], ChanT(elem), args[0].pos)
        if name == "send":
            self.unify(ts[1], elem, args[1].pos)
            self.sendable_checks.append((elem, args[1].pos, "a message"))
            return UNIT
        if name == "recv_timeout":
            self.unify(ts[1], INT, args[1].pos)
        return {"recv": elem, "close": UNIT}.get(name, ("opt", elem))

    # -- user-defined types
    def conv(self, te, pm):
        """A type expression (P.TyName / TyTuple / TyFn, from a type declaration or an annotation,
        checked by D.TypeEnv.check_type) as a type term; pm: type parameter name -> TVar.
        `_` is a fresh type variable each time."""
        match te:
            case P.TyTuple(items=items):
                return ("tup", tuple(self.conv(i, pm) for i in items))
            case P.TyFn(params=ps, ret=ret):
                return FnT([self.conv(i, pm) for i in ps], self.conv(ret, pm))
            case P.TyName(name=name, args=args):
                if name in pm:
                    return pm[name]
                if name == "_":
                    return TVar()
                if name == "tensor":  # tensor[dtype, rank]; a `_` part leaves the whole type inferred
                    d, r = args[0].name, args[1].name
                    return TVar() if "_" in (d, r) else TTY.TensorT(d, int(r))
                if name == "map":
                    return ("map", self.conv(args[0], pm), self.conv(args[1], pm))
                if name in D.CONTAINERS:
                    return (name, self.conv(args[0], pm))
                if name in D.GROUND:
                    return name
                return ("adt", name, tuple(self.conv(a, pm) for a in args))

    # -- annotations: constraints unified with the inferred types
    def annotation(self, te):
        """An annotation's type, with the type parameters of the enclosing annotated functions."""
        return self.conv(te, self.tyvars)

    def fn_type(self, s):
        """A fresh function type for Func s, constrained by its annotations. Its declared type
        parameters become rigid type variables (recorded for its body, see func_tyvars)."""
        params, ret = [TVar() for _ in s.params], TVar()
        if s.tparams or s.annotated:
            pm = {**self.tyvars, **{a: TVar(rigid=a) for a in s.tparams}}
            self.fn_tyvars[id(s)] = pm
            for i, a in enumerate(s.anns or []):
                if a is not None:
                    params[i] = self.conv(a, pm)
            if s.ret_ann is not None:
                ret = self.conv(s.ret_ann, pm)
        return FnT(params, ret)

    def release(self, group):
        """After a group of functions is checked and generalized: their type parameters stop being
        rigid. If the group was generalized (generic), each type parameter in a signature must have
        become generic, not fixed by a variable outside the function."""
        for s in group:
            pm = self.fn_tyvars.get(id(s), {})
            scheme = self.schemes.get(id(s))
            sig = ftv(scheme.type, {}) if scheme is not None else {}
            for a in s.tparams:
                v = pm[a]
                if scheme is not None and v in sig and v not in scheme.qvars:
                    raise TernError(f"{D.short(s.name)}: type parameter {a} is not generic: the body ties it to a "
                                    "variable outside the function", s.pos)
                v.rigid = None

    def annotated(self, te, t, pos, what):
        """Unify the inferred type t with annotation te; a mismatch names both."""
        at = self.annotation(te)
        want, got = show_type(at), show_type(t)
        try:
            self.unify(at, t, pos)
        except TernError:
            raise TernError(f"{what} is annotated {want} but its value is {got}", te.pos) from None
        return at

    def declare_types(self, decls):
        for d in decls:
            pm = {p: TVar() for p in d.params}
            fields = None if d.fields is None else [(f, self.conv(t, pm)) for f, t in d.fields]
            variants = None if d.variants is None else [(c, [self.conv(t, pm) for t in ts]) for c, ts in d.variants]
            self.decl_types[d.name] = ([pm[p] for p in d.params], fields, variants)
            for tag, (c, _) in enumerate(d.variants or []):
                self.ctor_info[c] = (d.name, tag)

    def fresh_adt(self, name):
        """A fresh instance of type name: (its type, param -> TVar map)."""
        params = self.decl_types[name][0]
        m = {p: TVar() for p in params}
        return ("adt", name, tuple(m[p] for p in params)), m

    def field_types(self, t, tag=None):
        """[(field, type)] of record type t, or the field types of constructor tag of sum type t."""
        params, fields, variants = self.decl_types[t[1]]
        m = dict(zip(params, t[2]))
        if fields is not None:
            return [(f, subst(ft, m)) for f, ft in fields]
        return [subst(ft, m) for ft in variants[tag][1]]

    def components(self, t):
        t = find(t)
        if t[0] == "tup":
            return list(t[1])
        if t[0] in ("list", "set"):
            return [t[1]]
        if t[0] == "map":
            return [t[1], t[2]]
        if self.decl_types[t[1]][1] is not None:
            return [ft for _, ft in self.field_types(t)]
        return [ft for tag in range(len(self.decl_types[t[1]][2])) for ft in self.field_types(t, tag)]

    def deep_allow(self, t, allowed, pos, what, seen):
        key = show_type(t)
        if key in seen:
            return
        seen.add(key)
        for c in self.components(t):
            k = kind(c)
            if isinstance(k, TVar):
                continue
            if k not in allowed:
                raise TernError(f"{what} is not defined on {show_type(c)} (in {show_type(t)})", pos)
            if k in DEEP_KINDS:
                self.deep_allow(c, allowed, pos, what, seen)

    def ctor_type(self, name, pos):
        """The type of constructor name used as a value: the type itself, or a function to it."""
        tname, tag = self.ctor_info[name]
        t, _ = self.fresh_adt(tname)
        fields = self.field_types(t, tag)
        if not fields:
            return t
        if len(fields) > 8:
            raise TernError(f"{name}: the compiler passes at most 8 arguments", pos)
        return FnT(fields, t)

    def pattern(self, pat, t):
        """Unify t with what pattern pat matches and bind its variables in the innermost scope."""
        match pat:
            case ("wild",):
                pass
            case (lit, _):
                self.unify(t, {"trit": TRIT, "logic": LOGIC, "int": INT, "unit": UNIT}[lit], getattr(pat, "pos", None))
            case P.PVar(name=name):
                self.define(name, t, pat)
            case P.PTuple(items=items, pos=pos):
                elems = [TVar() for _ in items]
                self.unify(t, ("tup", tuple(elems)), pos)
                for i, e in zip(items, elems):
                    self.pattern(i, e)
            case P.PCtor(name=name, args=args, pos=pos):
                tname, tag = self.ctor_info[name]
                at, _ = self.fresh_adt(tname)
                self.unify(t, at, pos)
                for a, ft in zip(args, self.field_types(at, tag)):
                    self.pattern(a, ft)
            case P.PRecord(type_name=name, names=names, pats=pats, pos=pos):
                at, _ = self.fresh_adt(name)
                self.unify(t, at, pos)
                fields = dict(self.field_types(at))
                for f, sub in zip(names, pats):
                    self.pattern(sub, fields[f])

    def general_match(self, node):
        st, result = self.expr(node.subject), TVar()
        for arm in node.arms:
            self.scopes.append({})
            self.defs.append({})
            self.pattern(arm.pattern, st)
            if arm.guard is not None:
                self.condition(arm.guard)
            body = self.block(arm.body) if isinstance(arm.body, P.Block) else self.expr(arm.body)
            self.unify(result, body, arm.body.pos)
            self.scopes.pop()
            self.defs.pop()
        return result

    def record_lit(self, node):
        decl = self.decl_types.get(node.type_name)
        if decl is None or decl[1] is None:
            raise TernError(f"{node.type_name!r} is not a record type", node.pos)
        t, _ = self.fresh_adt(node.type_name)
        fields = dict(self.field_types(t))
        if node.base is not None:
            self.unify(self.expr(node.base), t, node.base.pos)
        for f, v in zip(node.names, node.values):
            if f not in fields:
                raise TernError(f"{node.type_name} has no field {f!r}", v.pos)
            if node.names.count(f) > 1:
                raise TernError(f"field {f!r} given twice", v.pos)
            self.unify(self.expr(v), fields[f], v.pos)
        absent = [f for f in fields if f not in node.names]
        if absent and node.base is None:
            raise TernError(f"{node.type_name} literal is missing {', '.join(absent)}", node.pos)
        return t

    def call_groups(self):
        """Top-level functions as strongly connected components of the call graph, callees first."""
        nodes = [node for _, _, node in self.funcs.values()]
        deps = {id(n): [self.funcs[c.name][2] for c in free_names(n)
                        if c.name in self.funcs] for n in nodes}
        index, low, stack, on, out = {}, {}, [], set(), []

        def visit(n):  # Tarjan
            index[id(n)] = low[id(n)] = len(index)
            stack.append(n)
            on.add(id(n))
            for m in deps[id(n)]:
                if id(m) not in index:
                    visit(m)
                    low[id(n)] = min(low[id(n)], low[id(m)])
                elif id(m) in on:
                    low[id(n)] = min(low[id(n)], index[id(m)])
            if low[id(n)] == index[id(n)]:
                group = []
                while True:
                    m = stack.pop()
                    on.discard(id(m))
                    group.append(m)
                    if m is n:
                        break
                out.append(group[::-1])
        for n in nodes:
            if id(n) not in index:
                visit(n)
        return out

    def lookup(self, name, pos, node=None):
        """The type bound to name; node is the Name being resolved (for function uses)."""
        for j in range(len(self.scopes) - 1, -1, -1):
            if name in self.scopes[j]:
                if j > 0:  # scope 0 holds globals, which every function reads directly
                    crossed = [caps for base, caps in self.frames if caps is not None and base > j]
                    for caps in crossed:
                        caps.setdefault(name, self.defs[j].get(name))
                    if crossed:
                        self.boxed.add(self.defs[j][name])
                else:
                    if self.scopes[0] is self.global_vars:
                        self.used_globals.add(name)
                    for f in self.fstack:
                        self.global_uses.setdefault(id(f), set()).add(name)
                t = self.scopes[j][name]
                key = self.defs[j].get(name) if j < len(self.defs) else None
                if key in self.unchecked and key not in self.group:  # used before its group is checked
                    self.premature.add(key)
                if node is not None and key in self.undefined:  # a sibling whose `fn` may not have run
                    self.forward_refs[id(node)] = name
                    self.forward_decl.add(key)
                if node is not None and key in self.fn_bindings:
                    fnode = self.fn_bindings[key]
                    if isinstance(t, Scheme):
                        return self.instantiate(node, fnode, t)
                    self.insts[id(node)] = (fnode, None)
                return t
        if name == "INT_MAX":
            return INT
        if name in FLOAT_CONSTS:
            return FLOAT
        raise TernError(f"undefined name {name!r}", pos)

    def block(self, node):
        self.scopes.append({})
        self.defs.append({})
        counts, assigned = {}, set()
        for s in node.stmts:
            if isinstance(s, (P.Let, P.Func)):
                counts[s.name] = counts.get(s.name, 0) + (1 if isinstance(s, P.Func) else 2)
            for n in walk(s):
                if isinstance(n, P.Assign):
                    assigned.add(n.name)
        self.blocks.append(({n for n, c in counts.items() if c > 1}, assigned))
        decl = {}  # id(Func) -> its index, for the nested functions declared at block entry
        for i, s in enumerate(node.stmts):  # a function may call a sibling defined later in the block
            if (isinstance(s, P.Func) and counts[s.name] == 1 and s.name not in assigned
                    and not self.bound(s.name) and s.name not in self.funcs and s.name not in self.BUILTINS
                    and s.name not in self.POLYMORPHIC and s.name not in ("print", "INT_MAX")):
                # (an outer binding of the name would be the one used before the `fn` runs)
                self.scopes[-1][s.name] = self.fn_type(s)
                self.defs[-1][s.name] = id(s)
                self.undefined.add(id(s))
                self.unchecked.add(id(s))
                decl[id(s)] = i
        ready = self.block_groups(node.stmts, decl)
        snapshots = {}
        t = UNIT
        for i, s in enumerate(node.stmts):
            if id(s) in decl:  # its body is checked with its definition group, once that is complete
                self.undefined.discard(id(s))
                snapshots[id(s)] = dict(self.scopes[-1]), dict(self.defs[-1])
                t = UNIT
            else:
                t = self.stmt(s)
            for group in ready.get(i, []):
                self.func_group(group, decl, snapshots)
        self.blocks.pop()
        self.scopes.pop()
        self.defs.pop()
        return t

    def block_groups(self, stmts, decl):
        """The block's pre-declared nested functions as strongly connected components of their
        call graph, callees first, keyed by the index of the statement after which the group and
        everything it uses are defined (where it is checked and generalized)."""
        funcs = [s for s in stmts if id(s) in decl]
        by_name = {s.name: s for s in funcs}
        deps = {id(f): [by_name[n.name] for n in free_names(f) if n.name in by_name] for f in funcs}
        index, low, stack, on, comp, ready = {}, {}, [], set(), {}, {}

        def visit(f):  # Tarjan
            index[id(f)] = low[id(f)] = len(index)
            stack.append(f)
            on.add(id(f))
            for g in deps[id(f)]:
                if id(g) not in index:
                    visit(g)
                    low[id(f)] = min(low[id(f)], low[id(g)])
                elif id(g) in on:
                    low[id(f)] = min(low[id(f)], index[id(g)])
            if low[id(f)] == index[id(f)]:
                group = []
                while True:
                    g = stack.pop()
                    on.discard(id(g))
                    group.append(g)
                    if g is f:
                        break
                group = sorted(group, key=lambda g: decl[id(g)])
                at = max(decl[id(g)] for g in group)
                for g in group:  # (callees' groups are already numbered)
                    at = max([at] + [comp[id(d)] for d in deps[id(g)] if id(d) in comp])
                for g in group:
                    comp[id(g)] = at
                ready.setdefault(at, []).append(group)
        for f in funcs:
            if id(f) not in index:
                visit(f)
        return ready

    def func_group(self, group, decl, snapshots):
        """Check the bodies of a definition group of pre-declared nested functions, each in the
        scope of its `fn` statement, then generalize them together. Uses inside the group are
        monomorphic; a group used before it is checked (by a statement between the `fn`s) is too."""
        generic = not any(id(s) in self.premature for s in group)
        if generic:
            for s in group:
                self.fn_bindings[id(s)] = s
        fts = [self.scopes[-1][s.name] for s in group]
        mark = self.mark()
        saved_group, self.group = self.group, {id(s) for s in group}
        for s, ft in zip(group, fts):
            scope, defs = self.scopes[-1], self.defs[-1]
            old, olddefs = snapshots[id(s)]
            self.scopes[-1] = {**old, **{n: scope[n] for n, k in olddefs.items() if k in decl}}
            self.defs[-1] = olddefs
            later = {k for k, i in decl.items() if i > decl[id(s)]}  # siblings whose `fn` has not run there
            saved_undefined, self.undefined = self.undefined, self.undefined | later
            self.func_body(s, ft)
            self.undefined = saved_undefined
            self.scopes[-1], self.defs[-1] = scope, defs
        self.group = saved_group
        for s in group:
            self.unchecked.discard(id(s))
        if generic:
            scope = self.scopes[-1]
            if self.generalize(group, fts, mark, exclude={(id(scope), s.name) for s in group}):
                for s in group:
                    scope[s.name] = self.schemes[id(s)]
                self.release(group)
            else:
                self.release(group)
                for s in group:
                    del self.schemes[id(s)]
        else:
            self.release(group)

    def bound(self, name):
        return any(name in scope for scope in self.scopes)

    def define(self, name, t, node):
        """Bind name in the innermost scope. Re-binding a name in the same (non-global) scope
        reuses the binding, as the interpreter's Env does, so closures see the new value."""
        key = id(node)
        if len(self.scopes) == 1 and name in self.scopes[0]:
            self.mutable_globals.add(name)  # re-bound at main level: the same global, changed
        if len(self.scopes) == 1 and name in self.global_vars:  # main level: functions may read it
            if name not in self.scopes[0] or name in self.used_globals:
                self.unify(self.global_vars[name], t, node.pos)
                t = self.global_vars[name]
        elif name in self.scopes[-1] and len(self.scopes) > 1:
            old = self.defs[-1][name]
            self.alias[key] = old
            self.relets.append((old, self.scopes[-1][name], t, node.pos))
            self.assigned_keys.add(old)
            key = old
        self.scopes[-1][name] = t
        self.defs[-1][name] = key
        self.key_types[key] = t

    def nested_func(self, s):
        """A nested function not pre-declared at block entry: checked (and generalized alone) here."""
        multi, assigned = self.blocks[-1] if self.blocks else (set(), set())
        ft = self.fn_type(s)
        self.define(s.name, ft, s)  # before the body, so the function can call itself
        # generic unless the binding can change (re-bound or assigned)
        generic = self.blocks and s.name not in multi and s.name not in assigned and id(s) not in self.alias
        if generic:
            self.fn_bindings[self.defs[-1][s.name]] = s
        mark = self.mark()
        self.func_body(s, ft)
        if generic:
            if self.generalize([s], [ft], mark, exclude={(id(self.scopes[-1]), s.name)}):
                self.scopes[-1][s.name] = self.schemes[id(s)]
                self.release([s])
            else:
                self.release([s])
                del self.schemes[id(s)]
        else:
            self.release([s])

    def func_body(self, s, ft):
        if s.name in ("print", "INT_MAX"):
            raise TernError(f"{s.name!r} is already defined", s.pos)
        if len(s.params) > 8:
            raise TernError(f"{s.name}(): the compiler passes at most 8 arguments", s.pos)
        self.nested.append(s)
        self.parent[id(s)] = self.fstack[-1] if self.fstack else None
        caps, saved = {}, self.ret
        self.frames.append((len(self.scopes), caps))
        self.scopes.append(dict(zip(s.params, ft[1])))
        self.defs.append({p: (id(s), i) for i, p in enumerate(s.params)})
        self.key_types.update({(id(s), i): t for i, t in enumerate(ft[1])})
        self.func_of_key[self.defs[-2].get(s.name) if s.name in self.defs[-2] else id(s)] = s
        if len(self.scopes) == 2:  # (the parameter scope is already pushed) a main-level fn
            self.global_funcs[s.name] = s
        self.ret = ft[2]
        self.rets.append(ft[2])
        self.fstack.append(s)
        saved_tyvars, self.tyvars = self.tyvars, self.fn_tyvars.get(id(s), self.tyvars)
        self.block(s.body)
        self.no_return(s, ft[2])
        self.tyvars = saved_tyvars
        self.fstack.pop()
        self.rets.pop()
        self.scopes.pop()
        self.defs.pop()
        self.frames.pop()
        self.ret = saved
        self.captures[id(s)] = list(caps)
        self.cap_keys[id(s)] = dict(caps)

    def no_return(self, s, ret):
        """A function without `return` statements returns unit."""
        if isinstance(find(ret), TVar) and not find(ret).rigid and not any(isinstance(n, P.Return) for n in own_nodes(s.body)):
            self.unify(ret, UNIT, s.pos)
        elif s.ret_ann is not None and not any(isinstance(n, P.Return) and n.value is not None for n in own_nodes(s.body)):
            if find(ret) != UNIT:
                raise TernError(f"{D.short(s.name)} is annotated to return {show_type(ret)} but has no "
                                "`return value` statement", s.ret_ann.pos)

    def returned(self, value, pos):
        """`return value`: unify with the function's return type (annotated: name both on a mismatch)."""
        t = UNIT if value is None else self.expr(value)
        s = self.fstack[-1] if self.fstack else None
        if s is None or s.ret_ann is None:
            ret = find(self.ret)
            try:
                self.unify(self.ret, t, pos)
            except TernError:  # the return type came from a `?`: say so
                if not (s is not None and ((isinstance(ret, tuple) and ret[0] == "adt") or ret == LOGIC)
                        and any(isinstance(n, P.Try) for n in own_nodes(s.body))):
                    raise
                raise TernError(f"this function returns {show_type(ret)} because it uses '?', but this "
                                f"return gives {show_type(t)}", pos) from None
            return
        want, got = show_type(self.ret), show_type(t)
        try:
            self.unify(self.ret, t, pos)
        except TernError:
            raise TernError(f"{D.short(s.name)} is annotated to return {want} but returns {got}",
                            pos if value is None else value.pos) from None

    def argument(self, a, p, fnode, i):
        """Unify argument a (the i-th) of a call with parameter type p of Func fnode (or None)."""
        t = self.expr(a)
        ann = fnode.anns[i] if fnode is not None and fnode.anns and i < len(fnode.anns) else None
        if ann is None:
            self.unify(t, p, a.pos)
            return
        want, got = show_type(p), show_type(t)
        try:
            self.unify(t, p, a.pos)
        except TernError:
            raise TernError(f"{D.short(fnode.name)}(): parameter {fnode.params[i]} is annotated {want} but the "
                            f"argument is {got}", a.pos) from None

    def stmt(self, s):
        match s:
            case P.Let(name=name, value=value, ann=ann, pos=pos):
                t = self.expr(value)
                if ann is not None:
                    t = self.annotated(ann, t, pos, D.short(name))
                self.define(name, t, s)
            case P.Assign(name=name, value=value, pos=pos):
                self.unify(self.lookup(name, pos), self.expr(value), pos)
                j = next((j for j in range(len(self.scopes) - 1, -1, -1) if name in self.scopes[j]), 0)
                if j == 0:
                    self.mutable_globals.add(name)
                elif j < len(self.defs) and name in self.defs[j]:
                    self.assigned_keys.add(self.defs[j][name])
            case P.Func():
                self.nested_func(s)
            case P.TypeDecl():
                pass
            case P.LetPat(pattern=pattern, value=value, ann=ann, pos=pos):
                t = self.expr(value)
                if ann is not None:
                    t = self.annotated(ann, t, pos, "the pattern")
                self.pattern(pattern, t)
            case P.Extern(pos=pos):
                raise TernError("extern declarations must be at the top level", pos)
            case P.Return(value=value, pos=pos):
                if self.ret is None:
                    raise TernError("return outside a function", pos)
                self.returned(value, pos)
            case P.If(cond=cond, then=then, orelse=orelse):
                self.condition(cond)
                self.block(then)
                if orelse is not None:
                    self.stmt(orelse) if isinstance(orelse, P.If) else self.block(orelse)
            case P.While(cond=cond, body=body):
                self.condition(cond)
                self.block(body)
            case P.SetIndex(obj=obj, index=index, value=value, pos=pos):
                ot, vt = self.expr(obj), self.expr(index)
                self.unify(vt, INT, index.pos)
                self.when_known("index", (ot, self.expr(value)), "set" if isinstance(obj, P.Name) else "set-expr",
                                pos, "this element assignment")
            case P.For(var=var, lo=lo, hi=hi, body=body, pos=pos):
                if hi is not None:
                    self.unify(self.expr(lo), INT, lo.pos)
                    self.unify(self.expr(hi), INT, hi.pos)
                    vt = INT
                else:
                    vt = TVar()
                    self.log(vt)  # (a generic function's instances each get their own element type)
                    self.when_known("iter", (self.expr(lo), vt), None, pos, "this for loop")
                self.scopes.append({var: vt})
                self.defs.append({var: id(s)})
                self.key_types[id(s)] = vt
                self.block(body)
                self.scopes.pop()
                self.defs.pop()
            case P.Break() | P.Continue():
                return TVar()  # (control does not continue past it: any type)
            case P.ParFor(var=var, lo=lo, hi=hi, body=body):
                self.par_infos[id(s)] = self.par_analyze(s)  # syntactic rules; types are checked in codegen
                self.unify(self.expr(lo), INT, lo.pos)
                self.unify(self.expr(hi), INT, hi.pos)
                self.scopes.append({var: INT})
                self.defs.append({var: id(s)})
                self.block(body)
                self.scopes.pop()
                self.defs.pop()
            case P.Block():
                return self.block(s)
            case _:
                return self.expr(s)
        return UNIT

    def par_analyze(self, s):
        """tern/parallel.py's rules; called names resolve to top-level functions unless bound here."""
        def resolve(name):
            if self.bound(name):
                return parallel.NOT_A_FUNCTION
            return self.funcs[name][2] if name in self.funcs else None
        return parallel.analyze(s, resolve, lambda name: self.funcs[name][2] if name in self.funcs else None)

    def par_reduce(self, node):
        """`parallel <op> i in lo..hi { body }`: sum gives an int (of int or trit values), min / max
        the values' type (int or trit), all / any logic."""
        self.par_infos[id(node)] = self.par_analyze(node)
        self.unify(self.expr(node.lo), INT, node.lo.pos)
        self.unify(self.expr(node.hi), INT, node.hi.pos)
        self.scopes.append({node.var: INT})
        self.defs.append({node.var: id(node)})
        t = self.expr(node.body)
        self.scopes.pop()
        self.defs.pop()
        what = f"parallel {node.op} (ints or trits; floats are not associative)"
        if node.op in ("all", "any"):
            self.unify(t, LOGIC, node.body.pos)
            return LOGIC
        self.allow(t, (INT, TRIT), node.pos, what)
        return INT if node.op == "sum" else t

    def condition(self, node):
        t = find(self.expr(node))
        if not isinstance(t, TVar) and t != LOGIC:
            raise TernError(f"condition must be logic, got {show_type(t)}", node.pos)
        self.unify(t, LOGIC, node.pos)

    def expr(self, node):
        if id(node) in self.pretyped:  # argument types already checked (tensor overloads below)
            return self.pretyped.pop(id(node))
        if (isinstance(node, P.Call) and isinstance(node.func, P.Name) and node.func.name in TTY.OVERLOADS
                and not self.bound(node.func.name) and node.func.name not in self.funcs):
            ts = [self.expr(a) for a in node.args]
            if self.maybe_tensor(*ts):
                t = self.tensor_overload(node.func.name, ts, node.pos)
            elif self.overload_undecided(node.func.name, ts):  # e.g. max(x, 0), x not known yet (tensor_types.py)
                t = self.tensor_deferred("over", tuple(ts), node.func.name, node.pos, f"{node.func.name}()")
            else:
                self.pretyped.update({id(a): t for a, t in zip(node.args, ts)})
                t = self._expr(node)
            self.types[id(node)] = t
            self.log(t)
            return t
        t = self._expr(node)
        self.types[id(node)] = t
        self.log(t)
        if isinstance(node, P.Call) and isinstance(node.func, P.Name):
            name = node.func.name
            if name == "len":
                name = "len.map"
            if name in STD.BINDINGS and not self.bound(node.func.name) and node.func.name not in self.funcs:
                if not (name == "join" and len(node.args) != 2):  # join(task) is the task join
                    module, fn = STD.BINDINGS[name]
                    self.std_calls.append((node, f"std.{module}.{fn}", [self.types[id(a)] for a in node.args], t))
        return t

    def bind_std(self):
        """Instantiate the std function of every builtin call bound to one (tern/std), now that the
        argument types are known: the call is checked by the builtin's rules, then compiled as a call
        to that instance. An opaque map[k, v] / set[k] is the std record Map[k, v] / Map[k, int]."""
        def rep(t):
            t = find(t)
            if isinstance(t, tuple) and t[0] == "map":
                return ("adt", "std.map.Map", (t[1], t[2]))
            if isinstance(t, tuple) and t[0] == "set":
                return ("adt", "std.map.Map", (t[1], INT))
            return t
        for node, fn, args, ret in self.std_calls:
            if fn == "std.map.map_len" and kind(args[0]) not in MAPPY:
                continue  # len of a list / str / vector
            fnode = self.funcs[fn][2]
            t = self.instantiate(node, fnode, self.schemes[id(fnode)])
            if fn.startswith("std.map."):  # the map / set is the first argument (or the result)
                args = [rep(args[0]), *args[1:]] if args else args
                ret = rep(ret) if fn.endswith(("_new", "_of")) else ret
            self.unify(t, FnT(args, ret), node.pos)
        self.std_calls = []

    def _expr(self, node):
        match node:
            case P.Literal(value=None):  # `()`
                return UNIT
            case P.Literal(value=v, pos=pos):
                if isinstance(v, bool) or not isinstance(v, (int, float, str)):
                    raise TernError(f"the compiler does not support {type(v).__name__} values yet", pos)
                return {int: INT, float: FLOAT, str: STR}[type(v)]
            case P.ListLit(items=items, pos=pos):
                elem = TVar()
                for item in items:
                    self.unify(elem, self.expr(item), item.pos)
                return ListT(elem)
            case P.Index(obj=obj, index=index, pos=pos):
                ot, result = self.expr(obj), TVar()
                self.unify(self.expr(index), INT, index.pos)
                self.when_known("index", (ot, result), None, pos, "this index")
                return result
            case P.Slice(obj=obj, lo=lo, hi=hi, pos=pos):
                ot, result = self.expr(obj), TVar()
                self.unify(self.expr(lo), INT, lo.pos)
                self.unify(self.expr(hi), INT, hi.pos)
                self.when_known("slice", (ot, result), None, pos, "this slice")
                return result
            case P.Field(obj=obj, name=name, pos=pos):
                ot, result = self.expr(obj), TVar()
                ctx = (id(node) in self.ok_subjects) if name == "ok" else (
                    isinstance(obj, P.Name) and obj.name in self.proven)
                self.when_known("field", (ot, result), (name, ctx), pos, f"field {name!r}")
                return result
            case P.Spawn():
                return self.spawn(node)
            case P.TritLit():
                return TRIT
            case P.LogicLit():
                return LOGIC
            case P.Name(name=name, pos=pos) if name in self.ctor_info and not self.bound(name):
                return self.ctor_type(name, pos)
            case P.RecordLit():
                return self.record_lit(node)
            case P.TupleLit(items=items):
                return ("tup", tuple(self.expr(i) for i in items))
            case P.TupleIndex(obj=obj, index=index, pos=pos):
                ot, result = self.expr(obj), TVar()
                self.when_known("tindex", (ot, result), index, pos, f"tuple index .{index}")
                return result
            case P.Name(name=name, pos=pos) if self.gpu_kernel(name) and not self.bound(name):
                raise TernError(f"{name} is a gpu kernel: run it with launch({name}, groups, ...)", pos)
            case P.Name(name=name, pos=pos):
                if name in self.funcs and not self.bound(name):
                    return self.top_ref(name, node)  # a top-level function as a value
                if name in self.externs and not self.bound(name):
                    raise TernError(f"extern function {name!r} can only be called, not used as a value", pos)
                return self.lookup(name, pos, node)
            case P.Unary(op=op, operand=operand, pos=pos):
                t = self.expr(operand)
                self.allow(t, (INT, TRIT, LOGIC, FLOAT, TVEC, *NUMS, "tensor") if op == "-" else (INT, TRIT, TVEC, "tensor"),
                           pos, f"'{op}'")
                return t
            case P.Binary(op="&&" | "||" as op, left=left, right=right):
                for side in (left, right):  # short-circuit Kleene AND / OR: logic only
                    t = find(self.expr(side))
                    if not isinstance(t, TVar) and t != LOGIC:
                        raise TernError(f"'{op}' is not defined on {show_type(t)} (only on logic)", side.pos)
                    self.unify(t, LOGIC, side.pos)
                return LOGIC
            case P.Binary(op=op, left=left, right=right, pos=pos):
                lt, rt = self.expr(left), self.expr(right)
                if op == "@" or self.maybe_tensor(lt, rt):  # (tern/tensor_types.py)
                    return self.tensor_binary(op, lt, rt, pos)
                if op in ("+", "-", "*", "/") and {find(lt), find(rt)} == {FVEC, FLOAT}:
                    return FVEC  # elementwise with a scalar (either side), as in the interpreter
                if op in ARITH_OPS and self.undecided(lt, rt):
                    # x + 1 with x not known yet: x may still turn out to be a tensor (broadcasting the
                    # scalar), so decide once it is known; unresolved at the end, both are one type
                    return self.tensor_deferred("arith", (lt, rt), op, pos, f"'{op}'")
                self.unify(lt, rt, pos)
                if op in P.COMPARISONS:
                    self.allow(lt, (INT, TRIT, LOGIC, FLOAT, TVEC, STR, *NUMS, "adt", "tup", "tensor") if op in ("==", "!=")
                               else ORDERED_OPTION if op != "<=>" else ORDERED, pos, f"'{op}'")
                    return TRIT if op == "<=>" else LOGIC
                if op in ("&", "|"):
                    self.allow(lt, (INT, TRIT, LOGIC, TVEC, "tensor"), pos, f"'{op}'")
                elif op in ("+", "-", "*", "/"):
                    self.allow(lt, (INT, FLOAT, FVEC, *NUMS, "tensor") + ((STR,) if op == "+" else ()), pos, f"'{op}'")
                else:
                    self.unify(lt, INT, pos)
                return lt
            case P.Call(func=P.Name(name="print"), args=args):
                for a in args:
                    self.allow(self.expr(a), PRINTABLE_KINDS, a.pos, "print")
                return UNIT
            case P.Call(func=P.Name(name=name), args=args, pos=pos) if name.startswith("prim."):
                return self.prim_call(name[5:], args, pos)
            case P.Call(func=P.Name(name="launch"), args=args, pos=pos) if not self.bound("launch") and "launch" not in self.funcs:
                return self.launch(args, pos)
            case P.Call(func=P.Name(name=name) as fname) if self.gpu_kernel(name) and not self.bound(name):
                return self.expr(fname)  # (the error: a gpu kernel / fn is not a host value)
            case P.Call(func=P.Name(name=name) as fname, args=args, pos=pos) if name in self.ctor_info and not self.bound(name):
                ft = find(self.expr(fname))
                if not (isinstance(ft, tuple) and ft[0] == "fn"):
                    raise TernError(f"{show_type(ft)} is not callable", pos)
                if len(args) != len(ft[1]):
                    raise TernError(f"{name}() takes {len(ft[1])} arguments, got {len(args)}", pos)
                for a, p in zip(args, ft[1]):
                    self.unify(self.expr(a), p, a.pos)
                return ft[2]
            case P.Call(func=func, args=args, pos=pos) if not isinstance(func, P.Name) or self.bound(func.name):
                return self.value_call(func, args, pos)
            case P.Call(func=P.Name(name=name), args=args, pos=pos) if name in self.externs:
                decl = self.externs[name]
                if len(args) != len(decl.params):
                    raise TernError(f"{name}() takes {len(decl.params)} arguments, got {len(args)}", pos)
                for a, (_, t) in zip(args, decl.params):
                    self.unify(self.expr(a), ffi.TYPES[t][0], a.pos)
                return UNIT if decl.ret is None else ffi.TYPES[decl.ret][0]
            case P.Call(func=P.Name(name=name), args=args, pos=pos) if name in TTY.FNS and name not in self.funcs:
                return self.tensor_call(name, args, pos)
            case P.Call(func=P.Name(name=name), args=args, pos=pos) if name in self.POLYMORPHIC and name not in self.funcs:
                return self.polymorphic(name, args, pos)
            case P.Call(func=P.Name(name=name) as fname, args=args, pos=pos) if name in self.BUILTINS or name in self.funcs:
                if name in self.funcs:
                    ft = find(self.top_ref(name, fname))
                    params, ret = ft[1], ft[2]
                else:
                    params, ret = self.BUILTINS[name]
                if len(args) != len(params):
                    raise TernError(f"{name}() takes {len(params)} arguments, got {len(args)}", pos)
                fnode = self.funcs[name][2] if name in self.funcs else None
                for i, (a, p) in enumerate(zip(args, params)):
                    self.argument(a, p, fnode, i)
                return ret
            case P.Call(func=P.Name(name=name), pos=pos):
                raise TernError(f"undefined name {name!r}", pos)
            case P.Match(general=True):
                return self.general_match(node)
            case P.Match(subject=subject, arms=arms, pos=pos):
                okvar = None  # match r.ok: r.value is available in the true arm
                if isinstance(subject, P.Field) and subject.name == "ok":
                    self.ok_subjects.add(id(subject))
                    if isinstance(subject.obj, P.Name):
                        okvar = subject.obj.name
                st, result = self.expr(subject), TVar()
                for arm in arms:
                    if arm.pattern[0] != "wild":
                        self.unify(st, {"trit": TRIT, "logic": LOGIC, "int": INT, "unit": UNIT}[arm.pattern[0]], pos)
                    proven = okvar is not None and arm.pattern == ("logic", 1) and not any(
                        isinstance(n, (P.Assign, P.Let, P.Func)) and n.name == okvar for n in walk(arm.body))
                    if proven:
                        self.proven.append(okvar)
                    body = self.block(arm.body) if isinstance(arm.body, P.Block) else self.expr(arm.body)
                    if proven:
                        self.proven.pop()
                    self.unify(result, body, arm.body.pos)
                return result
            case P.Block():
                return self.block(node)
            case P.ParReduce():
                return self.par_reduce(node)
            case P.Try(value=value, pos=pos):
                if self.ret is None:
                    raise TernError("'?' outside a function", pos)
                result = TVar()
                self.when_known("try", (self.expr(value), self.ret, result), None, pos, "'?'")
                return result
        raise TernError(f"the compiler does not support {type(node).__name__} yet", node.pos)

    def value_call(self, func, args, pos):
        """Calling a function value (closure): f(x), adder(5)(10), fs[i](x)."""
        ft = self.expr(func)
        if len(args) > 8:
            raise TernError("the compiler passes at most 8 arguments", args[8].pos)
        t = find(ft)
        if not isinstance(t, TVar) and not (isinstance(t, tuple) and t[0] == "fn"):
            raise TernError(f"{show_type(t)} is not callable", pos)
        if isinstance(t, tuple) and len(t[1]) != len(args):
            raise TernError(f"function takes {len(t[1])} arguments, got {len(args)}", pos)
        want = FnT([TVar() for _ in args], TVar())
        self.unify(ft, want, pos)
        fnode = self.insts[id(func)][0] if isinstance(func, P.Name) and id(func) in self.insts else None
        for i, (a, p) in enumerate(zip(args, want[1])):
            self.argument(a, p, fnode, i)
        return want[2]

    def polymorphic(self, name, args, pos):
        if name in MAP_ARITY:
            return self.map_call(name, args, pos)
        if name in self.CONC:
            return self.conc_call(name, args, pos)
        if name in ("float", *NUMS):
            return self.number_call(name, args, pos)
        if name in STD_POLY:
            return self.std_call(name, args, pos)
        if name in RESULT_BUILTINS:
            return self.result_call(name, args, pos)
        arity = {"int": 1, "len": 1, "push": 2, "save_ints": 2}[name]
        if len(args) != arity:
            raise TernError(f"{name}() takes {arity} arguments, got {len(args)}", pos)
        ts = [self.expr(a) for a in args]
        if name == "int":
            self.allow(ts[0], (TRIT, FLOAT, *NUMS), pos, "int()")
            return INT
        if name == "len":
            self.allow(ts[0], ("list", INTS, FVEC, TVEC, STR, *MAPPY, "tensor"), pos, "len()")
            return INT
        if name == "push":
            self.unify(ts[0], ListT(ts[1]), pos)
            return UNIT
        self.unify(ts[0], STR, pos)  # save_ints(path, ints or list of int)
        self.when_known("ints", (ts[1],), None, pos, "save_ints()")
        return UNIT

    def prim_call(self, name, args, pos):
        """prim.<name>(...): the primitives the std modules are written on (tern/std/__init__.py)."""
        a, b = TVar(), TVar()
        params, ret = {
            "hash": ([a], INT), "key_eq": ([a, a], LOGIC), "bit_and": ([INT, INT], INT), "len": ([ListT(a)], INT),
            "push": ([ListT(a), a], UNIT), "list_truncate": ([ListT(a), INT], UNIT),
            "list_fill": ([ListT(a), INT, a], UNIT), "reserve": ([ListT(a), INT], UNIT),
            "int_zeros": ([ListT(INT), INT], UNIT), "str_len": ([STR], INT), "byte": ([STR, INT], INT),
            "str_slice": ([STR, INT, INT], STR), "str_concat": ([ListT(STR)], STR), "fail": ([STR], b),
        }[name]
        if len(args) != len(params):
            raise TernError(f"prim.{name}() takes {len(params)} arguments, got {len(args)}", pos)
        for x, p in zip(args, params):
            self.unify(self.expr(x), p, x.pos)
        return ret

    def map_call(self, name, args, pos):
        """Maps and sets (tern/std/map.tern): map[k, v] / set[k], k hashable."""
        arity = MAP_ARITY[name]
        if len(args) != arity:
            raise TernError(f"{name}() takes {arity} argument{'s' if arity != 1 else ''}, got {len(args)}", pos)
        ts = [self.expr(a) for a in args]
        k, v = TVar(), TVar()
        m = ("set", k) if name.startswith("set_") else MapT(k, v)
        if name in ("map_new", "set_new", "map_of", "set_of"):  # every map is made here: its key type must hash
            self.deferred.append(("hash", (k,), None, pos, "set element" if m[0] == "set" else "map key"))
            if name == "map_of":
                self.unify(ts[0], ListT(("tup", (k, v))), args[0].pos)
            elif name == "set_of":
                self.unify(ts[0], ListT(k), args[0].pos)
            return m
        self.unify(ts[0], m, args[0].pos)
        if arity > 1:
            self.unify(ts[1], k, args[1].pos)
        if arity > 2:
            self.unify(ts[2], v, args[2].pos)
        if name in ("map_set", "set_add"):
            return UNIT
        if name in ("map_has", "map_remove", "set_has", "set_remove"):
            return LOGIC
        if name == "map_get":
            return ("adt", "Option", (v,))
        return {"map_get_or": v, "map_keys": ListT(k), "set_items": ListT(k), "map_values": ListT(v),
                "map_items": ListT(("tup", (k, v)))}[name]

    def check_hashable(self, t, pos, what, outer, seen):
        """Map keys / set elements: int, trit, logic, str, and tuples / user types of those."""
        t = find(t)
        k = kind(t)
        if isinstance(k, TVar):
            return
        if k not in HASHABLE:
            where = f" (in {show_type(outer)})" if outer is not None else ""
            raise TernError(f"{what}: {show_type(t)} is not hashable{where} (keys are int, trit, logic, str, "
                            f"or tuples / user types of those)", pos)
        if k in ("adt", "tup") and show_type(t) not in seen:
            seen.add(show_type(t))
            for c in self.components(t):
                self.check_hashable(c, pos, what, t if outer is None else outer, seen)

    def std_call(self, name, args, pos):
        """str / format / shuffle, and abs / min / max on int or float (tern/rt_std.c)."""
        if name == "format":
            if not args:
                raise TernError("format() needs a template string", pos)
            self.unify(self.expr(args[0]), STR, args[0].pos)
            for a in args[1:]:
                self.allow(self.expr(a), PRINTABLE_KINDS, a.pos, "format()")
            return STR
        arity = 2 if name in ("min", "max") else 1
        if len(args) != arity:
            raise TernError(f"{name}() takes {arity} argument{'s' if arity > 1 else ''}, got {len(args)}", pos)
        ts = [self.expr(a) for a in args]
        if name == "str":
            self.allow(ts[0], PRINTABLE_KINDS, pos, f"{name}()")
            return STR
        if name == "shuffle":
            self.unify(ts[0], ListT(TVar()), pos)
            return UNIT
        if name == "pop":  # removes and returns a list's last item
            item = TVar()
            self.unify(ts[0], ListT(item), pos)
            return item
        if arity == 2:
            self.unify(ts[0], ts[1], pos)
        self.allow(ts[0], (INT, FLOAT, "tensor"), pos, f"{name}()")
        return ts[0]

    def result_call(self, name, args, pos):
        """try_get(list, i) -> Option; unwrap(x) / expect(x, msg) on an Option or Result; panic(msg)."""
        arity = RESULT_BUILTINS[name]
        if len(args) != arity:
            raise TernError(f"{name}() takes {arity} argument{'s' if arity > 1 else ''}, got {len(args)}", pos)
        ts = [self.expr(a) for a in args]
        if name == "panic":  # never returns: its value fits anywhere
            self.unify(ts[0], STR, args[0].pos)
            return TVar()
        if name == "try_get":
            elem = TVar()
            self.unify(ts[0], ListT(elem), args[0].pos)
            self.unify(ts[1], INT, args[1].pos)
            return OptionT(elem)
        if name == "expect":
            self.unify(ts[1], STR, args[1].pos)
        result = TVar()
        self.when_known("unwrap", (ts[0], result), None, pos, f"{name}()")
        return result

    def number_call(self, name, args, pos):
        """float(x), and the tfloat / rational / decimal constructors (tern/rt_numbers.c)."""
        if name == "rational" and len(args) == 2:
            for a in args:
                self.unify(self.expr(a), INT, a.pos)
            return RATIONAL
        if len(args) != 1:
            raise TernError(f"{name}() takes 1 argument, got {len(args)}", pos)
        t = self.expr(args[0])
        self.allow(t, (INT, FLOAT, *NUMS) + ((STR,) if name in NUMS else ()), pos, f"{name}()")
        return FLOAT if name == "float" else name


def contains(t, k):
    """Does type t have a k (list, fn, opt ...) anywhere inside?"""
    t = find(t)
    if not isinstance(t, tuple):
        return False
    if t[0] == k:
        return True
    return any(contains(c, k) for c in comps(t))


def own_nodes(node):
    """walk() without descending into nested function definitions."""
    yield node
    for v in vars(node).values():
        for c in v if isinstance(v, list) else [v]:
            if isinstance(c, P.Arm):
                if c.guard is not None:
                    yield from own_nodes(c.guard)
                yield from own_nodes(c.body)
            elif isinstance(c, P.Node) and not isinstance(c, (P.Func, P.GpuFunc)):
                yield from own_nodes(c)


walk = parallel.walk  # every node, pre-order


def free_names(node, bound=frozenset()):
    """The Name nodes under node that no enclosing local binding of node shadows: parameters, `let`,
    `let` patterns, `for` / parallel loop variables, match-arm patterns and nested `fn`s (visible in
    their whole block, as their bindings exist from its start). The call graph of the checker's
    definition groups is made of these, so a local variable that happens to share a function's
    name (`let out = ...` in the prelude's concat, a user `fn out()`) is not a call."""
    if isinstance(node, P.Name):
        if node.name not in bound:
            yield node
        return
    if isinstance(node, P.GpuFunc):
        return
    if isinstance(node, P.Func):
        yield from free_names(node.body, bound | set(node.params))
        return
    if isinstance(node, P.Block):
        inner = set(bound) | {s.name for s in node.stmts if isinstance(s, P.Func)}
        for s in node.stmts:
            if isinstance(s, P.Let):
                yield from free_names(s.value, frozenset(inner))
                inner.add(s.name)
            elif isinstance(s, P.LetPat):
                yield from free_names(s.value, frozenset(inner))
                inner.update(v.name for v in D.pattern_vars(s.pattern))
            else:
                yield from free_names(s, frozenset(inner))
        return
    if isinstance(node, (P.For, P.ParFor, P.ParReduce)):
        yield from free_names(node.lo, bound)
        if node.hi is not None:
            yield from free_names(node.hi, bound)
        yield from free_names(node.body, bound | {node.var})
        return
    if isinstance(node, P.Match):
        yield from free_names(node.subject, bound)
        for arm in node.arms:
            inner = bound | {v.name for v in D.pattern_vars(arm.pattern)} if isinstance(arm.pattern, P.Node) else bound
            if arm.guard is not None:
                yield from free_names(arm.guard, inner)
            yield from free_names(arm.body, inner)
        return
    for v in vars(node).values():
        for c in v if isinstance(v, list) else [v]:
            if isinstance(c, P.Arm):  # (arms outside a Match: none today)
                if c.guard is not None:
                    yield from free_names(c.guard, bound)
                yield from free_names(c.body, bound)
            elif isinstance(c, P.Node):
                yield from free_names(c, bound)


# ----------------------------------------------------------- codegen


def mov_imm(reg, value):
    u = value & (2**64 - 1)
    halves = [(u >> s) & 0xFFFF for s in (0, 16, 32, 48)]
    if sum(h != 0xFFFF for h in halves) < sum(h != 0 for h in halves):  # mostly ones (negative): movn
        first = next((i for i, h in enumerate(halves) if h != 0xFFFF), 0)
        out = [f"movn {reg}, #{~halves[first] & 0xFFFF}, lsl #{16 * first}"]
        out += [f"movk {reg}, #{h}, lsl #{16 * i}" for i, h in enumerate(halves) if i != first and h != 0xFFFF]
        return out
    out = [f"movz {reg}, #{u & 0xFFFF}"]
    out += [f"movk {reg}, #{(u >> s) & 0xFFFF}, lsl #{s}" for s in (16, 32, 48) if (u >> s) & 0xFFFF]
    return out


def sub_imm(dst, src, n):
    """`sub dst, src, #n` for 0 <= n < 2**24: an add/sub immediate has 12 bits, so a larger n (a big
    stack frame, a far slot) is `#hi, lsl #12` then `#lo`."""
    if n < 4096:
        return [f"sub {dst}, {src}, #{n}"]
    out = [f"sub {dst}, {src}, #{n // 4096}, lsl #12"]
    if n % 4096:
        out.append(f"sub {dst}, {dst}, #{n % 4096}")
    return out


def peephole(lines):
    """Local clean-ups of adjacent instructions (no label between them):
    `mov x0, xN; ldr x0, [x0, #k]` -> `ldr x0, [xN, #k]`; `mov xA, x0; mov x0, xA` -> the first;
    `mov x0, #0` / `movz x0, ...` followed by an instruction that writes x0 without reading it -> dropped."""
    out = []
    for line in lines:
        i = line.strip()
        prev = out[-1].strip() if out else ""
        if prev.startswith("mov x0, x") and prev not in ("mov x0, x0", "mov x0, xzr") and "," not in prev[9:]:
            src = prev[8:]
            if i.startswith("ldr x0, [x0") and i.endswith("]") and "x0" not in i[11:]:
                out[-1] = f"    ldr x0, [{src}{i[11:]}"
                continue
        if prev.startswith("mov x") and prev.endswith(", x0") and i == f"mov x0, {prev[4:prev.index(',')]}":
            continue  # x0 already holds it
        if (prev == "mov x0, #0" or (prev.startswith("movz x0,") and "lsl" not in prev)) and writes_x0_only(i):
            out[-1] = line
            continue
        out.append(line)
    return out


def writes_x0_only(i):
    """Does instruction i set x0 without reading it (or anything else)?"""
    if i.startswith(("movz x0,", "movn x0,")) or i == "mov x0, #0":
        return True
    if i.startswith("mov x0, x") and "," not in i[8:] and i not in ("mov x0, x0", "mov x0, xzr"):
        return True
    if i.startswith("ldr x0, [x") and not i.startswith("ldr x0, [x0") and "@" not in i:
        return True
    return False


def asm_string(s):
    """The assembler's quoted form of s, as tc/gen.tern's asm_string writes it: only control bytes,
    DEL, " and \\ are escaped in octal, and every other character goes through as itself (the file is
    written as UTF-8, so a non-ASCII character's bytes land unchanged -- none of them is in the escape
    set, so iterating characters here and bytes there give the same text).

    Not `c.isprintable()`: that is false for an unassigned code point such as U+3040, and the escape
    was then the octal of the CODE POINT rather than of its UTF-8 bytes -- "\\30100" for U+3040, which
    an assembler reads as \\301 (three octal digits at most) followed by a literal "00". The string came
    out as the wrong bytes. tern/std/bpe.tern's split pre-tokenizer has U+3040 in its CJK class, so
    `train_tokenizer ... split1` died in bytes_str() on Linux, where compiler.py is always the
    compiler; ternc escapes by byte and was right, which is why a Mac (ternc by default) never saw it."""
    return '"' + "".join(f"\\{ord(c):03o}" if ord(c) < 32 or c in '\x7f"\\' else c for c in s) + '"'


CALLEE_SAVED = [f"x{i}" for i in range(19, 28)]  # locals; x28 holds INT_MAX for range checks
INV_COND = {"lt": "ge", "ge": "lt", "le": "gt", "gt": "le", "eq": "ne", "ne": "eq",
            "mi": "pl", "pl": "mi", "ls": "hi", "hi": "ls"}
FLOAT_CONDS = {"<": "mi", "<=": "ls", ">": "gt", ">=": "ge", "==": "eq", "!=": "ne"}
SWAPPED = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "==", "!=": "!="}
SAVE_AREA = 80  # bytes below x29 reserved for x19..x28


def fold(op, a, b):
    """Compile-time value of an int operator on constants, or None (errors stay at run time)."""
    from .runtime import bdivmod, wrap
    if op == "+":
        return wrap(a + b)
    if op == "-":
        return wrap(a - b)
    if op == "*":
        return wrap(a * b)
    if op in ("/", "%"):
        if b == 0:
            return None
        q, r = bdivmod(a, b)
        return wrap(q) if op == "/" else r
    if op in ("<<", ">>") and 0 <= b <= 200:
        return wrap(a * 3**b) if op == "<<" else bdivmod(a, 3**b)[0]
    return None


class DataGen:
    """Code generation for user-defined types, mixed into CodeGen.

    Representation: a record is a heap object (rt_alloc) of 8-byte slots in declaration order; a
    tuple likewise; a sum value is {tag, fields...} with the tag = the constructor's index, and a
    constructor without fields is a static {tag} object in the data section (never collected, and
    the collector ignores pointers outside its heap). A match on them compiles to tag compares."""

    def alloc_fields(self, values, first, tag):
        """x0 = a new object: tag at offset 0 when first == 8, then the values (evaluated in order)."""
        for v in values:
            self.expr(v)
            self.push()
        self.new_box(max(8, first + 8 * len(values)))
        if tag:
            self.emit(*mov_imm("x1", tag), "str x1, [x0]")
        for i in reversed(range(len(values))):
            self.emit("ldr x1, [sp], #16", f"str x1, [x0, #{first + 8 * i}]")

    def record_lit(self, node):
        """`T { f: v, ... }`; with `..base` (evaluated first) the other fields are copied from base."""
        fields = [f for f, _ in self.ck.decl_types[node.type_name][1]]
        if node.base is not None:
            self.expr(node.base)
            self.push()
        for v in node.values:
            self.expr(v)
            self.push()
        self.new_box(8 * len(fields))
        for f in reversed(node.names):
            self.emit("ldr x1, [sp], #16", f"str x1, [x0, #{8 * fields.index(f)}]")
        if node.base is not None:
            self.emit("ldr x1, [sp], #16")
            for i, f in enumerate(fields):
                if f not in node.names:
                    self.emit(f"ldr x2, [x1, #{8 * i}]", f"str x2, [x0, #{8 * i}]")

    def ctor_value(self, name, reg):
        """A constructor used as a value: the static object of a unit constructor, else a static
        closure of a function that builds the value."""
        tname, tag = self.ck.ctor_info[name]
        n = len(self.ck.decl_types[tname][2][tag][1])
        if n == 0:
            label = f"_tu_{tname}_{name}"
            self.unit_ctors[label] = tag
            self.emit(f"adrp {reg}, {label}@PAGE", f"add {reg}, {reg}, {label}@PAGEOFF")
        else:
            symbol = f"_tk_{tname}_{name}"
            self.ctor_fns[symbol] = (tag, n)
            self.static_closure(symbol, reg)

    def pattern_steps(self, pat, path, tests, binds):
        """Tests [(path, "tag" | "eq", value)] and bindings [(PVar, path)] for pat at path
        (a tuple of byte offsets to load through, starting from the subject)."""
        match pat:
            case ("wild",) | ("unit", _):  # unit has one value: nothing to test
                pass
            case (_, v):
                tests.append((path, "eq", v))
            case P.PVar():
                binds.append((pat, path))
            case P.PTuple(items=items):
                for i, sub in enumerate(items):
                    self.pattern_steps(sub, path + (8 * i,), tests, binds)
            case P.PCtor(name=name, args=args):
                tname, tag = self.ck.ctor_info[name]
                if len(self.ck.decl_types[tname][2]) > 1:
                    tests.append((path, "tag", tag))
                for i, sub in enumerate(args):
                    self.pattern_steps(sub, path + (8 * (i + 1),), tests, binds)
            case P.PRecord(type_name=tname, names=names, pats=pats):
                fields = [f for f, _ in self.ck.decl_types[tname][1]]
                for f, sub in zip(names, pats):
                    self.pattern_steps(sub, path + (8 * fields.index(f),), tests, binds)

    def load_path(self, path):
        """x0 = the part of the subject (at [sp]) at path."""
        self.emit("ldr x0, [sp]", *[f"ldr x0, [x0, #{off}]" for off in path])

    def bind_pattern(self, pat):
        """Bind pat's variables from the subject at [sp] (the pattern is irrefutable or tested)."""
        binds = []
        self.pattern_steps(pat, (), [], binds)
        for var, path in binds:
            self.load_path(path)
            self.let(var, var.name)

    def general_match(self, node):
        """The subject stays at [sp] while an arm is tested, bound and guarded, then the arm runs."""
        self.expr(node.subject)
        self.push()
        end = self.new_label("endmatch")
        for arm in node.arms:
            nxt = self.new_label("nextarm")
            tests = []
            self.pattern_steps(arm.pattern, (), tests, [])
            for path, what, v in tests:
                self.load_path(path)
                if what == "tag":
                    self.emit("ldr x0, [x0]")
                self.compare("x0", None, v)
                self.emit(f"b.ne {nxt}")
            self.push_scope()
            self.bind_pattern(arm.pattern)
            if arm.guard is not None:
                self.condition(arm.guard, nxt, False)
            self.emit("add sp, sp, #16")
            self.block(arm.body) if isinstance(arm.body, P.Block) else self.expr(arm.body)
            self.pop_scope()
            self.emit(f"b {end}")
            self.label(nxt)
        self.string("no match arm")  # unreachable unless guards reject every arm that could match
        self.emit("bl _rt_error")
        self.label(end)

    # -- helpers per ground type, generated after the functions
    def helper(self, kind_, t):
        key = (kind_, t)
        if key not in self.helpers:
            self.helpers[key] = f"_t{kind_}{len(self.helpers)}"
            self.helper_queue.append(key)
        return self.helpers[key]

    def layout(self, t):
        """[(label or None, [(offset, field name or None, ground type)])] per constructor of t;
        label None for a record / tuple (one shape)."""
        if t[0] == "tup":
            return [(None, [(8 * i, None, c) for i, c in enumerate(t[1])])]
        tname = t[1]
        if self.ck.decl_types[tname][1] is not None:
            return [(None, [(8 * i, f, self.ground(ft)) for i, (f, ft) in enumerate(self.ck.field_types(t))])]
        return [(c, [(8 * (i + 1), None, self.ground(ft)) for i, ft in enumerate(self.ck.field_types(t, tag))])
                for tag, (c, _) in enumerate(self.ck.decl_types[tname][2])]

    def data_helpers(self):
        while self.helper_queue:
            kind_, t = key = self.helper_queue.pop(0)
            self.lines.append(f"{self.helpers[key]}:")
            self.emit("stp x29, x30, [sp, #-32]!", "mov x29, sp", "stp x19, x20, [sp, #16]", "mov x19, x0", "mov x20, x1")
            if kind_ in ORDER_OPS:
                self.order_helper(t, ORDER_OPS[kind_])
            else:
                {"print": self.print_helper, "eq": self.eq_helper, "hash": self.hash_helper}[kind_](t)
            self.emit("ldp x19, x20, [sp, #16]", "ldp x29, x30, [sp], #32", "ret")
        for symbol, (tag, n) in sorted(self.ctor_fns.items()):  # constructor as a function value
            self.lines.append(f"{symbol}:")
            self.emit("stp x29, x30, [sp, #-80]!", "mov x29, sp", "stp x0, x1, [sp, #16]", "stp x2, x3, [sp, #32]",
                      "stp x4, x5, [sp, #48]", "stp x6, x7, [sp, #64]", f"mov x0, #{8 * (n + 1)}", "bl _rt_alloc")
            if tag:
                self.emit(*mov_imm("x1", tag), "str x1, [x0]")
            for i in range(n):
                self.emit(f"ldr x1, [x29, #{16 + 8 * i}]", f"str x1, [x0, #{8 * (i + 1)}]")
            self.emit("ldp x29, x30, [sp], #80", "ret")

    def print_str(self, s):
        self.string(s)
        self.emit("bl _rt_print_str")

    def inner_printer(self, t):
        """The function printing a t value (in x0) inside a compound value: strings are quoted."""
        if isinstance(t, tuple):
            return self.helper("print", t)
        return "_rt_print_str_quoted" if t == STR else self.scalar_printer(t)

    @staticmethod
    def scalar_printer(t):
        """rt_print_<t> for a non-compound printable type (a tensor type's name is not a symbol)."""
        return "_rt_t_print" if TTY.is_tensor(t) else f"_rt_print_{t}"

    def load_symbol(self, reg, symbol):
        self.emit(f"adrp {reg}, {symbol}@PAGE", f"add {reg}, {reg}, {symbol}@PAGEOFF")

    def print_helper(self, t):
        """Print the value in x19: `Name(a, b)`, `T { f: a }`, `(a, b)`, `[a, b]`, `{k: v}`, `{k}`;
        strings inside are quoted (as the interpreter's show_inner)."""
        if t[0] == "list":  # rt_print_list(l, element printer), tern/rt.c
            self.emit("mov x0, x19")
            self.load_symbol("x1", self.inner_printer(t[1]))
            self.emit("bl _rt_print_list")
            return
        if t[0] in ("map", "set"):  # the live entries of the std Map record (tern/std/map.tern)
            rec = ("adt", "std.map.Map", (t[1], t[2] if t[0] == "map" else INT))
            off = {f: o for o, f, _ in self.layout(rec)[0][1]}
            self.emit(f"ldr x0, [x19, #{off['keys']}]", f"ldr x1, [x19, #{off['vals']}]",
                      f"ldr x2, [x19, #{off['hashes']}]")
            self.load_symbol("x3", self.inner_printer(t[1]))
            if t[0] == "map":
                self.load_symbol("x4", self.inner_printer(t[2]))
            else:
                self.emit("mov x4, #0")
            self.emit("bl _rt_print_entries")
            return
        shapes = self.layout(t)
        done = self.new_label("pdone")
        labels = [self.new_label("pctor") for _ in shapes]
        if shapes[0][0] is not None:
            self.emit("ldr x9, [x19]")
            for tag, label in enumerate(labels):
                self.emit(f"cmp x9, #{tag}", f"b.eq {label}")
        for (name, fields), label in zip(shapes, labels):
            self.label(label)
            record = t[0] == "adt" and name is None
            if record:
                self.print_str(f"{D.short(t[1])} {{ ")
            elif name is not None:
                self.print_str(D.short(name) + ("(" if fields else ""))
            else:
                self.print_str("(")
            for i, (off, f, ft) in enumerate(fields):
                if i:
                    self.print_str(", ")
                if f is not None:
                    self.print_str(f"{f}: ")
                if isinstance(ft, tuple) and ft[0] not in DEEP_KINDS or ft == UNIT:
                    # a fn / chan / unit field: the checker rejects printing it, so this is only
                    # reached on paths that never run (unwrap's Ok side of a Result[T, e])
                    self.print_str("...")
                    continue
                self.emit(f"ldr x0, [x19, #{off}]", f"bl {self.inner_printer(ft)}")
            if record:
                self.print_str(" }")
            elif fields:
                self.print_str(")")
            self.emit(f"b {done}")
        self.label(done)

    def hash_helper(self, t):
        """x0 = the hash of the map key in x19 (tuple / user type): the tag, then each field's hash
        mixed in with rt_hash_mix (tern/rt_std.c). Consistent with eq_helper; callable from C."""
        shapes = self.layout(t)
        done = self.new_label("hdone")
        labels = [self.new_label("hctor") for _ in shapes]
        if shapes[0][0] is not None:
            self.emit("ldr x20, [x19]")
            for tag, label in enumerate(labels):
                self.emit(f"cmp x20, #{tag}", f"b.eq {label}")
        else:
            self.emit("mov x20, #0")
        for (_, fields), label in zip(shapes, labels):
            self.label(label)
            for off, _, ft in fields:
                self.emit(f"ldr x0, [x19, #{off}]")
                if isinstance(ft, tuple):
                    self.emit(f"bl {self.helper('hash', ft)}")
                else:
                    self.emit("bl _rt_hash_str" if ft == STR else "bl _rt_hash_word")
                self.emit("mov x1, x0", "mov x0, x20", "bl _rt_hash_mix", "mov x20, x0")
            self.emit(f"b {done}")
        self.label(done)
        self.emit("mov x0, x20")

    def eq_helper(self, t):
        """x0 = true (1) if the values in x19, x20 are structurally equal, else false (-1)."""
        shapes = self.layout(t)
        yes, no, done = self.new_label("eqt"), self.new_label("eqf"), self.new_label("eqdone")
        labels = [self.new_label("ector") for _ in shapes]
        if shapes[0][0] is not None:
            self.emit("ldr x9, [x19]", "ldr x10, [x20]", "cmp x9, x10", f"b.ne {no}")
            for tag, label in enumerate(labels):
                self.emit(f"cmp x9, #{tag}", f"b.eq {label}")
        for (_, fields), label in zip(shapes, labels):
            self.label(label)
            for off, _, ft in fields:
                self.emit(f"ldr x0, [x19, #{off}]", f"ldr x1, [x20, #{off}]")
                if isinstance(ft, tuple):
                    self.emit(f"bl {self.helper('eq', ft)}", "cmp x0, #1", f"b.ne {no}")
                elif ft == FLOAT:
                    self.emit("fmov d0, x0", "fmov d1, x1", "fcmp d0, d1", f"b.ne {no}")
                elif ft == TVEC:
                    self.emit("bl _rt_tvec_eq", "cmp x0, #1", f"b.ne {no}")
                elif ft in NUMS:
                    self.emit("bl _rt_num_cmp", f"cbnz x0, {no}")
                elif ft == STR:
                    self.emit("bl _rt_str_cmp", f"cbnz x0, {no}")
                else:
                    self.emit("cmp x0, x1", f"b.ne {no}")
            self.emit(f"b {yes}")
        self.label(yes)
        self.emit("mov x0, #1", f"b {done}")
        self.label(no)
        self.emit("mov x0, #-1")
        self.label(done)

    def order_helper(self, t, op):
        """x0 = Option values x19 op x20 (op one of < <= > >=) as logic: unknown (0) if either is None,
        else the comparison of the contents (Some is tag 0, None tag 1)."""
        unk, done = self.new_label("ordu"), self.new_label("orddone")
        inner = self.ground(self.ck.field_types(t, 0)[0])
        self.emit("ldr x9, [x19]", "ldr x10, [x20]", "orr x9, x9, x10", f"cbnz x9, {unk}",
                  "ldr x0, [x19, #8]", "ldr x1, [x20, #8]")
        if isinstance(inner, tuple):  # Option[Option[..]]
            self.emit(f"bl {self.helper(ORDER_HELPERS[op], inner)}")
        elif inner in (INT, TRIT):
            self.emit("cmp x0, x1", f"cset x0, {CONDS[op]}", "lsl x0, x0, #1", "sub x0, x0, #1")
        else:  # float, str, tfloat / rational / decimal
            self.binary(op, inner)
        self.emit(f"b {done}")
        self.label(unk)
        self.emit("mov x0, #0")
        self.label(done)


class CodeGen(DataGen, TTY.TensorGen):
    def __init__(self, checker):
        self.ck = checker
        self.gpu_src = None  # the gpu kernels as MSL (tern/gpuk_msl.py) or, on Linux, PTX: made at the first launch
        self.lines, self.data, self.strings = [], [], {}
        self.labels = 0
        self.copy_descs, self.copy_rows = {}, []  # ground type -> label; (label, words): see copy_desc
        self.fzk = {}  # fused program label (_tfzN) -> its native kernel's C source (tfzkN), or None: tern/fzk.py
        self.preval = {}  # id(node) -> where its value already is (a fused block's outputs: TensorGen.fused_block)
        self.scopes = []
        self.frame_slots = 0
        self.epilogue = None
        # main-level variables that no function mentions can live in registers
        self.fn_names = set()
        for node in [node for _, _, node in checker.funcs.values()] + checker.nested:
            for n in walk(node.body):
                if isinstance(n, (P.Name, P.Assign, P.Let)):
                    self.fn_names.add(n.name)
        self.queue = []  # function instances still to generate: (symbol, Func node, subst, closure?)
        self.instances = {}  # (id(Func), values of its qvars and its enclosing functions') -> symbol
        self.static_closures = {}  # label -> code symbol: functions used as values without captures
        self.env_where = None  # where the current closure's environment pointer lives
        self.subst = {}  # qvar -> ground type, for the function instance being generated
        # user-defined types: per ground type print / == helpers, constructor functions, unit values
        self.helpers, self.helper_queue = {}, []  # (kind, ground type) -> symbol; still to generate
        self.ctor_fns = {}  # symbol -> (tag, field count): a constructor used as a function value
        self.unit_ctors = {}  # label -> tag: static object of a constructor without fields
        self.par_symbols = []
        self.par_queue = []  # outlined parallel-for bodies still to generate: (symbol, ParFor, subst, free names)
        self.loops = []  # (continue label, break label) of the enclosing while / for loops in this function
        self.trips = {}  # id(For) -> most iterations it can run (range analysis), for safepoint elision
        self.safe = set()  # ids of the int + - * nodes of the current function proven not to wrap (tern/ranges.py)
        self.inbounds = set()  # ids of its list / ints `xs[i]` (and `xs[i] = v`) proven in range: no bounds check
        # Source positions of runtime errors, free on the hot path: every call emitted while
        # compiling a node with a position gets a label at its return address, and the table
        # (label, line, col, file) lets rt_error map the return addresses on the stack to the
        # position of the innermost tern call site that failed (tern/rt.c, rt_error).
        self.pos = None  # (line, col) or (line, col, file) of the node being compiled
        self.pos_sites = []  # (label, pos)
        self.files = {}  # source file path (None: the main file) -> DWARF / table file number
        self.path = None  # the main file's path (for the debug line table), if known
        self.func_ranges = []  # generated function symbols (DWARF subprograms: L<symbol> .. Lend<symbol>)

    def emit(self, *instrs):
        for i in instrs:
            if self.pos is not None and (i.startswith("bl ") or i.startswith("blr ")):
                self.loc()
                self.lines.append("    " + i)
                self.labels += 1
                label = f"Lpc{self.labels}"
                self.lines.append(f"{label}:")
                self.pos_sites.append((label, self.pos))
            else:
                self.lines.append("    " + i)

    def file_no(self, pos):
        f = pos[2] if len(pos) > 2 else None
        if f not in self.files:
            self.files[f] = len(self.files) + 1
        return self.files[f]

    def loc(self):
        """A DWARF line-table entry for the current position (lldb maps instructions to tern lines)."""
        if self.pos is not None and self.pos[0]:
            self.lines.append(f"    .loc {self.file_no(self.pos)} {self.pos[0]} {self.pos[1]}")

    def at(self, pos):
        """Set the current source position; returns the previous one (restore with self.pos = old)."""
        old = self.pos
        if pos is not None:
            self.pos = pos
        return old

    def label(self, name):
        self.lines.append(f"{name}:")

    def new_label(self, hint):
        self.labels += 1
        return f"L{hint}{self.labels}"

    # -- storage
    def declare(self, name, boxed=False):
        """Storage for a new binding; a boxed one is ("box", where the box pointer lives)."""
        if not boxed and self.epilogue == "Lmain_ret" and name in self.fn_names:  # globals so functions can see them
            old = self.scopes[-1].get(name)
            if old and old[0] == "global" and len(self.scopes) == 1:
                return old  # `let` again at top level: the same variable, as in the interpreter
            label = f"_g_{name}_{len(self.data)}"
            self.data.append(label)
            where = ("global", label)
        elif self.free_regs:
            reg = self.free_regs.pop(0)
            self.used_regs.add(reg)
            where = ("reg", reg)
        else:
            self.frame_slots += 1
            where = ("local", SAVE_AREA + 8 * self.frame_slots)
        if boxed:
            where = ("box", where)
        self.scopes[-1][name] = where
        return where

    def push_scope(self):
        self.scopes.append({})

    def pop_scope(self):
        wheres = [w[1] if w[0] == "box" else w for w in self.scopes.pop().values()]
        regs = [loc for kind, loc in wheres if kind == "reg"]
        self.free_regs = sorted(self.free_regs + regs, key=lambda r: int(r[1:]))

    def resolve(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def address(self, where):
        kind, loc = where
        if kind == "global":
            self.emit(f"adrp x9, {loc}@PAGE", f"add x9, x9, {loc}@PAGEOFF")
        else:
            self.emit(*sub_imm("x9", "x29", loc))

    def box_ptr(self, where, reg):
        """Load the address of a boxed / captured variable's cell into reg."""
        if where[0] == "box":
            self.load(where[1], reg)
        else:  # ("cap", i): slot i of the closure environment
            self.load(self.env_where, "x9")
            self.emit(f"ldr {reg}, [x9, #{8 * (where[1] + 1)}]")

    def load(self, where, reg="x0"):
        if where[0] in ("box", "cap"):
            self.box_ptr(where, "x9")
            self.emit(f"ldr {reg}, [x9]")
        elif where[0] == "reg":
            if where[1] != reg:
                self.emit(f"mov {reg}, {where[1]}")
        elif where[0] == "global":
            self.emit(f"adrp x9, {where[1]}@PAGE", f"ldr {reg}, [x9, {where[1]}@PAGEOFF]")
        else:
            self.address(where)
            self.emit(f"ldr {reg}, [x9]")

    def store(self, where):
        if where[0] in ("box", "cap"):
            self.box_ptr(where, "x9")
            self.emit("str x0, [x9]")
        elif where[0] == "reg":
            self.emit(f"mov {where[1]}, x0")
        elif where[0] == "global":
            self.emit(f"adrp x9, {where[1]}@PAGE", f"str x0, [x9, {where[1]}@PAGEOFF]")
        else:
            self.address(where)
            self.emit("str x0, [x9]")

    def push(self):
        self.emit("str x0, [sp, #-16]!")

    def string(self, s, reg="x0"):
        if s not in self.strings:
            self.strings[s] = f"l_str{len(self.strings)}"
        label = self.strings[s]
        self.emit(f"adrp {reg}, {label}@PAGE", f"add {reg}, {reg}, {label}@PAGEOFF")

    # -- program
    def program(self, prog):
        self.ck.tvec_targets, self.ck.borrowed = tvec_borrows(prog, self.ck)
        globals_ = {}
        self.scopes = [globals_]
        self.function("_main", [], [s for s in prog.stmts if not isinstance(s, (P.Func, P.Extern, P.GpuFunc))], "Lmain_ret")
        for _, _, node in self.ck.funcs.values():  # every non-generic function, used or not
            if not self.qvars(node):
                self.instance(node, None)
        while self.queue or self.par_queue:  # generic instances and nested functions; generating one may queue more
            if self.par_queue:  # outlined `parallel for` bodies (from any function)
                self.par_body(globals_, *self.par_queue.pop(0))
                continue
            symbol, node, self.subst, closure = self.queue.pop(0)
            if closure:
                caps = self.ck.captures[id(node)]
                self.scopes = [globals_, {name: ("cap", i) for i, name in enumerate(caps)}, {}]
            else:
                self.scopes = [globals_, {}]
            self.function(symbol, node.params, node.body.stmts, f"Lret{symbol}", node, closure=closure)
        self.data_helpers()
        table = self.position_table()
        out = self.debug_files() + [".text", ".globl _main", ".p2align 2", "Ltext_start:"] + self.lines + MATVEC_KERNEL
        out += ["Lerr_unknown:", "    adrp x0, l_unknown@PAGE", "    add x0, x0, l_unknown@PAGEOFF", "    b _rt_error"]
        out += ["Ltext_end:"]
        out += [".section __TEXT,__cstring", 'l_unknown: .asciz "condition is unknown; use match to handle it"']
        out += [f"{label}: .asciz {asm_string(s)}" for s, label in self.strings.items()]
        out += table + self.debug_info()
        # global slots sit between the two labels: the collector scans them as roots
        out += [".data", ".p2align 3", "_tern_globals_start:"] + [f"{label}: .quad 0" for label in self.data]
        out += ["_tern_globals_end:"] + [f"{label}: .quad {symbol}" for label, symbol in sorted(self.static_closures.items())]
        out += [f"{label}: .quad {tag}" for label, tag in sorted(self.unit_ctors.items())]
        for label, words in self.copy_rows:  # a fused program is preceded by its kernel's address (or 0)
            if label in self.fzk:
                out.append(f"    .quad {'_tfzk' + label[4:] if self.fzk[label] else 0}")
            out.append(f"{label}: .quad {', '.join(map(str, words))}")
        kernels = [c for c in self.fzk.values() if c]
        if kernels:  # their C source, compiled by build (fzk_object)
            out += [f"{FZK_PREFIX}{line}" for line in (fzk.HEADER + "\n".join(kernels)).splitlines()]
        return "\n".join(out) + "\n"

    # -- values crossing a task boundary
    def copy_desc(self, t, pos, what):
        """The label of the copy descriptor (tern/rt_conc.c) of ground type t, or None when values of
        t cross a task boundary as they are (immutable, or channels / task handles). Rejects types
        holding functions or recv results: the checker does too, but generic code is checked here,
        per instance."""
        self.ck.check_sendable(t, pos, what)
        return self.desc_label(t, pos)

    def desc_label(self, t, pos):
        if isinstance(t, tuple) and t[0] in MAPPY:  # the std record of lists (tern/std/map.tern): copied as one
            t = ("adt", "std.map.Map", (t[1], t[2] if t[0] == "map" else INT))
        if not self.ck.deep_contains(t, MUTABLE_KINDS, pos, through=COPIED_THROUGH):
            return None
        if t in self.copy_descs:
            return self.copy_descs[t]
        label = self.copy_descs[t] = f"_tcp{len(self.copy_descs)}"
        sub = lambda c: self.desc_label(c, pos) or 0  # noqa: E731
        if t == INTS or t == FVEC:
            words = [4 if t == INTS else 5]
        elif t[0] == "list":
            words = [1, 0]
            self.copy_rows.append((label, words))
            words[1] = sub(self.ground(t[-1]))
            return label
        else:
            shapes = self.layout(t)
            words = [2, len(shapes[0][1])] if shapes[0][0] is None else [3, len(shapes)]
            self.copy_rows.append((label, words))
            if shapes[0][0] is None:
                words += [sub(ft) for _, _, ft in shapes[0][1]]
            else:
                for _, fields in shapes:
                    clabel = f"{label}_{len(words) - 2}"
                    words.append(clabel)
                    self.copy_rows.append((clabel, [len(fields)] + [sub(ft) for _, _, ft in fields]))
            return label
        self.copy_rows.append((label, words))
        return label

    def check_spawn_captures(self, node):
        """Captured variables of a generic type, checked in this instance (see Checker.check_spawns)."""
        for target, name, t, via in self.ck.spawn_generic.get(id(node), ()):
            reason = self.ck.share_reason(False, self.ground(t), node.pos)
            if reason:
                raise TernError(self.ck.share_message(target, reason, name, via), node.pos)

    def copy_arg(self, reg, t, pos, what):
        """reg = the address of t's copy descriptor, or 0."""
        label = self.copy_desc(t, pos, what)
        if label is None:
            self.emit(f"mov {reg}, #0")
        else:
            self.emit(f"adrp {reg}, {label}@PAGE", f"add {reg}, {reg}, {label}@PAGEOFF")

    def debug_files(self):
        """`.file` directives for the `.loc` line entries: the main file and imported modules."""
        out = []
        for f, no in self.files.items():
            path = f or self.path or "<input>"
            if path != "<input>":
                path = str(Path(path).resolve())
            out.append(f".file {no} {asm_string(path)}")
        return out

    def debug_info(self):
        """A minimal DWARF compile unit over the whole text section, pointing at the line table the
        assembler builds from the `.loc` directives: enough for lldb (after dsymutil, see build(),
        `debug=True`) to map addresses to tern lines and to set breakpoints by file:line."""
        if not self.files:
            return []
        path = self.path or "<input>"
        name = Path(path).name
        cwd = str(Path(path).resolve().parent) if self.path else os.getcwd()
        return [
            ".section __DWARF,__debug_abbrev,regular,debug", "Ldebug_abbrev:",
            "    .byte 1, 0x11, 1",  # abbrev 1: DW_TAG_compile_unit, with children
            "    .byte 0x25, 0x08, 0x13, 0x05, 0x03, 0x08, 0x10, 0x17",  # producer, language, name, stmt_list
            "    .byte 0x1b, 0x08, 0x11, 0x01, 0x12, 0x06, 0, 0",  # comp_dir, low_pc (addr), high_pc (length)
            "    .byte 2, 0x2e, 0",  # abbrev 2: DW_TAG_subprogram (a generated function), no children
            "    .byte 0x11, 0x01, 0x12, 0x06, 0x03, 0x08, 0, 0",  # low_pc, high_pc, name
            "    .byte 0",
            ".section __DWARF,__debug_info,regular,debug", "Ldebug_info:",
            ".set Ldebug_len, Ldebug_info_end-Ldebug_info_start", "    .long Ldebug_len", "Ldebug_info_start:",
            "    .short 5", "    .byte 1, 8",  # DWARF 5, DW_UT_compile, 8-byte addresses
            ".set Ldebug_abbrev_off, Ldebug_abbrev-Ldebug_abbrev", "    .long Ldebug_abbrev_off",
            "    .byte 1", '    .asciz "tern"', "    .short 0x0c",  # producer; language: C99 (lldb knows it)
            f"    .asciz {asm_string(name)}",
            ".set Ldebug_line_off, Lline_table_start-Ldebug_line", "    .long Ldebug_line_off",
            f"    .asciz {asm_string(cwd)}",
            "    .quad Ltext_start", ".set Ldebug_text_len, Ltext_end-Ltext_start", "    .long Ldebug_text_len",
            *(line for k, sym in enumerate(self.func_ranges) for line in (
                "    .byte 2", f"    .quad {sym}", f".set Ldebug_fn{k}, Lend{sym}-{sym}", f"    .long Ldebug_fn{k}",
                f"    .asciz {asm_string(sym[1:])}")),
            "    .byte 0",  # end of the compile unit's children
            "Ldebug_info_end:",
            ".section __DWARF,__debug_line,regular,debug", "Ldebug_line:", "Lline_table_start:",
        ]

    def position_table(self):
        """_tern_pos_table: {return address, line, col, file} per call site (rt_error in tern/rt.c);
        _tern_pos_files: file names by number, NULL for the main file (its errors are "line:col: msg",
        an imported module's "file:line:col: msg", as the interpreter's)."""
        # prelude and std (tern/std) call sites are left out, so an error inside a prelude function (a failed assert,
        # slice bounds) is reported at the call that entered the prelude, as the interpreter does
        sites = [(label, pos, self.file_no(pos)) for label, pos in self.pos_sites if not D.library_pos(pos)]
        names = sorted(self.files.items(), key=lambda kv: kv[1])
        out = [".section __TEXT,__cstring"]
        out += [f"l_posfile{no}: .asciz {asm_string(f)}" for f, no in names if f]
        out += [".section __DATA,__const", ".p2align 3", ".globl _tern_pos_files", "_tern_pos_files:", "    .quad 0"]
        out += [f"    .quad l_posfile{no}" if f else "    .quad 0" for f, no in names]
        out += [".globl _tern_pos_count", "_tern_pos_count:", f"    .quad {len(sites)}"]
        out += [".globl _tern_pos_table", "_tern_pos_table:"]
        for label, pos, no in sites:
            out += [f"    .quad {label}", f"    .long {pos[0]}, {pos[1] | no << 20}"]
        return out

    def function(self, symbol, params, stmts, epilogue, node=None, closure=False, prologue=None):
        """A closure is called with its environment {code, boxes...} in x15."""
        body_start = len(self.lines)
        outer_pos, self.pos = self.pos, None
        self.frame_slots, self.epilogue = 0, epilogue
        saved_loops, self.loops = self.loops, []
        self.free_regs, self.used_regs, self.cold = list(CALLEE_SAVED), set(), []
        incoming = [(p, f"x{i}") for i, p in enumerate(params)]
        if closure:
            incoming.insert(0, ("%env", "x15"))
        for p, src in incoming:
            where = self.declare(p)
            if where[0] == "reg":
                self.emit(f"mov {where[1]}, {src}")
            else:
                self.emit(*sub_imm("x9", "x29", where[1]), f"str {src}, [x9]")
        self.env_where = self.resolve("%env") if closure else None
        for i, p in enumerate(params):  # captured parameters move into heap boxes
            if node is not None and (id(node), i) in self.ck.boxed:
                inner = self.resolve(p)
                self.new_box()
                self.load(inner, "x1")
                self.emit("str x1, [x0]")
                self.store(inner)
                self.scopes[-1][p] = ("box", inner)
        if prologue:
            prologue()
        # int + - * nodes that provably never leave the 40-trit range: no range check (tern/ranges.py)
        saved_safe = self.safe
        untracked = R.untracked_names(stmts, self.fn_names if symbol == "_main" else ())
        saved_trips = self.trips
        analysis = R.RangeAnalysis(self, untracked)
        self.safe = analysis.analyze([p for p, _ in incoming], stmts)
        self.trips = analysis.trips
        saved_inbounds = self.inbounds
        self.inbounds = set() if self.ck.uses_tasks else R.inbounds_indexes(stmts, self.builtin_name)
        self.predeclare(stmts)
        for s in stmts:
            self.stmt(s)
        if node is not None and P.returns_value(node):  # reported at the call site (rt_error's frame walk)
            self.string(P.fell_off_msg(node.name))
            self.emit("bl _rt_error")
        self.emit("mov x0, #0")
        body = peephole(self.lines[body_start:])
        uses_max = any("x28" in line for line in body)
        saved = sorted(self.used_regs | ({"x28"} if uses_max else set()), key=lambda r: int(r[1:]))
        pairs = sorted({(int(r[1:]) - 19) // 2 for r in saved})
        frame = (SAVE_AREA + 8 * self.frame_slots + 15) // 16 * 16
        self.lines[body_start:] = [f"{symbol}:"]
        if node is not None and node.pos:  # the prologue belongs to the `fn` line
            self.pos = node.pos
            self.loc()
            self.pos = None
        self.emit("stp x29, x30, [sp, #-16]!", "mov x29, sp", *sub_imm("sp", "sp", frame))
        for k in pairs:
            self.emit(f"stp x{19 + 2 * k}, x{20 + 2 * k}, [x29, #-{16 * (k + 1)}]")
        if uses_max:
            self.emit(*mov_imm("x28", INT_MAX))
        if symbol == "_main":  # save argc / argv for args(), then start the collector with the global slots as roots
            self.emit("bl _rt_args_init")
            self.emit("adrp x0, _tern_globals_start@PAGE", "add x0, x0, _tern_globals_start@PAGEOFF",
                      "adrp x1, _tern_globals_end@PAGE", "add x1, x1, _tern_globals_end@PAGEOFF", "bl _rt_gc_init")
        self.lines += body
        self.label(epilogue)
        for k in pairs:
            self.emit(f"ldp x{19 + 2 * k}, x{20 + 2 * k}, [x29, #-{16 * (k + 1)}]")
        self.emit("mov sp, x29", "ldp x29, x30, [sp], #16", "ret")
        self.lines += self.cold  # out-of-line slow paths
        self.loops = saved_loops
        self.safe, self.trips, self.inbounds = saved_safe, saved_trips, saved_inbounds
        self.lines.append(f"Lend{symbol}:")
        self.func_ranges.append(symbol)
        self.pos = outer_pos

    # -- statements
    def block(self, node, value=True):
        self.push_scope()
        self.predeclare(node.stmts)
        if value:
            self.emit("mov x0, #0")
        for s in node.stmts:
            self.stmt(s)
            if value and not self.is_expr(s):
                self.emit("mov x0, #0")
        self.pop_scope()

    def new_box(self, size=8):
        """x0 = a fresh zeroed heap cell from the collector (clobbers caller-saved registers)."""
        self.emit(f"mov x0, #{size}", "bl _rt_alloc")

    def let(self, s, name):
        """Bind name to the value in x0 (a Let, or a nested Func's closure)."""
        key = self.ck.alias.get(id(s), id(s))
        if key in self.ck.boxed:
            if id(s) in self.ck.alias:  # same binding as an earlier one in this scope
                self.store(self.scopes[-1][name])
            else:
                self.push()
                self.new_box()
                self.emit("ldr x1, [sp], #16", "str x1, [x0]")
                self.store(self.declare(name, boxed=True)[1])
        else:
            self.store(self.declare(name))

    def predeclare(self, stmts):
        """Bind the functions of a block that may be used before their `fn` runs to 0; such a
        use checks for it and fails with "undefined name", as in the interpreter."""
        for s in stmts:
            if isinstance(s, P.Func) and id(s) in self.ck.forward_decl:
                if id(s) in self.ck.boxed:
                    self.new_box()
                    self.store(self.declare(s.name, boxed=True)[1])
                else:
                    self.emit("mov x0, #0")
                    self.store(self.declare(s.name))

    def nested_func(self, s):
        """Build the closure {code, boxes of captured variables...} and bind it. A generic
        function's closure has no code pointer: each use names its instance (fn_value, value_call)."""
        key = self.ck.alias.get(id(s), id(s))
        bound = id(s) in self.ck.forward_decl
        self_ref = not bound and key in self.ck.boxed and id(s) not in self.ck.alias
        if self_ref:  # bind first: the closure may capture its own box (recursion)
            self.new_box()
            self.store(self.declare(s.name, boxed=True)[1])
        caps = self.ck.captures[id(s)]
        self.new_box(8 * (len(caps) + 1))
        if not self.qvars(s):
            symbol = self.instance(s, None)
            self.emit(f"adrp x1, {symbol}@PAGE", f"add x1, x1, {symbol}@PAGEOFF", "str x1, [x0]")
        for i, name in enumerate(caps):
            self.box_ptr(self.resolve(name), "x1")
            self.emit(f"str x1, [x0, #{8 * (i + 1)}]")
        if self_ref or bound:
            self.store(self.resolve(s.name))
        else:
            self.let(s, s.name)

    # -- function instances (monomorphization)
    def ground(self, t):
        """t in the instance being generated; unconstrained type variables default to int."""
        t = find(t)
        if isinstance(t, TVar):
            return self.subst.get(t, INT)
        if isinstance(t, tuple):
            return remake(t, [self.ground(c) for c in comps(t)])
        return t

    def qvars(self, fnode):
        scheme = self.ck.schemes.get(id(fnode))
        return scheme.qvars if scheme else []

    def inst_values(self, fnode, m):
        outer, p = [], self.ck.parent[id(fnode)]
        while p is not None:
            outer = self.qvars(p) + outer
            p = self.ck.parent[id(p)]
        own = self.qvars(fnode)
        values = tuple(self.ground(q) for q in outer) + tuple(self.ground(q if m is None else m[q]) for q in own)
        return outer + own, values

    def inst_subst(self, fnode, m):
        """The type substitution in effect inside fnode's instance for a use with m (see instance)."""
        qs, values = self.inst_values(fnode, m)
        return dict(zip(qs, values))

    def instance(self, fnode, m):
        """Symbol of fnode's code specialized for a use in the code being generated; m maps
        fnode's qvars to types there (None: a recursive use, so the same instance)."""
        qs, values = self.inst_values(fnode, m)
        key = (id(fnode), values)
        if key not in self.instances:
            top = fnode.name in self.ck.funcs and self.ck.funcs[fnode.name][2] is fnode
            n = len(self.instances)
            symbol = (f"_f_{fnode.name}_{n}" if values else f"_f_{fnode.name}") if top else f"_cl{n}_{fnode.name}"
            self.instances[key] = symbol
            self.queue.append((symbol, fnode, dict(zip(qs, values)), not top))
        return self.instances[key]

    def generic_ref(self, node):
        """(Func node, instance symbol) if node names a generic nested function, else None."""
        inst = self.ck.insts.get(id(node)) if isinstance(node, P.Name) else None
        if inst is None or not self.qvars(inst[0]) or self.resolve(node.name) is None:
            return None
        return inst[0], self.instance(*inst)

    def top_symbol(self, node):
        """Instance symbol for a use of a top-level function."""
        return self.instance(*self.ck.insts[id(node)])

    def fn_value(self, fnode, symbol):
        """x0 holds a generic function's closure: make one whose code is this instance."""
        caps = len(self.ck.captures[id(fnode)])
        if not caps:
            self.static_closure(symbol, "x0")
            return
        self.push()
        self.new_box(8 * (caps + 1))
        self.emit("ldr x1, [sp], #16", f"adrp x2, {symbol}@PAGE", f"add x2, x2, {symbol}@PAGEOFF", "str x2, [x0]")
        for i in range(caps):
            self.emit(f"ldr x2, [x1, #{8 * (i + 1)}]", f"str x2, [x0, #{8 * (i + 1)}]")

    def check_defined(self, node, reg):
        """A use of a function that may run before its `fn`: 0 there means "undefined name"."""
        name = self.ck.forward_refs.get(id(node))
        if name is None:
            return
        err = self.new_label("undef")
        self.emit(f"cbz {reg}, {err}")
        lines, self.lines = self.lines, []
        old = self.at(node.pos)
        self.label(err)
        self.string(f"undefined name {name!r}")
        self.emit("bl _rt_error")
        self.pos = old
        self.cold += self.lines
        self.lines = lines

    @staticmethod
    def is_expr(s):
        return not isinstance(s, (P.Let, P.Assign, P.Func, P.Return, P.If, P.While, P.For, P.Break, P.Continue,
                                  P.SetIndex, P.ParFor, P.TypeDecl, P.LetPat))

    def stmt(self, s):
        old = self.at(s.pos)
        if not isinstance(s, (P.Func, P.Block)):
            self.loc()
        self._stmt(s)
        self.pos = old

    def _stmt(self, s):
        match s:
            case P.Let(name=name, value=value):
                self.expr(value)
                self.let(s, name)
            case P.Func():
                self.nested_func(s)
            case P.TypeDecl():
                pass
            case P.LetPat(pattern=pattern, value=value):
                self.expr(value)
                self.push()
                self.bind_pattern(pattern)
                self.emit("add sp, sp, #16")
            case P.Assign(name=name, value=value):
                self.expr(value)
                self.store(self.resolve(name))
            case P.Return(value=value):
                self.expr(value) if value is not None else self.emit("mov x0, #0")
                self.emit(f"b {self.epilogue}")
            case P.If(cond=cond, then=then, orelse=orelse):
                other, end = self.new_label("else"), self.new_label("endif")
                self.condition(cond, other, False)
                self.block(then, value=False)
                if orelse is not None:
                    self.emit(f"b {end}")
                self.label(other)
                if orelse is not None:
                    self.stmt(orelse) if isinstance(orelse, P.If) else self.block(orelse, value=False)
                self.label(end)
            case P.While(cond=cond, body=body):  # rotated: test at the bottom
                top, test, end = self.new_label("while"), self.new_label("test"), self.new_label("endwhile")
                self.emit(f"b {test}")
                self.label(top)
                self.loops.append((test, end))
                self.block(body, value=False)
                self.loops.pop()
                self.label(test)
                self.safepoint(s)
                self.condition(cond, top, True)
                self.label(end)
            case P.For():
                self.for_loop(s)
            case P.Break():
                self.emit(f"b {self.loops[-1][1]}")
            case P.Continue():
                self.emit(f"b {self.loops[-1][0]}")
            case P.SetIndex(obj=obj, index=index, value=value):
                self.set_index(obj, index, value, id(s) not in self.inbounds)
            case P.ParFor():
                self.par_for(s)
            case P.Block():
                self.block(s)
            case _:
                self.expr(s)

    def safepoint(self, loop=None, counter=None):
        """A GC safepoint at a loop back-edge: park if another thread wants to collect (only in
        programs that use tasks). Skipped where poll_free proves it unnecessary. A `for` loop
        whose body has no inner loop and calls only builtins (counter: where its counter lives)
        polls once every POLL_BATCH iterations: a test of the counter's low bits on the hot path,
        the load of rt_gc_stop out of line."""
        if not self.ck.uses_tasks or (loop is not None and self.poll_free(loop)):
            return
        poll, back = self.new_label("poll"), self.new_label("polled")
        if counter is not None and self.straight_body(loop):
            check = self.new_label("pollchk")
            reg = counter[1] if counter[0] == "reg" else "x9"
            self.load(counter, reg)
            self.emit(f"tst {reg}, #{self.POLL_BATCH - 1}", f"b.eq {check}")
            self.label(back)
            self.cold += [f"{check}:", "    adrp x9, _rt_gc_stop@PAGE", "    ldr w9, [x9, _rt_gc_stop@PAGEOFF]",
                          f"    cbz w9, {back}", f"{poll}:", "    bl _rt_gc_safepoint", f"    b {back}"]
            return
        self.emit("adrp x9, _rt_gc_stop@PAGE", f"ldr w9, [x9, _rt_gc_stop@PAGEOFF]", f"cbnz w9, {poll}")
        self.label(back)
        self.cold += [f"{poll}:", "    bl _rt_gc_safepoint", f"    b {back}"]

    POLL_BATCH = 1024

    POLL_FREE_TRIPS = 1024

    def poll_free(self, loop):
        """Can this loop's back-edge skip the GC safepoint poll? Yes if every iteration allocates
        (an allocation is a safepoint: rt_alloc takes the slow path while rt_gc_stop is set), or if
        it is an innermost `for` over at most POLL_FREE_TRIPS ints (range analysis) whose body
        calls only builtins (bounded time per iteration: no loops, no tern function calls), so the
        loop ends soon and the enclosing code polls."""
        if self.allocates_first(loop.body.stmts):
            return True
        if not isinstance(loop, P.For) or loop.hi is None or self.trips.get(id(loop), self.POLL_FREE_TRIPS + 1) > self.POLL_FREE_TRIPS:
            return False
        return self.straight_body(loop)

    def straight_body(self, loop):
        """No inner loop and no call of a tern function: each iteration takes bounded time."""
        for n in walk(loop.body):
            if isinstance(n, (P.While, P.For, P.ParFor, P.ParReduce, P.Spawn, P.Func)):
                return False
            if isinstance(n, P.Call) and not self.cheap_call(n):
                return False
        return True

    CHEAP_BUILTINS = {"prim.len", "prim.byte", "prim.bit_and", "prim.push", "push", "pop", "abs", "min", "max",
                      "float", "int", "sign", "len", "prim.hash", "prim.key_eq"}

    def cheap_call(self, n):
        """A builtin call that takes O(1) time (no string scans, no copies of a collection)."""
        if not self.builtin_call(n) or n.func.name not in self.CHEAP_BUILTINS:
            return False
        if n.func.name in ("len", "prim.hash", "prim.key_eq", "int", "float"):
            t = self.type(n.args[0])
            return t in (INT, FLOAT, TRIT, LOGIC) or (n.func.name == "len" and isinstance(t, tuple) and t[0] == "list")
        return True

    def builtin_name(self, name):
        """Does a call of name, at function entry, reach the builtin (no function, extern, constructor
        or variable of that name)?"""
        return (name not in self.ck.funcs and name not in self.ck.externs and name not in self.ck.ctor_info
                and self.resolve(name) is None)

    def builtin_call(self, n):
        """A call of a C / inline builtin (not a tern function: user, prelude or std-bound)."""
        if not isinstance(n.func, P.Name) or id(n) in self.ck.insts:
            return False
        name = n.func.name
        return name.startswith("prim.") or (name not in self.ck.funcs and name not in self.ck.externs
                                             and self.resolve(name) is None)

    def allocates_first(self, stmts):
        """Does running these statements surely allocate before any branch could skip it?"""
        for s in stmts:
            if not isinstance(s, (P.Let, P.Assign, P.SetIndex)) and not self.is_expr(s):
                return False
            if isinstance(s, (P.Match, P.Block, P.ParReduce)):
                return False
            stack = [s]
            while stack:  # subexpressions evaluated unconditionally (not match arms / blocks)
                n = stack.pop()
                if isinstance(n, (P.ListLit, P.TupleLit)):  # rt_list_new / alloc_fields: always rt_alloc
                    return True
                if isinstance(n, (P.Match, P.Block, P.Func, P.ParReduce)):
                    continue
                for v in vars(n).values():
                    stack.extend(c for c in (v if isinstance(v, list) else [v]) if isinstance(c, P.Node))
        return False

    def for_loop(self, s):
        """for var in lo..hi / for var in collection, as the interpreter: lo, hi, the collection and
        its length are evaluated once into hidden locals (registers when free); each iteration
        binds var afresh (a new heap box when a closure captures it) and advances the counter
        before the body, so `continue` goes straight to the test."""
        self.push_scope()
        n = self.labels
        ctr, end_, coll = f"%for_k{n}", f"%for_n{n}", f"%for_c{n}"
        if s.hi is not None:
            self.expr(s.lo)
            self.store(self.declare(ctr))
            self.expr(s.hi)
            self.store(self.declare(end_))
            get = None
        else:
            t = self.type(s.lo)
            self.expr(s.lo)
            self.store(self.declare(coll))
            kind_ = {INTS: "ints", FVEC: "fvec", TVEC: "tvec", STR: "str"}.get(t, "list")
            self.emit(f"bl _rt_{kind_}_len")
            self.store(self.declare(end_))
            self.emit("mov x0, #0")
            self.store(self.declare(ctr))
            # (k < the length at loop start, and strings are immutable: a byte load needs no check)
            get = "ldrb w0, [x0, x1]" if t == STR else f"bl _rt_{kind_}_get"
        top, test, end = self.new_label("for"), self.new_label("fortest"), self.new_label("endfor")
        ctr_w, end_w = self.resolve(ctr), self.resolve(end_)
        self.emit(f"b {test}")
        self.label(top)
        self.push_scope()
        if get is None:
            key = self.ck.alias.get(id(s), id(s))
            if ctr_w[0] == "reg" and key not in self.ck.boxed and not (
                    self.epilogue == "Lmain_ret" and s.var in self.fn_names):  # straight into var's register
                where = self.declare(s.var)
                if where[0] == "reg":
                    self.emit(f"mov {where[1]}, {ctr_w[1]}")
                else:
                    self.load(ctr_w, "x0")
                    self.store(where)
            else:
                self.load(ctr_w, "x0")
                self.let(s, s.var)
        else:
            self.load(self.resolve(coll), "x0")
            self.load(ctr_w, "x1")
            if get == "bl _rt_list_get":  # inline (the list may have shrunk: still checked)
                self.list_access(["ldr x0, [x9, x1, lsl #3]"], "_rt_list_get")
            elif get == "bl _rt_ints_get":
                self.list_access(["ldr x0, [x9, x1, lsl #3]"], "_rt_ints_get", 8)
            else:
                self.emit(get)
            self.let(s, s.var)
        if ctr_w[0] == "reg":
            self.emit(f"add {ctr_w[1]}, {ctr_w[1]}, #1")
        else:
            self.load(ctr_w, "x0")
            self.emit("add x0, x0, #1")
            self.store(ctr_w)
        self.loops.append((test, end))
        self.block(s.body, value=False)
        self.loops.pop()
        self.pop_scope()
        self.label(test)
        self.safepoint(s, ctr_w)
        a = ctr_w[1] if ctr_w[0] == "reg" else "x0"
        b = end_w[1] if end_w[0] == "reg" else "x1"
        self.load(ctr_w, a)
        self.load(end_w, b)
        self.emit(f"cmp {a}, {b}", f"b.lt {top}")
        self.label(end)
        self.pop_scope()

    def condition(self, node, target, jump_if):
        """Branch to target when the condition is true (jump_if) or false (not jump_if); unknown is an error."""
        if isinstance(node, P.LogicLit) and node.value != 0:  # `while true`: no test
            if (node.value == 1) == jump_if:
                self.emit(f"b {target}")
            return
        if (isinstance(node, P.Call) and isinstance(node.func, P.Name) and node.func.name == "prim.key_eq"
                and not isinstance(self.type(node.args[0]), tuple)):  # == of words / strings, never unknown
            self.load_args(node.args)
            if self.type(node.args[0]) == STR:
                self.emit("bl _rt_str_cmp", "mov x1, #0")
            self.emit("cmp x0, x1", f"b.{'eq' if jump_if else 'ne'} {target}")
            return
        if isinstance(node, P.Binary) and node.op in CONDS and self.type(node.left) in (INT, TRIT, LOGIC, FLOAT):
            if self.type(node.left) == FLOAT:
                a, b, rc = self.operands(node.left, node.right)
                self.normalize(a, b, rc)
                self.emit("fmov d0, x0", "fmov d1, x1", "fcmp d0, d1")
                cc = FLOAT_CONDS[node.op]
            else:
                op, left, right = node.op, node.left, node.right
                if self.const(left) is not None and self.const(right) is None:
                    op, left, right = SWAPPED[op], right, left
                a, b, rc = self.operands(left, right)
                self.compare(a, b, rc)
                cc = CONDS[op]
            self.emit(f"b.{cc if jump_if else INV_COND[cc]} {target}")
            return
        self.expr(node)
        unknown = self.new_label("unknown")  # one stub per condition, so the error has its position
        self.emit(f"cbz x0, {unknown}", "cmp x0, #0", f"b.{'gt' if jump_if else 'lt'} {target}")
        lines, self.lines = self.lines, []
        old = self.at(node.pos)
        self.label(unknown)
        self.emit("bl Lerr_unknown")
        self.pos = old
        self.cold += self.lines
        self.lines = lines

    # -- expressions (result in x0)
    def type(self, node):
        return self.ground(self.ck.types[id(node)])

    def const(self, node):
        """The value of an int/trit expression known at compile time, or None."""
        match node:
            case P.Literal(value=v) if isinstance(v, int) and not isinstance(v, bool):
                return v
            case P.TritLit(value=v) | P.LogicLit(value=v):
                return v
            case P.Name(name="INT_MAX") if self.resolve("INT_MAX") is None:
                return INT_MAX
            case P.Unary(op="-", operand=operand) if self.type(operand) == INT:
                v = self.const(operand)
                return None if v is None else -v
            case P.Binary(op=op, left=left, right=right) if self.type(left) == INT and op in ("+", "-", "*", "/", "%", "<<", ">>"):
                a, b = self.const(left), self.const(right)
                if a is not None and b is not None:
                    return fold(op, a, b)
        return None

    def shares_tvec(self, node):
        """A load of a tvec variable that may keep a reference: clears the unique mark (tvec_borrows)."""
        return (isinstance(node, P.Name) and node.name in self.ck.tvec_targets and id(node) not in self.ck.borrowed
                and id(node) in self.ck.types and self.type(node) == TVEC)

    def reg_of(self, node):
        if self.shares_tvec(node):
            return None
        if isinstance(node, P.Name) and id(node) not in self.ck.forward_refs and not self.generic_ref(node):
            where = self.resolve(node.name)
            if where and where[0] == "reg":
                return where[1]
        return None

    def simple(self, node):
        """Loadable into a register without side effects and without clobbering x0..x8 (except the target)."""
        return (self.const(node) is not None or (isinstance(node, P.Name) and not self.generic_ref(node)
                                                 and not self.shares_tvec(node))
                or (isinstance(node, P.Literal) and isinstance(node.value, (float, str))))

    def mutates(self, node):
        """Could evaluating node change a variable's value? (Any call except a builtin's.)"""
        return any(isinstance(n, P.Assign) or (isinstance(n, P.Call) and not (
            isinstance(n.func, P.Name) and n.func.name not in self.ck.funcs and n.func.name not in self.ck.externs
            and n.func.name != "ptr_str" and self.resolve(n.func.name) is None))  # C may fail or have effects
            for n in walk(node))

    def operand(self, node, scratch, allow_zr=True):
        """Register holding a simple node's value (loading into scratch if needed)."""
        c = self.const(node)
        if c is not None:
            if c == 0 and allow_zr:
                return "xzr"
            self.emit(*mov_imm(scratch, c))
            return scratch
        if isinstance(node, P.Literal):
            if isinstance(node.value, str):
                self.string(node.value, scratch)
            else:
                self.emit(*mov_imm(scratch, struct.unpack("<q", struct.pack("<d", node.value))[0]))
            return scratch
        where = self.resolve(node.name)
        if where is None and node.name in self.ck.ctor_info:
            self.ctor_value(node.name, scratch)
            return scratch
        if where is None and node.name in FLOAT_CONSTS and node.name not in self.ck.funcs:  # PI, E
            self.emit(*mov_imm(scratch, struct.unpack("<q", struct.pack("<d", FLOAT_CONSTS[node.name]))[0]))
            return scratch
        if where is None:  # a top-level function as a value
            self.static_closure(self.top_symbol(node), scratch)
            return scratch
        if where[0] == "reg":
            self.check_defined(node, where[1])
            return where[1]
        self.load(where, scratch)
        self.check_defined(node, scratch)
        return scratch

    def static_closure(self, symbol, reg):
        label = f"_c{symbol}"
        self.static_closures[label] = symbol
        self.emit(f"adrp {reg}, {label}@PAGE", f"add {reg}, {reg}, {label}@PAGEOFF")

    def operands(self, left, right):
        """Evaluate left then right; return (a, b, rc): registers for each, or rc = the constant
        right operand (b is None then). a is never x1/x2/x3/xzr; b is never x2/x3."""
        rc = self.const(right)
        ra = self.reg_of(left)
        if rc is not None:
            if ra:
                return ra, None, rc
            self.expr(left)
            return "x0", None, rc
        if ra:
            if self.simple(right):
                return ra, self.operand(right, "x1"), None
            if not any(isinstance(n, P.Assign) and n.name == left.name for n in walk(right)):
                self.expr(right)
                return ra, "x0", None
        elif self.simple(right):
            self.expr(left)
            return "x0", self.operand(right, "x1"), None
        elif self.simple(left) and (self.const(left) is not None or not self.mutates(right)):
            self.expr(right)
            self.emit("mov x1, x0")
            return self.operand(left, "x0", allow_zr=False), "x1", None
        self.expr(left)
        self.push()
        self.expr(right)
        self.emit("mov x1, x0", "ldr x0, [sp], #16")
        return "x0", "x1", None

    def rhs(self, b, rc, reg="x1"):
        if b is None:
            if rc == 0:
                return "xzr"
            self.emit(*mov_imm(reg, rc))
            return reg
        return b

    def normalize(self, a, b, rc):
        """Move operands into x0, x1."""
        if b is None:
            self.emit(*mov_imm("x1", rc))
        elif b != "x1":
            self.emit(f"mov x1, {b}")
        if a != "x0":
            self.emit(f"mov x0, {a}")

    def compare(self, a, b, rc):
        if b is None and 0 <= rc < 4096:
            self.emit(f"cmp {a}, #{rc}")
        elif b is None and -4096 < rc < 0:
            self.emit(f"cmn {a}, #{-rc}")
        else:
            self.emit(f"cmp {a}, {self.rhs(b, rc)}")

    def expr(self, node):
        old = self.at(node.pos)
        self._expr(node)
        self.pos = old

    def _expr(self, node):
        c = self.const(node)
        if c is not None:
            self.emit(*mov_imm("x0", c))
            return
        if id(node) in self.preval:
            self.load(self.preval[id(node)])
            return
        if self.maybe_fuse_reduce(node) or self.maybe_fuse(node):  # elementwise tensor expressions (and a
            # trailing tsum / tmax / tmin): one pass (tern/tensor_types.py)
            return
        match node:
            case P.Literal(value=None):  # `()`: unit is 0
                self.emit("mov x0, #0")
            case P.Literal(value=v):
                if isinstance(v, str):
                    self.string(v)
                else:
                    self.emit(*mov_imm("x0", struct.unpack("<q", struct.pack("<d", v))[0] if isinstance(v, float) else v))
            case P.ListLit(items=items):
                self.emit("bl _rt_list_new")
                self.push()
                for item in items:
                    self.expr(item)
                    self.emit("mov x1, x0", "ldr x0, [sp]", "bl _rt_list_push")
                self.emit("ldr x0, [sp], #16")
            case P.Index(obj=obj, index=index) if TTY.is_tensor(self.type(obj)):
                self.tensor_index(obj, index)
            case P.Slice(obj=obj, lo=lo, hi=hi) if TTY.is_tensor(self.type(obj)):
                self.tcall("_rt_t_slice", [obj, lo, hi])
            case P.Index(obj=obj, index=index):
                a, b, rc = self.operands(obj, index)
                self.normalize(a, b, rc)
                fn = {INTS: "bl _rt_ints_get", TVEC: "bl _rt_tvec_get", FVEC: "bl _rt_fvec_get", STR: "bl _rt_str_get"}.get(self.type(obj))
                checked = id(node) not in self.inbounds
                if self.type(obj) == INTS:  # ints_t {len, v}: as a list's, the data pointer at 8
                    self.list_access(["ldr x0, [x9, x1, lsl #3]"], "_rt_ints_get", 8, checked)
                elif fn is None:
                    self.list_access(["ldr x0, [x9, x1, lsl #3]"], "_rt_list_get", checked=checked)
                else:
                    self.emit(fn)
            case P.Slice(obj=obj, lo=lo, hi=hi):
                self.expr(obj)
                self.push()
                self.expr(lo)
                self.push()
                self.expr(hi)
                self.emit("mov x2, x0", "ldr x1, [sp], #16", "ldr x0, [sp], #16")
                t = self.type(obj)
                self.emit({INTS: "bl _rt_ints_slice", TVEC: "bl _rt_tvec_slice", FVEC: "bl _rt_fvec_slice",
                           STR: "bl _rt_str_slice"}.get(t, "bl _rt_list_slice"))
            case P.Field(obj=obj, name=name):
                self.expr(obj)
                t = self.type(obj)
                if isinstance(t, tuple) and t[0] == "opt":  # {ok, value} (rt_conc.c)
                    index = ["ok", "value"].index(name)
                elif isinstance(t, tuple):  # a user record (tern/datatypes.py)
                    index = [f for f, _ in self.ck.field_types(t)].index(name)
                else:
                    index = [f for f, _ in RECORDS[t]].index(name)
                self.emit(f"ldr x0, [x0, #{8 * index}]")
            case P.Try(value=value) if self.type(value) == LOGIC:  # true / false -> itself; unknown (0) is returned
                self.expr(value)
                self.emit(f"cbz x0, {self.epilogue}")
            case P.Try(value=value):  # Ok(x) / Some(x) -> x; an Err / None object is returned as is
                self.expr(value)
                ok = self.new_label("tryok")
                self.emit("ldr x9, [x0]", f"cbz x9, {ok}", f"b {self.epilogue}")
                self.label(ok)
                self.emit("ldr x0, [x0, #8]")
            case P.TupleIndex(obj=obj, index=index):
                self.expr(obj)
                self.emit(f"ldr x0, [x0, #{8 * index}]")
            case P.TupleLit(items=items):
                self.alloc_fields(items, 0, 0)
            case P.RecordLit():
                self.record_lit(node)
            case P.Name(name=name) if name in self.ck.ctor_info and self.resolve(name) is None:
                self.ctor_value(name, "x0")
            case P.Spawn(call=P.Call(func=func, args=args)):
                # rt_spawn(a0..a7, closure, spec = {nargs, copy descriptor of each argument})
                self.check_spawn_captures(node)
                self.expr(func)
                self.push()
                self.load_args(args)
                spec = f"_tsp{len(self.copy_rows)}"
                self.copy_rows.append((spec, [len(args)] + [self.copy_desc(self.type(a), a.pos, "a spawn argument") or 0
                                                            for a in args]))
                self.copy_desc(self.type(node)[1], node.pos, "a task result")
                self.emit("ldr x9, [sp], #16", f"adrp x10, {spec}@PAGE", f"add x10, x10, {spec}@PAGEOFF",
                          "stp x9, x10, [sp, #-16]!", "bl _rt_spawn", "add sp, sp, #16")
            case P.Name(name=name):
                where, gen = self.resolve(name), self.generic_ref(node)
                if where is None and name in FLOAT_CONSTS and name not in self.ck.funcs:  # PI, E
                    self.emit(*mov_imm("x0", struct.unpack("<q", struct.pack("<d", FLOAT_CONSTS[name]))[0]))
                elif where is None:
                    self.static_closure(self.top_symbol(node), "x0")
                elif gen:
                    self.load(where)
                    self.check_defined(node, "x0")
                    self.fn_value(*gen)
                else:
                    self.load(where)
                    self.check_defined(node, "x0")
                    if self.shares_tvec(node):
                        self.emit("str xzr, [x0, #24]")  # tvec_t.unique = 0 (tern/rt_tvec.c)
            case P.Unary(op=op, operand=operand) if TTY.is_tensor(self.type(operand)):
                self.tensor_unary(op, operand)
            case P.Unary(op="-", operand=operand):
                self.expr(operand)
                if self.type(operand) == FLOAT:
                    self.emit("fmov d0, x0", "fneg d0, d0", "fmov x0, d0")
                elif self.type(operand) == TVEC:
                    self.emit("bl _rt_tvec_neg")
                elif self.type(operand) in NUMS:
                    self.emit("bl _rt_num_neg")
                else:
                    self.emit("neg x0, x0")  # the range is symmetric, so this never overflows
            case P.Unary(op="rot", operand=operand):
                self.expr(operand)
                if self.type(operand) == TRIT:  # - -> 0 -> + -> -
                    self.emit("add x1, x0, #1", "mov x2, #-1", "cmp x0, #1", "csel x0, x2, x1, eq")
                elif self.type(operand) == TVEC:
                    self.emit("bl _rt_tvec_rot")
                else:
                    self.emit("bl _rt_trot")
            case P.Binary(op="&&" | "||" as op, left=left, right=right):
                # logic is -1 / 0 / +1: false && b and true || b are decided without b, else min / max
                done = self.new_label("sc")
                self.expr(left)
                self.emit(f"cmp x0, #{-1 if op == '&&' else 1}", f"b.eq {done}")
                self.push()
                self.expr(right)
                self.emit("ldr x1, [sp], #16", "cmp x0, x1", f"csel x0, x0, x1, {'lt' if op == '&&' else 'gt'}")
                self.label(done)
            case P.Binary(op=op, left=left, right=right) if (
                    op == "@" or TTY.is_tensor(self.type(left)) or TTY.is_tensor(self.type(right))):
                self.tensor_binary(op, left, right, self.type(node))
            case P.Binary(op=op, left=left, right=right):
                t = self.type(left)
                if {t, self.type(right)} == {FVEC, FLOAT}:  # vector with a scalar: rt_fvec_scalar(op, a, b, scalar_left)
                    a, b, rc = self.operands(left, right)
                    self.normalize(a, b, rc)
                    self.emit("mov x2, x1", "mov x1, x0", f"mov x0, #{ord(op)}", f"mov x3, #{int(t == FLOAT)}",
                              "bl _rt_fvec_scalar")
                elif t in (INT, TRIT, LOGIC):
                    if op in ("+", "*", "&", "|") and self.const(left) is not None:
                        left, right = right, left  # constants have no side effects, so order is free
                    a, b, rc = self.operands(left, right)
                    self.int_binary(op, t, a, b, rc, safe=id(node) in self.safe)
                else:
                    a, b, rc = self.operands(left, right)
                    self.normalize(a, b, rc)
                    self.binary(op, t)
            case P.Call(func=P.Name(name="launch"), args=args) if (
                    self.ck.gpu_prog and self.resolve("launch") is None and "launch" not in self.ck.funcs):
                self.launch(args)
            case P.Call(func=P.Name(name="print"), args=args):
                # an argument that may fail must fail before anything is printed, as in the interpreter
                staged = len(args) > 1 and any(not self.simple(a) for a in args[1:])
                locked = self.ck.uses_tasks  # one print is one line: evaluate everything, then lock stdout
                staged = staged or (locked and len(args) > 0)
                if staged:  # evaluate every argument before printing anything
                    for a in args:
                        self.expr(a)
                        self.push()
                if locked:
                    self.emit("bl _rt_print_lock")
                for i, a in enumerate(args):
                    if i:
                        self.emit("bl _rt_print_space")
                    if staged:
                        self.emit(f"ldr x0, [sp, #{16 * (len(args) - 1 - i)}]")
                    else:
                        self.expr(a)
                    t = self.type(a)
                    self.emit(f"bl {self.helper('print', t)}" if isinstance(t, tuple) else
                              f"bl {self.scalar_printer(t)}")
                if staged:
                    self.emit(f"add sp, sp, #{16 * len(args)}")
                self.emit("bl _rt_print_newline", *(["bl _rt_print_unlock"] if locked else []), "mov x0, #0")
            case P.Call(func=func, args=args) if not isinstance(func, P.Name) or self.resolve(func.name) is not None:
                self.value_call(func, args)
            case P.Call(func=P.Name(name=name) as fname, args=args):
                self.call(name, args, fname, node)
            case P.Match(general=True):
                self.general_match(node)
            case P.Match():
                self.match(node)
            case P.Block(fused=True) if self.fused_block(node):
                pass
            case P.Block():
                self.block(node)
            case P.ParReduce():
                self.par_reduce(node)

    def binary(self, op, t):
        """Operands in x0, x1 (floats, float vectors, trit vectors, user types)."""
        if isinstance(t, tuple) and op in ORDER_HELPERS:  # Option[T]: lifted (checked)
            self.emit(f"bl {self.helper(ORDER_HELPERS[op], t)}")
            return
        if isinstance(t, tuple) and t[0] in ("adt", "tup"):  # structural ==, != (checked)
            self.emit(f"bl {self.helper('eq', t)}", *(["neg x0, x0"] if op == "!=" else []))
            return
        if t == TVEC:  # & | == != only (checked); lengths are checked in the runtime
            self.emit(f"bl _rt_tvec_{ {'&': 'and', '|': 'or', '==': 'eq', '!=': 'ne'}[op] }")
            return
        if t == FLOAT:
            self.emit("fmov d0, x0", "fmov d1, x1")
            if op in ("+", "-", "*", "/"):
                self.emit(f"{ {'+': 'fadd', '-': 'fsub', '*': 'fmul', '/': 'fdiv'}[op] } d0, d0, d1", "fmov x0, d0")
            elif op == "<=>":
                self.emit("fcmp d0, d1", "cset x2, gt", "csetm x3, mi", "orr x0, x2, x3")
            else:
                self.emit("fcmp d0, d1", f"cset x0, {FLOAT_CONDS[op]}", "lsl x0, x0, #1", "sub x0, x0, #1")
            return
        if t == STR:  # tern/rt_std.c: + concatenates, comparisons are bytewise (-1 / 0 / +1)
            if op == "+":
                self.emit("bl _rt_str_cat")
            elif op == "<=>":
                self.emit("bl _rt_str_cmp")
            else:
                self.emit("bl _rt_str_cmp", "cmp x0, #0", f"cset x0, {CONDS[op]}", "lsl x0, x0, #1", "sub x0, x0, #1")
            return
        if t in NUMS:  # tern/rt_numbers.c; comparisons get -1 / 0 / +1 back
            if op in ("+", "-", "*", "/"):
                self.emit("mov x2, x1", "mov x1, x0", f"mov x0, #{ord(op)}", "bl _rt_num_binop")
            elif op == "<=>":
                self.emit("bl _rt_num_cmp")
            else:
                self.emit("bl _rt_num_cmp", "cmp x0, #0", f"cset x0, {CONDS[op]}", "lsl x0, x0, #1", "sub x0, x0, #1")
            return
        if t == FVEC:  # rt_fvec_binop(op, a, b)
            self.emit("mov x2, x1", "mov x1, x0", f"mov x0, #{ord(op)}", "bl _rt_fvec_binop")
            return
        raise TernError(f"unsupported operator {op!r} on {t}")

    def int_binary(self, op, t, a, b, rc, safe=False):
        """Int / trit operator on registers a, b (or constant rc); result in x0. safe: the result
        is proven to stay in the 40-trit range (tern/ranges.py), so + - * need no check."""
        if safe and t == INT and op in ("+", "-", "*"):
            if op == "*" and b is None and rc in (0, 1, -1):
                self.emit({0: "mov x0, #0", 1: f"mov x0, {a}", -1: f"neg x0, {a}"}[rc])
            elif op in ("+", "-") and b is None and abs(rc) < 4096:
                if op == "-":
                    rc = -rc
                self.emit(f"mov x0, {a}" if rc == 0 else f"{'add' if rc > 0 else 'sub'} x0, {a}, #{abs(rc)}")
            else:
                self.emit(f"{ {'+': 'add', '-': 'sub', '*': 'mul'}[op] } x0, {a}, {self.rhs(b, rc)}")
            return
        if op in ("&", "|"):
            if t in (TRIT, LOGIC):
                r = self.rhs(b, rc)
                self.emit(f"cmp {a}, {r}", f"csel x0, {a}, {r}, {'lt' if op == '&' else 'gt'}")
            else:
                self.normalize(a, b, rc)
                self.emit(f"bl _rt_{'tmin' if op == '&' else 'tmax'}")
        elif op == "<=>":
            self.compare(a, b, rc)
            self.emit("cset x2, gt", "csetm x3, lt", "orr x0, x2, x3")
        elif op in CONDS:
            self.compare(a, b, rc)
            self.emit(f"cset x0, {CONDS[op]}", "lsl x0, x0, #1", "sub x0, x0, #1")
        elif op in ("+", "-"):
            if b is None and op == "-":
                op, rc = "+", -rc
            if b is None and abs(rc) < 4096:  # cannot overflow 64 bits; only one side of the range
                if rc == 0:
                    self.emit(f"mov x0, {a}")
                    return
                self.checked([f"{'add' if rc > 0 else 'sub'} x2, {a}, #{abs(rc)}"], None, "_rt_add",
                             a, b, rc, upper=rc > 0, lower=rc < 0)
            else:
                self.checked([f"{'adds' if op == '+' else 'subs'} x2, {a}, {self.rhs(b, rc)}"], "b.vs",
                             "_rt_add" if op == "+" else "_rt_sub", a, b, rc)
        elif op == "*":
            if b is None and rc in (0, 1, -1):
                self.emit({0: "mov x0, #0", 1: f"mov x0, {a}", -1: f"neg x0, {a}"}[rc])
                return
            r = self.rhs(b, rc)
            self.checked([f"mul x2, {a}, {r}", f"smulh x3, {a}, {r}", "cmp x3, x2, asr #63"], "b.ne",
                         "_rt_mul", a, "x1" if b is None else b, None)
        elif b is None and op in ("/", "%") and rc != 0:
            self.div_const(a, rc, op == "/")
        elif b is None and op == ">>" and rc >= 0:
            if rc >= 40:
                self.emit("mov x0, #0")
            else:
                self.div_const(a, 3**rc, True)
        elif b is None and op == "<<" and rc >= 0:
            if rc >= 40:
                self.emit("mov x0, #0")  # a multiple of 3^40 wraps to 0
            else:
                self.int_binary("*", INT, a, None, 3**rc, safe=safe)
        elif op in ("/", "%") and b is not None:
            self.div_var(a, b, op == "/")
        else:
            self.normalize(a, b, rc)
            self.emit(f"bl _rt_{ {'/': 'div', '%': 'mod', '<<': 'shl', '>>': 'shr'}[op] }")

    def checked(self, compute, overflow_branch, slow, a, b, rc, upper=True, lower=True):
        """Inline fast path into x2; the runtime wraps only results that leave the 40-trit range."""
        slow_label, done = self.new_label("slow"), self.new_label("done")
        self.emit(*compute)
        if overflow_branch:
            self.emit(f"{overflow_branch} {slow_label}")
        if upper and lower:
            self.emit("cmp x2, x28", "ccmn x2, x28, #8, le", f"b.lt {slow_label}")
        elif upper:
            self.emit("cmp x2, x28", f"b.gt {slow_label}")
        else:
            self.emit("cmn x2, x28", f"b.lt {slow_label}")
        self.emit("mov x0, x2")
        self.label(done)
        lines, self.lines = self.lines, []
        self.label(slow_label)
        self.normalize(a, b, rc)
        self.emit(f"bl {slow}", f"b {done}")
        self.cold += self.lines
        self.lines = lines

    def div_const(self, a, c, quotient):
        """Balanced a / c or a % c for a nonzero constant c: quotient rounded to nearest, ties toward
        zero. |q| <= |a|, so no wrap is needed. Result in x0."""
        m = abs(c)
        if m == 1:
            self.emit((f"mov x0, {a}" if c == 1 else f"neg x0, {a}") if quotient else "mov x0, #0")
            return
        k = m.bit_length() - 1
        if m == 1 << k:  # truncating division by a power of two
            if k == 1:
                self.emit(f"add x2, {a}, {a}, lsr #63")
            else:
                self.emit(f"asr x3, {a}, #63", f"add x2, {a}, x3, lsr #{64 - k}")
            self.emit(f"asr x2, x2, #{k}", f"sub x3, {a}, x2, lsl #{k}")
        else:
            self.emit(*mov_imm("x9", m), f"sdiv x2, {a}, x9", f"msub x3, x2, x9, {a}")
        if m > 2:  # round: |r| > m/2, i.e. |r| >= h, moves q one step away from zero
            h = m // 2 + 1
            if h < 4096:
                up, down = f"cmp x3, #{h}", f"cmn x3, #{h}"
            else:
                self.emit(*mov_imm("x10", h))
                up, down = "cmp x3, x10", "cmn x3, x10"
            if quotient:
                self.emit(up, "cinc x2, x2, ge", down, "sub x4, x2, #1", "csel x2, x4, x2, le")
            else:
                if m >= 4096:
                    self.emit(*mov_imm("x9", m))
                sub = f"#{m}" if m < 4096 else "x9"
                self.emit(up, f"sub x4, x3, {sub}", "csel x3, x4, x3, ge",
                          down, f"add x4, x3, {sub}", "csel x3, x4, x3, le")
        if quotient:
            self.emit("neg x0, x2" if c < 0 else "mov x0, x2")
        else:
            self.emit("mov x0, x3")

    def div_var(self, a, b, quotient):
        """Balanced a / b or a % b with b in a register; b == 0 goes to the runtime (error)."""
        err = self.new_label("divz")
        self.emit(f"cbz {b}, {err}", f"sdiv x2, {a}, {b}", f"msub x3, x2, {b}, {a}",
                  # |r| > |b| - |r|  <=>  2|r| > |b|  (no overflow): step q toward sign(r) * sign(b)
                  "cmp x3, #0", "cneg x4, x3, lt", f"cmp {b}, #0", f"cneg x5, {b}, lt",
                  "sub x5, x5, x4", "cmp x4, x5", "b.le " + (done := self.new_label("ddone")),
                  f"eor x6, x3, {b}", "asr x6, x6, #63", "orr x6, x6, #1")  # +1 if same sign, else -1
        if quotient:
            self.emit("add x2, x2, x6")
        else:
            self.emit(f"msub x3, x6, {b}, x3")
        self.label(done)
        self.emit(f"mov x0, {'x2' if quotient else 'x3'}")
        lines, self.lines = self.lines, []
        self.label(err)
        self.normalize(a, b, None)
        self.emit("bl _rt_div")  # reports division by zero
        self.cold += self.lines
        self.lines = lines

    def int_floordiv(self, args):
        """floordiv(a, b) on ints: the quotient rounded toward -inf. Truncating sdiv, then one step down when
        the remainder is nonzero and its sign differs from b's. |q| <= |a|: no wrap. b == 0: rt_div's error."""
        self.load_args(args)
        err = self.new_label("divz")
        self.emit("cbz x1, " + err, "sdiv x2, x0, x1", "msub x3, x2, x1, x0", "eor x4, x3, x1", "asr x4, x4, #63",
                  "cmp x3, #0", "csel x4, x4, xzr, ne", "add x0, x2, x4")
        lines, self.lines = self.lines, []
        self.label(err)
        self.emit("bl _rt_div")  # reports division by zero
        self.cold += self.lines
        self.lines = lines

    def load_args(self, args):
        """Evaluate args left to right into x0..x(n-1)."""
        if len(args) > 8:  # a safety net: every caller checks the limit with a better message first
            raise TernError("the compiler passes at most 8 arguments", args[8].pos)
        complex_ =[i for i, a in enumerate(args)
                    if not (self.simple(a) and (self.const(a) is not None
                                                or not any(self.mutates(l) for l in args[i + 1:])))]
        for i in complex_:
            self.expr(args[i])
            if i == complex_[-1]:
                if i:
                    self.emit(f"mov x{i}, x0")
            else:
                self.push()
        for i in reversed(complex_[:-1]):
            self.emit(f"ldr x{i}, [sp], #16")
        for i, a in enumerate(args):
            if i not in complex_:
                r = self.operand(a, f"x{i}", allow_zr=False)
                if r != f"x{i}":
                    self.emit(f"mov x{i}, {r}")

    def call(self, name, args, fname=None, node=None):
        if node is not None and id(node) in self.ck.insts:  # a builtin bound to a std tern function (tern/std)
            symbol = self.instance(*self.ck.insts[id(node)])
            self.load_args(args)
            self.emit(f"bl {symbol}")
            return
        if name.startswith("prim."):
            return self.prim_call(name[5:], args)
        if name in self.ck.ctor_info:
            tag = self.ck.ctor_info[name][1]
            return self.alloc_fields(args, 8, tag)
        if name in self.ck.externs:
            return self.extern_call(self.ck.externs[name], args)
        if name in self.ck.funcs:
            return self.user_call(name, args, fname)
        if name in Checker.CONC:
            self.load_args(args)
            if name == "send":  # mutable values are copied into the message
                self.copy_arg("x2", self.type(args[1]), args[1].pos, "a message")
            elif name == "join":  # and out of a task's result
                self.copy_arg("x1", self.type(args[0])[1], args[0].pos, "a task result")
            self.emit(f"bl {Checker.CONC[name]}")
            if name in ("send", "close"):
                self.emit("mov x0, #0")
            return
        if name == "floordiv" and not any(TTY.is_tensor(self.type(a)) for a in args):
            return self.int_floordiv(args)
        if name in TTY.FNS or (name in (*TTY.OVERLOADS, "len") and any(TTY.is_tensor(self.type(a)) for a in args)):
            return self.tensor_builtin(name, args)
        if name in ("float", *NUMS) or (name == "int" and self.type(args[0]) in NUMS):
            return self.number_call(name, args)
        if name in STD_POLY:
            return self.std_call(name, args)
        if name in RESULT_BUILTINS:
            return self.result_call(name, args)
        if name in Checker.POLYMORPHIC:
            t = self.type(args[0]) if name != "save_ints" else self.type(args[1])
            if name == "len" and kind(t) in MAPPY:  # len(x) in a generic function, x a map / set here
                self.load_args(args)
                self.emit(f"bl {self.map_len_instance(t)}")
                return
            lowered = {
                "int": [] if t == TRIT else ["bl _rt_float_to_int"],
                "len": [{INTS: "bl _rt_ints_len", FVEC: "bl _rt_fvec_len", TVEC: "bl _rt_tvec_len",
                         STR: "bl _rt_str_len"}.get(t, "bl _rt_list_len")],
                "push": [],
                "save_ints": ["bl _rt_save_ints" if t == INTS else "bl _rt_save_int_list", "mov x0, #0"],
            }[name]
            self.load_args(args)
            self.emit(*lowered)
            if name == "push":
                self.list_push()
            return
        if name in Checker.BUILTINS:
            self.load_args(args)
            self.emit(*{
                "tern": ["bl _rt_tern"],
                "sign": ["cmp x0, #0", "cset x1, gt", "csetm x2, lt", "orr x0, x1, x2"],
                "logic": [], "trit": [],
                **TRIT_OPS,
                "float": ["scvtf d0, x0", "fmov x0, d0"],
                **self.INLINE,
                "save_floats": ["bl _rt_save_floats", "mov x0, #0"],
                "save_int_rows": ["bl _rt_save_int_rows", "mov x0, #0"],
                "ptr_null": ["mov x0, #0"],
                "ptr_is_null": ["cmp x0, #0", "cset x0, eq", "lsl x0, x0, #1", "sub x0, x0, #1"],
            }.get(name, [f"bl _rt_{name}"]))
            return
        raise TernError(f"undefined function {name!r}", args[0].pos if args else (0, 0))

    def map_len_instance(self, t):
        """Symbol of std.map.map_len for map / set type t. A len(x) whose x is a map only in some
        instances of a generic function is not bound by Checker.bind_std (the type is a variable
        there), so its instance is picked here, per instance being generated."""
        fnode = self.ck.funcs["std.map.map_len"][2]
        scheme = self.ck.schemes[id(fnode)]
        rec = ("adt", "std.map.Map", (t[1], t[2] if t[0] == "map" else INT))
        m = {}

        def match(p, c):
            p = find(p)
            if isinstance(p, TVar):
                m.setdefault(p, c)
            elif isinstance(p, tuple) and isinstance(c, tuple) and p[0] == c[0]:
                for pc, cc in zip(comps(p), comps(c)):
                    match(pc, cc)
        match(scheme.type[1][0], rec)
        return self.instance(fnode, {q: m.get(q, INT) for q in scheme.qvars})

    def cold_error(self, msg):
        """A label for an out-of-line rt_error(msg)."""
        label = self.new_label("ffierr")
        lines, self.lines = self.lines, []
        self.label(label)
        self.string(msg)
        self.emit("bl _rt_error")
        self.cold += self.lines
        self.lines = lines
        return label

    def extern_call(self, decl, args):
        """A C function (tern/ffi.py): arguments are evaluated into x0..x(n-1) as tern slots, checked
        and converted in place, then moved to their AAPCS64 registers: integers and pointers to
        x0.., doubles to d0.. (numbered independently). The result is converted back into x0."""
        name = decl.name
        kinds = [ffi.TYPES[t][1] for _, t in decl.params]
        self.load_args(args)
        for i, k in enumerate(kinds):
            if k == "i32":
                self.emit(f"sxtw x9, w{i}", f"cmp x9, x{i}", f"b.ne {self.cold_error(ffi.arg_range_msg(name, i, k))}")
            elif k == "u8":
                self.emit(f"cmp x{i}, #255", f"b.hi {self.cold_error(ffi.arg_range_msg(name, i, k))}")
            elif k == "bool":  # false -1 -> 0, true +1 -> 1, unknown is an error
                self.emit(f"cbz x{i}, {self.cold_error(ffi.arg_unknown_msg(name, i))}", f"cmp x{i}, #0", f"cset x{i}, gt")
        nf = 0
        for i, k in enumerate(kinds):  # floats first: an integer moving down may overwrite their slot
            if k in ffi.FLOAT_KINDS:
                self.emit(f"fmov d{nf}, x{i}", *([f"fcvt s{nf}, d{nf}"] if k == "f32" else []))
                nf += 1
        ni = 0
        for i, k in enumerate(kinds):  # x(ni) with ni <= i: later slots are not touched
            if k not in ffi.FLOAT_KINDS:
                if ni != i:
                    self.emit(f"mov x{ni}, x{i}")
                ni += 1
        self.emit(f"bl _{name}")
        rkind = None if decl.ret is None else ffi.TYPES[decl.ret][1]
        if rkind is None:
            self.emit("mov x0, #0")
        elif rkind == "i64":
            self.emit("cmp x0, x28", "ccmn x0, x28, #8, le", f"b.lt {self.cold_error(ffi.ret_range_msg(name))}")
        elif rkind == "i32":
            self.emit("sxtw x0, w0")
        elif rkind == "u8":
            self.emit("and x0, x0, #0xff")
        elif rkind == "bool":
            self.emit("tst x0, #0xff", "cset x0, ne", "lsl x0, x0, #1", "sub x0, x0, #1")
        elif rkind == "f64":
            self.emit("fmov x0, d0")
        elif rkind == "f32":
            self.emit("fcvt d0, s0", "fmov x0, d0")
        elif rkind == "cstr":  # copied into collector memory; NULL is an error
            self.string(name, "x1")
            self.emit("bl _rt_ffi_str")

    # stdlib builtins inlined instead of `bl _rt_<name>`; unit results are 0
    INLINE = {
        "sqrt": ["fmov d0, x0", "fsqrt d0, d0", "fmov x0, d0"],
        "floor": ["fmov d0, x0", "frintm d0, d0", "fmov x0, d0"],
        "ceil": ["fmov d0, x0", "frintp d0, d0", "fmov x0, d0"],
        "round": ["fmov d0, x0", "frintn d0, d0", "fmov x0, d0"],  # ties to even, like Python's round
        **{f: [f"bl _rt_{f}", "mov x0, #0"] for f, (_, ret) in STD_BUILTINS.items() if ret == UNIT},
    }

    def prim_call(self, name, args):
        """prim.<name>(...) (Checker.prim_call, tern/std/__init__.py): inline, or a C function."""
        t = self.type(args[0]) if args else None
        if name in ("byte", "bit_and"):  # straight from the operands' registers
            a, b, rc = self.operands(args[0], args[1])
            if name == "byte":
                self.emit(f"ldrb w0, [{a}, #{rc}]" if b is None and 0 <= rc < 4096 else f"ldrb w0, [{a}, {self.rhs(b, rc)}]")
            else:
                self.emit(f"and x0, {a}, {self.rhs(b, rc)}")
            return
        self.load_args(args)
        if name == "hash":  # in [0, 2^62): splitmix64 of a word, rt_hash_str, or the type's helper
            if t == STR:
                self.emit("bl _rt_hash_str")
            elif isinstance(t, tuple):
                self.emit(f"bl {self.helper('hash', t)}")
            else:
                self.emit(*mov_imm("x9", 0x9e3779b97f4a7c15), "add x0, x0, x9", *mov_imm("x9", 0xbf58476d1ce4e5b9),
                          "eor x0, x0, x0, lsr #30", "mul x0, x0, x9", *mov_imm("x9", 0x94d049bb133111eb),
                          "eor x0, x0, x0, lsr #27", "mul x0, x0, x9", "eor x0, x0, x0, lsr #31")
            self.emit("lsr x0, x0, #2")
        elif name == "key_eq":  # logic: 1 / -1
            if isinstance(t, tuple):
                self.emit(f"bl {self.helper('eq', t)}")
            else:
                if t == STR:
                    self.emit("bl _rt_str_cmp", "mov x1, #0")
                self.emit("cmp x0, x1", "mov x0, #1", "cneg x0, x0, ne")
        else:
            self.emit(*{
                "bit_and": ["and x0, x0, x1"],
                "len": ["ldr x0, [x0]"],  # list_t.len (tern/rt.c)
                "push": [],
                "list_truncate": ["bl _rt_list_truncate", "mov x0, #0"],
                "list_fill": ["bl _rt_list_fill", "mov x0, #0"],
                "reserve": ["bl _rt_list_reserve", "mov x0, #0"],
                "int_zeros": ["bl _rt_list_int_zeros", "mov x0, #0"],
                "str_len": ["bl _rt_str_len"],
                "byte": ["ldrb w0, [x0, x1]"],
                "str_slice": ["bl _rt_prim_str_slice"],
                "str_concat": ["bl _rt_str_concat"],
                "fail": ["bl _rt_error"],
            }[name])
            if name == "push":
                self.list_push()

    def std_call(self, name, args):
        """str / format / shuffle / abs / min / max (see Checker.std_call)."""
        if name == "format":  # template, then a list of the arguments' show() texts
            self.expr(args[0])
            self.push()
            self.emit("bl _rt_list_new")
            self.push()
            for a in args[1:]:
                self.expr(a)
                self.show(self.type(a))
                self.emit("mov x1, x0", "ldr x0, [sp]", "bl _rt_list_push")
            self.emit("ldr x1, [sp], #16", "ldr x0, [sp], #16", "bl _rt_str_format")
            return
        self.load_args(args)
        t = self.type(args[0])
        if name == "str":
            self.show(t)
        elif name == "shuffle":
            self.emit("bl _rt_shuffle", "mov x0, #0")
        elif name == "pop":
            self.emit("bl _rt_list_pop")
        elif t == FLOAT:  # Python's min / max: the second only if strictly smaller / larger
            self.emit(*{"abs": ["fmov d0, x0", "fabs d0, d0", "fmov x0, d0"],
                        "min": ["fmov d0, x0", "fmov d1, x1", "fcmp d1, d0", "csel x0, x1, x0, mi"],
                        "max": ["fmov d0, x0", "fmov d1, x1", "fcmp d1, d0", "csel x0, x1, x0, gt"]}[name])
        else:
            self.emit(*{"abs": ["cmp x0, #0", "cneg x0, x0, lt"],
                        "min": ["cmp x0, x1", "csel x0, x0, x1, lt"],
                        "max": ["cmp x0, x1", "csel x0, x0, x1, gt"]}[name])

    def result_call(self, name, args):
        """try_get / unwrap / expect / panic (see Checker.result_call): the Some / Ok value is the
        field at offset 8 of a tag-0 object; a None / Err (tag 1) fails out of line."""
        self.load_args(args)
        if name == "panic":
            self.emit("bl _rt_error")
            return
        if name == "try_get":
            self.emit("bl _rt_try_get")
            return
        t = self.type(args[0])
        fail = self.new_label("unwrapfail")
        self.emit("ldr x9, [x0]", f"cbnz x9, {fail}", "ldr x0, [x0, #8]")
        lines, self.lines = self.lines, []
        self.label(fail)
        if name == "expect":
            self.emit("mov x0, x1")
        elif t[1] == "Option":
            self.string("unwrap() on None")
        else:  # "unwrap() on " + the Err value as print writes it
            symbol = self.helper("print", t)
            self.emit("mov x1, x0", f"adrp x0, {symbol}@PAGE", f"add x0, x0, {symbol}@PAGEOFF", "bl _rt_show_via",
                      "mov x1, x0")
            self.string("unwrap() on ")
            self.emit("bl _rt_str_cat")
        self.emit("bl _rt_error")
        self.cold += self.lines
        self.lines = lines

    def show(self, t):
        """x0 = the print text of the t value in x0, as a str."""
        if t in (INT, TRIT, LOGIC, FLOAT):
            self.emit(f"bl _rt_show_{t}")
        elif isinstance(t, tuple):  # a record / sum / tuple value: its print helper
            h = self.helper("print", t)
            self.emit("mov x1, x0", f"adrp x0, {h}@PAGE", f"add x0, x0, {h}@PAGEOFF", "bl _rt_show_via")
        elif t != STR:  # rt_print_<t> into a memory stream
            p = self.scalar_printer(t)
            self.emit("mov x1, x0", f"adrp x0, {p}@PAGE", f"add x0, x0, {p}@PAGEOFF", "bl _rt_show_via")

    def std_may_fail(self, node):
        """Could node raise a stdlib error (a call to a stdlib builtin, a str index)?"""
        return any((isinstance(n, P.Call) and isinstance(n.func, P.Name) and n.func.name in (*STD_BUILTINS, *STD_POLY))
                   or (isinstance(n, P.Index) and self.type(n.obj) == STR) for n in walk(node))


    def num_may_fail(self, node):
        """Could node raise a tfloat / rational / decimal error (division by zero, parse, overflow)?"""
        nodes = list(walk(node))
        return (any(isinstance(n, (P.Call, P.Binary)) for n in nodes)
                and any(id(n) in self.ck.types and self.type(n) in NUMS for n in nodes))

    def number_call(self, name, args):
        self.load_args(args)
        t = self.type(args[0])
        if name == "rational" and len(args) == 2:
            self.emit("bl _rt_rational2")
        elif name in ("int", "float"):
            self.emit(*{INT: ["scvtf d0, x0", "fmov x0, d0"], FLOAT: []}.get(t, [f"bl _rt_num_to_{name}"]))
        else:  # constructor: rt_num_from_<arg type>(kind, x)
            src = {INT: "int", FLOAT: "float", STR: "str"}.get(t, "num")
            self.emit("mov x1, x0", f"mov x0, #{NUM_KIND[name]}", f"bl _rt_num_from_{src}")

    def user_call(self, name, args, fname):
        if len(args) > 8:
            raise TernError(f"{name}(): the compiler passes at most 8 arguments", args[8].pos)
        symbol = self.top_symbol(fname)
        self.load_args(args)
        self.emit(f"bl {symbol}")

    def value_call(self, func, args):
        """Call a closure: callee first, then the arguments (as the interpreter evaluates them).
        A generic nested function's instance is called directly, with its closure in x15."""
        gen = self.generic_ref(func)
        if gen:
            self.load(self.resolve(func.name))
            self.check_defined(func, "x0")
        else:
            self.expr(func)
        self.push()
        self.load_args(args)
        self.emit("ldr x15, [sp], #16", *([f"bl {gen[1]}"] if gen else ["ldr x9, [x15]", "blr x9"]))

    def match(self, node):
        self.expr(node.subject)
        end = self.new_label("endmatch")
        arms = [self.new_label("arm") for _ in node.arms]
        for arm, label in zip(node.arms, arms):
            if arm.pattern[0] in ("wild", "unit"):
                self.emit(f"b {label}")
                break
            self.compare("x0", None, arm.pattern[1])
            self.emit(f"b.eq {label}")
        else:
            self.emit("brk #1")  # unreachable: the parser checked exhaustiveness
        for i, (arm, label) in enumerate(zip(node.arms, arms)):
            self.label(label)
            self.block(arm.body) if isinstance(arm.body, P.Block) else self.expr(arm.body)
            if i < len(arms) - 1:
                self.emit(f"b {end}")
        self.label(end)


    # -- element assignment and parallel loops

    def set_index(self, obj, index, value, checked=True):
        """a[i] = v: rt_<kind>_set(a, i, v) checks the index (tern/rt_par.c). For a tvec variable
        rt_tvec_set returns the tvec to store back into it (copy-on-write, see tvec_borrows)."""
        if TTY.is_tensor(self.type(obj)):
            return self.tensor_set(obj, index, value)
        fn = {INTS: "_rt_ints_set", FVEC: "_rt_fvec_set", TVEC: "_rt_tvec_set"}.get(self.type(obj), "_rt_list_set")
        if self.simple(obj) and self.simple(index) and not self.mutates(value):
            self.expr(value)
            self.emit("mov x2, x0")
            for node, reg in ((index, "x1"), (obj, "x0")):
                r = self.operand(node, reg, allow_zr=False)
                if r != reg:
                    self.emit(f"mov {reg}, {r}")
        else:
            self.expr(obj)
            self.push()
            self.expr(index)
            self.push()
            self.expr(value)
            self.emit("mov x2, x0", "ldr x1, [sp], #16", "ldr x0, [sp], #16")
        if fn == "_rt_list_set":
            self.list_access(["str x2, [x9, x1, lsl #3]"], fn, checked=checked)
        elif fn == "_rt_ints_set":
            self.list_access(["str x2, [x9, x1, lsl #3]"], fn, 8, checked)
        else:
            self.emit(f"bl {fn}")
        if self.type(obj) == TVEC:
            self.store(self.resolve(obj.name))

    def list_access(self, fast, slow, items=16, checked=True):
        """l[i] with the list in x0 and i in x1 (and a value in x2): the bounds check and fast path
        inline (list_t {len, cap, items}, tern/rt.c; ints_t {len, v}: items at 8); out of range, the
        runtime's slow (which reports the error) is called out of line. Not checked: i is proven in
        range (tern/ranges.py inbounds_indexes), only the fast path."""
        if not checked:
            self.emit(f"ldr x9, [x0, #{items}]", *fast)
            return
        cold, back = self.new_label("lcold"), self.new_label("lback")
        self.emit("ldr x9, [x0]", "cmp x1, x9", f"b.hs {cold}", f"ldr x9, [x0, #{items}]", *fast)
        self.label(back)
        lines, self.lines = self.lines, []
        self.label(cold)
        self.emit(f"bl {slow}", f"b {back}")
        self.cold += self.lines
        self.lines = lines

    def list_push(self):
        """push(l, v) with l in x0, v in x1: appended inline while there is room, else rt_list_push."""
        cold, back = self.new_label("pcold"), self.new_label("pback")
        self.emit("ldp x9, x10, [x0]", "cmp x9, x10", f"b.hs {cold}", "ldr x10, [x0, #16]",
                  "str x1, [x10, x9, lsl #3]", "add x9, x9, #1", "str x9, [x0]")
        self.label(back)
        lines, self.lines = self.lines, []
        self.label(cold)
        self.emit("bl _rt_list_push", f"b {back}")
        self.cold += self.lines
        self.lines = lines
        self.emit("mov x0, #0")

    def launch(self, args):
        """rt_gpuk_launch(src, name, sig, argv, groups, groups_is_list) (tern/rt_gpu_lang.m; on Linux
        tern/rt_cuda.c, src the PTX): argv holds the tensors and scalar values, in the kernel's parameter order."""
        fn = self.ck.gpu_prog.fns[args[0].name]
        if self.gpu_src is None:
            if GPU_SOURCE is not None:  # (tern/wasm.py: WGSL for WebGPU)
                self.gpu_src = GPU_SOURCE(self.ck.gpu_prog)
            elif target.LINUX:  # PTX for the CUDA driver API (tern/rt_cuda.c, docs/cuda.md)
                from . import gpuk_ptx
                self.gpu_src = gpuk_ptx.source(self.ck.gpu_prog, prefix="tk_")
            else:
                self.gpu_src = gpuk_msl.source(self.ck.gpu_prog, prefix="tk_")
        codes = {"int64": "l", "uint64": "L", "int32": "i", "uint32": "I", "float32": "f"}
        # A buffer the kernel never writes is marked `bc` ("const"): the host runtime can then skip copying it
        # back (tern/rt_cuda.c; gpuk's `written` is transitive through gpu fn calls). rt_gpu_lang.m reads the
        # kind, 'b', and ignores the character after it for buffers, so Metal is unaffected.
        sig = fn.name + ";" + ",".join(str(g) for g in fn.group) + "".join(
            (f";b:{p}" if p in fn.written else f";bc:{p}") if isinstance(t, gpuk.Buf) else f";s{codes[t]}:{p}"
            for p, t in fn.params)
        rest = args[2:]
        for a in rest:
            self.expr(a)
            self.push()
        self.expr(args[1])
        self.push()
        n = len(rest)
        size = (8 * n + 15) // 16 * 16
        if size:
            self.emit(f"sub sp, sp, #{size}")
        for k in range(n):
            self.emit(f"ldr x0, [sp, #{size + 16 * (n - k)}]", f"str x0, [sp, #{8 * k}]")
        gt = find(self.type(args[1]))
        self.string(self.gpu_src, "x0")
        self.string("tk_" + gpuk_msl.ident(fn.name), "x1")
        self.string(sig, "x2")
        self.emit("mov x3, sp", f"ldr x4, [sp, #{size}]", f"mov x5, #{1 if gt != INT else 0}", "bl _rt_gpuk_launch",
                  f"add sp, sp, #{size + 16 * (n + 1)}", "mov x0, #0")

    def par_for(self, s):
        """Snapshot the outside variables the body reads into a context array on the stack, then
        rt_par_for(desc, ctx, body, lo, hi) or rt_gpu_par_for(..., msl). The body is outlined as
        body(ctx, i) (par_body) and run on GCD worker threads (or, for a GPU loop, used to fall
        back to the CPU and to reproduce a GPU iteration's error message)."""
        self.par_launch(s, "_rt_gpu_par_for" if s.target == "gpu" else "_rt_par_for", [])

    def par_reduce(self, s):
        """rt_par_reduce(desc, ctx, body, lo, hi, op) (or rt_gpu_par_reduce(..., op, msl)): body(ctx, i)
        returns the iteration's value, the runtime combines them (tern/rt_par.c). Result in x0."""
        op = REDUCE_OPS[s.op]
        self.par_launch(s, "_rt_gpu_par_reduce" if s.target == "gpu" else "_rt_par_reduce", [f"mov x5, #{op}"])

    def par_launch(self, s, fn, extra):
        info = self.ck.par_infos[id(s)]
        free = [n for n in info.free if self.resolve(n) is not None]
        slots = self.par_check(s, info, free)
        symbol = f"_tern_par{len(self.par_symbols)}"
        self.par_symbols.append(symbol)
        self.par_queue.append((symbol, s, dict(self.subst), free))
        desc = ";".join(f"{kind_}{acc}:{name}" for name, kind_, acc in slots)
        self.expr(s.lo)
        self.push()
        self.expr(s.hi)
        self.push()
        size = (8 * len(free) + 15) // 16 * 16
        if size:
            self.emit(f"sub sp, sp, #{size}")
        for k, name in enumerate(free):
            self.load(self.resolve(name), "x0")
            self.emit(f"str x0, [sp, #{8 * k}]")
        self.string(desc, "x0")
        self.emit("mov x1, sp", f"adrp x2, {symbol}@PAGE", f"add x2, x2, {symbol}@PAGEOFF",
                  f"ldr x3, [sp, #{size + 16}]", f"ldr x4, [sp, #{size}]", *extra)
        if s.target == "gpu":
            src = msl.kernel(s, slots, self.type, self.const, self.msl_callee)
            self.string(src, "x6" if isinstance(s, P.ParReduce) else "x5")
        self.emit(f"bl {fn}")
        self.emit(f"add sp, sp, #{size + 32}")

    def par_body(self, globals_, symbol, s, subst, free):
        """The outlined body: symbol(ctx, i), the snapshot copied into locals first. A reduction's
        body returns the iteration's value."""
        self.subst = subst
        self.scopes = [globals_, {}]

        def prologue():
            ctx = self.resolve("%ctx")
            for k, name in enumerate(free):
                self.load(ctx, "x10")
                self.emit(f"ldr x0, [x10, #{8 * k}]")
                self.store(self.declare(name))
        stmts = [P.Return(s.pos, s.body)] if isinstance(s, P.ParReduce) else [s.body]
        self.function(symbol, ["%ctx", s.var], stmts, f"Lret{symbol}", prologue=prologue)

    def msl_callee(self, name_node):
        """For tern/msl.py: (Func node, a key naming its instance, a function that runs a callback
        with that instance's types in effect) for a call of a top-level function."""
        fnode, m = self.ck.insts[id(name_node)]
        qs, values = self.inst_values(fnode, m)
        subst, key = dict(zip(qs, values)), (id(fnode), values)

        def within(fn):
            saved, self.subst = self.subst, subst
            try:
                return fn()
            finally:
                self.subst = saved
        return fnode, key, within

    def par_check(self, s, info, free):
        """Type rules for a parallel body (the syntactic ones are in tern/parallel.py): every value is
        an int, float, trit or logic, except outside arrays used directly by indexing, element
        assignment, len() or the tvec_* builtins, or passed to a function. The same holds in every
        function the body calls, for the instance it calls. So the body never allocates. On the GPU
        also no floats, and only arrays of int / trit / logic. Returns [(name, kind, access)] per free name."""
        gpu = s.target == "gpu"
        prefix = ("gpu " if gpu else "") + parallel.label(s)

        def fail(msg, pos):
            raise TernError(f"{prefix}: {msg}", pos)
        self.par_check_nodes(list(walk(s.body)), gpu, fail, set())
        slots = []
        for name in free:
            node = info.first_use[name]
            t = self.type(node)
            if t in (INT, FLOAT, TRIT, LOGIC):
                kind_ = "s"
            elif t in (INTS, FVEC, TVEC) or kind(t) == "list":
                kind_ = {INTS: "I", FVEC: "F", TVEC: "T"}.get(t, "L")
            else:
                fail(f"cannot use {name!r} ({show_type(t)}) in the body", node.pos)
            if gpu and (kind_ == "F" or (kind_ == "L" and t[1] not in (INT, TRIT, LOGIC))):
                fail(f"{name!r} is {show_type(t)}; the GPU supports arrays of int, trit and logic "
                     f"(ints, lists, tvec)", node.pos)
            slots.append((name, kind_, "w" if name in info.written else "r"))
        return slots

    def par_check_nodes(self, nodes, gpu, fail, seen, chain=()):
        """Check the types of nodes (a body, or a called function's body under self.subst) and of
        the functions they call."""
        def where(n):
            return f"in {' -> '.join(f'{c}()' for c in chain)} (line {n.pos[0]}): " if chain else ""
        array_uses, calls, fn_names = set(), [], set()
        for n in nodes:
            if isinstance(n, (P.Index, P.SetIndex)):
                array_uses.add(id(n.obj))
            if isinstance(n, P.For) and n.hi is None:
                array_uses.add(id(n.lo))
                t = self.type(n.lo)
                if kind(t) == "list" and t[1] not in (INT, FLOAT, TRIT, LOGIC):
                    fail(f"{where(n)}local {n.var!r} must be an int, float, trit or logic, got {show_type(t[1])}",
                         n.pos)
            if isinstance(n, P.Call):
                name = n.func.name
                fn_names.add(id(n.func))
                if id(n.func) in self.ck.insts and self.ck.insts[id(n.func)][0].name == name:
                    calls.append(n)
                    array_uses.update(id(a) for a in n.args)
                    continue
                if gpu and name not in msl.BUILTINS:
                    fail(f"{where(n)}{name}() is not supported on the GPU", n.pos)
                if name in ARRAY_BUILTINS and n.args:
                    array_uses.add(id(n.args[0]))
                if name in TVEC_PAIR_BUILTINS:
                    array_uses.update(id(a) for a in n.args)
        for n in nodes:
            if isinstance(n, P.SetIndex) and self.type(n.obj) == TVEC:  # copy-on-write may allocate
                fail(f"{where(n)}tvec element assignment is not supported in the body", n.pos)
        for n in nodes:
            if id(n) not in self.ck.types or id(n) in fn_names:
                continue
            t = self.type(n)
            if id(n) in array_uses and (t in (INTS, FVEC, TVEC) or kind(t) == "list"):
                if gpu and t == FVEC:
                    fail(f"{where(n)}float values are not supported on the GPU (Metal has no f64); "
                         "use `parallel for` (CPU, exact f64)", n.pos)
                if gpu and kind(t) == "list" and t[1] not in (INT, TRIT, LOGIC):
                    fail(f"{where(n)}{show_type(t)} values are not supported on the GPU (only arrays of "
                         f"int, trit and logic)", n.pos)
                continue
            if t == UNIT and isinstance(n, (P.Match, P.Block)):
                continue
            if t not in (INT, FLOAT, TRIT, LOGIC):
                fail(f"{where(n)}values of type {show_type(t)} are not allowed in the body (only int, float, trit, "
                     f"logic, and outside arrays read or written by index)", n.pos)
            if gpu and t == FLOAT:
                fail(f"{where(n)}float values are not supported on the GPU (Metal has no f64); "
                     "use `parallel for` (CPU, exact f64)", n.pos)
        for n in calls:
            fnode, key, within = self.msl_callee(n.func)
            if key in seen:
                continue
            seen.add(key)
            within(lambda: self.par_check_nodes(list(walk(fnode.body)), gpu, fail, seen, chain + (fnode.name,)))


REDUCE_OPS = {"sum": 0, "min": 1, "max": 2, "all": 3, "any": 4}  # rt_par_reduce's op codes (tern/rt_par.c)
TVEC_PAIR_BUILTINS = {"tvec_dot", "tvec_hamming", "tvec_agree", "tvec_matches"}  # both arguments are arrays in parallel bodies
ARRAY_BUILTINS = {"len", "tvec_get", "tvec_len", "tvec_count", "tvec_all", "tvec_any", "tvec_sum", "tvec_find",
                  *TVEC_PAIR_BUILTINS}


# Builtins used as function values (`map(xs, len)`, `apply(abs, -3)`): the arity of the wrapper
# function builtin_values() makes for each (a builtin missing here takes a variable number of
# arguments or has several arities, e.g. print, format, rational, join: a compile error).
POLY_ARITY = {"int": 1, "float": 1, "len": 1, "push": 2, "pop": 1, "str": 1, "abs": 1, "min": 2, "max": 2,
              "shuffle": 1, "save_ints": 2, TFLOAT: 1, DECIMAL: 1}
VALUE_PREFIX = "std.builtin_value."  # std.* names can't be spelled by user code


def builtin_arity(name):
    if name in ("join", RATIONAL):  # join(task) / join(parts, sep); rational(n) / rational(a, b)
        return None
    for table in (POLY_ARITY, MAP_ARITY, RESULT_BUILTINS):
        if name in table:
            return table[name]
    if name in Checker.CONC:
        return {"chan": 0, "send": 2, "recv": 1, "try_recv": 1, "recv_timeout": 2, "close": 1}[name]
    if name in Checker.BUILTINS:
        return len(Checker.BUILTINS[name][0])
    return None


def builtin_values(prog):
    """Compiled code calls builtins directly (each lowered by its own rules), so a builtin used as a
    value gets a wrapper: a generic top-level `fn std.builtin_value.len(a0) { return len(a0) }`,
    instantiated per use like any function, so it takes every type the builtin takes. Only names
    the program never binds itself (as a function, variable, parameter or pattern variable) are
    rewritten; the interpreter's builtins are plain function values already."""
    from .interp import TASK_BUILTINS, builtins
    names = {k for k, v in builtins(lambda *_: None).items() if callable(v)} | set(TASK_BUILTINS) | {"print"}
    bound, uses = set(), []
    calls = {id(n.func) for n in D.nodes(prog) if isinstance(n, P.Call)}
    for n in D.nodes(prog):
        if isinstance(n, P.Name) and n.name in names and id(n) not in calls:
            uses.append(n)
        elif isinstance(n, (P.Let, P.Func, P.Assign, P.ExternFn)):
            bound.add(n.name)
            bound.update(getattr(n, "params", ()) if isinstance(n, P.Func) else ())
        elif isinstance(n, P.Extern):
            bound.update(d.name for d in n.fns)
        elif isinstance(n, P.GpuFunc) and n.kernel:  # a kernel (launch's argument) hides a builtin of its name
            bound.add(n.name)
        elif isinstance(n, (P.For, P.ParFor, P.ParReduce)):
            bound.add(n.var)
        elif isinstance(n, P.LetPat):
            bound.update(v.name for v in D.pattern_vars(n.pattern))
        elif isinstance(n, P.Match):
            for arm in n.arms:
                if isinstance(arm.pattern, P.Node):
                    bound.update(v.name for v in D.pattern_vars(arm.pattern))
    wrappers = []
    for n in uses:
        if n.name in bound:
            continue
        arity = builtin_arity(n.name)
        if arity is None:
            raise TernError(f"{n.name} can't be used as a function value in compiled code (it takes a variable "
                            f"number of arguments): wrap it in a fn", n.pos)
        # one wrapper per use, at its position: a type error names the use (`apply(len, 5)`). The
        # call inside is a library position (D.library_pos: 4 items), left out of the runtime
        # position table, so a runtime error names the call of the value, as interpreted.
        pos, ps = n.pos, [f"a{i}" for i in range(arity)]
        lib = (*pos[:2], pos[2] if len(pos) > 2 else None, "builtin value")
        call = P.Call(lib, P.Name(pos, n.name), [P.Name(pos, p) for p in ps])
        n.name = f"{VALUE_PREFIX}{n.name}.{len(wrappers)}"
        wrappers.append(P.Func(pos, n.name, ps, P.Block(pos, [P.Return(pos, call)])))
    if not wrappers:
        return prog
    return P.Block(prog.pos, wrappers + prog.stmts)


def load_program(src, path=None):
    """Parse, link imports, add the prelude and run the static checks of tern/datatypes.py."""
    prog = D.with_prelude(STD.with_std(builtin_values(Linker().link(P.parse(src), path))))
    D.check_program(prog, D.TypeEnv())
    return prog


def compile_source(src, path=None):
    """Assembly for source text; path (the file it came from) locates its imports, which are
    linked into one program (tern/modules.py: module members get `<module>.<name>` symbols)."""
    prog = load_program(src, path)
    checker = Checker()
    checker.program(prog)
    from . import rules
    rules.run_pass(prog, checker)  # TERN_RULES: rewrite int arithmetic with the proved rule database
    gen = CodeGen(checker)
    gen.path = path
    return gen.program(prog)


# Builtins that read a tvec argument without keeping a reference to it.
BORROWING_BUILTINS = {"len", "print", "tvec_get", "tvec_len", "tvec_list", "tvec_int", "tvec_count", "tvec_all",
                      "tvec_any", "tvec_dot", "tvec_hamming", "tvec_agree", "tvec_sum", "tvec_find", "tvec_concat",
                      "tvec_repeat", "tvec_reverse", "tvec_rotl", "tvec_rotr",  # (these five always copy)
                      "tvec_matches", *(f"tvec_{f}" for f in TRIT_OPS)}


def tvec_borrows(prog, checker):
    """Copy-on-write for `v[i] = t` on tvecs (value semantics). rt_tvec_set copies the planes
    unless the tvec is marked unique, and marks the copy it stores into v unique: then v's cell
    holds the only reference to it. Every load of such a variable that may keep a reference
    (`let w = v`, `-v` (shares planes), passing / returning / storing v, ...) clears the mark, so
    the next write copies again. Loads that only read (v[i], v[a..b], & | == != rot, len, print,
    tvec_*) don't. Returns (names that are element-assignment targets: only their loads need
    the clear, ids of the borrowing Name nodes)."""
    targets, borrowed, bound = set(), set(), set()
    nodes = list(walk(prog))
    for n in nodes:
        if isinstance(n, (P.Let, P.PVar)):
            bound.add(n.name)
        elif isinstance(n, P.Func):
            bound.update([n.name, *n.params])
        elif isinstance(n, P.For):
            bound.add(n.var)
    for n in nodes:
        reads = []
        if isinstance(n, P.SetIndex) and isinstance(n.obj, P.Name):
            targets.add(n.obj.name)
            reads = [n.obj]
        elif isinstance(n, (P.Index, P.Slice)):
            reads = [n.obj]
        elif isinstance(n, P.Binary):
            reads = [n.left, n.right]
        elif isinstance(n, P.Unary) and n.op == "rot":
            reads = [n.operand]
        elif (isinstance(n, P.Call) and isinstance(n.func, P.Name) and n.func.name in BORROWING_BUILTINS
              and n.func.name not in checker.funcs and n.func.name not in bound):
            reads = n.args
        borrowed.update(id(r) for r in reads if isinstance(r, P.Name))
    return targets, borrowed


# The gpu kernels' source for a target other than the host's: a function of the checked gpu program (tern/wasm.py sets
# it to tern/gpuk_wgsl.py's WGSL while it compiles for WebAssembly); None: Metal, or PTX on Linux.
GPU_SOURCE = None

RUNTIME_PAR_C = Path(__file__).with_name("rt_par.c")  # element assignment, CPU parallel for (GCD)
RUNTIME_GPU_M = Path(__file__).with_name("rt_gpu_lang.m")  # gpu parallel for (Metal)
RUNTIME_BATCH_M = Path(__file__).with_name("rt_gpu_batch.m")  # GPU batches of the trainer ops (tern/metal/iops.metal)
RUNTIME_NOGPU_C = Path(__file__).with_name("rt_nogpu.c")  # Linux: no Metal; the GPU entry points report it
RUNTIME_CUDA_C = Path(__file__).with_name("rt_cuda.c")  # Linux: gpu kernel launches through the CUDA driver API
RUNTIME_PINHEAP_C = Path(__file__).with_name("rt_pinheap.c")  # Linux: page-locked heap pages (rt_gc.c)
RUNTIMES = [RUNTIME_C, RUNTIME_TVEC_C, RUNTIME_NUMBERS_C, RUNTIME_GC_C, RUNTIME_TRAIN_C, RUNTIME_INT_C,
            RUNTIME_METAL_M, RUNTIME_BATCH_M, RUNTIME_PAR_C, RUNTIME_GPU_M, RUNTIME_FFI_C,
            RUNTIME_CONC_C, RUNTIME_STD_C, RUNTIME_DP_C, RUNTIME_IC_C,
            RUNTIME_INT_PARAMS_C, RUNTIME_INT_STEP_C, RUNTIME_TENSOR_C, RUNTIME_TENSOR_GPU_C]
if target.LINUX:  # (tern/target.py)
    RUNTIMES = [r for r in RUNTIMES if r.suffix != ".m"] + [RUNTIME_NOGPU_C, RUNTIME_CUDA_C, RUNTIME_PINHEAP_C]
    if target.X86:  # register slots, rt_call_closure and the matvec kernel for translated code (tern/x86.py)
        RUNTIMES.append(Path(__file__).with_name("rt_x86.c"))
CFLAGS = ["-O2"]
OBJCFLAGS = ["-fobjc-arc"]  # extra flags for .m runtimes
FRAMEWORKS = target.FRAMEWORKS
# files a runtime pulls in with #embed / #include, hashed into its cache key
RUNTIME_DEPS = {RUNTIME_METAL_M: sorted(Path(__file__).with_name("metal").glob("*.metal")),
                RUNTIME_BATCH_M: sorted(Path(__file__).with_name("metal").glob("iops*.metal")),
                RUNTIME_TENSOR_C: [Path(__file__).with_name("rt_ifast.h")]}
RUNTIME_CACHE = Path(os.environ.get("TERN_RUNTIME_CACHE", Path(tempfile.gettempdir()) / "tern-runtime-cache"))


def local_includes(src, seen=None):
    """The files src pulls in with `#include "..."` / `#embed "..."`, recursively (part of the
    runtime object's cache key, with RUNTIME_DEPS)."""
    seen = set() if seen is None else seen
    for name in re.findall(r'^\s*#\s*(?:include|embed)\s+"([^"]+)"', src.read_text(), re.M):
        dep = src.parent / name
        if dep.is_file() and dep not in seen:
            seen.add(dep)
            local_includes(dep, seen)
    return seen


def runtime_object(src):
    """The runtime compiled to an object file, cached by a hash of its source, flags and clang.

    Every compiled program links the same C runtime; building it once instead of per program
    is most of the per-build time. Safe under parallel builds: objects are written to a
    temporary name and renamed into place."""
    flags = CFLAGS + (OBJCFLAGS if src.suffix == ".m" else [])
    deps = b"".join(d.read_bytes() for d in sorted({*RUNTIME_DEPS.get(src, []), *local_includes(src)}))
    key = hashlib.sha256(src.read_bytes() + deps + " ".join(flags).encode() + _clang_version().encode()).hexdigest()[:16]
    obj = RUNTIME_CACHE / f"{src.stem}-{key}.o"
    if not obj.exists():
        RUNTIME_CACHE.mkdir(parents=True, exist_ok=True)
        tmp = obj.with_name(f"{obj.name}.{os.getpid()}.tmp")
        subprocess.run(target.cc(*flags, "-c", "-o", str(tmp), str(src)), check=True)
        os.replace(tmp, obj)
    return obj


FZK_PREFIX = "// FZK "  # assembly comment lines carrying the fused programs' kernels (tern/fzk.py)


def fzk_object(asm):
    """The object file of the fused-program kernels in asm (tern/fzk.py), cached by a hash of their C, the
    flags and clang; None if there are none."""
    src = "\n".join(line[len(FZK_PREFIX):] for line in asm.splitlines() if line.startswith(FZK_PREFIX))
    if not src:
        return None
    flags = CFLAGS + ["-ffp-contract=off"]
    key = hashlib.sha256(src.encode() + " ".join(flags).encode() + _clang_version().encode()).hexdigest()[:20]
    obj = RUNTIME_CACHE / f"fzk-{key}.o"
    if not obj.exists():
        RUNTIME_CACHE.mkdir(parents=True, exist_ok=True)
        c = obj.with_name(f"{obj.name}.{os.getpid()}.c")
        tmp = obj.with_name(f"{obj.name}.{os.getpid()}.tmp")
        c.write_text(src + "\n")
        try:
            subprocess.run(target.cc(*flags, "-c", "-o", str(tmp), str(c)), check=True)
        finally:
            c.unlink(missing_ok=True)
        os.replace(tmp, obj)
    return obj


@functools.cache
def _clang_version():
    version = subprocess.run(target.cc("--version"), capture_output=True, text=True, check=True).stdout
    return version + " ".join(target.TARGET_FLAGS + target.LINK_FLAGS)


# Linked executables, keyed by everything the link reads (below). TERN_NO_BINARY_CACHE=1 turns it off.
BINARY_CACHE = Path(os.environ.get("TERN_BINARY_CACHE", Path(tempfile.gettempdir()) / "tern-binary-cache"))
BINARY_CACHE_MAX_AGE = 3 * 86400  # seconds since last use
BINARY_CACHE_MAX_BYTES = 2 << 30  # beyond this, least recently used entries go first
BINARY_CACHE_PRUNE_EVERY = 600  # seconds between prunes (any process)


def binary_cache_path(asm, objs, link_flags):
    """Where the executable linked from asm, the runtime objects and link_flags is cached, or None
    if caching is off. The key covers every input of the link: the assembly (so any compiler
    change that alters the output gets a new entry, and one that doesn't reuses the old one), the
    runtime objects (their names carry hashes of the runtime sources, headers, flags and clang),
    the clang version, CFLAGS / FRAMEWORKS, the extern libraries named (and the contents of any
    library given as a file), and the environment variables clang's link reads."""
    if os.environ.get("TERN_NO_BINARY_CACHE", "") not in ("", "0"):
        return None
    h = hashlib.sha256()
    for part in [asm, target.asm_key(), _clang_version(), *(Path(o).name for o in objs), *CFLAGS, *FRAMEWORKS, *link_flags,
                 *(f"{k}={os.environ.get(k, '')}" for k in ("SDKROOT", "MACOSX_DEPLOYMENT_TARGET", "LIBRARY_PATH",
                                                             "DEVELOPER_DIR", "CPATH"))]:
        h.update(part.encode() + b"\0")
    for f in link_flags:
        if os.path.isfile(f):
            h.update(Path(f).read_bytes())
    return BINARY_CACHE / h.hexdigest()[:32]


def _cache_get(entry, out):
    """Copy a cached executable to out (a new file, renamed into place); False on a miss."""
    tmp = Path(f"{out}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    try:
        shutil.copyfile(entry, tmp)
    except OSError:
        return False
    os.chmod(tmp, 0o755)
    os.replace(tmp, out)
    try:
        os.utime(entry)  # recently used: pruned last
    except OSError:
        pass
    return True


def _cache_put(entry, out):
    try:
        BINARY_CACHE.mkdir(parents=True, exist_ok=True)
        tmp = entry.with_name(f"{entry.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
        shutil.copyfile(out, tmp)
        os.replace(tmp, entry)  # atomic: concurrent builds of the same program just race to rename
        _cache_prune()
    except OSError:
        pass


def _cache_prune():
    """Every BINARY_CACHE_PRUNE_EVERY seconds: drop entries unused for BINARY_CACHE_MAX_AGE, then the
    least recently used until the cache is under BINARY_CACHE_MAX_BYTES (and stray temp files)."""
    stamp = BINARY_CACHE / ".pruned"
    now = time.time()
    try:
        if now - stamp.stat().st_mtime < BINARY_CACHE_PRUNE_EVERY:
            return
    except FileNotFoundError:
        pass
    stamp.touch()
    entries = []
    for e in os.scandir(BINARY_CACHE):
        try:
            st = e.stat()
        except OSError:
            continue
        if e.name.startswith("."):
            continue
        if now - st.st_mtime > (3600 if e.name.endswith(".tmp") else BINARY_CACHE_MAX_AGE):
            Path(e.path).unlink(missing_ok=True)
        elif not e.name.endswith(".tmp"):
            entries.append((st.st_mtime, st.st_size, e.path))
    total = sum(size for _, size, _ in entries)
    for _, size, p in sorted(entries):
        if total <= BINARY_CACHE_MAX_BYTES:
            break
        Path(p).unlink(missing_ok=True)
        total -= size


COMPILERS = ("ternc", "python")


def ternc_runs():
    """Whether ternc can build here: it writes arm64 Mach-O executables only."""
    return sys.platform == "darwin" and not target.LINUX and target._HOST == "arm64"


def compiler_choice(debug=False):
    """The compiler build() and main() use: TERN_COMPILER (ternc or python), else ternc where it runs. A debug
    build (-g) is always python's: ternc's linker writes no debug map for dsymutil yet."""
    v = os.environ.get("TERN_COMPILER", "")
    if v not in ("", *COMPILERS):
        raise SystemExit(f"TERN_COMPILER={v}: expected one of {', '.join(COMPILERS)}")
    if debug or v == "python" or (v == "" and not ternc_runs()):
        return "python"
    if not ternc_runs():
        raise SystemExit("TERN_COMPILER=ternc: ternc builds arm64 macOS executables only")
    return "ternc"


_ternc_broken = []  # the error, once building ternc failed in this process (the default then falls back)


def ternc_exe():
    """The shared ternc of this checkout's sources (tern/ternc.py), or None when TERN_COMPILER isn't set and it
    can't be built (a warning, once; python's compiler is used instead)."""
    from . import ternc
    if _ternc_broken:
        return None
    try:
        return ternc.ensure()
    except (OSError, subprocess.CalledProcessError) as e:
        if os.environ.get("TERN_COMPILER") == "ternc":
            raise
        _ternc_broken.append(e)
        print(f"tern.compiler: cannot build ternc ({e}); compiling with compiler.py", file=sys.stderr)
        return None


def ternc_compile(src, out, path=None):
    """build() with ternc: the assembly (as compile_source returns it), and the executable out unless out is None;
    None when it fails (build() then compiles with compiler.py, which raises the error as it always has, or
    finds no error: ternc_disagrees)."""
    from . import ternc
    _ternc_failed.clear()
    exe = ternc_exe()
    if exe is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        text, s = Path(tmp) / "src.tern", Path(tmp) / "prog.s"
        text.write_text(src)
        cmd = [str(exe), *([str(path)] if path is not None else []), "--source", str(text), "--root",
               str(Path(__file__).resolve().parent.parent)]
        cmd += ["-S"] if out is None else ["-o", str(out), "--asm-out", str(s)]
        r = subprocess.run(cmd, capture_output=True, text=True, env=ternc.env())
        if r.returncode != 0:
            _ternc_failed.append(r.stderr)
            return None
        return r.stdout if out is None else s.read_text()


_ternc_failed = []  # ternc's stderr, while build() checks the failure with compiler.py


def ternc_disagrees(path):
    """ternc failed on a program compiler.py compiles: a bug in ternc, reported rather than hidden."""
    return RuntimeError(f"ternc failed on {path or 'a program'} that compiler.py compiles (TERN_COMPILER=python "
                        f"skips ternc):\n{_ternc_failed[-1] if _ternc_failed else ''}")


def build(src, out, path=None, debug=False):
    """Compile and link src into the executable out; the assembly. path names the file src came from (its imports
    are found from there). With ternc (compiler_choice) when it is selected; an error is then raised by this file's
    compiler, as before. debug: also write out.dSYM (dsymutil), the DWARF line table that lets lldb map
    instructions to tern lines (docs/debugging.md), with this file's compiler."""
    if compiler_choice(debug) == "ternc":
        asm = ternc_compile(src, out, path)
        if asm is not None:
            return asm
        if _ternc_failed:  # ternc rejected it: compiler.py raises the same error (with its exact text)
            python_build(src, out, path)
            raise ternc_disagrees(path)
    return python_build(src, out, path, debug)


def python_build(src, out, path=None, debug=False):
    """build() with this file's compiler. The link is skipped when the same executable is in BINARY_CACHE
    (binary_cache_path)."""
    if debug and target.LINUX:
        raise SystemExit("tern.compiler -g: the DWARF line table is written for macOS (dsymutil) only so far")
    asm = compile_source(src, path)
    objs = [str(runtime_object(r)) for r in RUNTIMES]
    kernels = fzk_object(asm)  # the fused programs' native kernels (tern/fzk.py)
    if kernels is not None:
        objs.append(str(kernels))
    prog = load_program(src, path)  # imported modules' extern libraries too
    libs = ffi.link_flags(prog)
    entry = None if debug else binary_cache_path(asm, objs, libs)
    if entry is not None and _cache_get(entry, out):
        return asm
    with tempfile.TemporaryDirectory() as tmp:
        s = Path(tmp) / "prog.s"
        s.write_text(target.target_asm(asm))
        if debug:  # dsymutil reads the debug info from the object file the executable was linked from
            obj = Path(tmp) / "prog.o"
            subprocess.run(target.cc("-c", "-o", str(obj), str(s)), check=True)
            s = obj
        cmd = target.cc(*CFLAGS, "-o", str(out), str(s), *objs, *(a for f in FRAMEWORKS for a in ("-framework", f)),
                        *libs, *target.LINK_FLAGS)  # extern libraries
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            link_error(r, cmd, prog)
        if debug:
            subprocess.run(["dsymutil", str(out)], check=True)
    if entry is not None:
        _cache_put(entry, out)
    return asm


def link_error(r, cmd, prog):
    """A failed link: an undefined symbol that an extern declares is reported like the interpreter
    reports it (normally the checker's dlsym already caught it); anything else is re-raised."""
    undefined = set(re.findall(r'"_(\w+)", referenced from', r.stderr))  # (ld64)
    undefined |= set(re.findall(r"undefined (?:symbol: |reference to [`'])(\w+)", r.stderr))  # (lld, GNU ld)
    for s in prog.stmts:
        for decl in s.fns if isinstance(s, P.Extern) else []:
            if decl.name in undefined:
                raise TernError(f"cannot find C function {decl.name!r}", decl.pos)
    sys.stderr.write(r.stderr)
    raise subprocess.CalledProcessError(r.returncode, cmd, r.stdout, r.stderr)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("-o", "--output", help="executable path (default: file name without .tern)")
    p.add_argument("-S", action="store_true", help="print the assembly instead of building")
    p.add_argument("--run", action="store_true", help="run the executable after building")
    p.add_argument("-g", action="store_true", help="write DWARF line info (file.dSYM) for lldb")
    argv = sys.argv[1:]  # after `--`: the program's arguments for --run (what args() returns)
    prog_args = argv[argv.index("--") + 1:] if "--" in argv else []
    args = p.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    try:
        src = Path(args.file).read_text()
        if args.S:
            asm = ternc_compile(src, None, args.file) if compiler_choice() == "ternc" else None
            if asm is None:
                asm = compile_source(src, args.file)
                if _ternc_failed:
                    raise ternc_disagrees(args.file)
            print(target.target_asm(asm), end="")
            return
        out = Path(args.output or Path(args.file).with_suffix(""))
        build(src, out, args.file, debug=args.g)
    except TernError as e:  # rendered like the interpreter's: file:line:col, source line, caret, hint
        sys.exit(render_error(e, args.file))
    if args.run:
        sys.exit(run_rendered([str(out.resolve()), *prog_args], args.file))


def run_rendered(cmd, path):
    """Run a compiled program; a runtime error is rendered like the interpreter's (`python -m tern`):
    file:line:col, the source line, a caret and a hint. Returns the exit status, or the rendered
    error (for sys.exit, which prints it and exits with status 1)."""
    with tempfile.TemporaryDirectory() as tmp:
        errfile = Path(tmp) / "error"
        code = subprocess.run(cmd, env={**os.environ, "TERN_ERROR_FILE": str(errfile)}).returncode
        if not errfile.exists():
            return code
        file, _, text = errfile.read_text().partition("\n")
    e = TernError(text)
    e.file = file or None
    return render_error(e, path)


def render_error(e, path):
    """A TernError as `python -m tern` shows it; errors in imported modules name their own file."""
    from .diagnostics import explain
    try:
        src = Path(e.file or path).read_text()
    except OSError:
        src = ""
    return explain(e, src, e.file or path)


TTY.C = sys.modules[__name__]  # (tensor_types uses the compiler's types and helpers)

if __name__ == "__main__":
    main()

