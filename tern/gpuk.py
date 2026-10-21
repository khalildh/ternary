"""GPU kernels written in tern: `gpu kernel` / `gpu fn` (docs/LANGUAGE.md §32).

A typed sublanguage for the kernels `gpu parallel for` cannot express: threadgroup (shared) memory,
barriers, simdgroup reductions and shuffles, atomics, Apple's 8 x 8 simdgroup matrices, fixed-width
integers that wrap like C's, and explicit integer <-> float conversions with an exactness rule.

    gpu fn rshr(v: int64, s: int64) -> int64 { ... }               # a device function
    gpu kernel scale(x: buf[int64], y: buf[int64], n: uint32, k: int64) group 256 { ... }
    launch(scale, groups, x, y, n, k)                              # tensors for buffers, ints / floats for scalars

This module is shared by the interpreter, the compiler and the ahead-of-time generator:

- `check(funcs)`: the static rules and types (every expression gets one fixed-width type; no implicit
  conversions; an int literal takes the type of the other operand and must fit it).
- `Sim`: the reference semantics. A kernel runs on the CPU with every thread of the dispatch in
  lockstep (SIMT: each value is a numpy array over the threads, control flow is masks), so a launch
  costs a few numpy operations per statement. What the GPU leaves undefined is an error here: an index
  out of range, a race (a thread reading or writing a location another thread wrote, or writing one
  another thread read, without a barrier between, in threadgroup memory; any two threads touching
  a device location one of them writes), a barrier not reached by the whole threadgroup, a 64-bit
  simdgroup operation or a shuffle over inactive lanes, a simdgroup matrix operation in divergent
  control flow, a float -> int conversion out of range, reading threadgroup memory before any write,
  and a simdgroup matrix accumulator that could leave the exact range (the exactness rule below).
- `Msl`: Metal Shading Language for a set of kernels; the compiled code (tern/rt_gpu_lang.m
  rt_gpuk_launch) and the runtime's own kernels (tern/gpu/*.tern -> tern/metal/*_tern.metal) use it.

Exactness of the matrix units: an 8 x 8 simdgroup matrix holds integers (loads check it); the hardware
multiplies half or float inputs and adds into float accumulators in an unspecified order, which is
exact as long as every partial sum is an integer of magnitude <= 2^24. So mat_mma(a, b, c) requires
sum_k |a[i][k] b[k][j]| + |c[i][j]| <= 2^24 for every element (checked; then every order gives the
exact sum), and the kernel flushes its float accumulators into integers (mat_elem + a conversion)
before that bound can be passed.
"""

from dataclasses import dataclass, field

import numpy as np

from . import parser as P
from .runtime import TernError

# ---------------------------------------------------------------- types

INTS = {"int64": (64, True), "uint64": (64, False), "int32": (32, True), "uint32": (32, False),
        "int16": (16, True), "uint16": (16, False), "int8": (8, True), "uint8": (8, False)}
FLOATS = {"float32": 32, "float16": 16}
ARITH = ("int64", "uint64", "int32", "uint32", "float32")  # types with arithmetic (narrower: storage only)
PARAM_SCALARS = ("int64", "uint64", "int32", "uint32", "float32")  # kernel scalar parameters
ATOMICS = ("atomic_uint32", "atomic_int32")
ELEMS = (*INTS, *FLOATS, *ATOMICS)
MSL_T = {"int64": "long", "uint64": "ulong", "int32": "int", "uint32": "uint", "int16": "short",
         "uint16": "ushort", "int8": "char", "uint8": "uchar", "float32": "float", "float16": "half",
         "logic": "bool", "atomic_uint32": "atomic_uint", "atomic_int32": "atomic_int"}
NP_T = {"int64": np.int64, "uint64": np.uint64, "int32": np.int32, "uint32": np.uint32, "int16": np.int16,
        "uint16": np.uint16, "int8": np.int8, "uint8": np.uint8, "float32": np.float32, "float16": np.float16,
        "logic": np.bool_, "atomic_uint32": np.uint32, "atomic_int32": np.int32}
UNSIGNED = {"int64": "uint64", "int32": "uint32", "int16": "uint16", "int8": "uint8"}
# tensor dtypes a buffer of each element type accepts (same width; the bits are reinterpreted)
TENSOR_FOR = {"int64": ("int64",), "uint64": ("int64",), "int32": ("int32",), "uint32": ("int32",),
              "atomic_uint32": ("int32",), "atomic_int32": ("int32",), "int16": ("int16",), "uint16": ("int16",),
              "float16": ("int16",), "int8": ("int8", "trit"), "uint8": ("int8", "trit"), "float32": ("float32",)}
EXACT = 1 << 24  # the matrix accumulators' exact range


@dataclass(frozen=True)
class Buf:
    """An array: space "device" (a kernel's buffer parameter), "shared" (threadgroup memory), "local"
    (thread-private) or "mats" (simdgroup matrices); elem its element type."""
    space: str
    elem: str


@dataclass(frozen=True)
class Mat:
    """An 8 x 8 simdgroup matrix of float16 or float32 (holding integers: the exactness rule)."""
    elem: str


def show(t):
    if isinstance(t, Buf):
        return {"device": "buf", "shared": "shared", "local": "local", "mats": "mats"}[t.space] + f"[{t.elem}]"
    if isinstance(t, Mat):
        return f"mat[{t.elem}]"
    return t


def is_int(t):
    return t in INTS


def fits(v, t):
    if t in INTS:
        w, signed = INTS[t]
        return (-(1 << (w - 1)) <= v < (1 << (w - 1))) if signed else 0 <= v < (1 << w)
    return True


# builtins: thread positions (uint32), with an optional axis 0 / 1 / 2
IDS = {"global_id": "thread_position_in_grid", "local_id": "thread_position_in_threadgroup",
       "group_id": "threadgroup_position_in_grid", "grid_groups": "threadgroups_per_grid"}
SIMD_RED = ("simd_sum", "simd_max", "simd_min", "simd_or", "simd_and", "simd_xor")
ATOMIC_OPS = ("atomic_add", "atomic_or", "atomic_and", "atomic_min", "atomic_max")
ATOMIC_ALL = (*ATOMIC_OPS, "atomic_store", "atomic_load")
BUILTINS = {*IDS, "local_index", "lane_id", "simd_id", "group_size", *INTS, *FLOATS, "abs", "min", "max",
            "clamp", "select", "floordiv", "floormod", "quot", "rem", "bit_and", "bit_or", "bit_xor", "bit_not", "bit_shl",
            "bit_shr", "clz", "sqrt", "mulhi", "barrier", "simdgroup_barrier", *SIMD_RED, "simd_shuffle_xor", "simd_shuffle",
            "simd_broadcast_first", "simd_is_first", "simd_any", "simd_all", *ATOMIC_ALL, "shared", "local",
            "mats", "mat_zeros", "mat_load", "mat_load_t", "mat_mma", "mat_elem", "mat_store", "mat_row",
            "mat_col", "gpu_fail"}
# gpu_fail(code): a broken precondition. Compiled, it sets bit 31 of word 0 of the launch's status words (and the
# largest code into word 3), bound at this buffer index of every kernel that can reach it; the host raises
# "gpu kernel NAME: gpu_fail(CODE)" when it next waits for the GPU. The simulation raises the same at the launch's end.
FAIL_INDEX = 30
COLLECTIVE = {"barrier", *SIMD_RED, "simd_shuffle_xor", "simd_shuffle", "simd_broadcast_first", "simd_is_first",
              "simd_any", "simd_all", "mat_zeros", "mat_load", "mat_load_t", "mat_mma", "mat_store"}
SIMD = COLLECTIVE - {"barrier"} | {"mat_elem", "mat_row", "mat_col", "lane_id", "simd_id", "simdgroup_barrier"}


def literalish(e):
    """An expression of literals only (its type comes from the context)."""
    match e:
        case P.Literal(value=v):
            return type(v) in (int, float)
        case P.Unary(op="-", operand=o):
            return literalish(o)
        case P.Binary(op=op, left=l, right=r) if op in ("+", "-", "*"):
            return literalish(l) and literalish(r)
    return False


def const_value(e):
    """The value of a literal expression (exact Python arithmetic), or None."""
    match e:
        case P.Literal(value=v) if type(v) in (int, float):
            return v
        case P.Unary(op="-", operand=o):
            v = const_value(o)
            return None if v is None else -v
        case P.Binary(op=op, left=l, right=r) if op in ("+", "-", "*"):
            a, b = const_value(l), const_value(r)
            if a is None or b is None:
                return None
            return a + b if op == "+" else a - b if op == "-" else a * b
    return None


# ---------------------------------------------------------------- the checker


@dataclass
class Fn:
    node: P.GpuFunc
    name: str
    kernel: bool
    params: list  # [(name, type)]
    ret: object  # type or None
    group: tuple = (1, 1, 1)
    calls: set = field(default_factory=set)
    sites: list = field(default_factory=list)  # (callee, [(its device parameter, our argument)])
    written: set = field(default_factory=set)  # buffer parameters written (device: not const)
    simd: bool = False  # uses simdgroup operations (itself or a callee): threadgroups of whole simdgroups
    barrier: bool = False
    fails: bool = False  # can call gpu_fail (itself or a callee): takes the status words (FAIL_INDEX)


@dataclass
class Program:
    fns: dict  # name -> Fn
    ty: dict  # id(expression node) -> type
    vars: dict  # id(Let / For node) -> type of the bound name
    arrays: dict  # id(Let node of shared / local / mats) -> (Buf, size)
    order: list  # function names, callees first


class Checker:
    def __init__(self, funcs):
        self.funcs = {f.name: f for f in funcs}
        self.ty, self.vars, self.arrays = {}, {}, {}
        self.fns = {}

    def fail(self, msg, pos):
        raise TernError(f"{self.where}: {msg}", pos)

    # -- declarations
    def ptype(self, ann, kernel, what):
        bad = (f"{what}: parameter types are int64 uint64 int32 uint32 float32"
               + (", buf[T] (T an integer, float32, float16, atomic_uint32 or atomic_int32)" if kernel else
                  ", logic, buf[T], shared[T], local[T], mat[float16 | float32], mats[float16 | float32]"))
        if not isinstance(ann, P.TyName):
            raise TernError(bad, ann.pos)
        if not ann.args:
            if ann.name in PARAM_SCALARS or (not kernel and ann.name == "logic"):
                return ann.name
            raise TernError(bad, ann.pos)
        if len(ann.args) != 1 or ann.args[0].args:
            raise TernError(bad, ann.pos)
        e = ann.args[0].name
        if ann.name == "buf" and e in ELEMS:
            return Buf("device", e)
        if not kernel and ann.name in ("shared", "local") and (e in (*INTS, *FLOATS) or ann.name == "shared"
                                                                and e in ATOMICS):
            return Buf(ann.name, e)
        if not kernel and ann.name in ("mat", "mats") and e in FLOATS:
            return Mat(e) if ann.name == "mat" else Buf("mats", e)
        raise TernError(bad, ann.pos)

    def declare(self, f):
        what = f"gpu {'kernel' if f.kernel else 'fn'} {f.name}"
        if len(set(f.params)) != len(f.params):
            raise TernError(f"{what}: a parameter name is repeated", f.pos)
        params = [(p, self.ptype(a, f.kernel, what)) for p, a in zip(f.params, f.anns)]
        ret = None
        if f.ret is not None:
            r = f.ret
            if isinstance(r, P.TyName) and not r.args and r.name in (*ARITH, "logic"):
                ret = r.name
            elif isinstance(r, P.TyName) and r.name == "mat" and len(r.args) == 1 and r.args[0].name in FLOATS:
                ret = Mat(r.args[0].name)
            else:
                raise TernError(f"{what}: the result type must be int64 uint64 int32 uint32 float32 logic or "
                                f"mat[float16 | float32]", r.pos)
        group = (1, 1, 1)
        if f.kernel:
            if not 1 <= len(f.group) <= 3 or any(g < 1 for g in f.group):
                raise TernError(f"{what}: group takes 1 to 3 positive sizes (group 256, group [32, 8])", f.pos)
            group = tuple(f.group) + (1,) * (3 - len(f.group))
            if group[0] * group[1] * group[2] > 1024:
                raise TernError(f"{what}: at most 1024 threads per threadgroup", f.pos)
        return Fn(f, f.name, f.kernel, params, ret, group)

    def run(self):
        for name, f in self.funcs.items():
            self.fns[name] = self.declare(f)
        for fn in self.fns.values():
            self.where = f"gpu {'kernel' if fn.kernel else 'fn'} {fn.name}"
            self.fn = fn
            self.loops = 0
            self.scopes = [{p: (t, "param") for p, t in fn.params}]
            self.top = True
            self.block(fn.node.body.stmts, top=True)
            if fn.ret is not None and P.returns_value(fn.node) and not self.ends_returning(fn.node.body.stmts):
                pass  # (falling off the end returns 0 / zeros; documented)
        self.order = self.call_order()
        for name in self.order:  # simd use and writes through device parameters are transitive
            fn = self.fns[name]
            for c in fn.calls:
                fn.simd |= self.fns[c].simd
                fn.barrier |= self.fns[c].barrier
                fn.fails |= self.fns[c].fails
            for c, pairs in fn.sites:  # a device buffer a callee writes is written here too
                fn.written.update(a for p, a in pairs if p in self.fns[c].written)
            if fn.kernel and fn.simd and (fn.group[0] * fn.group[1] * fn.group[2]) % 32:
                raise TernError(f"gpu kernel {name}: simdgroup operations need threadgroups of whole simdgroups "
                                f"(a multiple of 32 threads), got {fn.group[0] * fn.group[1] * fn.group[2]}",
                                fn.node.pos)
            if fn.kernel and fn.fails and bindings(fn) > FAIL_INDEX:
                raise TernError(f"gpu kernel {name}: a kernel that can call gpu_fail has at most {FAIL_INDEX} buffers and "
                                f"runs of scalars (buffer index {FAIL_INDEX} holds its status words), got {bindings(fn)}",
                                fn.node.pos)
        return Program(self.fns, self.ty, self.vars, self.arrays, self.order)

    def ends_returning(self, stmts):
        return bool(stmts) and isinstance(stmts[-1], P.Return)

    def call_order(self):
        """Functions callees first; recursion is an error (a kernel has no call stack)."""
        order, state = [], {}

        def visit(name, chain):
            if state.get(name) == 2:
                return
            if state.get(name) == 1:
                cyc = chain[chain.index(name):] + [name]
                raise TernError(f"gpu fn {name}: {' -> '.join(c + '()' for c in cyc)} is recursive; the GPU "
                                f"cannot run recursive functions", self.fns[name].node.pos)
            state[name] = 1
            for c in sorted(self.fns[name].calls):
                visit(c, chain + [name])
            state[name] = 2
            order.append(name)
        for name in self.fns:
            visit(name, [])
        return order

    # -- scopes
    def lookup(self, name, pos):
        for s in reversed(self.scopes):
            if name in s:
                return s[name]
        if name in self.fns:
            self.fail(f"{name} is a gpu function; call it", pos)
        self.fail(f"undefined name {name!r} (a gpu kernel sees only its parameters, its locals and gpu fns)", pos)

    def bind(self, name, t, kind, pos):
        if name in self.scopes[-1] and kind != "var":
            pass
        self.scopes[-1][name] = (t, kind)

    # -- statements
    def block(self, stmts, top=False):
        self.scopes.append({})
        for s in stmts:
            self.stmt(s, top)
        self.scopes.pop()

    def stmt(self, s, top=False):
        match s:
            case P.Let(name=name, value=value, ann=ann, pos=pos):
                arr = self.array_decl(value, top)
                if arr is not None:
                    if ann is not None:
                        self.fail("an array declaration takes no annotation", ann.pos)
                    self.arrays[id(s)] = arr
                    self.vars[id(s)] = arr[0]
                    self.bind(name, arr[0], "array", pos)
                    return
                want = None
                if ann is not None:
                    if not (isinstance(ann, P.TyName) and not ann.args and ann.name in (*ARITH, "logic")):
                        self.fail("a local's annotation must be int64 uint64 int32 uint32 float32 or logic", ann.pos)
                    want = ann.name
                t = self.expr(value, want)
                if want is not None and t != want:
                    self.fail(f"{name} is annotated {want} but its value is {show(t)}", value.pos)
                if t == "unit":
                    self.fail(f"{name}: the value has no type (a call that returns nothing)", value.pos)
                if isinstance(t, Buf):
                    self.fail(f"{name}: arrays cannot be copied or aliased (use the original name)", value.pos)
                self.vars[id(s)] = t
                self.bind(name, t, "var", pos)
            case P.Assign(name=name, value=value, pos=pos):
                t, kind = self.lookup(name, pos)
                if kind != "var":
                    self.fail(f"cannot assign to {name!r} ({'a parameter: copy it into a let first' if kind == 'param' else 'the loop variable' if kind == 'loop' else 'an array: assign its elements'})", pos)
                v = self.expr(value, t)
                if v != t:
                    self.fail(f"cannot assign a {show(v)} to {name!r} ({show(t)}); convert explicitly", value.pos)
            case P.SetIndex(obj=obj, index=index, value=value, pos=pos):
                if not isinstance(obj, P.Name):
                    self.fail("only a named array can be written (a[i] = v)", pos)
                t, kind = self.lookup(obj.name, obj.pos)
                if not isinstance(t, Buf):
                    self.fail(f"{obj.name!r} is not an array", obj.pos)
                self.index_type(index)
                if t.elem in ATOMICS:
                    self.fail(f"{obj.name!r} is atomic: write it with atomic_add / atomic_or / ... ", pos)
                want = Mat(t.elem) if t.space == "mats" else t.elem
                v = self.expr(value, want)
                if v != want:
                    self.fail(f"cannot store a {show(v)} into {obj.name!r} ({show(t)}); convert explicitly", value.pos)
                if t.space == "device":
                    self.fn.written.add(obj.name)
                self.ty[id(obj)] = t
            case P.If(cond=cond, then=then, orelse=orelse):
                self.cond(cond)
                self.block(then.stmts)
                if orelse is not None:
                    self.block(orelse.stmts if isinstance(orelse, P.Block) else [orelse])
            case P.While(cond=cond, body=body):
                self.cond(cond)
                self.loops += 1
                self.block(body.stmts)
                self.loops -= 1
            case P.For(var=var, lo=lo, hi=hi, body=body, pos=pos):
                if hi is None:
                    self.fail("for over an array is not supported in a gpu kernel; use for i in lo..hi", pos)
                if literalish(lo) and not literalish(hi):
                    t = self.expr(hi)
                    self.expr(lo, t)
                else:
                    t = self.expr(lo)
                    self.expr(hi, t)
                if t not in INTS or self.ty[id(hi)] != t:
                    self.fail(f"for: the bounds must be integers of one type, got {show(t)} and "
                              f"{show(self.ty[id(hi)])}", pos)
                self.vars[id(s)] = t
                self.loops += 1
                self.scopes.append({var: (t, "loop")})
                self.block(body.stmts)
                self.scopes.pop()
                self.loops -= 1
            case P.Break() | P.Continue():
                pass  # inside a loop: parser.check_jumps
            case P.Block():
                self.block(s.stmts)
            case P.Return(value=value, pos=pos):
                if self.fn.kernel:
                    if value is not None:
                        self.fail("a kernel returns no value (return alone ends the thread)", pos)
                elif self.fn.ret is None:
                    if value is not None:
                        self.fail("this gpu fn declares no result type", pos)
                else:
                    if value is None:
                        self.fail(f"return needs a {show(self.fn.ret)} value", pos)
                    v = self.expr(value, self.fn.ret)
                    if v != self.fn.ret:
                        self.fail(f"returns {show(v)}, declared {show(self.fn.ret)}", value.pos)
            case P.Let() | P.LetPat() | P.Func() | P.GpuFunc() | P.ParFor() | P.Extern() | P.TypeDecl():
                self.fail(f"{type(s).__name__} is not supported in a gpu kernel", s.pos)
            case _:
                self.expr(s)

    def cond(self, e):
        t = self.expr(e)
        if t != "logic":
            self.fail(f"a condition must be logic, got {show(t)}", e.pos)

    def array_decl(self, value, top):
        if not (isinstance(value, P.Call) and isinstance(value.func, P.Name)
                and value.func.name in ("shared", "local", "mats")):
            return None
        kind, args, pos = value.func.name, value.args, value.pos
        if len(args) != 2 or not (isinstance(args[0], P.Literal) and isinstance(args[0].value, str)):
            self.fail(f'{kind}(dtype, n): a dtype string literal and a constant size, e.g. {kind}("int64", 256)', pos)
        d = args[0].value
        ok = FLOATS if kind == "mats" else (*INTS, *FLOATS, *ATOMICS) if kind == "shared" else (*INTS, *FLOATS)
        if d not in ok:
            self.fail(f"{kind}: dtype must be one of {', '.join(ok)}, got {d!r}", args[0].pos)
        n = const_value(args[1])
        if type(n) is not int or n < 1:
            self.fail(f"{kind}: the size must be a positive constant (literals, + - *)", args[1].pos)
        if kind == "shared" and not (top and self.fn.kernel):
            self.fail("shared arrays are declared at the top level of a kernel's body (pass them to gpu fns)", pos)
        if not top:
            self.fail(f"{kind} arrays are declared at the top level of a body", pos)
        space = {"shared": "shared", "local": "local", "mats": "mats"}[kind]
        if kind == "mats":
            self.fn.simd = True
        self.ty[id(value)] = Buf(space, d)
        return Buf(space, d), n

    def index_type(self, index):
        t = self.expr(index, "uint32" if literalish(index) else None)
        if t not in INTS:
            self.fail(f"an index must be an integer, got {show(t)}", index.pos)
        return t

    # -- expressions
    def expr(self, e, want=None):
        t = self.expr_(e, want)
        self.ty[id(e)] = t
        return t

    def lit(self, e, want):
        v = const_value(e)
        if type(v) is float:
            if want is None or want == "float32":
                return "float32"
            self.fail(f"a float literal where {show(want)} is expected", e.pos)
        if want is None:
            t = "int64"
        elif want in INTS:
            t = want
        elif want in FLOATS:
            self.fail(f"an int literal where {want} is expected: write {v}.0 (no implicit conversions)", e.pos)
        else:
            self.fail(f"an int literal where {show(want)} is expected", e.pos)
        if not fits(v, t):
            self.fail(f"the literal {v} does not fit {t}", e.pos)
        return t

    def lit_tree(self, e, t):
        """Give every node of a literal expression type t."""
        self.ty[id(e)] = t
        for c in (getattr(e, "operand", None), getattr(e, "left", None), getattr(e, "right", None)):
            if isinstance(c, P.Node):
                self.lit_tree(c, t)

    def expr_(self, e, want):
        if literalish(e):
            t = self.lit(e, want)
            self.lit_tree(e, t)
            return t
        match e:
            case P.Literal(value=v):
                self.fail(f"{type(v).__name__} values are not supported in a gpu kernel", e.pos)
            case P.LogicLit(value=v):
                if v == 0:
                    self.fail("unknown is not a value in a gpu kernel (logic there is true / false)", e.pos)
                return "logic"
            case P.Name(name=name, pos=pos):
                t, kind = self.lookup(name, pos)
                return t
            case P.Unary(op=op, operand=o):
                t = self.expr(o, want)
                if op == "-" and t == "logic":
                    return t
                if op == "-" and t in ARITH:
                    return t
                self.fail(f"unary {op} is not defined for {show(t)} in a gpu kernel"
                          + (" (use bit_not for the bits)" if t in INTS else ""), e.pos)
            case P.Binary(op=op, left=l, right=r):
                return self.binary(e, op, l, r, want)
            case P.Index(obj=obj, index=index):
                if not isinstance(obj, P.Name):
                    self.fail("only a named array can be indexed", e.pos)
                t = self.expr(obj)
                if not isinstance(t, Buf):
                    self.fail(f"{obj.name!r} ({show(t)}) is not an array", e.pos)
                if t.elem in ATOMICS:
                    self.fail(f"{obj.name!r} is atomic: it is only updated with atomic_* (read it after the launch)",
                              e.pos)
                self.index_type(index)
                return Mat(t.elem) if t.space == "mats" else t.elem
            case P.Call(func=P.Name(name=name), args=args):
                return self.call(e, name, args, want)
        self.fail(f"{type(e).__name__} is not supported in a gpu kernel", e.pos)

    def pair(self, l, r, want):
        """Types of two operands that must agree; a literal side takes the other side's type."""
        if literalish(l) and not literalish(r):
            b = self.expr(r, want)
            a = self.expr(l, b if b in (*INTS, *FLOATS) else None)
        elif literalish(r) and not literalish(l):
            a = self.expr(l, want)
            b = self.expr(r, a if a in (*INTS, *FLOATS) else None)
        else:
            a, b = self.expr(l, want), self.expr(r, want)
        return a, b

    def binary(self, e, op, l, r, want):
        if op in ("<", "<=", ">", ">=", "==", "!="):
            a, b = self.pair(l, r, None)
            if a != b:
                self.fail(f"{op}: operand types differ ({show(a)} and {show(b)}); convert explicitly", e.pos)
            if a not in ARITH and not (a == "logic" and op in ("==", "!=")):
                self.fail(f"{op} is not defined for {show(a)}", e.pos)
            return "logic"
        if op in ("&", "|"):
            a, b = self.expr(l), self.expr(r)
            if a == b == "logic":
                return "logic"
            self.fail(f"{op} takes logic operands in a gpu kernel (for the bits of integers use "
                      f"bit_{'and' if op == '&' else 'or'})", e.pos)
        if op in ("+", "-", "*", "/"):
            a, b = self.pair(l, r, want)
            if a != b:
                self.fail(f"{op}: operand types differ ({show(a)} and {show(b)}); convert explicitly "
                          f"(int64(x), uint32(x), float32(x), ...)", e.pos)
            if a not in ARITH:
                self.fail(f"{op} is not defined for {show(a)}"
                          + (" (narrow integers are for storage: convert to int32 / int64 first)" if a in INTS else ""),
                          e.pos)
            if op == "/" and a in INTS:
                self.fail("integer / is not defined in a gpu kernel (tern's / rounds to nearest): use floordiv(a, b) "
                          "(floor) or quot(a, b) (toward zero, as C)", e.pos)
            return a
        if op == "%":
            self.fail("% is not defined in a gpu kernel (tern's % is balanced): use floormod(a, b) (the divisor's "
                      "sign) or rem(a, b) (the dividend's, as C)", e.pos)
        if op in ("<<", ">>"):
            self.fail(f"{op} is a ternary shift in tern: in a gpu kernel use bit_{'shl' if op == '<<' else 'shr'}(x, k)",
                      e.pos)
        self.fail(f"operator {op} is not supported in a gpu kernel", e.pos)

    def nargs(self, name, args, n, pos, usage):
        if len(args) not in (n if isinstance(n, tuple) else (n,)):
            self.fail(f"{name}{usage}: wrong number of arguments ({len(args)})", pos)

    def same(self, name, args, want, pos, allowed):
        """Arguments of one type (literals adapt): their type."""
        ts = [None] * len(args)
        anchor = next((i for i, a in enumerate(args) if not literalish(a)), None)
        t = self.expr(args[anchor], want) if anchor is not None else None
        if anchor is not None:
            ts[anchor] = t
        base = t if t in (*INTS, *FLOATS) else want
        for i, a in enumerate(args):
            if i != anchor:
                ts[i] = self.expr(a, base)
        if len(set(ts)) != 1:
            self.fail(f"{name}: argument types differ ({', '.join(show(x) for x in ts)}); convert explicitly", pos)
        if ts[0] not in allowed:
            self.fail(f"{name} is not defined for {show(ts[0])}", pos)
        return ts[0]

    def axis(self, name, args, pos):
        if not args:
            return 0
        if len(args) != 1 or not isinstance(args[0], P.Literal) or args[0].value not in (0, 1, 2):
            self.fail(f"{name}(axis): the axis is a literal 0, 1 or 2", pos)
        self.ty[id(args[0])] = "uint32"
        return args[0].value

    def call(self, e, name, args, want):
        pos = e.pos
        if any(name in s for s in self.scopes):
            self.fail(f"{name!r} is not a function", pos)
        if name in self.fns:
            f = self.fns[name]
            if f.kernel:
                self.fail(f"{name} is a kernel: launch it from the host with launch({name}, groups, ...)", pos)
            if len(args) != len(f.params):
                self.fail(f"{name}() takes {len(f.params)} arguments, got {len(args)}", pos)
            pairs = []
            for a, (p, t) in zip(args, f.params):
                if isinstance(t, Buf) and t.space == "device" and isinstance(a, P.Name):
                    pairs.append((p, a.name))
                if isinstance(t, (Buf, Mat)):
                    v = self.expr(a)
                    ok = v == t or (isinstance(t, Buf) and isinstance(v, Buf) and v.elem == t.elem
                                    and v.space == t.space)
                    if not ok:
                        self.fail(f"{name}(): parameter {p} is {show(t)}, the argument is {show(v)}", a.pos)
                    if isinstance(t, Buf) and not isinstance(a, P.Name):
                        self.fail(f"{name}(): pass an array by its name", a.pos)
                    if isinstance(t, Buf) and t.elem in ATOMICS:
                        self.fn.written.add(a.name)
                else:
                    v = self.expr(a, t)
                    if v != t:
                        self.fail(f"{name}(): parameter {p} is {show(t)}, the argument is {show(v)}; convert explicitly",
                                  a.pos)
            self.fn.calls.add(name)
            self.fn.sites.append((name, pairs))
            if f.ret is None:
                return "unit"
            return f.ret
        if name not in BUILTINS:
            self.fail(f"{name}() is not available in a gpu kernel", pos)
        if name in SIMD:
            self.fn.simd = True
        if name in IDS:
            self.axis(name, args, pos)
            return "uint32"
        if name == "group_size":
            self.axis(name, args, pos)
            if not self.fn.kernel:
                self.fail("group_size() is only available in a kernel's body", pos)
            return "uint32"
        if name in ("local_index", "lane_id", "simd_id", "mat_row", "mat_col"):
            self.nargs(name, args, 0, pos, "()")
            return "uint32"
        if name in INTS or name in FLOATS:
            self.nargs(name, args, 1, pos, "(x)")
            if literalish(args[0]):
                v = const_value(args[0])
                same = (name in FLOATS) == (type(v) is float) and (name in FLOATS or fits(v, name))
                t = self.expr(args[0], name if same and name in ARITH else None)
            else:
                t = self.expr(args[0])
            if t not in (*INTS, *FLOATS):
                self.fail(f"{name}(x) converts numbers, got {show(t)}", pos)
            return name
        if name == "abs":
            self.nargs(name, args, 1, pos, "(x)")
            return self.same(name, args, want, pos, ARITH)
        if name in ("min", "max"):
            self.nargs(name, args, 2, pos, "(a, b)")
            return self.same(name, args, want, pos, ARITH)
        if name == "clamp":
            self.nargs(name, args, 3, pos, "(x, lo, hi)")
            return self.same(name, args, want, pos, ARITH)
        if name == "select":
            self.nargs(name, args, 3, pos, "(cond, a, b)")
            self.cond(args[0])
            return self.same(name, args[1:], want, pos, (*ARITH, "logic"))
        if name in ("floordiv", "floormod", "quot", "rem", "bit_and", "bit_or", "bit_xor"):
            self.nargs(name, args, 2, pos, "(a, b)")
            return self.same(name, args, want, pos, [t for t in ARITH if t in INTS])
        if name in ("bit_not", "clz"):
            self.nargs(name, args, 1, pos, "(x)")
            return self.same(name, args, want, pos, [t for t in ARITH if t in INTS])
        if name in ("bit_shl", "bit_shr"):
            self.nargs(name, args, 2, pos, "(x, k)")
            t = self.same(name, args[:1], want, pos, [t for t in ARITH if t in INTS])
            k = self.expr(args[1], t if literalish(args[1]) else None)
            if k not in INTS:
                self.fail(f"{name}: the shift must be an integer, got {show(k)}", args[1].pos)
            return t
        if name == "sqrt":
            self.nargs(name, args, 1, pos, "(x)")
            return self.same(name, args, want, pos, ("float32",))
        if name in ("barrier", "simdgroup_barrier"):
            self.nargs(name, args, 0, pos, "()")
            self.fn.barrier = True
            return "unit"
        if name == "gpu_fail":
            self.nargs(name, args, 1, pos, "(code)")
            if self.expr(args[0], "uint32") != "uint32":
                self.fail("gpu_fail(code): the code is a uint32", args[0].pos)
            self.fn.fails = True
            return "unit"
        if name == "mulhi":
            self.nargs(name, args, 2, pos, "(a, b)")
            return self.same(name, args, want, pos, ("int32", "uint32"))
        if name in SIMD_RED:
            self.nargs(name, args, 1, pos, "(v)")
            ok = [t for t in ARITH if t in INTS] + (["logic"] if name in ("simd_or", "simd_and") else [])
            return self.same(name, args, want, pos, ok)
        if name in ("simd_shuffle_xor", "simd_shuffle"):
            self.nargs(name, args, 2, pos, "(v, lane)")
            t = self.same(name, args[:1], want, pos, (*ARITH, "logic"))
            k = self.expr(args[1], "uint32")
            if k != "uint32":
                self.fail(f"{name}: the lane (mask) is a uint32, got {show(k)}", args[1].pos)
            return t
        if name == "simd_broadcast_first":
            self.nargs(name, args, 1, pos, "(v)")
            return self.same(name, args, want, pos, (*ARITH, "logic"))
        if name == "simd_is_first":
            self.nargs(name, args, 0, pos, "()")
            return "logic"
        if name in ("simd_any", "simd_all"):
            self.nargs(name, args, 1, pos, "(c)")
            self.cond(args[0])
            return "logic"
        if name in ATOMIC_ALL:
            self.nargs(name, args, 2 if name == "atomic_load" else 3, pos,
                       "(array, i)" if name == "atomic_load" else "(array, i, v)")
            b = self.expr(args[0])
            if not (isinstance(b, Buf) and b.elem in ATOMICS and isinstance(args[0], P.Name)):
                self.fail(f"{name}: the first argument must be an atomic array (buf[atomic_uint32], "
                          f"shared(\"atomic_uint32\", n), ...)", args[0].pos)
            self.index_type(args[1])
            et = "uint32" if b.elem == "atomic_uint32" else "int32"
            if name == "atomic_load":
                return et
            v = self.expr(args[2], et)
            if v != et:
                self.fail(f"{name}: the value must be {et}, got {show(v)}", args[2].pos)
            self.fn.written.add(args[0].name)
            return "unit"
        if name in ("shared", "local", "mats"):
            self.fail(f"{name}(...) declares an array: let name = {name}(dtype, n) at the top level of a body", pos)
        if name == "mat_zeros":
            self.nargs(name, args, 0, pos, "()")
            return Mat("float32")
        if name in ("mat_load", "mat_load_t"):
            self.nargs(name, args, 3, pos, "(array, offset, stride)")
            b = self.expr(args[0])
            if not (isinstance(b, Buf) and b.space in ("device", "shared") and b.elem in FLOATS
                    and isinstance(args[0], P.Name)):
                self.fail(f"{name}: the array must be a buf / shared array of float16 or float32", args[0].pos)
            for a in args[1:]:
                if self.expr(a, "uint32") != "uint32":
                    self.fail(f"{name}: offset and stride are uint32", a.pos)
            return Mat(b.elem)
        if name == "mat_mma":
            self.nargs(name, args, 3, pos, "(a, b, c)")
            ta, tb, tc = (self.expr(a) for a in args)
            if not (isinstance(ta, Mat) and ta == tb and tc == Mat("float32")):
                self.fail(f"mat_mma(a, b, c): a and b matrices of one type, c a mat[float32], got {show(ta)}, "
                          f"{show(tb)}, {show(tc)}", pos)
            return Mat("float32")
        if name == "mat_elem":
            self.nargs(name, args, 2, pos, "(m, e)")
            t = self.expr(args[0])
            if not isinstance(t, Mat):
                self.fail(f"mat_elem: the first argument is a matrix, got {show(t)}", args[0].pos)
            if not (isinstance(args[1], P.Literal) and args[1].value in (0, 1)):
                self.fail("mat_elem(m, e): e is a literal 0 or 1 (the lane's two elements)", args[1].pos)
            self.ty[id(args[1])] = "uint32"
            return t.elem
        if name == "mat_store":
            self.nargs(name, args, 4, pos, "(m, array, offset, stride)")
            t = self.expr(args[0])
            b = self.expr(args[1])
            if not (isinstance(t, Mat) and isinstance(b, Buf) and b.space in ("device", "shared") and b.elem == t.elem
                    and isinstance(args[1], P.Name)):
                self.fail(f"mat_store: a matrix into a buf / shared array of its element type, got {show(t)}, "
                          f"{show(b)}", pos)
            for a in args[2:]:
                if self.expr(a, "uint32") != "uint32":
                    self.fail("mat_store: offset and stride are uint32", a.pos)
            if b.space == "device":
                self.fn.written.add(args[1].name)
            return "unit"
        self.fail(f"{name}() is not available in a gpu kernel", pos)  # pragma: no cover


def bindings(fn):
    """A kernel's buffer indices: one per buffer parameter, one per run of consecutive scalars."""
    n, run = 0, False
    for _, t in fn.params:
        if isinstance(t, Buf):
            n, run = n + 1, False
        elif not run:
            n, run = n + 1, True
    return n


def check(funcs):
    """Check gpu kernels / fns (P.GpuFunc nodes, one program's). Returns a Program. Raises TernError."""
    return Checker(funcs).run()


def program_funcs(prog):
    return [s for s in prog.stmts if isinstance(s, P.GpuFunc)]
