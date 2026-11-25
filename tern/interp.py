"""Tree-walking interpreter."""

import numpy as np

import math
import sys
import time

from . import datatypes as D
from . import ffi
from . import intops
from . import intops_step
from . import tgpu
from . import maps
from . import intops_params
from . import numbers
from . import gpuk_sim
from . import parallel
from . import parser as P
from . import tasks
from . import stdlib
from . import tensors
from . import tensor as TT
from . import trainops
from . import dp
from . import ic_native
from . import tvec
from .modules import Linker
from . import std as STD
from .runtime import (INT_MAX, UNKNOWN, TRUE, Logic, Trit, TernError, bdivmod, logic, rotate, show,
                      to_ternary, trit, tritwise, truth, wrap)


class GpuRef:
    """A `gpu kernel` / `gpu fn` as a host value: a kernel is launched with launch(k, groups, ...)
    (tern/gpuk_sim.py runs it); a gpu fn is only callable from gpu code."""

    def __init__(self, compiled, name, kernel):
        self.compiled, self.name, self.kernel = compiled, name, kernel

    def __repr__(self):
        return f"<gpu {'kernel' if self.kernel else 'fn'} {self.name}>"


def launch(k, groups, *args):
    if not isinstance(k, GpuRef) or not k.kernel:
        raise TernError(f"launch: the first argument must be a gpu kernel, got {type_name(k)}")
    if type(groups) is int:
        groups = [groups]
    if not isinstance(groups, list):
        raise TernError(f"launch {k.name}: groups is an int or a list of 1 to 3 ints >= 0 (threadgroups per axis), "
                        f"got {type_name(groups)}")
    k.compiled.launch(k.name, groups, list(args))
    return None


class Function:
    def __init__(self, node, env):
        self.node, self.env = node, env

    def __repr__(self):
        return f"<fn {self.node.name}>"


class _Return(Exception):
    def __init__(self, value):
        self.value = value


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class Env:
    def __init__(self, parent=None):
        self.vars, self.parent = {}, parent

    def lookup(self, name, pos):
        env = self
        while env is not None:
            if name in env.vars:
                return env
            env = env.parent
        raise TernError(f"undefined name {name!r}", pos)


TYPE_NAMES = {Trit: "trit", Logic: "logic", int: "int", float: "float", str: "str", list: "list", Function: "fn",
              tensors.TritMatrix: "trits", tensors.IntVector: "ints", tensors.FloatVector: "floats",
              tensors.FloatMatrix: "float matrix", tensors.Record: "record", tvec.TVec: "tvec",
              intops.Int8Matrix: "int8 matrix", ffi.Ptr: "ptr",
              tasks.Channel: "chan", tasks.Task: "task", tasks.Recv: "recv result",
              **{t: t.NAME for t in numbers.TYPES}}


def ann_type_name(v):
    """type_name(v), with a tuple's item types: what an annotation mismatch reports."""
    if isinstance(v, tuple):
        return f"({', '.join(ann_type_name(x) for x in v)})"
    return type_name(v)


ANN_NAMES = {"fmatrix": "float matrix"}  # annotation name -> type_name() where they differ


def type_name(v):
    if v is None:
        return "unit"
    if isinstance(v, (D.Variant, D.RecordVal)):
        return v.tname
    if isinstance(v, D.Constructor):
        return "fn"
    if isinstance(v, maps.TMap):
        return "set" if v.is_set else "map"
    if isinstance(v, TT.Tensor):
        return TT.type_name(v)
    return TYPE_NAMES.get(type(v), type(v).__name__)


def to_int(x):
    """int(trit) is -1/0/+1; int(float) rounds to nearest (ties to even) and wraps."""
    if isinstance(x, Trit):
        return x.v
    if type(x) is float:
        if x != x or x in (math.inf, -math.inf):
            raise TernError("cannot convert a non-finite float to int")
        return wrap(round(x))
    raise TernError(f"int() got {type_name(x)}")


def to_logic(t):
    """logic(t): '+' -> true, '0' -> unknown, '-' -> false."""
    if not isinstance(t, Trit):
        raise TernError(f"logic() needs a trit, got {type_name(t)}")
    return logic(t.v)


def to_trit(b):
    """trit(l): true -> '+', unknown -> '0', false -> '-'."""
    if not isinstance(b, Logic):
        raise TernError(f"trit() needs a logic value, got {type_name(b)}")
    return trit(b.v)


def to_float(x):
    if type(x) not in (int, float):
        raise TernError(f"float() got {type_name(x)}")
    return float(x)


def length(x):
    if isinstance(x, str):
        return stdlib.str_len(x)  # UTF-8 bytes
    if isinstance(x, list):
        return len(x)
    if isinstance(x, tensors.IntVector):
        return len(x.values)
    if isinstance(x, tensors.FloatVector):
        return len(x.data)
    if isinstance(x, tvec.TVec):
        return x.len
    if isinstance(x, maps.TMap):
        return len(x)
    raise TernError(f"len() got {type_name(x)}")


def push(lst, v):
    if not isinstance(lst, list):
        raise TernError(f"push() needs a list, got {type_name(lst)}")
    lst.append(v)


def ints_zeros(n):
    if type(n) is not int or n < 0:
        raise TernError(f"ints_zeros() needs a non-negative int, got {show(n) if type(n) is int else type_name(n)}")
    return tensors.IntVector([0] * n)


def floats_zeros(n):
    if type(n) is not int or n < 0:
        raise TernError(f"floats_zeros() needs a non-negative int, got {show(n) if type(n) is int else type_name(n)}")
    return tensors.FloatVector(np.zeros(n))


def bit_builtins(need):
    """bit_and / bit_or / bit_xor / bit_shl / bit_shr: the 64-bit two's complement operation on the
    ints (every tern int fits in 64 bits), the result reduced into the 40-trit range like +."""
    M64 = (1 << 64) - 1

    def s64(v):
        v &= M64
        return v - (1 << 64) if v >> 63 else v

    def shift(name, k):
        need(name, k, int)
        if not 0 <= k <= 63:
            raise TernError(f"{name}: shift {k} out of range 0..63")
        return k

    return {
        "bit_and": lambda a, b: wrap(need("bit_and", a, int) & need("bit_and", b, int)),
        "bit_or": lambda a, b: wrap(need("bit_or", a, int) | need("bit_or", b, int)),
        "bit_xor": lambda a, b: wrap(need("bit_xor", a, int) ^ need("bit_xor", b, int)),
        "bit_shl": lambda a, k: wrap(s64(need("bit_shl", a, int) << shift("bit_shl", k))),
        "bit_shr": lambda a, k: need("bit_shr", a, int) >> shift("bit_shr", k),
    }


def builtins(out, argv=(), std=None):
    """std(module, fn): a callable running a std tern function (tern/std); None outside an interpreter."""
    if std is None:
        def std(module, fn):
            raise TernError("the tern standard library needs an interpreter")

    def need(name, v, *types):
        if not isinstance(v, types) or isinstance(v, bool):
            raise TernError(f"{name}() got {type_name(v)}")
        return v

    b = {
        "print": lambda *args: out(" ".join(show(a) for a in args)),
        "tern": lambda x: to_ternary(need("tern", x, int)),
        "sign": lambda x: trit((need("sign", x, int) > 0) - (x < 0)),
        "int": lambda x: numbers.to_int(x) if isinstance(x, numbers.Number) else to_int(x),
        "float": lambda x: numbers.to_float(x) if isinstance(x, numbers.Number) else to_float(x),
        "logic": to_logic,
        "trit": to_trit,
        "tfloat": numbers.tfloat,
        "rational": numbers.rational,
        "decimal": numbers.decimal,
        **numbers.BUILTINS,  # trit_at / with_trit / trit_weight / trit_len, tfloat_parts / tfloat_from_parts
        "len": length,
        "push": push,
        "launch": launch,
        "ints_zeros": ints_zeros,
        "floats_zeros": floats_zeros,
        "abs": lambda x: abs(need("abs", x, int)),
        **bit_builtins(need),
        "min": lambda a, b: min(need("min", a, int), need("min", b, int)),
        "max": lambda a, b: max(need("max", a, int), need("max", b, int)),
        "INT_MAX": INT_MAX,
        "load_trits": lambda path: tensors.load_trits(need("load_trits", path, str)),
        "save_trits": lambda path, w, *scale: tensors.storage.save_trits(need("save_trits", path, str), w, *scale),
        "load_ints": lambda path: tensors.load_ints(need("load_ints", path, str)),
        "save_ints": lambda path, v: tensors.save_ints(need("save_ints", path, str), v),
        "matvec": tensors.matvec,
        # the device variants compute the same integers (see tern/rt_metal.m)
        **{f"matmul{s}": tensors.matmul for s in ("", "_cpu", "_gpu")},
        **{f"matmul_t{s}": tensors.matmul_t for s in ("", "_cpu", "_gpu")},
        "clock_ns": time.perf_counter_ns,
        "load_model": lambda path: tensors.load_model(need("load_model", path, str)),
        "save_floats": lambda path, vs: tensors.save_floats(need("save_floats", path, str), vs),
        **{f.__name__: f for f in (tensors.row, tensors.fmatvec, tensors.rmsnorm, tensors.quantize,
                                   tensors.rescale, tensors.rope, tensors.attend, tensors.silu,
                                   tensors.argmax)},
        **tvec.BUILTINS,
        **trainops.BUILTINS,
        **dp.BUILTINS,  # data-parallel BitLinear step (tern/rt_dp.c)
        **ic_native.BUILTINS,  # the Interaction Calculus reducer (tern/rt_ic.c; tern/std/ic.tern reduce_native)
        **intops.BUILTINS,  # integer-only forward pass (tern/intref.py)
        **intops_step.BUILTINS,  # float-free trainer: data, placeholder param updates, save (tern/intref_signsgd.py)
        **tgpu.BUILTINS,  # the fused GPU primitives on tensors (tern/tgpu.py; tern/rt_tensor_gpu.c)
        **maps.builtins(std),  # maps and sets (tern/maps.py around tern/std/map.tern)
        **intops_params.BUILTINS,  # integer update of non-ternary params (tern/intref_params.py)
        **ffi.BUILTINS,  # ptr_null / ptr_is_null / ptr_str (tern/ffi.py)
        **stdlib.builtins(argv, std),  # args, strings, files, math, random, time (tern/stdlib.py)
        **TT.BUILTINS,  # tensors (tern/tensor.py)
    }
    return _tensor_overloads(b)


def _tensor_overloads(b):
    """len / abs / sign / min / max also take tensors (elementwise; len is the first dimension); floordiv takes
    two ints too."""
    def over(name, f):
        def g(*args):
            if any(isinstance(a, TT.Tensor) for a in args):
                try:
                    return f(*args)
                except TernError:
                    raise
            return old(*args)
        old = b[name]
        b[name] = g
    over("len", TT.length)
    over("abs", TT.t_abs)
    over("sign", TT.t_sign)
    over("min", lambda x, y: TT.t_minmax("min", x, y))
    over("max", lambda x, y: TT.t_minmax("max", x, y))

    def floordiv(x, y):  # on two ints: the floor of x / y (Python's //); on tensors: tern/tensor.py
        if isinstance(x, TT.Tensor) or isinstance(y, TT.Tensor):
            return tensor_floordiv(x, y)
        if not (type(x) is int and type(y) is int):
            raise TernError(f"floordiv() needs two ints or an integer tensor, got {type_name(x)} and {type_name(y)}")
        if y == 0:
            raise TernError("division by zero")
        return x // y  # |x // y| <= |x| (y != 0, rounding toward -inf adds at most 1 when |y| >= 2): no wrap
    tensor_floordiv = b["floordiv"]
    b["floordiv"] = floordiv
    return b


ARRAYS = (list, tensors.IntVector, tensors.FloatVector, tvec.TVec)
SCALARS = (int, float, Trit, Logic)
ORDER_OPS = ("<", "<=", ">", ">=")  # also lifted to Option (Interpreter.option_order)


# Task/channel builtins: bound per interpreter (they need its scheduler), not in builtins().
TASK_BUILTINS = ("chan", "send", "recv", "try_recv", "recv_timeout", "close", "join")

# Python frames while running a program: deep enough for tens of thousands of nested tern calls
# (each takes a few frames; compiled code, 8 MB of stack, manages ~85000 for a small function).
# Python 3.11+ runs Python-to-Python calls without growing the C stack, so this is safe.
RECURSION_LIMIT = 400_000
STACK_OVERFLOW = "stack overflow (recursion too deep)"
_prelude_prog = []  # the prelude parsed and statically checked, once per process (see Interpreter.run)


class Interpreter:
    """seed: None runs tasks in a fixed FIFO order; an int picks a reproducible random schedule
    (see tern/tasks.py). argv: what args() returns."""

    def __init__(self, out=print, seed=None, argv=()):
        self.globals = Env()
        self.globals.vars.update(builtins(out, argv, self.std_fn))  # argv: what args() returns
        self.rng = self.globals.vars["rand_seed"].__self__  # stdlib.Rng: per-task generators (tern/tasks.py)
        self.globals.vars.update(STD.interp_prims())  # prim.* for the std modules (tern/std)
        self.std_loaded = set()
        string_join = self.globals.vars["join"]
        self.builtin_values = {id(v) for v in self.globals.vars.values()}
        self.par_info = {}  # id(ParFor) -> parallel.ParInfo
        self.returns_value = {}  # id(Func) -> has `return expr` (falling off its end is an error)
        self.in_parallel = 0
        self.gpu_prefix = None  # "gpu parallel for" etc. while running a gpu loop's body
        self.linker = Linker()  # imported modules (tern/modules.py), each loaded once
        self.seed, self.sched = seed, None
        self.globals.vars.update({
            name: (lambda name: lambda *a: getattr(self.scheduler(), name)(*a))(name)
            for name in TASK_BUILTINS})
        task_join = self.globals.vars["join"]
        # join(task) joins a task; join(parts, sep) is the standard library's string join
        self.globals.vars["join"] = lambda *a: string_join(*a) if len(a) == 2 else task_join(*a)
        self.types = D.TypeEnv()  # user-defined types, kept across run() calls (REPL)
        self.run(D.PRELUDE, file=D.PRELUDE_FILE)
        # the prelude's merge sort, transcribed (merge_sort below): same comparisons, same order
        self.prelude_cmp = (self.globals.vars["_cmp3"], self.globals.vars["_cmp_key"])
        self.globals.vars["_msort"] = self.merge_sort
        self.globals.vars["_sift_up"] = self.sift_up  # and the heap's sifts
        self.globals.vars["_sift_down"] = self.sift_down

    STD_FAST = True  # False: run the std modules' tern code only (tests/test_std.py)

    def std_fn(self, module, fn):
        """A Python callable running the std tern function std.<module>.<fn> (tern/std), loading
        the module the first time. Errors inside it are reported at the builtin's call site."""
        if module not in self.std_loaded:
            stmts = STD.parsed(module)
            D.check_program(P.Block((0, 0), stmts), self.types)
            self.globals.vars.update(D.constructor_values([s for s in stmts if isinstance(s, P.TypeDecl)]))
            for s in stmts:
                self.exec(s, self.globals)
            if self.STD_FAST:  # hot helpers transcribed to Python (tern/std/__init__.py, interp_fast)
                self.globals.vars.update({name: f for name, f in STD.interp_fast().items()
                                          if name.startswith(f"std.{module}.")})
            self.std_loaded.add(module)
        f = self.globals.vars[f"std.{module}.{fn}"]

        def run(*args):
            try:
                return self.call(f, list(args), None)
            except TernError as e:
                raise TernError(e.msg) from None
        return run

    def scheduler(self):
        if self.sched is None:
            self.sched = tasks.Scheduler(self, self.seed)
        return self.sched

    def run(self, src, path=None, file=None):
        """Run source text; path (the file it came from) locates its imports; file: the name its
        positions carry (none for the main file)."""
        result = None
        try:
            # Every Interpreter runs the same prelude first, into a fresh type env: parsing and
            # checking it again gives the same AST and the same verdict, and was most of the cost
            # of constructing an Interpreter. So that is done once per process; later runs of it
            # only register its types.
            prelude = src is D.PRELUDE and file == D.PRELUDE_FILE
            if prelude and _prelude_prog:
                prog = _prelude_prog[0]
                self.types.declare_all([s for s in prog.stmts if isinstance(s, P.TypeDecl)])
            else:
                prog = self.linker.link(P.parse(src, file), path)
                D.check_program(prog, self.types)  # declarations, patterns, exhaustiveness: before running
            self.globals.vars.update(D.constructor_values([s for s in prog.stmts if isinstance(s, P.TypeDecl)]))
            stmts = prog.stmts
            gfuncs = [s for s in stmts if isinstance(s, P.GpuFunc)]
            if gfuncs:  # gpu kernels are checked (types, rules) and bound before the program runs, as compiled
                self.gpu = gpuk_sim.Compiled(gfuncs)
                for g in gfuncs:  # (gpu fns are only visible to gpu code: they don't shadow host names)
                    if g.kernel:
                        self.globals.vars[g.name] = GpuRef(self.gpu, g.name, True)
            if not (prelude and _prelude_prog):
                parallel.gpu_static_check(prog)  # floats / builtins a `gpu` loop can't run: before running, as compiled
                if prelude:
                    _prelude_prog.append(prog)
            for stmt in stmts:  # extern declarations are bound before the program runs, as compiled
                if isinstance(stmt, P.Extern):
                    for decl in stmt.fns:
                        self.globals.vars[decl.name] = ffi.bind(decl, stmt.lib, stmt.framework)
            limit = sys.getrecursionlimit()
            sys.setrecursionlimit(max(limit, RECURSION_LIMIT))
            try:
                for stmt in stmts:
                    result = self.exec(stmt, self.globals)
            except RecursionError:  # as compiled (tern/rt.c): no position, the stack is gone
                raise TernError(STACK_OVERFLOW) from None
            finally:
                sys.setrecursionlimit(limit)
        finally:
            if self.sched is not None:
                self.sched.shutdown()
                self.sched = None
        return result

    def run_file(self, path):
        return self.run(open(path).read(), path)

    # -- statements
    def exec(self, node, env):
        match node:
            case P.Let(name=name, value=value, pos=pos):
                v = self.eval(value, env)
                if node.ann is not None and not self.fits(node.ann, v):
                    raise TernError(f"{D.short(name)} is annotated {P.show_ty(node.ann)} but its value is "
                                    f"{ann_type_name(v)}", node.ann.pos)
                if self.in_parallel and not isinstance(v, SCALARS):
                    raise TernError(f"parallel for: local {name!r} must be an int, float, trit or logic, "
                                    f"got {type_name(v)}", pos)
                if self.gpu_prefix and type(v) is float:  # a float the loop-start check couldn't see
                    raise TernError(f"{self.gpu_prefix}: {parallel.GPU_FLOAT}", value.pos)
                env.vars[name] = v
            case P.SetIndex(obj=obj, index=index, value=value, pos=pos):
                target, i, v = self.eval(obj, env), self.eval(index, env), self.eval(value, env)
                if self.gpu_prefix and type(v) is float:
                    raise TernError(f"{self.gpu_prefix}: {parallel.GPU_FLOAT}", value.pos)
                if isinstance(target, tvec.TVec):  # value semantics: rebind the variable to a new tvec
                    self.set_tvec(obj, target, i, v, env, pos)
                else:
                    self.set_index(target, i, v, pos)
            case P.ParFor():
                self.par_for(node, env)
            case P.Assign(name=name, value=value, pos=pos):
                env.lookup(name, pos).vars[name] = self.eval(value, env)
            case P.Func(name=name):
                env.vars[name] = Function(node, env)
            case P.GpuFunc():
                pass  # (kernels are bound before the program runs)
            case P.Extern(pos=pos):
                if env is not self.globals:
                    raise TernError("extern declarations must be at the top level", pos)
            case P.Return(value=value):
                raise _Return(None if value is None else self.eval(value, env))
            case P.If(cond=cond, then=then, orelse=orelse):
                if self.condition(cond, env):
                    return self.block(then, env)
                if orelse is not None:
                    return self.exec(orelse, env)
            case P.While(cond=cond, body=body):
                while self.condition(cond, env):
                    try:
                        self.block(body, env)
                    except _Continue:
                        pass
                    except _Break:
                        break
                    if self.sched is not None:
                        self.sched.maybe_yield()
            case P.For():
                self.for_loop(node, env)
            case P.Break():
                raise _Break()
            case P.Continue():
                raise _Continue()
            case P.Block():
                return self.block(node, env)
            case P.TypeDecl():
                pass  # registered before the program runs
            case P.LetPat(pattern=pattern, value=value, pos=pos):
                v, binds = self.eval(value, env), {}
                if node.ann is not None and not self.fits(node.ann, v):
                    raise TernError(f"the pattern is annotated {P.show_ty(node.ann)} but its value is "
                                    f"{ann_type_name(v)}", node.ann.pos)
                if not D.match_pattern(pattern, v, binds):
                    raise TernError(f"pattern does not match {D.show_inner(v)}", pos)
                env.vars.update(binds)
            case _:
                return self.eval(node, env)
        return None

    def for_loop(self, node, env):
        """for var in lo..hi / for var in collection: lo, hi and the collection are evaluated once; a
        collection's length is taken at loop start (elements pushed during the loop are not visited),
        element k is read when iteration k starts. Each iteration binds var afresh."""
        if node.hi is not None:
            lo, hi = self.eval(node.lo, env), self.eval(node.hi, env)
            for v, what in ((lo, "start"), (hi, "end")):
                if type(v) is not int:
                    raise TernError(f"for: range {what} must be an int, got {type_name(v)}", node.pos)
            items, get = range(lo, hi), None
        else:
            coll = self.eval(node.lo, env)
            if not isinstance(coll, (*ARRAYS, str)):
                raise TernError(f"for: cannot iterate over {type_name(coll)} (a list, ints, floats, tvec or str; "
                                f"or a range lo..hi)", node.pos)
            items, get = range(length(coll)), coll
        for k in items:
            v = k if get is None else self.index(get, k, node.pos)
            if self.in_parallel and not isinstance(v, SCALARS):
                raise TernError(f"parallel for: local {node.var!r} must be an int, float, trit or logic, "
                                f"got {type_name(v)}", node.pos)
            inner = Env(env)
            inner.vars[node.var] = v
            try:
                self.block(node.body, inner)
            except _Continue:
                pass
            except _Break:
                break
            if self.sched is not None:
                self.sched.maybe_yield()

    def resolve_fn(self, env):
        """resolve() for tern/parallel.py: the Func a called name denotes, if a top-level function."""
        def resolve(name):
            scope = env
            while scope is not None and name not in scope.vars:
                scope = scope.parent
            if scope is None:
                return None
            f = scope.vars[name]
            if isinstance(f, Function):
                if f.env is self.globals and self.globals.vars.get(f.node.name) is f:
                    return f.node
                return parallel.NOT_A_FUNCTION
            return None
        return resolve

    def par_analyze(self, node, env):
        """parallel.analyze, cached per loop while the names it calls denote the same functions."""
        resolve = self.resolve_fn(env)
        info = self.par_info.get(id(node))
        if info is None or any(resolve(n) is not f for n, f in info.site_calls.items()):
            info = self.par_info[id(node)] = parallel.analyze(node, resolve, self.resolve_fn(self.globals))
        return info

    def par_range(self, node, env):
        lo, hi = self.eval(node.lo, env), self.eval(node.hi, env)
        for v, what in ((lo, "start"), (hi, "end")):
            if type(v) is not int:
                raise TernError(f"{parallel.label(node)}: range {what} must be an int, got {type_name(v)}", node.pos)
        return lo, hi

    def par_values(self, info, env):
        values = {}
        for name in info.free:
            scope = env
            while scope is not None and name not in scope.vars:
                scope = scope.parent
            if scope is not None:
                values[name] = scope.vars[name]
        return values

    def gpu_check(self, node, env, info, values):
        """`gpu parallel ...`: reject what the GPU can't run (floats: Metal has no f64; builtins it
        lacks) before running the loop, with the compiler's message (tern/parallel.py gpu_error)."""
        if node.target != "gpu":
            return None
        def name_kind(name):
            v = values.get(name)
            if type(v) is float:
                return "f"
            if isinstance(v, tensors.FloatVector):
                return "a"
            return "l" if isinstance(v, list) and any(type(x) is float for x in v) else "n"
        err = parallel.gpu_error(node, self.resolve_fn(env), name_kind, strict=False)
        if err:
            raise TernError(*err)
        return f"gpu {parallel.label(node)}"

    def par_for(self, node, env):
        """Runs sequentially: the static rules (tern/parallel.py) make that equal to any parallel order."""
        info = self.par_analyze(node, env)
        lo, hi = self.par_range(node, env)
        values = self.par_values(info, env)
        for name in info.written:
            if name in values and not isinstance(values[name], (list, tensors.IntVector, tensors.FloatVector)):
                raise TernError(f"parallel for: {name!r} is {type_name(values[name])}, not a list or vector "
                                f"that can be written", node.pos)
        msg = parallel.alias_error(info, values, lambda v: isinstance(v, ARRAYS))
        if msg:
            raise TernError(msg, node.pos)
        gpu, outer = self.gpu_check(node, env, info, values), self.gpu_prefix
        self.in_parallel += 1
        self.gpu_prefix = gpu or outer
        try:
            for i in range(lo, hi):
                inner = Env(env)
                inner.vars[node.var] = i
                self.block(node.body, inner)
        finally:
            self.in_parallel -= 1
            self.gpu_prefix = outer

    def par_reduce(self, node, env):
        """`parallel sum / min / max / all / any`: sequential, left to right (tern/parallel.py gives the
        exact semantics; every grouping of the values gives the same result)."""
        info = self.par_analyze(node, env)
        lo, hi = self.par_range(node, env)
        op, what = node.op, parallel.label(node)
        allowed = (Logic,) if op in ("all", "any") else (int, Trit)
        acc, kind = None, None
        gpu, outer = self.gpu_check(node, env, info, self.par_values(info, env)), self.gpu_prefix
        self.gpu_prefix = gpu or outer
        self.in_parallel += 1
        try:
            for i in range(lo, hi):
                inner = Env(env)
                inner.vars[node.var] = i
                v = self.block(node.body, inner)
                if type(v) not in allowed:
                    if type(v) is float:
                        raise TernError(f"{what}: float values are not supported (float + is not associative, "
                                        f"so a parallel result would depend on the grouping); use ints", node.pos)
                    want = "logic" if op in ("all", "any") else "int or trit"
                    raise TernError(f"{what}: the body's value must be {want}, got {type_name(v)}", node.pos)
                if kind is None:
                    kind = type(v)
                elif type(v) is not kind:
                    raise TernError(f"{what}: the body's values must all have one type "
                                    f"({TYPE_NAMES[kind]} then {type_name(v)})", node.pos)
                x = v if type(v) is int else v.v
                if acc is None:
                    acc = x
                elif op == "sum":
                    acc = acc + x
                elif op in ("min", "all"):
                    acc = min(acc, x)
                else:
                    acc = max(acc, x)
        finally:
            self.in_parallel -= 1
            self.gpu_prefix = outer
        if op == "sum":
            return wrap(acc or 0)
        if op in ("all", "any"):
            return logic((1 if op == "all" else -1) if acc is None else acc)
        if acc is None:
            raise TernError(f"{what} over an empty range ({lo}..{hi})", node.pos)
        return acc if kind is int else trit(acc)

    def set_index(self, obj, i, v, pos):
        """a[i] = v: same index rules as reading; the element type must match the container."""
        if type(i) is not int:
            raise TernError(f"index must be an int, got {type_name(i)}", pos)
        if isinstance(obj, TT.Tensor):
            try:
                return TT.set_(obj, i, v)
            except TernError as e:
                raise TernError(e.msg, pos) from None
        if isinstance(obj, tensors.IntVector):
            if type(v) is not int:
                raise TernError(f"cannot store {type_name(v)} in ints", pos)
            obj.__dict__.pop("_np", None)  # the builtins' numpy copy (tern/intops.py arr) is stale now
            items = obj.values
        elif isinstance(obj, tensors.FloatVector):
            if type(v) is not float:
                raise TernError(f"cannot store {type_name(v)} in floats", pos)
            items = obj.data
        elif isinstance(obj, list):
            items = obj
        elif isinstance(obj, str):
            raise TernError("strings are immutable; element assignment is not supported", pos)
        else:
            raise TernError(f"cannot index {type_name(obj)}", pos)
        if not 0 <= i < len(items):
            raise TernError(f"index {i} out of range for length {len(items)}", pos)
        items[i] = v

    def set_tvec(self, obj, v, i, t, env, pos):
        """v[i] = t on a tvec variable: tvecs are values, so this rebinds the variable to a copy that
        differs at i; every other variable (w after `let w = v`, `-v`, ...) keeps the old value."""
        if not isinstance(obj, P.Name):
            raise TernError("tvec element assignment needs a variable: v[i] = t", pos)
        if self.in_parallel:
            raise TernError("parallel for: tvec element assignment is not supported in the body", pos)
        if type(i) is not int:
            raise TernError(f"index must be an int, got {type_name(i)}", pos)
        if not isinstance(t, Trit):
            raise TernError(f"cannot store {type_name(t)} in tvec", pos)
        try:
            new = tvec.with_(v, i, t)
        except TernError as e:
            raise TernError(str(e), pos) from None
        env.lookup(obj.name, pos).vars[obj.name] = new

    def slice(self, obj, lo, hi, pos):
        """obj[lo..hi]: half-open, 0 <= lo <= hi <= len, a new value of the same type (a shallow copy
        for lists); strings slice UTF-8 bytes and both ends must be character boundaries."""
        for v in (lo, hi):
            if type(v) is not int:
                raise TernError(f"slice bounds must be ints, got {type_name(v)}", pos)
        if isinstance(obj, TT.Tensor):
            try:
                return TT.slice_(obj, lo, hi)
            except TernError as e:
                raise TernError(e.msg, pos) from None
        if isinstance(obj, str):
            b = obj.encode()
            n = len(b)
        elif isinstance(obj, tvec.TVec):
            n = obj.len
        elif isinstance(obj, tensors.IntVector):
            n = len(obj.values)
        elif isinstance(obj, tensors.FloatVector):
            n = len(obj.data)
        elif isinstance(obj, list):
            n = len(obj)
        else:
            raise TernError(f"cannot slice {type_name(obj)}", pos)
        if not 0 <= lo <= hi <= n:
            raise TernError(f"slice {lo}..{hi} out of range for length {n}", pos)
        if isinstance(obj, str):
            if not (stdlib._boundary(b, lo) and stdlib._boundary(b, hi)):
                raise TernError(f"slice {lo}..{hi} is not on a UTF-8 character boundary", pos)
            return b[lo:hi].decode()
        if isinstance(obj, tvec.TVec):
            return tvec.slice_(obj, lo, hi)
        if isinstance(obj, tensors.IntVector):
            return tensors.IntVector(obj.values[lo:hi])
        if isinstance(obj, tensors.FloatVector):
            return tensors.FloatVector(obj.data[lo:hi].copy())
        return obj[lo:hi]

    def block(self, node, env):
        inner, result = Env(env), None
        for stmt in node.stmts:
            result = self.exec(stmt, inner)
        return result

    def condition(self, node, env):
        v = self.eval(node, env)
        if not isinstance(v, Logic):
            raise TernError(f"condition must be logic, got {type_name(v)}", node.pos)
        if v is UNKNOWN:
            raise TernError("condition is unknown; use match to handle it", node.pos)
        return v is TRUE

    # -- expressions
    def eval(self, node, env):
        match node:
            case P.Literal(value=v):
                return v
            case P.TritLit(value=v):
                return trit(v)
            case P.LogicLit(value=v):
                return logic(v)
            case P.Name(name=name, pos=pos):
                return env.lookup(name, pos).vars[name]
            case P.Unary(op=op, operand=operand, pos=pos):
                return self.unary(op, self.eval(operand, env), pos)
            case P.Binary(op="&&" | "||" as op, left=left, right=right, pos=pos):
                return self.short_circuit(op, left, right, env, pos)
            case P.Binary(op=op, left=left, right=right, pos=pos):
                return self.binary(op, self.eval(left, env), self.eval(right, env), pos)
            case P.Call(func=func, args=args, pos=pos):
                return self.call(self.eval(func, env), [self.eval(a, env) for a in args], pos)
            case P.ListLit(items=items):
                return [self.eval(i, env) for i in items]
            case P.Index(obj=obj, index=index, pos=pos):
                return self.index(self.eval(obj, env), self.eval(index, env), pos)
            case P.Slice(obj=obj, lo=lo, hi=hi, pos=pos):
                return self.slice(self.eval(obj, env), self.eval(lo, env), self.eval(hi, env), pos)
            case P.Spawn(call=P.Call(func=func, args=args), pos=pos):
                f = self.eval(func, env)
                if not isinstance(f, Function):
                    raise TernError(f"spawn needs a tern function, got {type_name(f)}", pos)
                return self.scheduler().spawn(f, [self.eval(a, env) for a in args], pos)
            case P.Field(obj=obj, name=name, pos=pos):
                rec = self.eval(obj, env)
                if isinstance(rec, tasks.Recv):
                    return tasks.field(rec, name, pos)
                if isinstance(rec, D.RecordVal) and name in rec.fields:
                    return rec.fields[name]
                if not isinstance(rec, tensors.Record) or name not in rec.fields:
                    raise TernError(f"{type_name(rec)} has no field {name!r}", pos)
                return rec.fields[name]
            case P.Match():
                return self.match(node, env)
            case P.Block():
                return self.block(node, env)
            case P.ParReduce():
                return self.par_reduce(node, env)
            case P.TupleLit(items=items):
                return tuple(self.eval(i, env) for i in items)
            case P.TupleIndex(obj=obj, index=i, pos=pos):
                t = self.eval(obj, env)
                if not isinstance(t, tuple):
                    raise TernError(f"cannot take .{i} of {type_name(t)}", pos)
                if i >= len(t):
                    raise TernError(f"tuple index {i} out of range for length {len(t)}", pos)
                return t[i]
            case P.RecordLit():
                return self.record(node, env)
            case P.Try(value=value, pos=pos):  # Ok(x) / Some(x) / true / false -> x; Err / None / unknown is returned
                v = self.eval(value, env)
                if isinstance(v, Logic):  # true / false -> itself; unknown is returned as is
                    if v is UNKNOWN:
                        raise _Return(v)
                    return v
                if not (isinstance(v, D.Variant) and v.tname in ("Option", "Result")):
                    raise TernError(f"'?' needs an Option, a Result or logic, got {type_name(v)}", pos)
                if v.tag == 0:
                    return v.args[0]
                raise _Return(v)
        raise TernError(f"cannot evaluate {type(node).__name__}", node.pos)

    def record(self, node, env):
        """`T { f: v, ... }`, or `T { f: v, ..base }` (a copy of base with those fields replaced)."""
        decl = self.types.decls.get(node.type_name)
        if decl is None or decl.fields is None:
            raise TernError(f"{node.type_name!r} is not a record type", node.pos)
        fields = [f for f, _ in decl.fields]
        base = None if node.base is None else self.eval(node.base, env)
        values = {}
        for f, v in zip(node.names, node.values):
            if f not in fields:
                raise TernError(f"{node.type_name} has no field {f!r}", v.pos)
            if f in values:
                raise TernError(f"field {f!r} given twice", v.pos)
            values[f] = self.eval(v, env)
        if node.base is not None:
            if not (isinstance(base, D.RecordVal) and base.tname == node.type_name):
                raise TernError(f"..{type_name(base)} in a {node.type_name} literal", node.base.pos)
            return D.RecordVal(node.type_name, {f: values.get(f, base.fields[f]) for f in fields})
        absent = [f for f in fields if f not in values]
        if absent:
            raise TernError(f"{node.type_name} literal is missing {', '.join(absent)}", node.pos)
        return D.RecordVal(node.type_name, {f: values[f] for f in fields})

    def equal(self, a, b, pos):
        """Structural == on records, variants and tuples; fields compare with ==."""
        if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
            return all(self.equal(x, y, pos) for x, y in zip(a, b))
        if isinstance(a, D.Variant) and isinstance(b, D.Variant) and a.tname == b.tname:
            return a.tag == b.tag and all(self.equal(x, y, pos) for x, y in zip(a.args, b.args))
        if isinstance(a, D.RecordVal) and isinstance(b, D.RecordVal) and a.tname == b.tname:
            return all(self.equal(a.fields[f], b.fields[f], pos) for f in a.fields)
        if isinstance(a, (tuple, D.Variant, D.RecordVal)) or isinstance(b, (tuple, D.Variant, D.RecordVal)):
            raise TernError(f"'==' between {type_name(a)} and {type_name(b)}", pos)
        return self.binary("==", a, b, pos) is TRUE

    def index(self, obj, i, pos):
        if type(i) is not int:
            raise TernError(f"index must be an int, got {type_name(i)}", pos)
        if isinstance(obj, TT.Tensor):
            try:
                return TT.get(obj, i)
            except TernError as e:
                raise TernError(e.msg, pos) from None
        if isinstance(obj, tvec.TVec):
            try:
                return tvec.get(obj, i)
            except TernError as e:
                raise TernError(str(e), pos) from None
        if isinstance(obj, str):  # the UTF-8 byte at i
            try:
                return stdlib.str_index(obj, i)
            except TernError as e:
                raise TernError(str(e), pos) from None
        if isinstance(obj, tensors.IntVector):
            obj = obj.values
        elif isinstance(obj, tensors.FloatVector):
            obj = obj.data
        elif not isinstance(obj, list):
            raise TernError(f"cannot index {type_name(obj)}", pos)
        if not 0 <= i < len(obj):
            raise TernError(f"index {i} out of range for length {len(obj)}", pos)
        v = obj[i]
        return float(v) if isinstance(obj, np.ndarray) else v

    def unary(self, op, v, pos):
        if isinstance(v, TT.Tensor):
            try:
                return TT.unary(op, v)
            except TernError as e:
                raise TernError(e.msg, pos) from None
        if op == "-" and isinstance(v, (float, tensors.FloatVector)):
            return tensors.FloatVector(-v.data) if isinstance(v, tensors.FloatVector) else -v
        if op == "-" and isinstance(v, numbers.Number):
            return numbers.negate(v)
        if isinstance(v, tvec.TVec):
            return tvec.negate(v) if op == "-" else tvec.rotate(v)
        if isinstance(v, Logic) and op == "-":
            return logic(-v.v)  # Kleene NOT
        if not isinstance(v, (int, Trit)):
            raise TernError(f"'{op}' needs an int or trit, got {type_name(v)}", pos)
        if op == "-":
            return trit(-v.v) if isinstance(v, Trit) else wrap(-v)
        return tritwise(rotate, v)

    def short_circuit(self, op, left, right, env, pos):
        """Kleene `a && b` / `a || b` on logic: a false (&&) / true (||) decides without evaluating b;
        otherwise the result is a & b / a | b (so `unknown && b` still evaluates b)."""
        a = self.eval(left, env)
        if type(a) is not Logic:
            raise TernError(f"'{op}' is not defined on {type_name(a)} (only on logic)", pos)
        if a.v == (-1 if op == "&&" else 1):
            return a
        b = self.eval(right, env)
        if type(b) is not Logic:
            raise TernError(f"'{op}' is not defined on {type_name(b)} (only on logic)", pos)
        return logic(min(a.v, b.v) if op == "&&" else max(a.v, b.v))

    def option_order(self, op, a, b, pos):
        """`< <= > >=` lifted to Option: unknown when either side is None (SQL's NULL), else the
        comparison of the contents."""
        if a.ctor == "None" or b.ctor == "None":
            return logic(0)
        return self.binary(op, a.args[0], b.args[0], pos)

    def binary(self, op, a, b, pos):
        ta, tb = type(a), type(b)
        if ta is TT.Tensor or tb is TT.Tensor:
            try:
                return TT.binary(op, a, b)
            except TernError as e:
                raise TernError(e.msg, pos) from None
        if op == "@":
            raise TernError(f"'@' between {type_name(a)} and {type_name(b)} (matrix product of tensors)", pos)
        if ta in (tuple, D.Variant, D.RecordVal) or tb in (tuple, D.Variant, D.RecordVal):
            if (op in ORDER_OPS and ta is D.Variant and tb is D.Variant and a.tname == "Option"
                    and b.tname == "Option"):
                return self.option_order(op, a, b, pos)
            if op not in ("==", "!="):
                raise TernError(f"'{op}' between {type_name(a)} and {type_name(b)}", pos)
            return truth(self.equal(a, b, pos) == (op == "=="))
        if tensors.FloatVector in (ta, tb):
            try:
                return tensors.vector_op(op, a, b)
            except TernError as e:
                raise TernError(str(e), pos) from None
        if ta is tvec.TVec and tb is tvec.TVec:
            try:
                return tvec.binary(op, a, b)
            except TernError as e:
                raise TernError(str(e), pos) from None
        if ta is str and tb is str:  # + concatenates, comparisons are bytewise
            try:
                return stdlib.str_binary(op, a, b)
            except TernError as e:
                raise TernError(str(e), pos) from None
        if ta is not tb or ta not in (int, Trit, Logic, float, *numbers.TYPES):
            raise TernError(f"'{op}' between {type_name(a)} and {type_name(b)}", pos)
        if ta in numbers.TYPES:
            try:
                c = numbers.binary(op, a, b, P.COMPARISONS)
            except TernError as e:
                raise TernError(str(e), pos) from None
            if op not in P.COMPARISONS:
                return c
            if op == "<=>":
                return trit(c)
            return truth({"<": c < 0, "<=": c <= 0, ">": c > 0, ">=": c >= 0, "==": c == 0, "!=": c != 0}[op])
        if ta is Logic:
            if op in ("&", "|"):  # Kleene AND / OR
                return logic(min(a.v, b.v) if op == "&" else max(a.v, b.v))
            if op in ("==", "!="):  # value equality: unknown == unknown is true
                return truth((a.v == b.v) == (op == "=="))
            raise TernError(f"'{op}' is not defined on logic", pos)
        if op in ("&", "|"):
            if ta is float:
                raise TernError(f"'{op}' is not defined on floats", pos)
            return tritwise(min if op == "&" else max, a, b)
        if op in P.COMPARISONS:
            x, y = (a.v, b.v) if ta is Trit else (a, b)
            if op == "<=>":  # nan <=> x is '0' (unordered), as compiled
                return trit((x > y) - (x < y))
            # IEEE for floats, as compiled: every comparison with nan is false except !=
            return truth({"<": x < y, "<=": x <= y, ">": x > y, ">=": x >= y, "==": x == y, "!=": x != y}[op])
        if ta is Trit:
            raise TernError(f"'{op}' is not defined on trits", pos)
        if ta is float:
            if op == "/" and b == 0.0:  # IEEE 754, as compiled: +-inf, or nan for 0/0 and nan/0
                return math.nan if a == 0.0 or a != a else math.copysign(math.inf, a) * math.copysign(1.0, b)
            if op == "+":
                return a + b
            if op == "-":
                return a - b
            if op == "*":
                return a * b
            if op == "/":
                return a / b
            raise TernError(f"'{op}' is not defined on floats", pos)
        if op == "+":
            return wrap(a + b)
        if op == "-":
            return wrap(a - b)
        if op == "*":
            return wrap(a * b)
        if op in ("/", "%"):
            try:
                q, r = bdivmod(a, b)
            except TernError as e:
                raise TernError(str(e), pos) from None
            return wrap(q) if op == "/" else r
        if b < 0:
            raise TernError(f"negative shift {b}", pos)
        if op == "<<":
            return wrap(a * 3**b)
        return bdivmod(a, 3**b)[0]  # >>: truncating trits rounds to nearest

    def call(self, f, args, pos):
        if callable(f):
            try:
                return f(*args)
            except TypeError as e:
                raise TernError(str(e), pos) from None
            except tasks.TaskError:
                raise
            except TernError as e:
                if e.pos is not None:  # raised in tern code the builtin called back (a comparator)
                    raise
                raise TernError(str(e), pos) from None
        if isinstance(f, GpuRef):
            raise TernError(f"{f.name} is a gpu kernel: run it with launch({f.name}, groups, ...)" if f.kernel else
                            f"{f.name} is a gpu fn: only gpu code can call it", pos)
        if not isinstance(f, Function):
            raise TernError(f"{type_name(f)} is not callable", pos)
        params = f.node.params
        if len(args) != len(params):
            raise TernError(f"{f.node.name}() takes {len(params)} arguments, got {len(args)}", pos)
        if self.sched is not None:
            self.sched.maybe_yield()
        env = Env(f.env)
        env.vars.update(zip(params, args))
        node = f.node
        if node.anns is not None:
            for i, (a, v) in enumerate(zip(node.anns, args)):
                if a is not None and not self.fits(a, v):
                    raise TernError(f"{D.short(node.name)}(): parameter {params[i]} is annotated {P.show_ty(a)} but "
                                    f"the argument is {ann_type_name(v)}", pos)
        try:
            self.block(node.body, env)
            value = None
            rv = self.returns_value.get(id(f.node))
            if rv is None:
                rv = self.returns_value[id(f.node)] = P.returns_value(f.node)
            if rv:  # fell off the end of a function that returns a value on other paths
                raise TernError(P.fell_off_msg(f.node.name), pos)
        except _Return as r:
            value = r.value
        except TernError as e:
            # an error inside a prelude function (an index error in slice, a failed assert) is
            # reported at the call that reached the prelude
            if getattr(e, "file", None) == D.PRELUDE_FILE and f.node.pos[2:] == (D.PRELUDE_FILE,):
                raise TernError(e.msg, pos) from None
            raise
        if node.ret_ann is not None and not self.fits(node.ret_ann, value):
            raise TernError(f"{D.short(node.name)} is annotated to return {P.show_ty(node.ret_ann)} but returns "
                            f"{ann_type_name(value)}", pos)
        return value

    def fits(self, t, v):
        """Does value v have the outermost shape of annotation t? Annotations are checked when a
        `let` binds, a function is called and returns, but only as deep as is cheap: tuples
        completely, a list's elements and a function's signature not at all; type parameters
        and `_` match anything. The compiler's checker checks them fully, before running."""
        match t:
            case P.TyTuple(items=items):
                return isinstance(v, tuple) and len(v) == len(items) and all(self.fits(i, x) for i, x in zip(items, v))
            case P.TyFn():
                return isinstance(v, Function) or callable(v)
            case P.TyName(name=name):
                if name in self.types.decls:
                    return isinstance(v, (D.Variant, D.RecordVal)) and v.tname == name
                if name == "unit":
                    return v is None
                if name == "tensor":
                    d, r = t.args[0].name, t.args[1].name
                    return TT.fits(v, None if d == "_" else d, int(r) if r.isdigit() else None)
                if name in D.GROUND or name in D.CONTAINERS or name == "map":
                    return type_name(v) == ANN_NAMES.get(name, name)
        return True  # a type parameter or _

    def ordering(self, t):
        if not isinstance(t, Trit):
            raise TernError(f"a comparator must return a trit, got {type_name(t)}")
        return t.v

    def cmp3(self, x, y):
        """x <=> y as -1 / 0 / 1."""
        t = type(x)
        if t is type(y) and (t is int or t is str or t is float):
            return (x > y) - (x < y)
        return self.binary("<=>", x, y, None).v

    def comparator(self, cmp):
        """A Python function for the tern comparator cmp (a prelude one compares directly)."""
        if cmp is self.prelude_cmp[0]:
            return self.cmp3
        if cmp is self.prelude_cmp[1]:
            return lambda p, q: self.cmp3(p[0], q[0])
        return lambda x, y: self.ordering(self.call(cmp, [x, y], None))

    def sift_up(self, a, cmp):
        """The prelude's _sift_up in Python (same comparisons, same order)."""
        c, i = self.comparator(cmp), len(a) - 1
        while i > 0:
            p = (i - 1) // 2
            if c(a[i], a[p]) != -1:
                break
            a[i], a[p] = a[p], a[i]
            i = p

    def sift_down(self, a, cmp):
        """The prelude's _sift_down in Python (same comparisons, same order)."""
        c, n, i = self.comparator(cmp), len(a), 0
        while 2 * i + 1 < n:
            ch = 2 * i + 1
            if ch + 1 < n and c(a[ch + 1], a[ch]) == -1:
                ch += 1
            if c(a[ch], a[i]) != -1:
                break
            a[i], a[ch] = a[ch], a[i]
            i = ch

    def merge_sort(self, a, cmp):
        """The prelude's _msort (tern/std/prelude.tern) in Python, step for step: a stable
        bottom-up merge sort that calls cmp on the same pairs in the same order."""
        if not isinstance(a, list):
            raise TernError(f"sort needs a list, got {type_name(a)}")
        n = len(a)
        if n < 2:
            return None
        if any(cmp is c for c in self.prelude_cmp):  # by <=> (of the keys, for sort_key)
            key = (lambda v: v) if cmp is self.prelude_cmp[0] else (lambda p: p[0])
            keys = [key(v) for v in a]
            t = type(keys[0])
            if ((t is int or t is str) and all(type(k) is t for k in keys)) or (
                    t is float and all(type(k) is float and k == k for k in keys)):
                a.sort(key=key)  # <=> is a total order here: every stable sort gives this order
                return None
        c = self.comparator(cmp)
        src, dst, in_a, w = a, list(a), True, 1
        while w < n:
            for lo in range(0, n, 2 * w):
                mid, hi = min(lo + w, n), min(lo + 2 * w, n)
                i, j, k = lo, mid, lo
                while i < mid and j < hi:
                    if c(src[i], src[j]) == 1:
                        dst[k] = src[j]
                        j += 1
                    else:
                        dst[k] = src[i]
                        i += 1
                    k += 1
                dst[k:k + mid - i] = src[i:mid]
                k += mid - i
                dst[k:k + hi - j] = src[j:hi]
            src, dst, in_a, w = dst, src, not in_a, w * 2
        if not in_a:
            a[:] = src
        return None

    def match(self, node, env):
        v = self.eval(node.subject, env)
        if node.general:  # patterns that bind, guards (tern/datatypes.py)
            for arm in node.arms:
                binds = {}
                if D.match_pattern(arm.pattern, v, binds):
                    inner = Env(env)
                    inner.vars.update(binds)
                    if arm.guard is None or self.condition(arm.guard, inner):
                        return self.eval(arm.body, inner)
            raise TernError(f"no match arm for {D.show_inner(v)}", node.pos)
        for arm in node.arms:
            kind = arm.pattern[0]
            if (kind == "wild" or (kind == "unit" and v is None)
                    or (kind == "trit" and isinstance(v, Trit) and v.v == arm.pattern[1])
                    or (kind == "logic" and isinstance(v, Logic) and v.v == arm.pattern[1])
                    or (kind == "int" and type(v) is int and v == arm.pattern[1])):
                return self.eval(arm.body, env)
        raise TernError(f"no match arm for {show(v)}", node.pos)
