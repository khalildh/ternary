"""Tree-walking interpreter."""

import numpy as np

import time

from . import datatypes as D
from . import intops
from . import numbers
from . import parser as P
from . import tensors
from . import trainops
from . import tvec
from .runtime import (INT_MAX, UNKNOWN, TRUE, Logic, Trit, TernError, bdivmod, logic, rotate, show,
                      to_ternary, trit, tritwise, truth, wrap)


class Function:
    def __init__(self, node, env):
        self.node, self.env = node, env

    def __repr__(self):
        return f"<fn {self.node.name}>"


class _Return(Exception):
    def __init__(self, value):
        self.value = value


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
              trainops.TrainState: "tstate", intops.Int8Matrix: "int8 matrix",
              **{t: t.NAME for t in numbers.TYPES}}


def type_name(v):
    if isinstance(v, (D.Variant, D.RecordVal)):
        return v.tname
    if isinstance(v, D.Constructor):
        return "fn"
    return TYPE_NAMES.get(type(v), type(v).__name__)


def to_int(x):
    """int(trit) is -1/0/+1; int(float) rounds to nearest (ties to even) and wraps."""
    if isinstance(x, Trit):
        return x.v
    if type(x) is float:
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
    if isinstance(x, (list, str)):
        return len(x)
    if isinstance(x, tensors.IntVector):
        return len(x.values)
    if isinstance(x, tensors.FloatVector):
        return len(x.data)
    if isinstance(x, tvec.TVec):
        return x.len
    raise TernError(f"len() got {type_name(x)}")


def push(lst, v):
    if not isinstance(lst, list):
        raise TernError(f"push() needs a list, got {type_name(lst)}")
    lst.append(v)


def builtins(out):
    def need(name, v, *types):
        if not isinstance(v, types) or isinstance(v, bool):
            raise TernError(f"{name}() got {type_name(v)}")
        return v

    return {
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
        "len": length,
        "push": push,
        "abs": lambda x: abs(need("abs", x, int)),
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
        **intops.BUILTINS,  # integer-only forward pass (tern/intref.py)
    }


class Interpreter:
    def __init__(self, out=print):
        self.globals = Env()
        self.globals.vars.update(builtins(out))
        self.types = D.TypeEnv()  # user-defined types, kept across run() calls (REPL)
        self.run(D.PRELUDE)

    def run(self, src):
        result = None
        prog = P.parse(src)
        D.check_program(prog, self.types)  # declarations, patterns, exhaustiveness: before running
        self.globals.vars.update(D.constructor_values([s for s in prog.stmts if isinstance(s, P.TypeDecl)]))
        for stmt in prog.stmts:
            result = self.exec(stmt, self.globals)
        return result

    # -- statements
    def exec(self, node, env):
        match node:
            case P.Let(name=name, value=value):
                env.vars[name] = self.eval(value, env)
            case P.Assign(name=name, value=value, pos=pos):
                env.lookup(name, pos).vars[name] = self.eval(value, env)
            case P.Func(name=name):
                env.vars[name] = Function(node, env)
            case P.Return(value=value):
                raise _Return(None if value is None else self.eval(value, env))
            case P.If(cond=cond, then=then, orelse=orelse):
                if self.condition(cond, env):
                    return self.block(then, env)
                if orelse is not None:
                    return self.exec(orelse, env)
            case P.While(cond=cond, body=body):
                while self.condition(cond, env):
                    self.block(body, env)
            case P.Block():
                return self.block(node, env)
            case P.TypeDecl():
                pass  # registered before the program runs
            case P.LetPat(pattern=pattern, value=value, pos=pos):
                v, binds = self.eval(value, env), {}
                if not D.match_pattern(pattern, v, binds):
                    raise TernError(f"pattern does not match {D.show_inner(v)}", pos)
                env.vars.update(binds)
            case _:
                return self.eval(node, env)
        return None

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
            case P.Binary(op=op, left=left, right=right, pos=pos):
                return self.binary(op, self.eval(left, env), self.eval(right, env), pos)
            case P.Call(func=func, args=args, pos=pos):
                return self.call(self.eval(func, env), [self.eval(a, env) for a in args], pos)
            case P.ListLit(items=items):
                return [self.eval(i, env) for i in items]
            case P.Index(obj=obj, index=index, pos=pos):
                return self.index(self.eval(obj, env), self.eval(index, env), pos)
            case P.Field(obj=obj, name=name, pos=pos):
                rec = self.eval(obj, env)
                if isinstance(rec, D.RecordVal) and name in rec.fields:
                    return rec.fields[name]
                if not isinstance(rec, tensors.Record) or name not in rec.fields:
                    raise TernError(f"{type_name(rec)} has no field {name!r}", pos)
                return rec.fields[name]
            case P.Match():
                return self.match(node, env)
            case P.Block():
                return self.block(node, env)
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
        if isinstance(obj, tvec.TVec):
            try:
                return tvec.get(obj, i)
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

    def binary(self, op, a, b, pos):
        ta, tb = type(a), type(b)
        if ta in (tuple, D.Variant, D.RecordVal) or tb in (tuple, D.Variant, D.RecordVal):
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
            c = (x > y) - (x < y)
            if op == "<=>":
                return trit(c)
            return truth({"<": c < 0, "<=": c <= 0, ">": c > 0, ">=": c >= 0, "==": c == 0, "!=": c != 0}[op])
        if ta is Trit:
            raise TernError(f"'{op}' is not defined on trits", pos)
        if ta is float:
            if op == "/" and b == 0.0:
                raise TernError("division by zero", pos)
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
            except TernError as e:
                raise TernError(str(e), pos) from None
        if not isinstance(f, Function):
            raise TernError(f"{type_name(f)} is not callable", pos)
        params = f.node.params
        if len(args) != len(params):
            raise TernError(f"{f.node.name}() takes {len(params)} arguments, got {len(args)}", pos)
        env = Env(f.env)
        env.vars.update(zip(params, args))
        try:
            self.block(f.node.body, env)
        except _Return as r:
            return r.value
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
            if (kind == "wild"
                    or (kind == "trit" and isinstance(v, Trit) and v.v == arm.pattern[1])
                    or (kind == "logic" and isinstance(v, Logic) and v.v == arm.pattern[1])
                    or (kind == "int" and type(v) is int and v == arm.pattern[1])):
                return self.eval(arm.body, env)
        raise TernError(f"no match arm for {show(v)}", node.pos)
