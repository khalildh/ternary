"""Tensors in the compiler: type rules (TensorChecker, mixed into compiler.Checker) and lowering
(TensorGen, mixed into compiler.CodeGen) of `tensor[dtype, rank]` values and their operations.

Types. A tensor type is the ground string "tensor[<dtype>, <rank>]" (e.g. "tensor[int8, 2]"):
dtype and rank are static, the shape is checked at run time. Operations whose result type
depends on their arguments' dtype / rank are deferred constraints of kind "tensor" (ts = argument
types + result, extra = (rule, data)), solved once the arguments are known; in a generic
function they are copied per instance like the other deferred constraints. Operators on
tensors are special-cased here (there are no traits yet): `+ - * /` (broadcasting, a scalar of
the element type on either side), `& | rot` (trit), unary `-`, `==` / `!=`, `@`, indexing and
slicing. Builtins abs / min / max / sign / len take tensors too.

Code. A tensor value is a pointer to a tensor_t (tern/rt_tensor.c). Every operation is a call
`bl _rt_t_<op>` with tensors / ints / float bits in x0.., and static facts (dtype codes, ranks,
op codes) as immediates; a scalar operand of a tensor operator is first made a rank-0 tensor of
the other operand's dtype (rt_t_scalar), which the runtime broadcasts.
"""

import os

from . import fzk
from . import parser as P
from .runtime import TernError
from .tensor import CMPS, FLOATS, FMATH, MAX_RANK, code, is_dtype, matmul_dtype, qbits

C = None  # tern.compiler (or __main__ when run as a script): set by compiler.py once loaded
FUSE_OFF = os.environ.get("TERN_FUSE") == "0"  # TERN_FUSE=0 at compile time: no fusion (for measuring)

FNS = {"tensor", "zeros", "tensor_of", "to_ints", "to_floats", "to_trits", "load_tensor", "save_tensor", "shape",
       "reshape", "transpose", "contiguous", "rshr", "shl", "floordiv", "clamp", "take", "cast", "cast_sr", "rshr_sr",
       "tsum", "tmax", "tmin", "targmax", "where", "isqrt", "bitlen", "iexp", "scatter_add", "rand32", "packed", "assign",
       "take_wsum", "scatter_wadd", "topk", "rand32_at", *CMPS,
       *FMATH, "relu", "step", "widen", "tmean", "shift", "unfold", "tconcat",  # (the last lines: tensor logic)
       "zeros_like", "ones_like", "bcast", "sum_like", "tfold", "trange", "tzeros", "tdiag", "tdiag_embed", "tpad", "tcrop", "sjoin"}
OVERLOADS = {"abs", "min", "max", "sign"}  # existing builtins that also take tensors
BINOPS = {"+": 0, "-": 1, "*": 2, "/": 3, "&": 4, "|": 5, "min": 6, "max": 7, "floordiv": 8}  # rt_t_binary op codes
REDUCE = {"tsum": 0, "tmax": 1, "tmin": 2, "targmax": 3}
UNARY_F = {"-": 16, "rot": 17, "abs": 18, "sign": 19, "isqrt": 20, "bitlen": 21, "iexp": 22}  # fused op codes (rt_tensor.c
# F_*); unfused (rt_t_unary): code - 16
F_NEG, F_RSHR, F_SHL, F_CLAMP, F_WHERE, F_CAST = 16, 32, 33, 40, 41, 48
WIDE = "int128"  # exact wide integers: never fused, except tsum(cast(x, "int128")) (a wide reduction, REDUCE_WIDE)
REDUCE_WIDE = 4  # rt_t_reduce / rt_t_fused_reduce: sum of an integer tensor into int128
CMP_CODES = {n: i for i, n in enumerate(CMPS)}  # rt_t_compare op codes (lt le gt ge eq ne); fused: F_LT + code
F_LT = 56


def cmp_scalar_dtype(d):
    """The dtype a scalar operand of a comparison becomes: compared exactly (int64 / float64), qN raw."""
    return "float64" if d in FLOATS else d if qbits(d) else "int64"


DONE = ("done", (), None, None, "a solved constraint")  # solve_in_place placeholder: always holds


def TensorT(d, r):
    return f"tensor[{d}, {r}]"


def tinfo(t):
    """(dtype, rank) of a tensor type, else None."""
    t = C.find(t)
    if isinstance(t, str) and t.startswith("tensor["):
        d, r = t[7:-1].split(", ")
        return d, int(r)
    return None


def is_tensor(t):
    return tinfo(t) is not None


def elem(d):
    """The scalar type of a dtype's elements."""
    return C.TRIT if d in ("trit", "ptrit") else C.FLOAT if d in FLOATS else C.INT


def is_float(d):
    return d in FLOATS


def as_trit(t):
    """A ptrit tensor type read by an operation that is not layout-aware: the trit tensor it is decoded to
    (rt_t_unpack); any other type as it is."""
    i = tinfo(t)
    return TensorT("trit", i[1]) if i is not None and i[0] == "ptrit" else t


def ptrit_rank(r, what, pos):
    if not 1 <= r <= 2:
        raise TernError(f"{what}: a ptrit tensor has rank 1 or 2, got {r}", pos)


# Calls that take a ptrit tensor as it is, by argument index (tern/rt_tensor.c "packed trits"); every other
# ptrit argument is first decoded to a trit tensor (rt_t_unpack)
PTRIT_AWARE = {"_rt_t_get": {0}, "_rt_t_row": {0}, "_rt_t_set": {0}, "_rt_t_setrow": {0}, "_rt_t_slice": {0},
               "_rt_t_transpose": {0}, "_rt_t_len": {0}, "_rt_t_shape": {0}, "_rt_t_matmul": {0, 1},
               "_rt_t_matmul_to": {0, 1}, "_rt_t_cast": {0}, "_rt_t_to_trits": {0}, "_rt_t_assign": {0}}


class TensorChecker:
    # -- entry points from Checker._expr / attempt
    def tensor_deferred(self, rule, ts, data, pos, what):
        result = C.TVar()
        self.when_known("tensor", (*ts, result), (rule, data), pos, what)
        return result

    def tensor_attempt(self, c):
        _, ts, (rule, data), pos, what = c
        args = [C.find(t) for t in ts[:-1]]
        if rule == "arith":  # a + b where one side was unknown: a tensor op, or both one scalar type
            if not any(is_tensor(a) for a in args):
                res = C.find(ts[-1])
                if any(isinstance(a, C.TVar) for a in args) and (isinstance(res, C.TVar) or is_tensor(res)):
                    return False
                self.arith_default(c)
                return True
            rule = "binop"
        if rule == "over":  # abs / sign / min / max / floordiv whose argument types were unknown (overload_undecided)
            if not any(is_tensor(a) for a in args):
                if any(isinstance(a, C.TVar) and not a.rigid for a in args):
                    return False
                self.over_default(c)
                return True
            # a tensor overload (tensor_overload's rule), applied here: a new constraint added to pending while
            # solve() runs would be dropped
            rule, data = (("same", "nosign" if data == "sign" else None) if data in ("abs", "sign")
                          else ("binop", data))
        res = self.tensor_rule(rule, data, args, pos, what)
        if res is None:
            return False
        self.unify(ts[-1], res, pos)
        return True

    def overload_undecided(self, name, ts):
        """abs / sign / min / max(...) with an argument that is still a flexible type variable which may
        turn out to be a tensor (e.g. `max(x - 1, 0)` in a function checked before x's type is known):
        deferred like arithmetic, so that the scalar typing (min / max unify their arguments, sign takes
        an int) is applied only if no argument becomes a tensor."""
        if len(ts) != (1 if name in ("abs", "sign") else 2):
            return False
        if len(ts) == 1:
            a = C.find(ts[0])
            return isinstance(a, C.TVar) and not a.rigid
        return self.undecided(ts[0], ts[1])

    def over_default(self, c):
        """The scalar meaning of a deferred abs / sign / min / max / floordiv (as the builtins type them)."""
        _, ts, (_, name), pos, what = c
        args, res = ts[:-1], ts[-1]
        if name == "sign":
            self.unify(args[0], C.INT, pos)
            self.unify(res, C.TRIT, pos)
            return
        if name == "floordiv":
            for a in args:
                self.unify(a, C.INT, pos)
            self.unify(res, C.INT, pos)
            return
        if len(args) == 2:
            self.unify(args[0], args[1], pos)
        self.allow(args[0], (C.INT, C.FLOAT, "tensor"), pos, what)
        self.unify(res, args[0], pos)

    def arith_default(self, c):
        """The scalar meaning of a deferred a op b: one type, of a kind op allows (or floats with a
        float scalar on either side)."""
        _, (a, b, res), (_, op), pos, what = c
        if op in ("+", "-", "*", "/") and {C.find(a), C.find(b)} == {C.FVEC, C.FLOAT}:
            self.unify(res, C.FVEC, pos)
            return
        self.unify(a, b, pos)
        self.unify(res, a, pos)
        self.allow(a, C.ARITH_OPS[op], pos, what)

    def default_arith(self):
        """At the end of checking: deferred a op b still undecided are scalar ops (one type)."""
        while True:
            rest = [c for c in self.pending if c[0] == "tensor" and c[2][0] in ("arith", "over")]
            if not rest:
                return
            self.pending = [c for c in self.pending if c not in rest]
            for c in rest:
                if not self.attempt(c):
                    if c[2][0] == "over":
                        self.over_default(c)
                    else:
                        self.arith_default(c)
            self.solve()

    def determined(self, env, constraints):
        """Generalization: the result of a pending tensor / arith constraint whose arguments are all
        fixed by the environment (e.g. `r * r` with r a global not checked yet) is fixed too, so it
        does not make the function generic."""
        grew = True
        while grew:
            grew = False
            for c in constraints:
                if c[0] != "tensor":
                    continue
                if all(v in env for t in c[1][:-1] for v in C.ftv(t, {})):
                    for v in C.ftv(c[1][-1], {}):
                        if v not in env:
                            env[v], grew = None, True

    def undecided(self, a, b):
        """a op b with an operand whose type is unknown yet, that might still be a tensor: a flexible
        type variable, with the other operand unknown too or a number that could broadcast."""
        a, b = C.find(a), C.find(b)
        if any(isinstance(t, C.TVar) and t.rigid for t in (a, b)):
            return False
        if isinstance(a, C.TVar) and isinstance(b, C.TVar):
            return True
        if isinstance(a, C.TVar) or isinstance(b, C.TVar):
            return (b if isinstance(a, C.TVar) else a) in (C.INT, C.FLOAT, C.TRIT)
        return False

    def maybe_tensor(self, *ts):
        """Is one of ts a tensor? An unknown type may still become one once pending constraints
        (e.g. of a generic function's instance whose arguments are now known) are solved."""
        if any(is_tensor(t) for t in ts):
            return True
        if any(isinstance(C.find(t), C.TVar) for t in ts) and self.pending:
            self.solve_in_place()
            return any(is_tensor(t) for t in ts)
        return False

    def solve_in_place(self):
        """Apply the pending constraints that are decidable now, without moving the others: the
        definition group being checked keeps its pending constraints after its mark (generalize),
        so a solved one becomes a no-op placeholder that the next solve() drops."""
        progress = True
        while progress:
            progress = False
            for i, c in enumerate(self.pending):
                if c[0] != "done" and self.attempt(c):
                    self.pending[i] = DONE
                    progress = True

    def tensor_binary(self, op, lt, rt, pos):
        """A binary operator with at least one operand known to be a tensor (or @)."""
        if op in P.COMPARISONS:
            if op not in ("==", "!="):
                raise TernError(f"'{op}' is not defined on tensors (only == and != compare whole tensors)", pos)
            self.unify(lt, rt, pos)
            return C.LOGIC
        if op == "@":
            return self.tensor_deferred("matmul", (lt, rt), None, pos, "'@'")
        if op not in BINOPS:
            raise TernError(f"'{op}' is not defined on tensors", pos)
        return self.tensor_deferred("binop", (lt, rt), op, pos, f"'{op}'")

    def tensor_overload(self, name, ts, pos):
        if name in ("abs", "sign"):
            if len(ts) != 1:
                raise TernError(f"{name}() takes 1 argument, got {len(ts)}", pos)
            return self.tensor_deferred("same", (ts[0],), "nosign" if name == "sign" else None, pos, f"{name}()")
        if len(ts) != 2:
            raise TernError(f"{name}() takes 2 arguments, got {len(ts)}", pos)
        return self.tensor_deferred("binop", tuple(ts), name, pos, f"{name}()")

    def tensor_call(self, name, args, pos):
        """The tensor builtins (FNS)."""
        what = f"{name}()"
        arity = {"tensor": 2, "zeros": 2, "load_tensor": 3, "save_tensor": 2, "clamp": 3, "cast": 2, "cast_sr": 4,
                 "rshr_sr": 4, "rshr": 2, "shl": 2, "floordiv": 2, "take": 2, "reshape": 2, "where": 3,
                 "scatter_add": 3, "rand32": 3, "assign": 2, "take_wsum": 3, "scatter_wadd": 4, "topk": 2, "rand32_at": 3, **{c: 2 for c in CMPS},
                 "shift": 3, "unfold": 3, "tconcat": 3, "bcast": 2, "sum_like": 2, "tfold": 2, "tzeros": 2,
                 "tdiag": 3, "tdiag_embed": 3, "tpad": 2, "tcrop": 2, "sjoin": 2}.get(name, 1)
        if name == "transpose" and len(args) == 2:
            arity = 2
        if len(args) != arity:
            raise TernError(f"{name}() takes {arity} argument{'s' if arity != 1 else ''}, got {len(args)}", pos)
        if name == "tensor":
            d = self.dtype_arg(args[1], what)
            return self.tensor_deferred("tlist", (self.expr(args[0]),), d, pos, what)
        if name == "zeros":
            d = self.dtype_arg(args[0], what)
            n = self.shape_arg(args[1], what)
            if d == "ptrit":
                ptrit_rank(n, what, pos)
            return TensorT(d, n)
        if name == "packed":
            self.unify(self.expr(args[0]), C.TRITS, args[0].pos)
            return TensorT("ptrit", 2)
        if name == "assign":
            self.tensor_deferred("assign", (self.expr(args[0]), self.expr(args[1])), None, pos, what)
            return C.UNIT
        if name == "load_tensor":
            self.unify(self.expr(args[0]), C.STR, args[0].pos)
            d = self.dtype_arg(args[1], what)
            if d == WIDE:
                raise TernError("load_tensor() is not defined on int128 tensors", args[1].pos)
            r = args[2]
            if not (isinstance(r, P.Literal) and type(r.value) is int and 1 <= r.value <= MAX_RANK):
                raise TernError(f"load_tensor(): the rank must be an int literal 1..{MAX_RANK}", r.pos)
            self.expr(r)
            if d == "ptrit":
                ptrit_rank(r.value, what, pos)
            return TensorT(d, r.value)
        if name == "save_tensor":
            self.unify(self.expr(args[0]), C.STR, args[0].pos)
            self.tensor_deferred("any", (self.expr(args[1]),), None, pos, what)
            return C.UNIT
        if name in ("cast", "cast_sr"):
            t = self.expr(args[0])
            d = self.dtype_arg(args[1], what)
            for a in args[2:]:
                self.unify(self.expr(a), C.INT, a.pos)
            return self.tensor_deferred(name, (t,), d, pos, what)
        if name == "reshape":
            t = self.expr(args[0])
            n = self.shape_arg(args[1], what)
            return self.tensor_deferred("reshape", (t,), n, pos, what)
        if name == "topk":
            t = self.expr(args[0])
            self.unify(self.expr(args[1]), C.INT, args[1].pos)
            return self.tensor_deferred("topk", (t,), None, pos, what)
        if name == "rand32_at":
            t = self.expr(args[0])
            for a in args[1:]:
                self.unify(self.expr(a), C.INT, a.pos)
            return self.tensor_deferred("rand_at", (t,), None, pos, what)
        if name in ("shift", "unfold", "tconcat"):
            k = 2 if name == "tconcat" else 1
            ts = [self.expr(a) for a in args[:k]]
            for a in args[k:]:
                self.unify(self.expr(a), C.INT, a.pos)
            return self.tensor_deferred("tshift" if name == "shift" else name, tuple(ts), None, pos, what)
        if name in ("zeros_like", "ones_like"):
            return self.tensor_deferred("tl_like", (self.expr(args[0]),), name, pos, what)
        if name in ("bcast", "sum_like"):
            return self.tensor_deferred("tl_shape", (self.expr(args[0]), self.expr(args[1])), name, pos, what)
        if name in ("tpad", "tcrop"):
            t = self.expr(args[0])
            n = self.shape_arg(args[1], what)
            return self.tensor_deferred("tl_pad", (t,), n, pos, what)
        if name == "sjoin":
            return self.tensor_deferred("tl_join", (self.expr(args[0]), self.expr(args[1])), None, pos, what)
        if name in ("tdiag", "tdiag_embed"):
            t = self.expr(args[0])
            for a in args[1:]:
                self.unify(self.expr(a), C.INT, a.pos)
            return self.tensor_deferred("tl_diag", (t,), name, pos, what)
        if name == "tfold":
            t = self.expr(args[0])
            self.unify(self.expr(args[1]), C.INT, args[1].pos)
            return self.tensor_deferred("tl_fold", (t,), None, pos, what)
        if name == "trange":
            self.unify(self.expr(args[0]), C.INT, args[0].pos)
            return TensorT("int64", 1)
        if name == "tzeros":
            t = self.expr(args[0])
            n = self.shape_arg(args[1], what)
            return self.tensor_deferred("tl_zeros", (t,), n, pos, what)
        if name in FMATH or name in ("relu", "step", "widen", "tmean"):
            return self.tensor_deferred("tl1", (self.expr(args[0]),), name, pos, what)
        if name == "rand32":
            n = self.shape_arg(args[0], what)
            for a in args[1:]:
                self.unify(self.expr(a), C.INT, a.pos)
            return TensorT("int64", n)
        if name == "transpose":
            t = self.expr(args[0])
            n = None
            if len(args) == 2:
                n = self.shape_arg(args[1], what)
            return self.tensor_deferred("transpose", (t,), n, pos, what)
        if name == "clamp":
            t = self.expr(args[0])
            return self.tensor_deferred("clamp", (t, self.expr(args[1]), self.expr(args[2])), None, pos, what)
        if name == "rshr_sr":
            t = self.expr(args[0])
            for a in args[1:]:
                self.unify(self.expr(a), C.INT, a.pos)
            return self.tensor_deferred("same", (t,), "narrow", pos, what)
        ts = [self.expr(a) for a in args]
        if name in CMPS:
            return self.tensor_deferred("cmp", tuple(ts), name, pos, what)
        if name == "where":
            return self.tensor_deferred("where", tuple(ts), None, pos, what)
        if name in ("isqrt", "bitlen", "iexp"):
            return self.tensor_deferred("same", tuple(ts), "narrow" if name == "iexp" else "int", pos, what)
        if name == "scatter_add":
            return self.tensor_deferred("scatter", tuple(ts), None, pos, what)
        if name in ("take_wsum", "scatter_wadd"):
            return self.tensor_deferred("wsum", tuple(ts), name, pos, what)
        if name in ("rshr", "shl"):
            return self.tensor_deferred("shift", tuple(ts), None, pos, what)
        if name == "floordiv":  # on tensors (a scalar operand broadcasts), or on two ints
            if self.maybe_tensor(*ts):
                return self.tensor_deferred("binop", tuple(ts), "floordiv", pos, what)
            if self.undecided(ts[0], ts[1]):  # e.g. floordiv(n, 2) with n's type not known yet
                return self.tensor_deferred("over", tuple(ts), "floordiv", pos, what)
            for a, t in zip(args, ts):
                self.unify(t, C.INT, a.pos)
            return C.INT
        if name == "take":
            return self.tensor_deferred("take", tuple(ts), None, pos, what)
        if name in REDUCE:
            return self.tensor_deferred("reduce", tuple(ts), name, pos, what)
        if name == "tensor_of":
            return self.tensor_deferred("tensor_of", tuple(ts), None, pos, what)
        if name in ("to_ints", "to_floats", "to_trits"):
            return self.tensor_deferred("to", tuple(ts), name, pos, what)
        if name == "shape":
            self.tensor_deferred("any", tuple(ts), None, pos, what)
            return C.ListT(C.INT)
        if name == "contiguous":
            return self.tensor_deferred("same", tuple(ts), None, pos, what)
        raise TernError(f"undefined function {name!r}", pos)

    def dtype_arg(self, node, what):
        if not (isinstance(node, P.Literal) and isinstance(node.value, str) and is_dtype(node.value)):
            raise TernError(f"{what}: the dtype must be a string literal: \"trit\", \"ptrit\", \"int8\", \"int16\", "
                            f"\"int32\", \"int64\", \"int128\", \"q1\"..\"q31\", \"float32\" or \"float64\"", node.pos)
        self.expr(node)
        return node.value

    def shape_arg(self, node, what):
        if not isinstance(node, P.ListLit) or not 1 <= len(node.items) <= MAX_RANK:
            raise TernError(f"{what}: the shape must be a list literal of 1..{MAX_RANK} ints, like [rows, cols] "
                            f"(its length is the rank)", node.pos)
        self.unify(self.expr(node), C.ListT(C.INT), node.pos)
        return len(node.items)

    # -- the rules
    def tensor_rule(self, rule, data, args, pos, what):
        if rule not in ("any", "transpose", "to", "cast", "assign", "matmul"):
            args = [as_trit(a) for a in args]  # ptrit operands are read as trit tensors (results are trit)
        infos = [tinfo(a) for a in args]
        if rule == "cmp":  # the operand rules of a binary op; a 0 / 1 trit result
            res = self.tensor_rule("binop", data, args, pos, what)
            return None if res is None else TensorT("trit", tinfo(res)[1])
        if rule == "where":
            m, a, b = args
            if isinstance(m, C.TVar):
                return None
            if infos[0] is None or is_float(infos[0][0]):
                raise TernError(f"{what}: the mask must be an integer tensor, got {C.show_type(m)}", pos)
            if infos[1] is None and infos[2] is None and not (isinstance(a, C.TVar) or isinstance(b, C.TVar)):
                raise TernError(f"{what}: one of the two values must be a tensor (a 0 / 1 mask as numbers: "
                                f"cast(mask, \"int64\"))", pos)
            res = self.tensor_rule("binop", "where", [a, b], pos, what)
            return None if res is None else TensorT(tinfo(res)[0], max(tinfo(res)[1], infos[0][1]))
        if rule in ("binop",):
            a, b = args
            ia, ib = infos
            if ia is None and ib is None:
                if isinstance(a, C.TVar) or isinstance(b, C.TVar):
                    return None
                raise TernError(f"{what} is not defined on {C.show_type(a)} and {C.show_type(b)}", pos)
            if ia is not None and ib is not None:
                if ia[0] != ib[0]:
                    raise TernError(f"{what} between {a} and {b}: dtypes differ (convert with cast)", pos)
                d, r = ia[0], max(ia[1], ib[1])
            else:
                info, other = (ia, b) if ia is not None else (ib, a)
                if isinstance(other, C.TVar):
                    return None
                if other != elem(info[0]):
                    raise TernError(f"{what} between {C.show_type(a)} and {C.show_type(b)} (a scalar operand must be "
                                    f"{C.show_type(elem(info[0]))}, the element type)", pos)
                d, r = info
            if data in ("&", "|") and d != "trit":
                raise TernError(f"{what} on tensors needs dtype trit, got {d}", pos)
            if data == "floordiv" and is_float(d):
                raise TernError(f"floordiv() needs integer tensors, got {TensorT(d, r)}", pos)
            return TensorT(d, r)
        if any(isinstance(a, C.TVar) for a in args) and rule != "clamp":
            return None
        if rule != "clamp":
            for a, i in zip(args, infos):
                if i is None and rule not in ("shift", "tensor_of", "tlist") and a is args[0]:
                    raise TernError(f"{what} needs a tensor, got {C.show_type(a)}", pos)
        if rule == "any":
            return C.UNIT
        if rule == "same":
            d, _ = infos[0]
            if data in ("int", "narrow") and is_float(d):
                raise TernError(f"{what} needs an integer tensor, got {args[0]}", pos)
            if data == "narrow" and d == WIDE:
                raise TernError(f"{what} is not defined on int128 tensors", pos)
            if data == "nosign" and qbits(d):
                raise TernError(f"{what} is not defined on {d} tensors", pos)
            return args[0]
        if rule == "clamp":
            if isinstance(args[0], C.TVar):
                return None
            if infos[0] is None:
                raise TernError(f"{what} needs a tensor, got {C.show_type(args[0])}", pos)
            e = elem(infos[0][0])
            self.unify(args[1], e, pos)
            self.unify(args[2], e, pos)
            return args[0]
        if rule == "matmul":
            (da, ra), (db, rb) = infos
            d = matmul_dtype(da, db)
            if d is None:
                raise TernError(f"'@' between {args[0]} and {args[1]} (integer dtypes give int64; floats need the "
                                f"same dtype; cast qN first)", pos)
            if ra == 1 and rb == 1:
                return elem(d)
            r = ra - 1 if rb == 1 else rb - 1 if ra == 1 else max(ra, rb)
            return TensorT(d, r)
        if rule == "reshape":
            return TensorT(infos[0][0], data)
        if rule == "transpose":
            if data is not None and data != infos[0][1]:
                raise TernError(f"transpose(): the permutation has {data} axes, the tensor {infos[0][1]}", pos)
            return args[0]
        if rule == "shift":
            t, s = infos
            if t is None:
                raise TernError(f"{what} needs an integer tensor, got {C.show_type(args[0])}", pos)
            if is_float(t[0]):
                raise TernError(f"{what} needs an integer tensor, got {args[0]}", pos)
            if s is None:
                if args[1] != C.INT:
                    raise TernError(f"{what}: the shift must be an int or an integer tensor, got "
                                    f"{C.show_type(args[1])}", pos)
                return args[0]
            if is_float(s[0]):
                raise TernError(f"{what}: the shift must be an int or an integer tensor, got {args[1]}", pos)
            return TensorT(t[0], max(t[1], s[1]))
        if rule == "tl1":  # one-tensor ops of tensor logic: float functions, relu, step, widen, tmean
            if isinstance(args[0], C.TVar):
                return None
            i = infos[0]
            if i is None:
                raise TernError(f"{what} needs a tensor, got {C.show_type(args[0])}", pos)
            d, r = i
            if data in FMATH:
                if not is_float(d):
                    raise TernError(f"{data}(): needs a float tensor, got {args[0]} (convert with cast(t, \"float64\"))",
                                    pos)
                return args[0]
            if data == "step":
                return TensorT("trit", r)
            if d == WIDE or (data == "widen" and qbits(d)):
                raise TernError(f"{what} is not defined on {d} tensors", pos)
            if data == "relu":
                return args[0]
            if data == "widen":
                return args[0] if is_float(d) else TensorT("int64", r)
            rd = d if is_float(d) else "int64"  # tmean
            return elem(rd) if r == 1 else TensorT(rd, r - 1)
        if rule == "tl_like":
            return args[0]
        if rule == "tl_zeros":
            return TensorT(infos[0][0], data)
        if rule == "tl_pad":
            if infos[0][1] != data:
                raise TernError(f"{what}: the shape has {data} entries, the tensor's rank is {infos[0][1]}", pos)
            return args[0]
        if rule == "tl_join":
            for a, i in zip(args, infos):
                if i is None or i[1] != 1 or is_float(i[0]) or i[0] == WIDE:
                    raise TernError(f"sjoin(): the keys must be rank-1 integer tensors, got {C.show_type(a)}", pos)
            return TensorT("int64", 2)
        if rule == "tl_diag":
            d, r = infos[0]
            if data == "tdiag":
                if r < 2:
                    raise TernError(f"tdiag() needs a tensor of rank >= 2, got {args[0]}", pos)
                return TensorT(d, r - 1)
            if r + 1 > MAX_RANK:
                raise TernError(f"tdiag_embed(): result rank above {MAX_RANK}", pos)
            return TensorT(d, r + 1)
        if rule == "tl_fold":
            if infos[0][1] < 2:
                raise TernError(f"tfold() needs a tensor of rank >= 2, got {args[0]}", pos)
            if infos[0][0] == WIDE:
                raise TernError("tfold() is not defined on int128 tensors", pos)
            return TensorT(infos[0][0], infos[0][1] - 1)
        if rule == "tl_shape":  # bcast(t, like) / sum_like(t, like): t's dtype, like's rank
            if infos[1] is None:
                raise TernError(f"{what} needs a tensor, got {C.show_type(args[1])}", pos)
            if data == "bcast" and infos[0][1] > infos[1][1]:
                raise TernError(f"bcast(): cannot broadcast a rank-{infos[0][1]} tensor to rank {infos[1][1]}", pos)
            if data == "sum_like" and infos[0][1] < infos[1][1]:
                raise TernError(f"sum_like(): cannot sum a rank-{infos[0][1]} tensor down to rank {infos[1][1]}", pos)
            if data == "sum_like" and infos[0][0] == WIDE:
                raise TernError("sum_like() is not defined on int128 tensors", pos)
            return TensorT(infos[0][0], infos[1][1])
        if rule in ("tshift", "unfold"):  # shift(t, axis, k), unfold(t, axis, k) (ptrit: read as trit)
            if isinstance(args[0], C.TVar):
                return None
            if infos[0] is None:
                raise TernError(f"{what} needs a tensor, got {C.show_type(args[0])}", pos)
            if rule == "unfold":
                if infos[0][1] + 1 > MAX_RANK:
                    raise TernError(f"unfold(): result rank above {MAX_RANK}", pos)
                return TensorT(infos[0][0], infos[0][1] + 1)
            return args[0]
        if rule == "tconcat":
            if any(isinstance(a, C.TVar) for a in args):
                return None
            for a, i in zip(args, infos):
                if i is None:
                    raise TernError(f"{what} needs tensors, got {C.show_type(a)}", pos)
            if infos[0][0] != infos[1][0]:
                raise TernError(f"{what} between {args[0]} and {args[1]}: dtypes differ (convert with cast)", pos)
            if infos[0][1] != infos[1][1]:
                raise TernError(f"{what} between {args[0]} and {args[1]}: ranks differ", pos)
            return args[0]
        if rule == "topk":
            if isinstance(args[0], C.TVar):
                return None
            i = infos[0]
            if i is None or is_float(i[0]) or i[0] == WIDE:
                raise TernError(f"topk(): needs an integer tensor (not int128), got {C.show_type(args[0])}", pos)
            return TensorT("int64", i[1])
        if rule == "rand_at":
            if isinstance(args[0], C.TVar):
                return None
            i = infos[0]
            if i is None or is_float(i[0]) or i[0] == WIDE:
                raise TernError(f"rand32_at(): indices must be an integer tensor (not int128), got {C.show_type(args[0])}",
                                pos)
            return TensorT("int64", i[1])
        if rule == "wsum":
            if any(isinstance(a, C.TVar) for a in args):
                return None
            names = ("table" if data == "take_wsum" else "t", "indices", "weights", "src")
            for k, info in enumerate(infos):
                if info is None or is_float(info[0]) or info[0] == WIDE or info[1] != 2:
                    raise TernError(f"{data}(): {names[k]} must be a rank-2 integer tensor (not int128), got "
                                    f"{C.show_type(args[k])}", pos)
            return TensorT("int64", 2) if data == "take_wsum" else args[0]
        if rule == "scatter":
            (dt, rt), i, sv = infos
            if i is None or is_float(i[0]):
                raise TernError(f"scatter_add(): indices must be an integer tensor, got {C.show_type(args[1])}", pos)
            if dt == WIDE:
                raise TernError("scatter_add() is not defined on int128 tensors", pos)
            if i[0] == WIDE:
                raise TernError(f"scatter_add(): indices must be an integer tensor (not int128), got {args[1]}", pos)
            if sv is None or sv[0] != dt:
                raise TernError(f"scatter_add() between {args[0]} and {C.show_type(args[2])}: dtypes differ "
                                f"(convert with cast)", pos)
            if sv[1] != i[1] + rt - 1:
                raise TernError(f"scatter_add(): src must have rank {i[1] + rt - 1} (rank(idx) + rank(t) - 1), "
                                f"got {sv[1]}", pos)
            return args[0]
        if rule == "take":
            (dt, rt), i = infos
            if i is None or is_float(i[0]) or i[0] == WIDE:
                raise TernError(f"take(): indices must be an integer tensor (not int128), got {C.show_type(args[1])}",
                                pos)
            r = i[1] + rt - 1
            if r > MAX_RANK:
                raise TernError(f"take(): result rank above {MAX_RANK}", pos)
            return TensorT(dt, r)
        if rule == "cast":
            if data == "ptrit":
                ptrit_rank(infos[0][1], what, pos)
            d = infos[0][0]
            if WIDE in (d, data) and (is_float(d) or is_float(data) or qbits(d) or qbits(data)):
                raise TernError(f"cast(): int128 converts only to and from the integer dtypes (trit, int8 ... int64), "
                                f"got {d} to {data}", pos)
            return TensorT(data, infos[0][1])
        if rule == "assign":
            (dd, rd), src = infos[0], args[1]
            if infos[1] is None:
                self.unify(src, elem(dd), pos)
            elif not (infos[1][0] == dd or {infos[1][0], dd} == {"trit", "ptrit"}):
                raise TernError(f"{what} between {args[0]} and {src}: dtypes differ (convert with cast)", pos)
            return C.UNIT
        if rule == "cast_sr":
            d, r = infos[0]
            if not is_float(d) or is_float(data) or data == WIDE:
                raise TernError(f"cast_sr() converts a float tensor to an integer dtype, got {args[0]} to {data}", pos)
            return TensorT(data, r)
        if rule == "reduce":
            d, r = infos[0]
            rd = d if data in ("tmax", "tmin") or (data == "tsum" and d == WIDE) else \
                "int64" if (data == "targmax" or not is_float(d)) else d
            return elem(rd) if r == 1 else TensorT(rd, r - 1)
        if rule == "tensor_of":
            t = args[0]
            m = {C.INTS: ("int64", 1), C.FVEC: ("float64", 1), C.TRITS: ("trit", 2), C.TVEC: ("trit", 1)}
            if t not in m:
                raise TernError(f"tensor_of() needs ints, floats, trits or a tvec, got {C.show_type(t)}", pos)
            return TensorT(*m[t])
        if rule == "to":
            d, r = infos[0]
            if data == "to_ints" and not is_float(d) and d != WIDE:
                return C.INTS
            if data == "to_floats" and is_float(d):
                return C.FVEC
            if data == "to_trits" and d in ("trit", "ptrit") and r in (1, 2):
                return C.TRITS if r == 2 else C.TVEC
            raise TernError(f"{what} is not defined on {args[0]}", pos)
        if rule == "tlist":
            t, depth = args[0], 0
            while C.kind(t) == "list":
                depth += 1
                t = C.find(t[1])
            if isinstance(t, C.TVar):
                return None
            if depth == 0 or t not in (C.INT, C.FLOAT, C.TRIT):
                raise TernError(f"tensor() needs a list (of lists ...) of int, float or trit, got "
                                f"{C.show_type(args[0])}", pos)
            if depth > MAX_RANK:
                raise TernError(f"tensor(): rank above {MAX_RANK}", pos)
            if data == "ptrit":
                ptrit_rank(depth, what, pos)
            return TensorT(data, depth)
        raise TernError(f"internal: unknown tensor rule {rule}", pos)


class TensorGen:
    """Lowering of tensor expressions to rt_tensor.c calls."""

    def tcall(self, symbol, items):
        """Evaluate items left to right into x0.. and call symbol. An item is a node, ("imm", value),
        or ("scalar", node, dtype): a scalar made a rank-0 tensor of that dtype."""
        slots = []
        aware = PTRIT_AWARE.get(symbol, ())
        for i, it in enumerate(items):
            if isinstance(it, P.Node):
                self.expr(it)
                if i not in aware:
                    self.unpack_ptrit(it)
                self.push()
                slots.append(True)
            elif it[0] == "scalar":
                self.scalar_tensor(it[1], it[2])
                self.push()
                slots.append(True)
            else:
                slots.append(False)
        n = sum(slots)
        k = n
        for i in reversed(range(len(items))):
            if slots[i]:
                k -= 1
                self.emit(f"ldr x{i}, [sp, #{16 * (n - 1 - k)}]")
        if n:
            self.emit(f"add sp, sp, #{16 * n}")
        for i, it in enumerate(items):
            if not slots[i]:
                self.emit(*C.mov_imm(f"x{i}", it[1]))
        self.emit(f"bl {symbol}")

    def unpack_ptrit(self, node):
        """x0 holds node's value: a ptrit tensor is decoded to the trit tensor the operation reads."""
        info = tinfo(self.type(node)) if id(node) in self.ck.types else None
        if info is not None and info[0] == "ptrit":
            self.emit("bl _rt_t_unpack")

    def scalar_tensor(self, node, d):
        if d == "ptrit":
            d = "trit"
        self.expr(node)
        self.emit(*C.mov_imm("x1", code(d)), *C.mov_imm("x2", 1 if self.type(node) == C.FLOAT else 0),
                  "bl _rt_t_scalar")

    def toperand(self, node, d):
        return node if is_tensor(self.type(node)) else ("scalar", node, d)

    def tensor_binary(self, op, left, right, rtype):
        lt, rt = self.type(left), self.type(right)
        if op in ("==", "!="):
            self.tcall("_rt_t_eq", [left, right])
            if op == "!=":
                self.emit("neg x0, x0")
            return
        if op == "@":
            self.tcall("_rt_t_matmul", [left, right])
            return
        d = (tinfo(lt) or tinfo(rt))[0]
        self.tcall("_rt_t_binary", [self.toperand(left, d), self.toperand(right, d), ("imm", BINOPS[op])])

    def tensor_unary(self, op, operand):
        self.tcall("_rt_t_unary", [operand, ("imm", 0 if op == "-" else 1)])

    def tensor_index(self, obj, index):
        d, r = tinfo(self.type(obj))
        self.tcall("_rt_t_get" if r == 1 else "_rt_t_row", [obj, index])

    def tensor_set(self, obj, index, value):
        d, r = tinfo(self.type(obj))
        if r == 1:
            self.tcall("_rt_t_set", [obj, index, value, ("imm", 1 if is_float(d) else 0)])
        else:
            self.tcall("_rt_t_setrow", [obj, index, value])

    def tensor_builtin(self, name, args):
        ts = [self.type(a) for a in args]
        if name in ("abs", "sign", "isqrt", "bitlen", "iexp"):
            return self.tcall("_rt_t_unary", [args[0], ("imm", UNARY_F[name] - F_NEG)])
        if name in CMPS:
            d = (tinfo(ts[0]) or tinfo(ts[1]))[0]
            sd = cmp_scalar_dtype(d)
            return self.tcall("_rt_t_compare", [self.toperand(args[0], sd), self.toperand(args[1], sd),
                                                ("imm", CMP_CODES[name])])
        if name == "where":
            d = (tinfo(ts[1]) or tinfo(ts[2]))[0]
            return self.tcall("_rt_t_where", [args[0], self.toperand(args[1], d), self.toperand(args[2], d)])
        if name in ("min", "max", "floordiv"):
            d = (tinfo(ts[0]) or tinfo(ts[1]))[0]
            return self.tcall("_rt_t_binary", [self.toperand(args[0], d), self.toperand(args[1], d),
                                               ("imm", BINOPS[name])])
        if name == "len":
            return self.tcall("_rt_t_len", [args[0]])
        if name == "assign":
            if not is_tensor(ts[1]):
                self.tcall("_rt_t_assign", [args[0], ("scalar", args[1], tinfo(ts[0])[0])])
            else:
                self.tcall("_rt_t_assign", [args[0], args[1]])
            return self.emit("mov x0, #0")
        if name == "tensor_of":
            kind = {C.INTS: 0, C.FVEC: 1, C.TRITS: 2, C.TVEC: 3}[ts[0]]
            return self.tcall("_rt_t_tensor_of", [args[0], ("imm", kind)])
        if name == "tensor":
            d = args[1].value
            t, depth = ts[0], 0
            while C.kind(t) == "list":
                depth += 1
                t = t[1]
            return self.tcall("_rt_t_from_list", [args[0], ("imm", depth), ("imm", code(d)),
                                                  ("imm", 1 if t == C.FLOAT else 0)])
        if name == "zeros":
            return self.tcall("_rt_t_zeros", [("imm", code(args[0].value)), args[1]])
        if name == "load_tensor":
            return self.tcall("_rt_t_load", [args[0], ("imm", code(args[1].value)), ("imm", args[2].value)])
        if name == "save_tensor":
            self.tcall("_rt_t_save", [args[0], args[1]])
            return self.emit("mov x0, #0")
        if name == "cast":
            mc = self.matmul_cast(args)
            if mc:  # cast(a @ b, d): the product stored as d directly (rt_t_matmul_to), errors at the '@'
                old = self.at(args[0].pos)
                self.tcall("_rt_t_matmul_to", [mc.left, mc.right, ("imm", code(args[1].value))])
                self.pos = old
                return
            return self.tcall("_rt_t_cast", [args[0], ("imm", code(args[1].value))])
        if name == "cast_sr":
            return self.tcall("_rt_t_cast_sr", [args[0], ("imm", code(args[1].value)), args[2], args[3]])
        if name == "rshr_sr":
            return self.tcall("_rt_t_rshr_sr", [args[0], args[1], args[2], args[3]])
        if name in ("rshr", "shl"):
            sym = "_rt_t_rshr" if name == "rshr" else "_rt_t_shl"
            if is_tensor(ts[1]):
                return self.tcall(sym, [args[0], args[1]])
            return self.tcall(sym, [args[0], ("scalar", args[1], "int64")])
        if name == "clamp":
            d = tinfo(ts[0])[0]
            return self.tcall("_rt_t_clamp", [args[0], ("scalar", args[1], d), ("scalar", args[2], d)])
        if name == "reshape":
            return self.tcall("_rt_t_reshape", [args[0], args[1]])
        if name == "transpose":
            return self.tcall("_rt_t_transpose", [args[0], args[1] if len(args) == 2 else ("imm", 0)])
        if name in REDUCE:
            return self.tcall("_rt_t_reduce", [args[0], ("imm", REDUCE[name])])
        if name in FMATH:
            return self.tcall("_rt_t_fmath", [args[0], ("imm", FMATH.index(name))])
        return self.tcall("_rt_t_" + name, list(args))  # take, contiguous, shape, tensor_of, to_*, relu, step, widen,
        # tmean, shift, unfold, tconcat  # take, contiguous, shape, tensor_of, to_*

    def matmul_cast(self, args):
        """The `@` node of cast(a @ b, d) with an integer product and d a narrower integer dtype (trit, int8,
        int16, int32), else None: compiled as one call that stores the exact product saturated to d."""
        if len(args) != 2 or not isinstance(args[0], P.Binary) or args[0].op != "@":
            return None
        if not (isinstance(args[1], P.Literal) and args[1].value in ("trit", "int8", "int16", "int32")):
            return None
        info = tinfo(self.type(args[0])) if id(args[0]) in self.ck.types else None
        return args[0] if info is not None and info[0] == "int64" else None

    # -- fusion: a tree of elementwise tensor ops becomes one pass (rt_t_fused, tern/rt_tensor.c)
    FUSE_MAX = 64  # inputs + instructions (rt_tensor.c FMAX)

    def fuse_kind(self, node):
        """(kind, code, operand nodes) if node is a fusable elementwise tensor op, else None."""
        if not isinstance(node, (P.Binary, P.Unary, P.Call)) or id(node) not in self.ck.types:
            return None
        if not is_tensor(self.type(node)):
            return None
        k = self.fuse_kind1(node)
        if k is not None and any(tinfo(self.type(n))[0] == WIDE for n in [node, *k[2]]
                                 if isinstance(n, P.Node) and is_tensor(self.type(n))):
            return None  # int128 runs op by op (rt_tensor.c wide_*)
        return k

    def fuse_kind1(self, node):
        match node:
            case P.Binary(op=op, left=left, right=right) if op in ("+", "-", "*", "/", "&", "|"):
                return ("bin", BINOPS[op], [left, right])
            case P.Unary(op=op, operand=operand):
                return ("un", UNARY_F[op], [operand])
            case P.Call(func=P.Name(name=name), args=args) if (
                    name not in self.ck.funcs and self.resolve(name) is None):
                if name in ("abs", "sign", "isqrt", "bitlen", "iexp") and len(args) == 1:
                    return ("un", UNARY_F[name], args)
                if name in CMPS and len(args) == 2:
                    return ("cmp", F_LT + CMP_CODES[name], args)
                if name == "where" and len(args) == 3:
                    return ("where", F_WHERE, args)
                if name in ("min", "max", "floordiv") and len(args) == 2:
                    return ("bin", BINOPS[name], args)
                if name == "clamp":
                    return ("clamp", F_CLAMP, args)
                if name in ("rshr", "shl"):
                    return ("shift", F_RSHR if name == "rshr" else F_SHL, args)
                if name == "cast":
                    if self.matmul_cast(args) or args[1].value == "ptrit":  # a leaf: one call
                        return None
                    return ("cast", F_CAST, args[:1])
        return None

    def maybe_fuse_reduce(self, node):
        """tsum / tmax / tmin of an elementwise tensor expression: one fused pass that folds every row as it
        computes it (rt_t_fused_reduce), without materializing the elementwise result."""
        if FUSE_OFF:
            return False
        match node:
            case P.Call(func=P.Name(name=name), args=[arg]) if (
                    name in ("tsum", "tmax", "tmin") and name not in self.ck.funcs and self.resolve(name) is None):
                wide = self.wide_sum_arg(name, arg)
                if wide is not None:  # tsum(cast(x, "int128")): x's rows summed exactly into int128
                    if self.fuse_kind(wide) is not None:
                        return self.maybe_fuse(wide, (REDUCE_WIDE, tinfo(self.type(wide))[1] == 1, node))
                    self.tcall("_rt_t_reduce", [wide, ("imm", REDUCE_WIDE)])
                    return True
                if self.fuse_kind(arg) is None:
                    return False
                return self.maybe_fuse(arg, (REDUCE[name], tinfo(self.type(arg))[1] == 1, node))
        return False

    def wide_sum_arg(self, name, arg):
        """x of tsum(cast(x, "int128")) with x of a narrower integer dtype, else None."""
        match arg:
            case P.Call(func=P.Name(name="cast"), args=[x, P.Literal(value="int128")]) if (
                    name == "tsum" and "cast" not in self.ck.funcs and self.resolve("cast") is None):
                info = tinfo(self.type(x)) if id(x) in self.ck.types else None
                if info is not None and info[0] in ("trit", "int8", "int16", "int32", "int64"):
                    return x
        return None

    def is_rand(self, n):
        """A call of the builtin rand32: a virtual input of a fused pass (rt_t_rand_lazy), never materialized."""
        return (isinstance(n, P.Call) and isinstance(n.func, P.Name) and n.func.name == "rand32" and len(n.args) == 3
                and "rand32" not in self.ck.funcs and self.resolve("rand32") is None and id(n) in self.ck.types)

    def maybe_fuse(self, node, red=None):
        """Compile node as one fused pass if it is a tree of at least two elementwise tensor ops (a rand32 counts
        as one; with red = (reduction code, rank-1 argument?, the reduction's node): of at least one, then
        reduced)."""
        if FUSE_OFF:
            return False
        k = self.fuse_kind(node)
        if k is None or (red is None and not any(self.fuse_kind(a) or self.is_rand(a) for a in k[2]
                                                 if isinstance(a, P.Node))):
            return False
        b = FuseBuild(self, {})
        top = b.value(node, None)
        if top[0] != "t":
            return False
        words = b.words()
        label = f"_tfz{len(self.copy_rows)}"
        self.copy_rows.append((label, words))
        last = len(b.leaves) + len(b.ins) - 1
        kout = [(FO_NEW, last, words[-5])] if red is None else [(FO_RED, last, red[0])]
        self.fzk[label] = fzk.kernel_c(f"tfzk{label[4:]}", words, kout, b.scalar_leaves())
        for leaf in b.leaves:
            self.emit_leaf(leaf)
        n_in = len(b.leaves)
        done = self.new_label("fused")
        if red is None:
            self.emit(f"adrp x0, {label}@PAGE", f"add x0, x0, {label}@PAGEOFF", "mov x1, sp", "bl _rt_t_fused",
                      f"cbnz x0, {done}")
        else:
            unfused = self.new_label("unfused")
            self.emit(f"adrp x0, {label}@PAGE", f"add x0, x0, {label}@PAGEOFF", "mov x1, sp",
                      *C.mov_imm("x2", red[0]), "bl _rt_t_fused_reduce", f"cbz x0, {unfused}",
                      *(["bl _rt_t_first"] if red[1] else []), f"b {done}")
            self.label(unfused)
        # fallback (an error, or an empty result): the same ops one by one, each at its own position,
        # so a failure is reported exactly as without fusion
        self.unfused_ops(b, [])
        self.emit(f"ldr x0, [sp], #16")  # the last op's result
        self.emit(f"add sp, sp, #{16 * (len(b.ins) - 1)}")
        if red is not None:  # then the reduction, also at its own position
            old = self.at(red[2].pos)
            self.emit(*C.mov_imm("x1", red[0]), "bl _rt_t_reduce")
            self.pos = old
        self.label(done)
        self.emit(f"add sp, sp, #{16 * n_in}")
        return True

    def emit_leaf(self, leaf):
        """Evaluate a leaf of a fused program and push it (its stack slot)."""
        n, sd, kind = leaf
        if kind == "rand":
            old = self.at(n.pos)
            self.tcall("_rt_t_rand_lazy", list(n.args))
            self.pos = old
        elif kind == "dst":  # an assign's destination: as it is (a ptrit one is written in place)
            self.expr(n)
        elif sd is None:
            self.expr(n)  # (a ptrit leaf is read in place: rt_tensor.c gather_pk; unfused_ops decodes it)
        else:
            self.scalar_tensor(n, sd)
        self.push()

    def unfused_ops(self, b, stores):
        """The fused program b op by op from its stacked leaves (rand32 ones materialized first), pushing every
        result; stores: (mark, dst leaf, value ref, assign node), run (rt_t_assign) before instruction mark."""
        n_in = len(b.leaves)
        for i, (n, _, kind) in enumerate(b.leaves):
            if kind == "rand":
                off = 16 * (n_in - 1 - i)
                self.emit(f"ldr x0, [sp, #{off}]", "bl _rt_t_rand_mat", f"str x0, [sp, #{off}]")
        depth = n_in

        def load(ref, reg, extra=0):
            pos = b.slot(ref)  # stack slot index from the bottom (leaves first, then temps)
            self.emit(f"ldr {reg}, [sp, #{16 * (depth + extra - 1 - pos)}]")

        def packed_leaf(ref):  # a ptrit leaf read by the ops (not a store's destination)
            if ref is None or ref[0] != "in":
                return False
            n, sd, kind = b.leaves[ref[1]]
            return kind is None and sd is None and tinfo(self.type(n))[0] == "ptrit"

        def load_operands(refs):
            # the ops read a ptrit leaf as trits: decoded (a copy) when the op runs, so it sees the stores
            # before it in the block; decoded copies are pushed until every operand is loaded
            pk = [(ref, reg) for ref, reg in refs if packed_leaf(ref)]
            for k, (ref, _) in enumerate(pk):
                load(ref, "x0", k)
                self.emit("bl _rt_t_unpack", "str x0, [sp, #-16]!")
            for ref, reg in refs:
                if not packed_leaf(ref):
                    load(ref, reg, len(pk))
            for ref, reg in reversed(pk):
                self.emit(f"ldr {reg}, [sp], #16")

        def store(dst, ref, node):
            old = self.at(node.pos)
            load_operands([(("in", dst), "x0"), (ref, "x1")])
            self.emit("bl _rt_t_assign")
            self.pos = old
        for q, (op, d, a, b_, c, src, n) in enumerate(b.ins):
            for mark, dst, ref, node in stores:
                if mark == q:
                    store(dst, ref, node)
            old = self.at(n.pos)
            load_operands([(ref, reg) for ref, reg in ((a, "x0"), (b_, "x1"), (c, "x2")) if ref is not None])
            if op in BINOPS.values():
                self.emit(*C.mov_imm("x2", op), "bl _rt_t_binary")
            elif op in UNARY_F.values():
                self.emit(*C.mov_imm("x1", op - F_NEG), "bl _rt_t_unary")
            elif op == F_CLAMP:
                self.emit("bl _rt_t_clamp")
            elif op == F_WHERE:
                self.emit("bl _rt_t_where")
            elif op >= F_LT:
                self.emit(*C.mov_imm("x2", op - F_LT), "bl _rt_t_compare")
            elif op in (F_RSHR, F_SHL):
                self.emit("bl _rt_t_rshr" if op == F_RSHR else "bl _rt_t_shl")
            else:
                self.emit(*C.mov_imm("x1", d), "bl _rt_t_cast")
            self.pos = old
            self.push()
            depth += 1
        for mark, dst, ref, node in stores:
            if mark == len(b.ins):
                store(dst, ref, node)
        return depth

    # -- `fused { ... }`: several outputs (new tensors, stores, reductions) from one pass (rt_t_fused_multi)
    def fused_block(self, node):
        """Compile a `fused { lets; assign(dst, v)...; value }` block as one pass if it has elementwise tensor work;
        else False (compiled as an ordinary block, which means the same: the interpreter runs it so)."""
        if FUSE_OFF or not node.stmts:
            return False
        plan = self.fused_plan(node)
        if plan is None:
            return False
        b, stmts, outs, stores, final = plan
        words = b.words()
        prog = list(words)
        words += [len(outs)]
        for o in outs:
            words += [o["kind"], b.slot(o["ref"]), o["arg"], o.get("mark", 0)]
        label = f"_tfz{len(self.copy_rows)}"
        self.copy_rows.append((label, words))
        kout = [(o["kind"], b.slot(o["ref"]), prog[2 + o["arg"]] if o["kind"] == FO_STORE else o["arg"]) for o in outs]
        self.fzk[label] = fzk.kernel_c(f"tfzk{label[4:]}", prog, kout, b.scalar_leaves())
        self.push_scope()
        # the statements in order: ordinary lets bound, the leaves of the fused ones evaluated and pushed
        for s, leaves in stmts:
            if leaves is None:
                self.stmt(s)
            for leaf in leaves or ():
                self.emit_leaf(leaf)
        n_in, n_out = len(b.leaves), len(outs)
        wheres = [self.declare(f"%fz{len(self.copy_rows)}_{i}") for i in range(n_out)]
        area = 16 * ((n_out + 1) // 2)
        done, unfused = self.new_label("fused"), self.new_label("unfused")
        self.emit(f"sub sp, sp, #{area}", f"adrp x0, {label}@PAGE", f"add x0, x0, {label}@PAGEOFF",
                  f"add x1, sp, #{area}", "mov x2, sp", "bl _rt_t_fused_multi", f"cbz x0, {unfused}")
        for o, w in zip(outs, wheres):  # (first all into their variables: no call in between)
            if o["kind"] != FO_STORE:
                self.emit(f"ldr x0, [sp, #{8 * outs.index(o)}]")
                self.store(w)
        self.emit(f"add sp, sp, #{area}")
        for o, w in zip(outs, wheres):
            if o["kind"] == FO_RED and o["rank1"]:
                self.load(w)
                self.emit("bl _rt_t_first")
                self.store(w)
        self.emit(f"b {done}")
        self.label(unfused)
        self.emit(f"add sp, sp, #{area}")
        depth = self.unfused_ops(b, [(s["mark"], s["dst"], s["ref"], s["node"]) for s in stores])
        for o, w in zip(outs, wheres):
            if o["kind"] == FO_STORE:
                continue
            self.emit(f"ldr x0, [sp, #{16 * (depth - 1 - b.slot(o['ref']))}]")
            if o["kind"] == FO_RED:
                old = self.at(o["node"].pos)
                self.emit(*C.mov_imm("x1", o["arg"]), "bl _rt_t_reduce")
                self.pos = old
            self.store(w)
        self.emit(f"add sp, sp, #{16 * len(b.ins)}")
        self.label(done)
        self.emit(f"add sp, sp, #{16 * n_in}")
        for o, w in zip(outs, wheres):  # outer reductions (tsum(tsum(...)): the inner one was in the pass)
            for c in o.get("chain", ()):
                old = self.at(c.pos)
                self.load(w)
                self.emit(*C.mov_imm("x1", REDUCE[c.func.name]), "bl _rt_t_reduce")
                self.store(w)
                self.pos = old
        saved = dict(self.preval)
        for o, w in zip(outs, wheres):
            if o["kind"] != FO_STORE:
                self.preval[id(o["item"])] = w
        if final is None:
            self.emit("mov x0, #0")
        else:
            self.expr(final)
        self.preval = saved
        self.pop_scope()
        return True

    def builtin(self, n, *names):
        return (isinstance(n, P.Call) and isinstance(n.func, P.Name) and n.func.name in names
                and n.func.name not in self.ck.funcs and self.resolve(n.func.name) is None)

    def fused_plan(self, node):
        """(builder, [(statement, its leaves or None for an ordinary statement)], outputs, stores, the final
        value or None) for a fused block, or None if it has no elementwise work to fuse (or cannot be one
        pass: an assign of a scalar, a leaf after an assign that reads elements, too many ops)."""
        stmts = node.stmts
        last = stmts[-1]
        final = None
        if not isinstance(last, P.Let) and not self.builtin(last, "assign"):
            final = last
            stmts = stmts[:-1]
        items = [] if final is None else final.items if isinstance(final, P.TupleLit) else [final]
        for s in stmts:
            if not isinstance(s, P.Let) and not is_tensor(self.type(s.args[1])):
                return None  # assign(dst, scalar)
        lets = [s for s in stmts if isinstance(s, P.Let)]
        cand = {id(s) for s in lets if id(s.value) in self.ck.types and is_tensor(self.type(s.value))
                and (self.fuse_kind(s.value) is not None or self.is_rand(s.value))}
        mat = set()  # candidates computed as ordinary lets (read outside the pass, or not read at all)

        def item_kind(x, env, names):  # ("red", arg, code, chain) / ("new", x) / None
            chain = []
            while self.builtin(x, "tsum", "tmax", "tmin", "targmax") and len(x.args) == 1:
                arg, name = x.args[0], x.func.name
                if name != "targmax":
                    wide = self.wide_sum_arg(name, arg)
                    if wide is not None and fusable(wide, env):
                        return ("red", wide, REDUCE_WIDE, chain, x)
                    if wide is None and fusable(arg, env):
                        return ("red", arg, REDUCE[name], chain, x)
                chain.insert(0, x)
                x = arg
            if not chain and fusable(x, env):
                return ("new", x, None, [], x)
            return None

        def fusable(x, env):
            if isinstance(x, P.Name):
                return env.get(x.name) is not None
            return id(x) in self.ck.types and is_tensor(self.type(x)) and (
                self.fuse_kind(x) is not None or self.is_rand(x))

        while True:  # until no more candidates must be materialized
            env, names, used, grow = {}, {}, set(), False

            def scan(x, fused):
                nonlocal grow
                if fused:
                    if isinstance(x, P.Name) and env.get(x.name) is not None:
                        names[id(x)] = env[x.name].value
                        used.add(id(env[x.name]))
                        return
                    fk = self.fuse_kind(x)
                    if fk is not None:
                        for a in fk[2]:
                            if isinstance(a, P.Node):
                                scan(a, True)
                        return
                for n in walk_nodes(x):  # a leaf: every fused let it reads is computed first, as a value
                    if isinstance(n, P.Name) and env.get(n.name) is not None:
                        mat.add(id(env[n.name]))
                        grow = True
            for s in stmts:
                if isinstance(s, P.Let):
                    f = id(s) in cand and id(s) not in mat
                    scan(s.value, f)
                    env[s.name] = s if f else None
                else:
                    scan(s.args[0], False)
                    scan(s.args[1], True)
            for it in items:
                k = item_kind(it, env, names)
                if k is None:
                    scan(it, False)
                else:
                    scan(k[1], True)
            for s in lets:  # candidates nothing reads: ordinary lets (their leaves still run, in order)
                if id(s) in cand and id(s) not in mat and id(s) not in used:
                    mat.add(id(s))
                    grow = True
            if not grow:
                break
        # build the program, statement by statement (instructions in source order: a store's mark is the
        # number of instructions before it)
        b = FuseBuild(self, names)
        plan_stmts, outs, stores, after_store = [], [], [], False

        def simple(leaf):  # a leaf that reads no elements: may be evaluated before a store that precedes it
            n, _, kind = leaf
            return kind in ("rand", "dst") or isinstance(n, (P.Name, P.Literal)) or self.const(n) is not None
        for s in stmts:
            k = len(b.leaves)
            if isinstance(s, P.Let):
                if id(s) not in cand or id(s) in mat:
                    if after_store:
                        return None  # (an ordinary let after a store: it runs before the pass)
                    plan_stmts.append((s, None))
                    continue
                b.value(s.value, None)
            else:
                dst = b.leaf(s.args[0], None, "dst")
                ref = b.value(s.args[1], None)
                st = {"kind": FO_STORE, "ref": ref, "arg": dst[1], "mark": len(b.ins), "dst": dst[1], "node": s}
                outs.append(st)
                stores.append(st)
            new = b.leaves[k:]
            if after_store and not all(simple(lf) for lf in new):
                return None
            after_store = after_store or not isinstance(s, P.Let)
            plan_stmts.append((s, new))
        k = len(b.leaves)
        for it in items:
            kind = item_kind(it, env, names)
            if kind is None:
                continue
            ref = b.value(kind[1], None)
            if kind[0] == "red":
                outs.append({"kind": FO_RED, "ref": ref, "arg": kind[2], "chain": kind[3], "item": it,
                             "node": kind[4], "rank1": tinfo(self.type(kind[1]))[1] == 1})
            else:
                outs.append({"kind": FO_NEW, "ref": ref, "arg": code(tinfo(self.type(kind[1]))[0]), "item": it})
        new = b.leaves[k:]
        if after_store and not all(simple(lf) for lf in new):
            return None
        if new:
            plan_stmts.append((None, new))
        if not outs or not b.ins or b.too_big or len(outs) > 16 or len(b.leaves) + len(b.ins) > self.FUSE_MAX:
            return None
        if any(lf[2] != "rand" and tinfo(self.type(lf[0])) and tinfo(self.type(lf[0]))[0] == WIDE for lf in b.leaves):
            return None
        return b, plan_stmts, outs, stores, final


def walk_nodes(x):
    """x and every node below it."""
    stack = [x]
    while stack:
        n = stack.pop()
        yield n
        for v in vars(n).values():
            if isinstance(v, P.Node):
                stack.append(v)
            elif isinstance(v, list):
                stack.extend(c for c in v if isinstance(c, P.Node))


FO_NEW, FO_STORE, FO_RED = 0, 1, 2  # rt_t_fused_multi output kinds
D_RAND = 9  # rt_tensor.c: a rand32 input of a fused pass


class FuseBuild:
    """A fused program under construction: leaves (node, scalar dtype or None, kind: None / "rand" / "dst") and
    instructions [op, dtype code, a, b, c, src dtype, node] with slot references ("in", i) / ("t", k).
    names: id(Name) -> the fused let value it reads (shared: computed once)."""

    def __init__(self, gen, names):
        self.g, self.names, self.leaves, self.ins, self.memo, self.too_big = gen, names, [], [], {}, False

    def leaf(self, n, sd, kind=None):
        c = self.g.const(n) if kind is None and sd is not None else None
        if c is not None:  # one slot per constant scalar (no side effects to repeat)
            key = ("const", c, sd, self.g.type(n))
            if key not in self.memo:
                self.leaves.append((n, sd, kind))
                self.memo[key] = ("in", len(self.leaves) - 1)
            return self.memo[key]
        self.leaves.append((n, sd, kind))
        return ("in", len(self.leaves) - 1)

    def value(self, n, scalar_dtype):
        g = self.g
        while isinstance(n, P.Name) and id(n) in self.names:
            n = self.names[id(n)]
        if id(n) in self.memo:
            return self.memo[id(n)]
        if g.is_rand(n):
            ref = self.memo[id(n)] = self.leaf(n, None, "rand")
            return ref
        fk = g.fuse_kind(n)
        if fk is None or len(self.leaves) + len(self.ins) >= g.FUSE_MAX - 2:
            if fk is not None:
                self.too_big = True
            return self.leaf(n, None if is_tensor(g.type(n)) else scalar_dtype)
        kind, op, operands = fk
        d = tinfo(g.type(n))[0]
        if kind == "shift":
            refs = [self.value(operands[0], d), self.value(operands[1], "int64")]
        elif kind == "cmp":  # scalars compare exactly: int64 / float64 (qN raw)
            sd = cmp_scalar_dtype(next(tinfo(g.type(a))[0] for a in operands if is_tensor(g.type(a))))
            refs = [self.value(a, sd) for a in operands]
        elif kind == "where":
            refs = [self.value(operands[0], None), self.value(operands[1], d), self.value(operands[2], d)]
        else:
            refs = [self.value(a, d) for a in operands]
        self.ins.append([op, code(d), *refs, *([None] * (3 - len(refs))), self.slot_dtype(refs[0]), n])
        ref = self.memo[id(n)] = ("t", len(self.ins) - 1)
        return ref

    def slot(self, ref):
        return -1 if ref is None else ref[1] if ref[0] == "in" else len(self.leaves) + ref[1]

    def scalar_leaves(self):
        """The leaves that are scalars (rank-0 tensors made from a number): {index: value if constant, else None}."""
        return {i: self.g.const(n) for i, (n, sd, kind) in enumerate(self.leaves) if sd is not None and kind is None}

    def slot_dtype(self, ref):
        if ref[0] == "in":
            return self.leaf_code(self.leaves[ref[1]])
        return self.ins[ref[1]][1]

    def leaf_code(self, leaf):
        n, sd, kind = leaf
        if kind == "rand":
            return D_RAND
        if sd is not None:
            return code("trit" if sd == "ptrit" else sd)
        d = tinfo(self.g.type(n))[0]
        if kind == "dst":
            return code(d)
        return code("trit" if d == "ptrit" else d)  # ptrit leaves: read in place as trits (rt_tensor.c gather_pk)

    def words(self):
        """[n_in, n_ins, leaf dtypes..., 6 words per instruction] (rt_tensor.c)."""
        w = [len(self.leaves), len(self.ins)] + [self.leaf_code(lf) for lf in self.leaves]
        for op, d, a, b, c, src, _ in self.ins:
            w += [op, d, self.slot(a), self.slot(b), self.slot(c), src]
        return w
