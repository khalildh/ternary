"""Decoding PTX functions into Python closures over numpy arrays, and running a launch.

Execution model. A launch runs in waves of whole blocks; within a wave every thread has its own
program counter (pc = the index of a basic block). The scheduler repeatedly takes the group of
runnable threads at the lowest pc and runs that basic block for all of them at once, each register
being a numpy array over the wave's threads. Taking the lowest pc reconverges divergent threads at
the first block where their paths meet (the immediate post-dominator for structured code), and it
is a valid schedule under independent thread scheduling: any interleaving of the threads is.

Threads leave the runnable set when they exit, when they wait at bar.sync (until every non-exited
thread of their block waits there), or when they wait at a warp collective (shfl.sync, vote.sync,
bar.warp.sync) for lanes of their membermask that are elsewhere.
"""

import os
import sys

import numpy as np

from . import num
from .mem import (CONST_START, CONST_WIN, Fault, GAP, GLOBAL_BASE, LOCAL_START, LOCAL_WIN, Region,
                  SHARED_START, SHARED_WIN, Space, WIN_SHIFT, WINDOW_BASE, WINDOW_OF)
from .num import F32, F64, U32, U64, U, S, F, npdt, kind as tkind, bits as tbits
from .parse import TYPES, Func, Insn, Label, PtxError, Var, flatten_init

ALL = slice(None)
TERMINATORS = {"bra", "call", "ret", "exit", "bar", "barrier", "shfl", "vote", "trap", "brkpt", "%postcall",
               "%end"}
SREGS_U32 = {"%tid", "%ntid", "%ctaid", "%nctaid"}
SPACES = ("global", "shared", "local", "param", "const")
IGNORED_MODS = {"weak", "relaxed", "acquire", "release", "acq_rel", "volatile", "nc", "sc", "mmio",
                "cta", "gpu", "sys", "cluster", "ca", "cg", "cs", "lu", "cv", "wb", "wt", "uni", "aligned",
                "L1::evict_normal", "L1::evict_unchanged", "L1::evict_first", "L1::evict_last",
                "L1::no_allocate", "L2::evict_normal", "L2::evict_first", "L2::evict_last", "L2::64B",
                "L2::128B", "L2::256B", "L2::cache_hint", "unified"}
GARBAGE = 0xA5          # fill byte of uninitialized shared memory and registers
LOCAL_GARBAGE = 0xC3    # fill byte of uninitialized local memory


def gidx(st, g):
    return st.ar if g is ALL else g


def glen(st, g):
    return st.T if g is ALL else len(g)


def _ut(t):
    return U[tbits(t)]


class Block:
    __slots__ = ("idx", "body", "term", "term_ins", "first")

    def __init__(self, idx):
        self.idx, self.body, self.term, self.term_ins, self.first = idx, [], None, None, None


class Program:
    """One entry of a module, with the functions it calls, decoded."""

    def __init__(self, mod, entry, trace=False):
        self.mod = mod
        self.trace = trace
        f = mod.funcs.get(entry)
        if f is None or f.kind != "entry":
            names = [n for n, x in mod.funcs.items() if x.kind == "entry"]
            raise PtxError(f"no .entry named {entry!r} in the module (entries: {', '.join(names) or 'none'})")
        if f.body is None:
            raise PtxError(f".entry {entry} has no body")
        self.entry = f
        self.funcs = self._reachable(f)
        self.fidx = {fn.name: i for i, fn in enumerate(self.funcs)}
        self.regs, self.reg_dt = {}, []
        self.fparams, self.fparam_size = {}, []
        self.shared, self.shared_end = {}, SHARED_START
        self.local, self.local_end = {}, LOCAL_START
        self.gvars, self.ginit, self.gend = {}, [], GLOBAL_BASE
        self.cvars, self.cinit, self.cend = {}, [], CONST_START
        self.kparams, self.kparam_size = {}, 0
        self.var_info = {}
        for p in f.params:
            if p.is_reg:
                raise PtxError(f".entry {entry}: parameter {p.name} must be .param, not .reg")
            al = p.align or (num.bits(p.type) // 8 if p.type != "pred" else 1)
            self.kparam_size = (self.kparam_size + al - 1) // al * al
            self.kparams[id(p)] = self.kparam_size
            self.kparam_size += p.size
        for v in mod.vars.values():
            if v.space == "global":
                self._alloc_flat(v, "g")
            elif v.space == "const":
                self._alloc_flat(v, "c")
        self._flatten()
        self._compile()
        self.uses_local = self.local_end > LOCAL_START

    # -- layout
    def _reachable(self, f):
        order, seen = [], {}
        stack = []

        def visit(fn):
            if fn.name in seen:
                if seen[fn.name] == 1:
                    raise PtxError(f"recursion through .func {fn.name} is not supported by the simulator")
                return
            if fn.body is None:
                raise PtxError(f".func {fn.name} is declared but not defined in the module")
            seen[fn.name] = 1
            order.append(fn)
            for st in fn.body:
                if isinstance(st, Insn) and st.op == "call":
                    callee = self._callee_name(st)
                    cf = self.mod.funcs.get(callee)
                    if cf is None:
                        raise PtxError(f"line {st.line}: call of an unknown function {callee}")
                    visit(cf)
            seen[fn.name] = 2

        visit(f)
        return order

    @staticmethod
    def _callee_name(ins):
        for a in ins.args:
            if a[0] == "name":
                return a[1]
        raise PtxError(f"line {ins.line}: `{ins.text}`: call without a function name")

    def _alloc_flat(self, v, which):
        size = v.size
        al = max(v.align or 1, v.elem_size if v.type != "pred" else 1, 16)
        if which == "g":
            base = (self.gend + 255) // 256 * 256
            self.gvars[id(v)] = base
            self.gend = base + max(size, 1) + GAP
            self.ginit.append((v, base, self._init_bytes(v)))
        else:
            base = (self.cend + al - 1) // al * al
            self.cvars[id(v)] = base
            self.cend = base + max(size, 1) + GAP
            self.cinit.append((v, base, self._init_bytes(v)))

    def _init_bytes(self, v):
        data = np.zeros(v.size, np.uint8)
        if v.init is None:
            return data
        items = flatten_init(v.init)
        t = v.type
        n = v.count * v.vec
        if len(items) > n:
            raise PtxError(f"line {v.line}: too many initializers for {v.name}")
        vals = []
        for it in items:
            if it[0] == "name":
                raise PtxError(f"line {v.line}: address initializers ({it[1]}) are not supported")
            c = num.const(t, it[0], it[1])
            if c is None:
                raise PtxError(f"line {v.line}: initializer {it[1]} does not fit .{t}")
            vals.append(c)
        if vals:
            raw = np.array(vals, npdt(t)).view(np.uint8)
            data[:raw.size] = raw
        return data

    def _alloc_rowspace(self, v, which):
        al = max(v.align or 1, v.elem_size, 4)
        if which == "s":
            base = (self.shared_end + al - 1) // al * al
            self.shared[id(v)] = base
            self.shared_end = base + max(v.size, 1) + 16
        else:
            base = (self.local_end + al - 1) // al * al
            self.local[id(v)] = base
            self.local_end = base + max(v.size, 1) + 16
        self.var_info[id(v)] = v
        return base

    # -- names
    def lookup(self, ins, name):
        v = ins.scope.lookup(name)
        return v

    def err(self, ins, msg):
        return PtxError(f"{ins.func.name} line {ins.line}: `{ins.text}`: {msg}")

    def reg(self, ins, name):
        v = self.lookup(ins, name)
        if not isinstance(v, Var) or not v.is_reg:
            raise self.err(ins, f"{name} is not a register")
        return self._reg_of(v)

    def _reg_of(self, v):
        k = id(v)
        i = self.regs.get(k)
        if i is None:
            i = self.regs[k] = len(self.reg_dt)
            self.reg_dt.append(np.bool_ if v.type == "pred" else U[num.bits(v.type)])
        return i, (1 if v.type == "pred" else num.bits(v.type))

    def fparam(self, v):
        k = id(v)
        i = self.fparams.get(k)
        if i is None:
            i = self.fparams[k] = len(self.fparam_size)
            self.fparam_size.append(max(v.size, 1))
        return i

    def var_addr(self, ins, v, generic=False):
        """(space, address) of a state-space variable."""
        sp = v.space
        if sp == "global":
            if id(v) not in self.gvars:
                self._alloc_flat(v, "g")
            return "global", self.gvars[id(v)]
        if sp == "const":
            if id(v) not in self.cvars:
                self._alloc_flat(v, "c")
            a = self.cvars[id(v)]
            return ("generic", a + CONST_WIN) if generic else ("const", a)
        if sp == "shared":
            a = self.shared.get(id(v))
            if a is None:
                a = self._alloc_rowspace(v, "s")
            return ("generic", a + SHARED_WIN) if generic else ("shared", a)
        if sp == "local":
            a = self.local.get(id(v))
            if a is None:
                a = self._alloc_rowspace(v, "l")
            return ("generic", a + LOCAL_WIN) if generic else ("local", a)
        raise self.err(ins, f"the address of the .{sp} variable {v.name} is not supported")

    # -- operands
    def rd(self, ins, a, t):
        """A reader of operand a as type t: fn(st, g) -> array or numpy scalar of npdt(t)."""
        k = a[0]
        if k == "imm":
            c = num.const(t, a[1], a[2], len(a) > 3 and a[3])
            if c is None:
                raise self.err(ins, f"immediate {a[2]} is not a valid .{t} operand")
            return lambda st, g: c
        if k == "not":
            i, b = self.reg(ins, a[1])
            if b != 1:
                raise self.err(ins, f"!{a[1]}: negation needs a predicate")
            return lambda st, g: ~st.R[i][g]
        if k != "name":
            raise self.err(ins, f"bad operand {a}")
        name, off = a[1], a[2]
        if name == "WARP_SZ":
            c = num.const(t, "int", 32)
            return lambda st, g: c
        v = self.lookup(ins, name)
        if v is None:
            if name.startswith("%"):
                return self.sreg(ins, name, t)
            raise self.err(ins, f"unknown name {name}")
        if isinstance(v, Func):
            raise self.err(ins, f"function addresses ({name}) are not supported")
        if not v.is_reg:
            if v.space == "param":
                raise self.err(ins, f"the address of the .param variable {name} is not supported")
            sp, addr = self.var_addr(ins, v)
            c = num.const(t, "int", addr + off)
            if tkind(t) not in "bus" or c is None:
                raise self.err(ins, f"the address of {name} needs an integer type")
            return lambda st, g: c
        if off:
            raise self.err(ins, f"{name}+{off}: offsets apply to addresses, not registers")
        i, rb = self._reg_of(v)
        if t == "pred":
            if rb != 1:
                raise self.err(ins, f"{name} is not a predicate")
            return lambda st, g: st.R[i][g]
        if rb == 1:
            raise self.err(ins, f"predicate {name} used as .{t}")
        tb = num.bits(t)
        dt = npdt(t)
        if rb == tb:
            if dt == U[tb]:
                return lambda st, g: st.R[i][g]
            return lambda st, g: st.R[i][g].view(dt)
        if rb > tb:
            ud = U[tb]
            return lambda st, g: st.R[i][g].astype(ud).view(dt)
        raise self.err(ins, f"register {name} (.b{rb}) is narrower than .{t}")

    def sreg(self, ins, name, t):
        base, _, comp = name.partition(".")
        ok = {"%tid", "%ntid", "%ctaid", "%nctaid"}
        if base in ok and comp in ("x", "y", "z"):
            key = name
        elif name in ("%laneid", "%warpid", "%nwarpid", "%lanemask_eq", "%lanemask_lt", "%lanemask_le",
                      "%lanemask_gt", "%lanemask_ge", "%smid", "%nsmid", "%gridid"):
            key = name
        else:
            raise self.err(ins, f"unsupported special register {name}")
        dt = npdt(t)
        if tkind(t) not in "bus":
            raise self.err(ins, f"special register {name} read as .{t}")
        same = num.bits(t) == 32

        def r(st, g):
            v = st.S[key]
            if isinstance(v, np.ndarray):
                v = v[g]
            v = np.asarray(v)
            return v.view(dt) if same else v.astype(dt)
        return r

    def wr(self, ins, a, t):
        """A writer of operand a (a register) as type t: fn(st, g, value)."""
        if a[0] != "name" or a[2]:
            raise self.err(ins, "the destination must be a register")
        name = a[1]
        if name == "_":
            return lambda st, g, v: None
        v = self.lookup(ins, name)
        if not isinstance(v, Var) or not v.is_reg:
            raise self.err(ins, f"{name} is not a register")
        i, rb = self._reg_of(v)
        if t == "pred":
            if rb != 1:
                raise self.err(ins, f"{name} is not a predicate")

            def wp(st, g, val):
                st.R[i][g] = val
            return wp
        if rb == 1:
            raise self.err(ins, f"predicate {name} written as .{t}")
        tb = num.bits(t)
        dt = npdt(t)
        ud = U[tb]
        if rb == tb:
            def w(st, g, val):
                val = np.asarray(val)
                if val.dtype != dt:
                    val = val.astype(dt)
                st.R[i][g] = val.view(ud)
            return w
        if rb > tb:
            rud = U[rb]
            if tkind(t) == "s":
                rsd = S[rb]

                def w(st, g, val):
                    val = np.asarray(val)
                    if val.dtype != dt:
                        val = val.astype(dt)
                    st.R[i][g] = val.astype(rsd).view(rud)
            else:
                def w(st, g, val):
                    val = np.asarray(val)
                    if val.dtype != dt:
                        val = val.astype(dt)
                    st.R[i][g] = val.view(ud).astype(rud)
            return w
        raise self.err(ins, f"register {name} (.b{rb}) is narrower than .{t}")

    def pred_reader(self, ins, a):
        if a[0] == "imm" and a[1] == "int":
            c = np.bool_(a[2] != 0)
            return lambda st, g: c
        return self.rd(ins, a, "pred")

    # -- code layout
    def _flatten(self):
        code = []
        self.labels = {}
        self.func_start = {}
        for fn in self.funcs:
            self.func_start[fn.name] = len(code)
            pending = []
            for s in fn.body:
                if isinstance(s, Label):
                    key = (fn.name, s.name)
                    if key in self.labels:
                        raise PtxError(f"{fn.name} line {s.line}: label {s.name} defined twice")
                    self.labels[key] = None
                    pending.append(key)
                    continue
                for key in pending:
                    self.labels[key] = len(code)
                pending = []
                s.func = fn
                code.append(s)
                if s.op == "call":
                    pc = Insn(None, False, "%postcall", [], s.scope, s.line, f"(return from {s.text})")
                    pc.func, pc.extra = fn, s
                    s.extra = pc
                    code.append(pc)
            end = Insn(None, False, "%end", [], fn.scope, fn.line, f"(end of {fn.name})")
            end.func = fn
            for key in pending:
                self.labels[key] = len(code)
            code.append(end)
        for i, s in enumerate(code):
            s.pc = i
        leaders = set(self.func_start.values())
        leaders.update(self.labels.values())
        for i, s in enumerate(code):
            if s.op in TERMINATORS and i + 1 < len(code):
                leaders.add(i + 1)
            if s.op in ("shfl", "vote") or (s.op == "bar" and "warp" in s.mods):
                leaders.add(i)     # a waiting collective re-runs its block: nothing may precede it
        starts = sorted(leaders)
        self.code = code
        self.pc2blk = {}
        self.blocks = []
        for bi, st in enumerate(starts):
            end = starts[bi + 1] if bi + 1 < len(starts) else len(code)
            b = Block(bi)
            b.first = st
            self.blocks.append((b, code[st:end]))
            self.pc2blk[st] = bi

    def blk(self, pc):
        return self.pc2blk[pc]

    def label_block(self, ins, name):
        pc = self.labels.get((ins.func.name, name))
        if pc is None:
            raise self.err(ins, f"unknown label {name}")
        return self.pc2blk[pc]

    def _compile(self):
        out = []
        for b, insns in self.blocks:
            for k, ins in enumerate(insns):
                last = k == len(insns) - 1
                if ins.op in TERMINATORS:
                    if not last:
                        raise PtxError("internal: terminator inside a block")
                    b.term_ins = ins
                    b.term = self._wrap_trace(ins, self.compile_term(ins), True)
                else:
                    fn = self.compile_body(ins)
                    b.body.append((ins, self._wrap_trace(ins, fn, False)))
            if b.term is None:
                nxt = b.idx + 1
                b.term_ins = insns[-1]
                b.term = lambda st, g, nxt=nxt: nxt
            out.append(b)
        self.blocks = out
        self.nblocks = len(out)
        self.entry_block = self.pc2blk[self.func_start[self.entry.name]]

    def _wrap_trace(self, ins, fn, term):
        if not self.trace:
            return fn
        txt = f"{ins.func.name}:{ins.line}: {ins.text}"

        def f(st, g, *rest):
            n = glen(st, g)
            first = int(gidx(st, g)[0]) if n else -1
            sys.stderr.write(f"[ptxsim] blk {st.wave0 + (first // st.tpb if n else 0)} thr {first % st.tpb} "
                             f"x{n}: {txt}\n")
            return fn(st, g, *rest)
        return f

    def compile_body(self, ins):
        h = BODY.get(ins.op)
        if h is None:
            fn = _unsupported(f"unsupported instruction {ins.op}")
        else:
            try:
                fn = h(self, ins)
            except Unsupported as e:
                fn = _unsupported(str(e))
        if ins.guard is not None:
            fn = self._guard(ins, fn)
        return fn

    def _guard(self, ins, fn):
        pi, b = self.reg(ins, ins.guard)
        if b != 1:
            raise self.err(ins, f"guard {ins.guard} is not a predicate")
        neg = ins.neg

        def f(st, g):
            pm = st.R[pi][g]
            if neg:
                pm = ~pm
            if pm.all():
                fn(st, g)
            elif pm.any():
                sub = gidx(st, g)[pm]
                try:
                    fn(st, sub)
                except Fault as e:
                    if e.tid is None and e.pos is not None:
                        e.tid = int(sub[e.pos])
                    raise
        return f

    def guard_mask(self, ins):
        """fn(st, g) -> bool array of the lanes whose guard is true (or None: no guard)."""
        if ins.guard is None:
            return None
        pi, b = self.reg(ins, ins.guard)
        if b != 1:
            raise self.err(ins, f"guard {ins.guard} is not a predicate")
        if ins.neg:
            return lambda st, g: ~st.R[pi][g]
        return lambda st, g: st.R[pi][g]

    def compile_term(self, ins):
        h = TERM.get(ins.op)
        if h is None:
            raise self.err(ins, "internal: no terminator handler")
        try:
            return h(self, ins)
        except Unsupported as e:
            msg = str(e)

            def f(st, g):
                raise Fault(msg)
            return f


class Unsupported(Exception):
    pass


def _unsupported(msg):
    def f(st, g):
        raise Fault(msg)
    return f


BODY = {}
TERM = {}


def body(*names):
    def deco(fn):
        for n in names:
            BODY[n] = fn
        return fn
    return deco


def term(*names):
    def deco(fn):
        for n in names:
            TERM[n] = fn
        return fn
    return deco


def _mods(ins, allowed=()):
    """The instruction's type (its last modifier) and the other modifiers."""
    if not ins.mods:
        raise PtxError(f"line {ins.line}: `{ins.text}`: missing type")
    t = ins.mods[-1]
    if t not in TYPES:
        raise PtxError(f"line {ins.line}: `{ins.text}`: .{t} is not a type")
    rest = ins.mods[:-1]
    for m in rest:
        if m not in allowed:
            raise Unsupported(f"`{ins.text}`: modifier .{m} is not supported")
    return t, rest


def _nargs(p, ins, n):
    if len(ins.args) not in (n if isinstance(n, tuple) else (n,)):
        raise p.err(ins, f"expected {n} operands")


# ---------------------------------------------------------------------------------------------
# moves


@body("mov")
def h_mov(p, ins):
    t, _ = _mods(ins)
    _nargs(p, ins, 2)
    d, a = ins.args
    if d[0] == "vec" or a[0] == "vec":
        tb = num.bits(t)
        items = d[1] if d[0] == "vec" else a[1]
        n = len(items)
        if tb % n or tb // n < 8:
            raise p.err(ins, "bad vector move")
        pt = f"b{tb // n}"
        if d[0] == "vec":     # unpack
            r = p.rd(ins, a, f"b{tb}")
            ws = [p.wr(ins, ("name", x, 0), pt) for x in items]
            pb = tb // n
            ud, pud = U[tb], U[pb]

            def f(st, g):
                v = np.asarray(r(st, g), ud)
                parts = [(v >> ud(pb * k)).astype(pud) for k in range(n)]
                for w, x in zip(ws, parts):
                    w(st, g, x)
            return f
        rs = [p.rd(ins, ("name", x, 0), pt) for x in items]
        w = p.wr(ins, d, f"b{tb}")
        pb = tb // n
        ud = U[tb]

        def f(st, g):
            acc = None
            for k, r in enumerate(rs):
                x = np.asarray(r(st, g)).astype(ud) << ud(pb * k)
                acc = x if acc is None else acc | x
            w(st, g, acc)
        return f
    r = p.rd(ins, a, t)
    w = p.wr(ins, d, t)

    def f(st, g):
        w(st, g, r(st, g))
    return f


@body("cvta")
def h_cvta(p, ins):
    mods = ins.mods
    to = "to" in mods
    sp = [m for m in mods if m in SPACES]
    t = mods[-1]
    if len(sp) != 1 or t not in ("u32", "u64"):
        raise p.err(ins, "expected cvta[.to].space.size")
    sp = sp[0]
    if sp == "param":
        raise Unsupported("cvta of the .param space is not supported")
    if t == "u32":
        raise Unsupported("cvta.u32 (32-bit generic addresses) is not supported with .address_size 64")
    d, a = ins.args
    r = p.rd(ins, a, "u64")
    w = p.wr(ins, d, "u64")
    if sp == "global":
        return lambda st, g: w(st, g, r(st, g))
    win = U64(WINDOW_BASE[sp])
    wid = WINDOW_BASE[sp] >> WIN_SHIFT
    if not to:
        def f(st, g):
            w(st, g, np.asarray(r(st, g), U64) + win)
        return f

    def f(st, g):
        x = np.asarray(r(st, g), U64)
        bad = (x >> U64(WIN_SHIFT)) != U64(wid)
        if np.any(bad):
            j = int(np.argmax(np.atleast_1d(bad)))
            xa = np.atleast_1d(x)
            raise Fault(f"cvta.to.{sp}: 0x{int(xa[j]):x} is not a generic address of the {sp} space", j)
        w(st, g, x - win)
    return f


# ---------------------------------------------------------------------------------------------
# integer and float arithmetic

INT_T = {"u16", "u32", "u64", "s16", "s32", "s64"}
FLT_T = {"f32", "f64"}


def _fflags(ins, allowed_rnd=("rn",), need_rnd=False):
    rest = ins.mods[:-1]
    rnd, ftz, satf, other = None, False, False, []
    for m in rest:
        if m in ("rn", "rz", "rm", "rp"):
            rnd = m
        elif m == "ftz":
            ftz = True
        elif m == "sat":
            satf = True
        else:
            other.append(m)
    if rnd is not None and rnd not in allowed_rnd:
        raise Unsupported(f"`{ins.text}`: rounding .{rnd} is not supported (only .rn)")
    if need_rnd and rnd is None:
        raise Unsupported(f"`{ins.text}`: needs a rounding modifier (.rn); the approximate forms are "
                          "not supported")
    return rnd, ftz, satf, other


def _fpost(x, b, ftz, satf):
    x = num.canon(x, b)
    if ftz:
        x = num.ftz(x, b)
    if satf:
        x = num.sat(x)
    return x


def _float_op(p, ins, nops, f, need_rnd=False):
    t = ins.mods[-1]
    rnd, ftz, satf, other = _fflags(ins, need_rnd=need_rnd)
    if other:
        raise Unsupported(f"`{ins.text}`: modifier .{other[0]} is not supported")
    if t == "f64" and ftz:
        raise p.err(ins, ".ftz needs .f32")
    b = num.bits(t)
    rs = [p.rd(ins, a, t) for a in ins.args[1:1 + nops]]
    w = p.wr(ins, ins.args[0], t)
    dt = npdt(t)

    def fn(st, g):
        xs = [np.asarray(r(st, g), dt) for r in rs]
        if ftz:
            xs = [num.ftz(x, b) for x in xs]
        w(st, g, _fpost(np.asarray(f(*xs), dt), b, ftz, satf))
    return fn


def _int_t(p, ins):
    t = ins.mods[-1]
    if t not in INT_T and t not in ("b16", "b32", "b64"):
        raise p.err(ins, f".{t} is not an integer type here")
    return t


@body("add", "sub")
def h_addsub(p, ins):
    t = ins.mods[-1]
    neg = ins.op == "sub"
    if t in FLT_T:
        return _float_op(p, ins, 2, (lambda a, b: a - b) if neg else (lambda a, b: a + b))
    if t == "f16":
        raise Unsupported(".f16 arithmetic is not supported")
    _int_t(p, ins)
    mods = ins.mods[:-1]
    satf = "sat" in mods
    for m in mods:
        if m != "sat":
            raise Unsupported(f"`{ins.text}`: modifier .{m} is not supported")
    if satf and t != "s32":
        raise p.err(ins, ".sat needs .s32")
    ut = _ut(t)
    a, b = p.rd(ins, ins.args[1], t), p.rd(ins, ins.args[2], t)
    w = p.wr(ins, ins.args[0], t)
    if satf:
        def f(st, g):
            x = np.asarray(a(st, g)).astype(np.int64)
            y = np.asarray(b(st, g)).astype(np.int64)
            r = x - y if neg else x + y
            w(st, g, np.clip(r, -2 ** 31, 2 ** 31 - 1).astype(np.int32))
        return f
    if neg:
        def f(st, g):
            w(st, g, np.asarray(a(st, g)).view(ut) - np.asarray(b(st, g)).view(ut))
    else:
        def f(st, g):
            w(st, g, np.asarray(a(st, g)).view(ut) + np.asarray(b(st, g)).view(ut))
    return f


def _mul_parts(t, mode, x, y):
    """mul.lo/.hi/.wide of integer arrays x, y of type t."""
    k, b = TYPES[t]
    if mode == "lo":
        return np.asarray(x).view(U[b]) * np.asarray(y).view(U[b])
    if mode == "wide":
        wt = (S if k == "s" else U)[2 * b]
        return np.asarray(x).astype(wt) * np.asarray(y).astype(wt)
    # hi
    if b == 64:
        return num.mulhi_s64(x, y) if k == "s" else num.mulhi_u64(x, y)
    wt = (S if k == "s" else U)[2 * b]
    prod = np.asarray(x).astype(wt) * np.asarray(y).astype(wt)
    return (prod >> wt(b)).astype((S if k == "s" else U)[b])


@body("mul")
def h_mul(p, ins):
    t = ins.mods[-1]
    if t in FLT_T:
        return _float_op(p, ins, 2, lambda a, b: a * b)
    if t not in INT_T:
        raise p.err(ins, f"mul.{t} is not valid")
    mode = [m for m in ins.mods[:-1] if m in ("lo", "hi", "wide")]
    if len(mode) != 1 or len(ins.mods) != 2:
        raise p.err(ins, "integer mul needs exactly one of .lo .hi .wide")
    mode = mode[0]
    if mode == "wide" and num.bits(t) == 64:
        raise p.err(ins, "mul.wide needs a 16- or 32-bit type")
    a, b = p.rd(ins, ins.args[1], t), p.rd(ins, ins.args[2], t)
    dt_t = (("s" if tkind(t) == "s" else "u") + str(2 * num.bits(t))) if mode == "wide" else t
    w = p.wr(ins, ins.args[0], dt_t)

    def f(st, g):
        w(st, g, _mul_parts(t, mode, a(st, g), b(st, g)))
    return f


@body("mad")
def h_mad(p, ins):
    t = ins.mods[-1]
    if t in FLT_T:
        rnd, ftz, satf, other = _fflags(ins, need_rnd=True)
        if t == "f64":
            raise Unsupported("mad.f64 / fma.f64 are not supported")
        return h_fma(p, ins)
    if t not in INT_T:
        raise p.err(ins, f"mad.{t} is not valid")
    mods = ins.mods[:-1]
    mode = [m for m in mods if m in ("lo", "hi", "wide")]
    satf = "sat" in mods
    if len(mode) != 1 or len(mods) != 1 + satf:
        raise p.err(ins, "integer mad needs exactly one of .lo .hi .wide")
    mode = mode[0]
    if satf and not (mode == "hi" and t == "s32"):
        raise p.err(ins, ".sat is only allowed for mad.hi.s32")
    a, b = p.rd(ins, ins.args[1], t), p.rd(ins, ins.args[2], t)
    dt_t = (("s" if tkind(t) == "s" else "u") + str(2 * num.bits(t))) if mode == "wide" else t
    c = p.rd(ins, ins.args[3], dt_t)
    w = p.wr(ins, ins.args[0], dt_t)
    ud = _ut(dt_t)

    def f(st, g):
        m = _mul_parts(t, mode, a(st, g), b(st, g))
        if satf:
            r = np.asarray(m).astype(np.int64) + np.asarray(c(st, g)).astype(np.int64)
            w(st, g, np.clip(r, -2 ** 31, 2 ** 31 - 1).astype(np.int32))
            return
        w(st, g, np.asarray(m).view(ud) + np.asarray(c(st, g)).view(ud))
    return f


@body("fma")
def h_fma(p, ins):
    t = ins.mods[-1]
    if t != "f32":
        raise Unsupported(f"{ins.op}.{t} is not supported (only .f32)")
    rnd, ftz, satf, other = _fflags(ins, need_rnd=True)
    if other:
        raise Unsupported(f"`{ins.text}`: modifier .{other[0]} is not supported")
    rs = [p.rd(ins, a, t) for a in ins.args[1:4]]
    w = p.wr(ins, ins.args[0], t)

    def fn(st, g):
        xs = [np.asarray(r(st, g), F32) for r in rs]
        if ftz:
            xs = [num.ftz(x, 32) for x in xs]
        w(st, g, _fpost(num.fma32(*xs), 32, ftz, satf))
    return fn


def _int_divmod(t, x, y, op):
    k, b = TYPES[t]
    x, y = np.asarray(x), np.asarray(y)
    z = y == 0
    if np.any(z):
        j = int(np.argmax(np.atleast_1d(z) if np.ndim(z) else [True]))
        raise Fault(f"{op}.{t} by zero (the PTX ISA leaves the result unspecified)", j if np.ndim(z) else 0)
    if k == "s":
        mn = S[b](-(1 << (b - 1)))
        ov = (x == mn) & (y == S[b](-1))
        if op == "div" and np.any(ov):
            j = int(np.argmax(np.atleast_1d(ov))) if np.ndim(ov) else 0
            raise Fault(f"div.{t} overflow ({int(mn)} / -1: the PTX ISA defines no result)", j)
        yy = np.where(ov, S[b](1), y).astype(S[b])
        q = np.floor_divide(x, yy)
        r = x - q * yy
        fix = (r != 0) & ((x < 0) != (yy < 0))
        q = np.where(fix, q + S[b](1), q).astype(S[b])
        if op == "div":
            return q
        r = (x - q * yy).astype(S[b])
        return np.where(ov, S[b](0), r).astype(S[b])
    ut = U[b]
    return (np.floor_divide(x, y) if op == "div" else np.remainder(x, y)).astype(ut)


@body("div", "rem")
def h_div(p, ins):
    t = ins.mods[-1]
    if ins.op == "div" and t in FLT_T:
        mods = ins.mods[:-1]
        if "approx" in mods or "full" in mods:
            raise Unsupported(f"`{ins.text}`: approximate division is not supported (use div.rn)")
        return _float_op(p, ins, 2, lambda a, b: a / b, need_rnd=True)
    if t not in INT_T:
        raise p.err(ins, f"{ins.op}.{t} is not valid")
    if len(ins.mods) != 1:
        raise p.err(ins, "integer div/rem take no modifiers")
    a, b = p.rd(ins, ins.args[1], t), p.rd(ins, ins.args[2], t)
    w = p.wr(ins, ins.args[0], t)
    op = ins.op

    def f(st, g):
        w(st, g, _int_divmod(t, a(st, g), b(st, g), op))
    return f


@body("sqrt", "rcp")
def h_sqrt(p, ins):
    t = ins.mods[-1]
    if t not in FLT_T:
        raise p.err(ins, f"{ins.op}.{t} is not valid")
    if "approx" in ins.mods:
        raise Unsupported(f"`{ins.text}`: approximate {ins.op} is not supported (use {ins.op}.rn)")
    if ins.op == "sqrt":
        return _float_op(p, ins, 1, np.sqrt, need_rnd=True)
    one = npdt(t)(1)
    return _float_op(p, ins, 1, lambda a: one / a, need_rnd=True)


@body("neg", "abs")
def h_negabs(p, ins):
    t = ins.mods[-1]
    mods = ins.mods[:-1]
    if t in FLT_T:
        ftz = "ftz" in mods
        if any(m != "ftz" for m in mods):
            raise Unsupported(f"`{ins.text}`: unsupported modifier")
        r = p.rd(ins, ins.args[1], t)
        w = p.wr(ins, ins.args[0], t)
        b = num.bits(t)
        op = np.negative if ins.op == "neg" else np.abs

        def f(st, g):
            x = np.asarray(r(st, g))
            if ftz:
                x = num.ftz(x, b)
            w(st, g, op(x))
        return f
    if t not in ("s16", "s32", "s64"):
        raise p.err(ins, f"{ins.op}.{t} is not valid (signed types only)")
    if mods:
        raise p.err(ins, "unexpected modifier")
    r = p.rd(ins, ins.args[1], t)
    w = p.wr(ins, ins.args[0], t)
    ut = _ut(t)
    if ins.op == "neg":
        def f(st, g):
            w(st, g, ut(0) - np.asarray(r(st, g)).view(ut))
    else:
        def f(st, g):
            x = np.asarray(r(st, g))
            w(st, g, np.where(x < 0, ut(0) - x.view(ut), x.view(ut)).astype(ut))
    return f


@body("min", "max")
def h_minmax(p, ins):
    t = ins.mods[-1]
    mods = ins.mods[:-1]
    ismin = ins.op == "min"
    if t in FLT_T:
        ftz = "ftz" in mods
        nanp = "NaN" in mods
        if any(m not in ("ftz", "NaN") for m in mods):
            raise Unsupported(f"`{ins.text}`: unsupported modifier")
        b = num.bits(t)
        dt = npdt(t)
        a, bb = p.rd(ins, ins.args[1], t), p.rd(ins, ins.args[2], t)
        w = p.wr(ins, ins.args[0], t)

        def f(st, g):
            x, y = np.asarray(a(st, g), dt), np.asarray(bb(st, g), dt)
            if ftz:
                x, y = num.ftz(x, b), num.ftz(y, b)
            # -0.0 orders below +0.0
            if ismin:
                r = np.where((x < y) | ((x == y) & np.signbit(x)), x, y)
            else:
                r = np.where((x > y) | ((x == y) & ~np.signbit(x)), x, y)
            xn, yn = np.isnan(x), np.isnan(y)
            if nanp:
                r = np.where(xn | yn, num.CANON.get(b, np.nan), r)
            else:
                r = np.where(xn, y, np.where(yn, x, r))
            w(st, g, num.canon(np.asarray(r, dt), b))
        return f
    if t not in INT_T:
        raise p.err(ins, f"{ins.op}.{t} is not valid")
    if mods:
        raise Unsupported(f"`{ins.text}`: unsupported modifier")
    a, bb = p.rd(ins, ins.args[1], t), p.rd(ins, ins.args[2], t)
    w = p.wr(ins, ins.args[0], t)
    op = np.minimum if ismin else np.maximum

    def f(st, g):
        w(st, g, op(a(st, g), bb(st, g)))
    return f


# -- bit operations

@body("and", "or", "xor")
def h_logic(p, ins):
    t = ins.mods[-1]
    if len(ins.mods) != 1:
        raise p.err(ins, "unexpected modifier")
    op = {"and": np.bitwise_and, "or": np.bitwise_or, "xor": np.bitwise_xor}[ins.op]
    if t == "pred":
        a, b = p.pred_reader(ins, ins.args[1]), p.pred_reader(ins, ins.args[2])
        w = p.wr(ins, ins.args[0], "pred")
        return lambda st, g: w(st, g, op(a(st, g), b(st, g)))
    if t not in ("b16", "b32", "b64"):
        raise p.err(ins, f"{ins.op}.{t} is not valid")
    a, b = p.rd(ins, ins.args[1], t), p.rd(ins, ins.args[2], t)
    w = p.wr(ins, ins.args[0], t)
    return lambda st, g: w(st, g, op(a(st, g), b(st, g)))


@body("not", "cnot")
def h_not(p, ins):
    t = ins.mods[-1]
    if ins.op == "not" and t == "pred":
        a = p.pred_reader(ins, ins.args[1])
        w = p.wr(ins, ins.args[0], "pred")
        return lambda st, g: w(st, g, ~np.asarray(a(st, g)))
    if t not in ("b16", "b32", "b64"):
        raise p.err(ins, f"{ins.op}.{t} is not valid")
    a = p.rd(ins, ins.args[1], t)
    w = p.wr(ins, ins.args[0], t)
    ut = _ut(t)
    if ins.op == "not":
        return lambda st, g: w(st, g, ~np.asarray(a(st, g)))
    return lambda st, g: w(st, g, np.where(np.asarray(a(st, g)) == 0, ut(1), ut(0)).astype(ut))


@body("shl", "shr")
def h_shift(p, ins):
    t = ins.mods[-1]
    k, b = TYPES[t]
    if ins.op == "shl" and k != "b" or b == 8 or k in "fp":
        raise p.err(ins, f"{ins.op}.{t} is not valid")
    a = p.rd(ins, ins.args[1], t)
    s = p.rd(ins, ins.args[2], "u32")
    w = p.wr(ins, ins.args[0], t)
    ut = U[b]
    if ins.op == "shl":
        def f(st, g):
            x = np.asarray(a(st, g)).view(ut)
            n = np.asarray(s(st, g))
            r = np.where(n >= b, ut(0), x << np.minimum(n, b - 1).astype(ut)).astype(ut)
            w(st, g, r)
        return f
    if k == "s":
        sd = S[b]

        def f(st, g):
            x = np.asarray(a(st, g), sd)
            n = np.asarray(s(st, g))
            w(st, g, (x >> np.minimum(n, b - 1).astype(sd)).astype(sd))
        return f

    def f(st, g):
        x = np.asarray(a(st, g)).view(ut)
        n = np.asarray(s(st, g))
        w(st, g, np.where(n >= b, ut(0), x >> np.minimum(n, b - 1).astype(ut)).astype(ut))
    return f


@body("clz", "popc", "brev")
def h_bitcount(p, ins):
    t = ins.mods[-1]
    if t not in ("b32", "b64") or len(ins.mods) != 1:
        raise p.err(ins, f"{ins.op}.{t} is not valid")
    b = num.bits(t)
    a = p.rd(ins, ins.args[1], t)
    if ins.op == "brev":
        w = p.wr(ins, ins.args[0], t)
        return lambda st, g: w(st, g, num.brev(a(st, g), b))
    w = p.wr(ins, ins.args[0], "u32")
    fn = num.clz if ins.op == "clz" else num.popc
    return lambda st, g: w(st, g, fn(a(st, g), b))


@body("bfind")
def h_bfind(p, ins):
    t = ins.mods[-1]
    shiftamt = "shiftamt" in ins.mods
    if t not in ("u32", "u64", "s32", "s64"):
        raise p.err(ins, f"bfind.{t} is not valid")
    b = num.bits(t)
    a = p.rd(ins, ins.args[1], t)
    w = p.wr(ins, ins.args[0], "u32")

    def f(st, g):
        x = np.asarray(a(st, g))
        if tkind(t) == "s":
            x = np.where(x < 0, ~x, x)
        u = x.view(U[b]) if x.ndim else U[b](x)
        nlz = num.clz(u, b).astype(np.int64)
        pos = (b - 1) - nlz
        r = np.where(nlz == b, 0xFFFFFFFF, (b - 1 - pos) if shiftamt else pos)
        w(st, g, np.asarray(r).astype(np.uint64).astype(U32))
    return f


@body("bfe")
def h_bfe(p, ins):
    t = ins.mods[-1]
    if t not in ("u32", "u64", "s32", "s64"):
        raise p.err(ins, f"bfe.{t} is not valid")
    b = num.bits(t)
    a = p.rd(ins, ins.args[1], t)
    pos = p.rd(ins, ins.args[2], "u32")
    ln = p.rd(ins, ins.args[3], "u32")
    w = p.wr(ins, ins.args[0], t)
    signed = tkind(t) == "s"
    return lambda st, g: w(st, g, num.bfe(a(st, g), pos(st, g), ln(st, g), b, signed))


@body("bfi")
def h_bfi(p, ins):
    t = ins.mods[-1]
    if t not in ("b32", "b64"):
        raise p.err(ins, f"bfi.{t} is not valid")
    b = num.bits(t)
    a, base = p.rd(ins, ins.args[1], t), p.rd(ins, ins.args[2], t)
    pos = p.rd(ins, ins.args[3], "u32")
    ln = p.rd(ins, ins.args[4], "u32")
    w = p.wr(ins, ins.args[0], t)
    return lambda st, g: w(st, g, num.bfi(a(st, g), base(st, g), pos(st, g), ln(st, g), b))


@body("prmt")
def h_prmt(p, ins):
    t = ins.mods[0]
    mode = ins.mods[1] if len(ins.mods) == 2 else None
    if t != "b32" or len(ins.mods) > 2 or (mode is not None and mode not in num.PRMT_MODES):
        raise p.err(ins, "expected prmt.b32{.f4e,.b4e,.rc8,.ecl,.ecr,.rc16}")
    a, b, c = (p.rd(ins, x, "b32") for x in ins.args[1:4])
    w = p.wr(ins, ins.args[0], "b32")
    return lambda st, g: w(st, g, num.prmt(a(st, g), b(st, g), c(st, g), mode))


# ---------------------------------------------------------------------------------------------
# comparisons, selection, predicates

INT_CMP = {"eq": np.equal, "ne": np.not_equal, "lt": np.less, "le": np.less_equal, "gt": np.greater,
           "ge": np.greater_equal}
UNS_CMP = {"lo": np.less, "ls": np.less_equal, "hi": np.greater, "hs": np.greater_equal}
BOOL_OPS = {"and": np.logical_and, "or": np.logical_or, "xor": np.logical_xor}


def _float_cmp(op):
    def nan2(a, b):
        return np.isnan(a) | np.isnan(b)
    if op in INT_CMP:
        f = INT_CMP[op]
        return lambda a, b: f(a, b) & ~nan2(a, b)
    if op in ("equ", "neu", "ltu", "leu", "gtu", "geu"):
        f = INT_CMP[op[:2]]
        return lambda a, b: f(a, b) | nan2(a, b)
    if op == "num":
        return lambda a, b: ~nan2(a, b)
    if op == "nan":
        return nan2
    return None


def _compare(p, ins, op, t, ftz):
    k = tkind(t)
    if k == "f":
        f = _float_cmp(op)
        if f is None:
            raise p.err(ins, f"comparison .{op} is not valid for .{t}")
        if ftz:
            b = num.bits(t)
            return lambda a, c: f(num.ftz(np.asarray(a), b), num.ftz(np.asarray(c), b))
        return f
    if ftz:
        raise p.err(ins, ".ftz needs a float type")
    if k == "b":
        if op not in ("eq", "ne"):
            raise p.err(ins, f"comparison .{op} is not valid for .{t}")
        return INT_CMP[op]
    if op in INT_CMP:
        return INT_CMP[op]
    if op in UNS_CMP:
        if k != "u":
            raise p.err(ins, f"comparison .{op} needs an unsigned type")
        return UNS_CMP[op]
    raise p.err(ins, f"unknown comparison .{op}")


@body("setp")
def h_setp(p, ins):
    mods = ins.mods
    t = mods[-1]
    op = mods[0]
    boolop = None
    ftz = False
    for m in mods[1:-1]:
        if m in BOOL_OPS:
            boolop = m
        elif m == "ftz":
            ftz = True
        else:
            raise p.err(ins, f"unexpected modifier .{m}")
    if t == "f16":
        raise Unsupported("setp.f16 is not supported")
    cmp = _compare(p, ins, op, t, ftz)
    d = ins.args[0]
    if d[0] == "pair":
        wp, wq = p.wr(ins, ("name", d[1], 0), "pred"), p.wr(ins, ("name", d[2], 0), "pred")
    else:
        wp, wq = p.wr(ins, d, "pred"), None
    a, b = p.rd(ins, ins.args[1], t), p.rd(ins, ins.args[2], t)
    if boolop is not None:
        if len(ins.args) != 4:
            raise p.err(ins, "setp with a boolean operation needs a predicate operand c")
        c = p.pred_reader(ins, ins.args[3])
        bop = BOOL_OPS[boolop]
    elif len(ins.args) != 3:
        raise p.err(ins, "setp without .and/.or/.xor takes 3 operands")

    def f(st, g):
        n = glen(st, g)
        r = num.arr(cmp(a(st, g), b(st, g)), n)
        if boolop is not None:
            cv = c(st, g)
            pv, qv = bop(r, cv), bop(~r, cv)
        else:
            pv, qv = r, ~r
        wp(st, g, num.arr(pv, n))
        if wq is not None:
            wq(st, g, num.arr(qv, n))
    return f


@body("selp")
def h_selp(p, ins):
    t, _ = _mods(ins)
    a, b = p.rd(ins, ins.args[1], t), p.rd(ins, ins.args[2], t)
    c = p.pred_reader(ins, ins.args[3])
    w = p.wr(ins, ins.args[0], t)
    return lambda st, g: w(st, g, np.where(c(st, g), a(st, g), b(st, g)))


@body("slct")
def h_slct(p, ins):
    mods = ins.mods
    ct = mods[-1]
    t = mods[-2]
    ftz = "ftz" in mods[:-2]
    if ct not in ("s32", "f32"):
        raise p.err(ins, "slct needs a .s32 or .f32 selector type")
    a, b = p.rd(ins, ins.args[1], t), p.rd(ins, ins.args[2], t)
    c = p.rd(ins, ins.args[3], ct)
    w = p.wr(ins, ins.args[0], t)

    def f(st, g):
        cv = np.asarray(c(st, g))
        if ct == "f32":
            if ftz:
                cv = num.ftz(cv, 32)
            nan = np.isnan(cv)
            if np.any(nan):
                j = int(np.argmax(np.atleast_1d(nan)))
                raise Fault("slct with a NaN selector (the PTX ISA leaves the result unspecified)", j)
        w(st, g, np.where(cv >= 0, a(st, g), b(st, g)))
    return f


@body("testp")
def h_testp(p, ins):
    op, t = ins.mods[0], ins.mods[-1]
    if t not in FLT_T:
        raise p.err(ins, "testp needs .f32 or .f64")
    a = p.rd(ins, ins.args[1], t)
    w = p.wr(ins, ins.args[0], "pred")
    tiny = num.TINY[num.bits(t)]
    fns = {
        "finite": np.isfinite,
        "infinite": np.isinf,
        "number": lambda x: ~np.isnan(x),
        "notanumber": np.isnan,
        "normal": lambda x: np.isfinite(x) & (np.abs(x) >= tiny),
        "subnormal": lambda x: (x != 0) & (np.abs(x) < tiny),
    }
    if op not in fns:
        raise p.err(ins, f"unknown testp.{op}")
    fn = fns[op]
    return lambda st, g: w(st, g, num.arr(fn(np.asarray(a(st, g))), glen(st, g)))


# ---------------------------------------------------------------------------------------------
# conversions

FP_RND = ("rn", "rz", "rm", "rp")
INT_RND = ("rni", "rzi", "rmi", "rpi")


@body("cvt")
def h_cvt(p, ins):
    mods = ins.mods
    if len(mods) < 2 or mods[-1] not in TYPES or mods[-2] not in TYPES:
        raise p.err(ins, "expected cvt{.rnd}{.ftz}{.sat}.dtype.atype")
    dt_t, at = mods[-2], mods[-1]
    rnd, ftz, satf = None, False, False
    for m in mods[:-2]:
        if m in FP_RND or m in INT_RND:
            rnd = m
        elif m == "ftz":
            ftz = True
        elif m == "sat":
            satf = True
        else:
            raise Unsupported(f"`{ins.text}`: modifier .{m} is not supported")
    dk, ak = tkind(dt_t), tkind(at)
    if dk in "bp" or ak in "bp":
        raise p.err(ins, "cvt takes typed (.u .s .f) operands")
    r = p.rd(ins, ins.args[1], at)
    w = p.wr(ins, ins.args[0], dt_t)
    dt = npdt(dt_t)
    db = num.bits(dt_t)
    if ak in "us" and dk in "us":
        if rnd is not None or ftz:
            raise p.err(ins, "integer-to-integer cvt takes no rounding or .ftz")
        return lambda st, g: w(st, g, num.int_to_int(r(st, g), at, dt_t, satf))
    if ak in "us":   # int -> float
        if rnd not in FP_RND:
            raise p.err(ins, "integer-to-float cvt needs a rounding modifier .rn .rz .rm .rp")

        def f(st, g):
            x = num.int_to_float(r(st, g), at, dt_t, rnd)
            if satf:
                x = num.sat(np.asarray(x))
            w(st, g, x)
        return f
    if dk in "us":   # float -> int
        if rnd not in INT_RND:
            raise p.err(ins, "float-to-integer cvt needs an integer rounding modifier .rni .rzi .rmi .rpi")
        return lambda st, g: w(st, g, num.float_to_int(r(st, g), rnd, dt_t, ftz))
    # float -> float
    ab = num.bits(at)

    def post(x):
        x = num.canon(x, db)
        if ftz and db == 32:
            x = num.ftz(x, 32)
        if satf:
            x = num.sat(x)
        return x
    if rnd in INT_RND:
        if db != ab:
            raise Unsupported(f"`{ins.text}`: integer rounding between different float types is not supported")
        fn = num.INT_ROUND[rnd]

        def f(st, g):
            x = np.asarray(r(st, g))
            if ftz and ab == 32:
                x = num.ftz(x, 32)
            w(st, g, post(fn(x).astype(dt)))
        return f
    if db < ab and rnd is None:
        raise p.err(ins, "narrowing float cvt needs a rounding modifier .rn .rz .rm .rp")
    if db > ab and rnd is not None:
        raise p.err(ins, "widening float cvt takes no rounding modifier")
    if db == ab and rnd is not None:
        raise p.err(ins, "cvt between equal float types takes only integer rounding")

    def f(st, g):
        x = np.asarray(r(st, g))
        if ftz and ab == 32:
            x = num.ftz(x, 32)
        w(st, g, post(np.asarray(num.float_to_float(x, dt_t, rnd))))
    return f


# ---------------------------------------------------------------------------------------------
# memory


def _space_of(ins):
    sp = [m for m in ins.mods if m in SPACES]
    if len(sp) > 1:
        raise PtxError(f"line {ins.line}: `{ins.text}`: two state spaces")
    return sp[0] if sp else "generic"


def _ldst_mods(p, ins):
    t = ins.mods[-1]
    if t not in TYPES or t in ("pred", "b128"):
        raise p.err(ins, f"bad type .{t}")
    vec = 1
    for m in ins.mods[:-1]:
        if m in ("v2", "v4"):
            vec = int(m[1])
        elif m in SPACES or m in IGNORED_MODS or m.startswith("L1::") or m.startswith("L2::"):
            pass
        else:
            raise Unsupported(f"`{ins.text}`: modifier .{m} is not supported")
    return t, vec


def _address(p, ins, a, space):
    """Address operand -> ('dyn', fn(st,g)->uint64 array or scalar, space) | ('static', addr, space) |
    ('param', var, off)."""
    if a[0] != "addr":
        raise p.err(ins, "expected an address operand [...]")
    base, off = a[1], a[2]
    if base is None:
        return ("static", off % (1 << 64), space)
    v = p.lookup(ins, base)
    if v is None:
        raise p.err(ins, f"unknown name {base}")
    if isinstance(v, Var) and not v.is_reg:
        if v.space == "param":
            if space not in ("param", "generic"):
                raise p.err(ins, f"{base} is a .param variable")
            return ("param", v, off)
        vsp, addr = p.var_addr(ins, v, generic=(space == "generic"))
        if space != "generic" and vsp != space:
            raise p.err(ins, f"{base} is a .{v.space} variable, not .{space}")
        return ("static", (addr + off) % (1 << 64), space)
    if space == "param":
        raise Unsupported(f"`{ins.text}`: .param addresses in registers are not supported")
    i, rb = p.reg(ins, base)
    if rb not in (32, 64):
        raise p.err(ins, f"address register {base} must be 32 or 64 bits")
    o = U64(off % (1 << 64))
    if rb == 64:
        if off:
            return ("dyn", lambda st, g: st.R[i][g] + o, space)
        return ("dyn", lambda st, g: st.R[i][g], space)
    return ("dyn", lambda st, g: st.R[i][g].astype(U64) + o, space)


def _addr_fn(addr):
    kind = addr[0]
    if kind == "dyn":
        f = addr[1]
        return lambda st, g: num.arr(f(st, g), glen(st, g))
    a = U64(addr[1])
    return lambda st, g: np.full(glen(st, g), a, U64)


def segments(st, space, gi, a, nbytes, what):
    """[(sel, viewer, eoff)] for addresses a (uint64 array) of threads gi; sel None = every lane;
    viewer.view(dt) the typed array; eoff the byte offsets into it."""
    if space == "generic":
        mn, mx = int(a.min()), int(a.max())
        w0, w1 = mn >> WIN_SHIFT, mx >> WIN_SHIFT
        if w0 == w1:
            sp = WINDOW_OF.get(w0)
            if sp is None:
                j = 0
                raise Fault(f"{what} at 0x{int(a[j]):x}: not a generic address of any state space", j)
            a2 = a if sp == "global" else a - U64(WINDOW_BASE[sp])
            return segments(st, sp, gi, a2, nbytes, what)
        ws = a >> U64(WIN_SHIFT)
        out = []
        for wv in np.unique(ws):
            sel = np.flatnonzero(ws == wv)
            sp = WINDOW_OF.get(int(wv))
            if sp is None:
                j = int(sel[0])
                raise Fault(f"{what} at 0x{int(a[j]):x}: not a generic address of any state space", j)
            a2 = a[sel] if sp == "global" else a[sel] - U64(WINDOW_BASE[sp])
            try:
                sub = segments(st, sp, gi[sel], a2, nbytes, what)
            except Fault as e:
                if e.pos is not None:
                    e.pos = int(sel[e.pos])
                raise
            for s2, v, eo in sub:
                out.append((sel if s2 is None else sel[s2], v, eo))
        return out
    if nbytes > 1:
        mis = (a & U64(nbytes - 1)) != 0
        if mis.any():
            j = int(np.argmax(mis))
            raise Fault(f"{what} of {nbytes} bytes at {space} address 0x{int(a[j]):x} is not aligned to "
                        f"{nbytes} bytes", j)
    sp = st.spaces[space]
    segs = sp.locate(a, nbytes, what)
    if sp.kind == "flat":
        return segs
    rows_all = st.blk if sp.kind == "block" else st.ar
    out = []
    for sel, r, off in segs:
        g2 = gi if sel is None else gi[sel]
        rows = rows_all if g2 is st.ar else rows_all[g2]
        out.append((sel, sp, rows * sp.stride + (r.col0 + off)))
    return out


def mem_read(st, space, gi, a, t, vec, what):
    dt = npdt(t)
    es = num.bits(t) // 8
    n = len(gi)
    segs = segments(st, space, gi, a, es * vec, what)
    if len(segs) == 1 and segs[0][0] is None:
        _, v, eo = segs[0]
        ei = eo // es
        view = v.view(dt)
        if vec == 1:
            return view[ei]
        return view[ei[:, None] + np.arange(vec)]
    out = np.empty((n, vec) if vec > 1 else n, dt)
    for sel, v, eo in segs:
        ei = eo // es
        view = v.view(dt)
        out[sel] = view[ei] if vec == 1 else view[ei[:, None] + np.arange(vec)]
    return out


def mem_write(st, space, gi, a, t, vec, vals, what):
    dt = npdt(t)
    es = num.bits(t) // 8
    segs = segments(st, space, gi, a, es * vec, what)
    for sel, v, eo in segs:
        ei = eo // es
        view = v.view(dt)
        x = vals if sel is None else vals[sel]
        if vec == 1:
            view[ei] = x
        else:
            view[ei[:, None] + np.arange(vec)] = x


def _param_rw(p, ins, var, off, t, vec):
    es = num.bits(t) // 8
    if off < 0 or off + es * vec > var.size:
        raise p.err(ins, f"access [{var.name}+{off}] of {es * vec} bytes is outside the parameter "
                         f"({var.size} bytes)")
    if off % es:
        raise p.err(ins, f"access [{var.name}+{off}] is not aligned to {es} bytes")
    is_k = var.owner is p.entry and id(var) in p.kparams
    if is_k:
        return ("k", p.kparams[id(var)] + off)
    return ("f", p.fparam(var), off)


@body("ld", "ldu")
def h_ld(p, ins):
    t, vec = _ldst_mods(p, ins)
    space = _space_of(ins)
    d, a = ins.args
    dsts = d[1] if d[0] == "vec" else [d[1]]
    if (d[0] == "vec") != (vec > 1) or len(dsts) != vec:
        raise p.err(ins, "vector operand does not match the .v modifier")
    ws = [p.wr(ins, ("name", x, 0), t) for x in dsts]
    addr = _address(p, ins, a, space)
    dt = npdt(t)
    es = num.bits(t) // 8
    if addr[0] == "param":
        loc = _param_rw(p, ins, addr[1], addr[2], t, vec)
        if loc[0] == "k":
            off = loc[1]

            def f(st, g):
                vals = np.frombuffer(st.kp, dt, vec, off)
                for k, w in enumerate(ws):
                    w(st, g, vals[k])
            return f
        _, pi, off = loc

        def f(st, g):
            raw = np.ascontiguousarray(st.P[pi][g, off:off + es * vec]).view(dt)
            for k, w in enumerate(ws):
                w(st, g, raw[:, k])
        return f
    af = _addr_fn(addr)
    sp = addr[2]
    what = f"ld.{sp}" if sp != "generic" else "ld"

    def f(st, g):
        gi = gidx(st, g)
        vals = mem_read(st, sp, gi, af(st, g), t, vec, what)
        if vec == 1:
            ws[0](st, g, vals)
        else:
            for k, w in enumerate(ws):
                w(st, g, vals[:, k])
    return f


@body("st")
def h_st(p, ins):
    t, vec = _ldst_mods(p, ins)
    space = _space_of(ins)
    a, s = ins.args
    srcs = s[1] if s[0] == "vec" else None
    if (s[0] == "vec") != (vec > 1) or (srcs is not None and len(srcs) != vec):
        raise p.err(ins, "vector operand does not match the .v modifier")
    rs = [p.rd(ins, ("name", x, 0), t) for x in srcs] if srcs else [p.rd(ins, s, t)]
    addr = _address(p, ins, a, space)
    dt = npdt(t)
    es = num.bits(t) // 8
    if addr[0] == "param":
        loc = _param_rw(p, ins, addr[1], addr[2], t, vec)
        if loc[0] == "k":
            raise p.err(ins, "kernel parameters are read-only")
        _, pi, off = loc

        def f(st, g):
            n = glen(st, g)
            vals = np.stack([num.arr(np.asarray(r(st, g), dt), n) for r in rs], 1)
            st.P[pi][g, off:off + es * vec] = np.ascontiguousarray(vals).view(np.uint8).reshape(n, es * vec)
        return f
    af = _addr_fn(addr)
    sp = addr[2]
    what = f"st.{sp}" if sp != "generic" else "st"

    def f(st, g):
        gi = gidx(st, g)
        n = len(gi)
        if vec == 1:
            vals = num.arr(np.asarray(rs[0](st, g), dt), n)
        else:
            vals = np.stack([num.arr(np.asarray(r(st, g), dt), n) for r in rs], 1)
        mem_write(st, sp, gi, af(st, g), t, vec, vals, what)
    return f


ATOM_OPS = {"add", "and", "or", "xor", "min", "max", "exch", "cas", "inc", "dec"}


def _atom_fn(op, t):
    dt = npdt(t)
    k = tkind(t)
    if op == "add":
        if k == "f":
            def f(o, b, c):
                r = num.ftz(np.asarray(o, dt) + np.asarray(b, dt), 32)
                return num.canon(r, 32)
            return f
        ut = _ut(t)
        return lambda o, b, c: (np.asarray(o).view(ut) + np.asarray(b).view(ut)).view(dt)
    if op == "and":
        return lambda o, b, c: o & b
    if op == "or":
        return lambda o, b, c: o | b
    if op == "xor":
        return lambda o, b, c: o ^ b
    if op == "min":
        return lambda o, b, c: np.minimum(o, b)
    if op == "max":
        return lambda o, b, c: np.maximum(o, b)
    if op == "exch":
        return lambda o, b, c: np.asarray(b, dt) + np.zeros_like(o)
    if op == "cas":
        return lambda o, b, c: np.where(o == b, c, o).astype(dt)
    if op == "inc":
        return lambda o, b, c: np.where(o >= b, dt(0), o + dt(1)).astype(dt)
    if op == "dec":
        return lambda o, b, c: np.where((o == 0) | (o > b), b, o - dt(1)).astype(dt)
    raise KeyError(op)


ATOM_TYPES = {
    "add": {"u32", "s32", "u64", "f32"},
    "and": {"b32", "b64"}, "or": {"b32", "b64"}, "xor": {"b32", "b64"},
    "min": {"u32", "s32", "u64", "s64"}, "max": {"u32", "s32", "u64", "s64"},
    "exch": {"b32", "b64"}, "cas": {"b32", "b64"},
    "inc": {"u32"}, "dec": {"u32"},
}


def atomic_rmw(st, space, gi, a, t, op, bv, cv, want_old, what):
    dt = npdt(t)
    es = num.bits(t) // 8
    n = len(gi)
    f = _atom_fn(op, t)
    old = np.empty(n, dt) if want_old else None
    for sel, v, eo in segments(st, space, gi, a, es, what):
        ei = eo // es
        view = v.view(dt)
        b = bv if sel is None else bv[sel]
        c = None if cv is None else (cv if sel is None else cv[sel])
        m = len(ei)
        if m == 1 or np.unique(ei).size == m:
            o = view[ei]
            view[ei] = f(o, b, c)
        elif op == "add" and tkind(t) != "f":
            ut = _ut(t)
            order = np.argsort(ei, kind="stable")
            se = ei[order]
            sb = np.asarray(b).view(ut)[order]
            incl = np.cumsum(sb, dtype=ut)
            excl_all = incl - sb
            start = np.r_[True, se[1:] != se[:-1]]
            gs = np.flatnonzero(start)
            gid = np.cumsum(start) - 1
            base = excl_all[gs]
            excl = excl_all - base[gid]
            mem0 = view[se].view(ut)
            oo = np.empty(m, ut)
            oo[order] = mem0 + excl
            last = np.r_[gs[1:] - 1, m - 1]
            tot = incl[last] - base
            u = se[gs]
            view[u] = (view[u].view(ut) + tot).view(dt)
            o = oo.view(dt)
        else:
            o = np.empty(m, dt)
            for j in range(m):
                e = ei[j]
                ov = view[e]
                o[j] = ov
                view[e] = f(ov, b[j], None if c is None else c[j])
        if want_old:
            if sel is None:
                old[:] = o
            else:
                old[sel] = o
    return old


def _atom_common(p, ins, is_red):
    mods = ins.mods
    t = mods[-1]
    space = "generic"
    op = None
    for m in mods[:-1]:
        if m in ("global", "shared"):
            space = m
        elif m in ATOM_OPS:
            op = m
        elif m in IGNORED_MODS or m.startswith("L2::"):
            pass
        else:
            raise Unsupported(f"`{ins.text}`: modifier .{m} is not supported")
    if op is None:
        raise p.err(ins, "atom/red needs an operation")
    if t not in ATOM_TYPES[op] and not (op in ("exch", "cas") and t in ("u32", "s32", "u64", "s64")) \
            and not (op in ("and", "or", "xor") and t in ("u32", "s32", "u64", "s64")):
        raise Unsupported(f"`{ins.text}`: {op}.{t} is not supported")
    if is_red and op in ("exch", "cas"):
        raise p.err(ins, f"red.{op} is not valid")
    args = ins.args
    if is_red:
        d, a, rest = None, args[0], args[1:]
    else:
        d, a, rest = args[0], args[1], args[2:]
    if len(rest) != (2 if op == "cas" else 1):
        raise p.err(ins, "wrong number of operands")
    addr = _address(p, ins, a, space)
    if addr[0] == "param":
        raise p.err(ins, "atomics on .param are not valid")
    af = _addr_fn(addr)
    sp = addr[2]
    rb = p.rd(ins, rest[0], t)
    rc = p.rd(ins, rest[1], t) if op == "cas" else None
    w = p.wr(ins, d, t) if d is not None else None
    dt = npdt(t)
    what = ("red" if is_red else "atom") + (f".{sp}" if sp != "generic" else "")

    def f(st, g):
        gi = gidx(st, g)
        n = len(gi)
        bv = num.arr(np.asarray(rb(st, g), dt), n)
        cv = num.arr(np.asarray(rc(st, g), dt), n) if rc is not None else None
        old = atomic_rmw(st, sp, gi, af(st, g), t, op, bv, cv, w is not None, what)
        if w is not None:
            w(st, g, old)
    return f


@body("atom")
def h_atom(p, ins):
    return _atom_common(p, ins, False)


@body("red")
def h_red(p, ins):
    return _atom_common(p, ins, True)


@body("membar", "fence", "nanosleep", "prefetch", "prefetchu", "pmevent")
def h_noop(p, ins):
    return lambda st, g: None


@body("activemask")
def h_activemask(p, ins):
    w = p.wr(ins, ins.args[0], "b32")

    def f(st, g):
        gi = gidx(st, g)
        bits = np.zeros(st.nW, U32)
        np.bitwise_or.at(bits, st.wid[gi], U32(1) << st.lane[gi])
        w(st, g, bits[st.wid[gi]])
    return f


# ---------------------------------------------------------------------------------------------
# control flow (terminators): fn(st, g) -> next block index for every lane of g, or None after
# setting st.pc (and the exited / waiting flags) of every lane of g itself.


def _split(st, g, gm):
    """(true lanes, false lanes) as thread index arrays."""
    m = np.asarray(gm(st, g))
    gi = gidx(st, g)
    return gi[m], gi[~m], m


@term("bra")
def t_bra(p, ins):
    if len(ins.args) != 1 or ins.args[0][0] != "name":
        raise p.err(ins, "bra needs a label")
    tgt = p.label_block(ins, ins.args[0][1])
    nxt = p.blk(ins.pc + 1) if ins.pc + 1 in p.pc2blk else None
    gm = p.guard_mask(ins)
    if gm is None:
        return lambda st, g: tgt

    def f(st, g):
        m = gm(st, g)
        if m.all():
            return tgt
        if not m.any():
            return nxt
        gi = gidx(st, g)
        st.pc[gi] = np.where(m, tgt, nxt)
        return None
    return f


def _exit(st, gi):
    st.exited[gi] = True
    st.any_exit = True
    st.n_exit_events += 1


@term("exit")
def t_exit(p, ins):
    nxt = p.blk(ins.pc + 1)
    gm = p.guard_mask(ins)

    def f(st, g):
        if gm is None:
            _exit(st, gidx(st, g))
            return None
        t_, f_, m = _split(st, g, gm)
        _exit(st, t_)
        st.pc[f_] = nxt
        return None
    return f


@term("%end", "ret")
def t_ret(p, ins):
    fn = ins.func
    if ins.op == "ret" and ins.mods and ins.mods != ["uni"]:
        raise p.err(ins, "unexpected modifier")
    if fn.kind == "entry":
        if ins.op == "%end":
            def f(st, g):
                _exit(st, gidx(st, g))
                return None
            return f
        return t_exit(p, ins)
    fi = p.fidx[fn.name]
    nxt = p.blk(ins.pc + 1) if ins.pc + 1 in p.pc2blk else None
    gm = p.guard_mask(ins) if ins.op == "ret" else None

    def f(st, g):
        rp = st.RP[fi]
        if gm is None:
            r = rp[g]
            r0 = r[0]
            if (r == r0).all():
                return int(r0)
            st.pc[gidx(st, g)] = r
            return None
        t_, f_, m = _split(st, g, gm)
        st.pc[t_] = rp[t_]
        st.pc[f_] = nxt
        return None
    return f


@term("trap", "brkpt")
def t_trap(p, ins):
    def f(st, g):
        raise Fault(f"{ins.op} executed")
    return f


def _bytes_reader(p, ins, a, size):
    """Reader of a call argument as raw bytes [n, size] (a .param variable, register or immediate)."""
    if a[0] == "name":
        v = p.lookup(ins, a[1])
        if isinstance(v, Var) and not v.is_reg and v.space == "param":
            if id(v) in p.kparams:
                off = p.kparams[id(v)]
                return lambda st, g: np.broadcast_to(np.frombuffer(st.kp, np.uint8, size, off),
                                                     (glen(st, g), size))
            pi = p.fparam(v)
            if v.size < size:
                raise p.err(ins, f"argument {a[1]} is smaller than the parameter")
            return lambda st, g: st.P[pi][g, :size]
        if isinstance(v, Var) and v.is_reg:
            t = "b" + str(num.bits(v.type)) if v.type != "pred" else None
            if t is None or num.bits(t) // 8 != size:
                raise p.err(ins, f"argument {a[1]} does not match the parameter's size")
            r = p.rd(ins, a, t)
            return lambda st, g: np.ascontiguousarray(num.arr(r(st, g), glen(st, g))).view(np.uint8) \
                .reshape(-1, size)
    if a[0] == "imm":
        t = f"b{size * 8}"
        if size * 8 not in (8, 16, 32, 64):
            raise p.err(ins, "bad immediate argument")
        c = num.const(t, a[1], a[2])
        raw = np.array([c]).view(np.uint8)
        return lambda st, g: np.broadcast_to(raw, (glen(st, g), size))
    raise p.err(ins, f"bad call argument {a}")


def _call_parts(p, ins):
    args = list(ins.args)
    rets = []
    if args and args[0][0] == "list":
        rets = args.pop(0)[1]
    if not args or args[0][0] != "name":
        raise p.err(ins, "call needs a function name")
    fname = args.pop(0)[1]
    params = []
    if args and args[0][0] == "list":
        params = args.pop(0)[1]
    if args:
        raise Unsupported("indirect calls (prototypes / function tables) are not supported")
    callee = p.mod.funcs[fname]
    if len(params) != len(callee.params) or len(rets) != len(callee.rets):
        raise p.err(ins, f"{fname} takes {len(callee.params)} argument(s) and {len(callee.rets)} return "
                         f"value(s)")
    return rets, fname, params, callee


@term("call")
def t_call(p, ins):
    rets, fname, params, callee = _call_parts(p, ins)
    fi = p.fidx[fname]
    copies = []
    for formal, actual in zip(callee.params, params):
        if formal.is_reg:
            copies.append(("reg", p.rd(ins, actual, formal.type), _formal_writer(p, callee, formal)))
        else:
            copies.append(("param", _bytes_reader(p, ins, actual, formal.size), p.fparam(formal)))
    post = ins.extra
    post_blk = p.blk(post.pc)
    after = p.blk(post.pc + 1)
    entry_blk = p.blk(p.func_start[fname])
    gm = p.guard_mask(ins)

    def go(st, g):
        st.RP[fi][g] = post_blk
        for kind, a, b in copies:
            if kind == "reg":
                b(st, g, a(st, g))
            else:
                st.P[b][g] = a(st, g)

    def f(st, g):
        if gm is None:
            go(st, g)
            return entry_blk
        t_, f_, m = _split(st, g, gm)
        if len(t_):
            go(st, t_)
        st.pc[t_] = entry_blk
        st.pc[f_] = after
        return None
    return f


def _formal_writer(p, callee, formal):
    fake = Insn(None, False, "mov", [], callee.scope, callee.line, f"(parameter {formal.name})")
    fake.func = callee
    return p.wr(fake, ("name", formal.name, 0), formal.type)


def _formal_reader(p, callee, formal):
    fake = Insn(None, False, "mov", [], callee.scope, callee.line, f"(parameter {formal.name})")
    fake.func = callee
    return p.rd(fake, ("name", formal.name, 0), formal.type)


@term("%postcall")
def t_postcall(p, ins):
    nxt = p.blk(ins.pc + 1)
    call = ins.extra
    rets, _, _, callee = _call_parts(p, call)
    copies = []
    for formal, actual in zip(callee.rets, rets):
        if formal.is_reg:
            r = _formal_reader(p, callee, formal)
            w = p.wr(call, actual, formal.type)
            copies.append(("reg", r, w))
        else:
            pi = p.fparam(formal)
            size = formal.size
            if actual[0] != "name":
                raise p.err(call, "bad return operand")
            v = p.lookup(call, actual[1])
            if isinstance(v, Var) and not v.is_reg and v.space == "param":
                copies.append(("p2p", pi, p.fparam(v), size))
            elif isinstance(v, Var) and v.is_reg:
                t = f"b{num.bits(v.type)}"
                if num.bits(t) // 8 != size:
                    raise p.err(call, f"return operand {actual[1]} does not match the parameter's size")
                copies.append(("p2r", pi, p.wr(call, actual, t), npdt(t)))
            else:
                raise p.err(call, f"bad return operand {actual[1]}")

    def f(st, g):
        for c in copies:
            if c[0] == "reg":
                c[2](st, g, c[1](st, g))
            elif c[0] == "p2p":
                st.P[c[2]][g, :c[3]] = st.P[c[1]][g, :c[3]]
            else:
                c[2](st, g, np.ascontiguousarray(st.P[c[1]][g]).view(c[3]).reshape(-1))
        return nxt
    return f


# -- barriers and warp collectives

@term("bar", "barrier")
def t_bar(p, ins):
    mods = [m for m in ins.mods if m != "cta"]
    nxt = p.blk(ins.pc + 1)
    gm = p.guard_mask(ins)
    if ins.op == "bar" and mods[:2] == ["warp", "sync"]:
        if len(ins.args) != 1:
            raise p.err(ins, "bar.warp.sync takes a membermask")
        mm = p.rd(ins, ins.args[0], "b32")
        me = p.blk(ins.pc)
        return _collective(p, ins, mm, None, gm, me, nxt)
    if ins.op == "bar":
        if mods not in (["sync"], ["sync", "aligned"]):
            raise Unsupported(f"`{ins.text}`: only bar.sync / barrier.sync are supported")
        aligned = True
    else:
        if mods not in (["sync"], ["sync", "aligned"]):
            raise Unsupported(f"`{ins.text}`: only bar.sync / barrier.sync are supported")
        aligned = "aligned" in mods
    if len(ins.args) not in (1, 2):
        raise p.err(ins, "bar.sync takes a barrier id and an optional thread count")
    rid = p.rd(ins, ins.args[0], "u32")
    rcnt = p.rd(ins, ins.args[1], "u32") if len(ins.args) == 2 else None
    pc_here = ins.pc

    def f(st, g):
        gi = gidx(st, g)
        if gm is not None:
            m = np.asarray(gm(st, g))
            st.pc[gi[~m]] = nxt
            gi = gi[m]
            sub = gi
        else:
            sub = g
        if len(gi) == 0:
            return None
        bid = num.arr(rid(st, sub), len(gi)).astype(np.int64)
        if (bid > 15).any():
            j = int(np.argmax(bid > 15))
            raise Fault(f"barrier id {int(bid[j])} is out of range (0..15)", tid=int(gi[j]))
        if rcnt is not None:
            cnt = num.arr(rcnt(st, sub), len(gi)).astype(np.int64)
            need = st.tpb_r32
            if (cnt != need).any():
                j = int(np.argmax(cnt != need))
                raise Unsupported(f"bar.sync with a thread count of {int(cnt[j])} (only the whole block, "
                                  f"{need}, is supported)")
        st.atbar[gi] = True
        st.barid[gi] = bid
        st.barpc[gi] = pc_here if aligned else -1
        st.pc[gi] = nxt
        st.bar_pending = True
        return None

    def wrapped(st, g):
        try:
            return f(st, g)
        except Unsupported as e:
            raise Fault(str(e))
    return wrapped


def _collective(p, ins, mm_r, op, gm, me, nxt):
    """The membermask protocol of shfl.sync / vote.sync / bar.warp.sync: op(st, E, done_idx, info)
    computes and writes the results of the lanes that complete."""
    text = ins.text

    def f(st, g):
        gi = gidx(st, g)
        if gm is not None:
            m = np.asarray(gm(st, g))
            st.pc[gi[~m]] = nxt
            E = gi[m]
        else:
            E = gi
        n = len(E)
        if n == 0:
            return None
        mm = num.arr(np.asarray(mm_r(st, E)).view(U32), n)
        if st.cw_any:
            Wt = np.flatnonzero(st.cwait & (st.pc == me))
            if len(Wt):
                st.cwait[Wt] = False
                E = np.concatenate([E, Wt])
                mm = np.concatenate([mm, num.arr(np.asarray(mm_r(st, Wt)).view(U32), len(Wt))])
                n = len(E)
                gm_used = True
            else:
                gm_used = False
        else:
            gm_used = False
        lane = st.lane[E]
        w = st.wid[E]
        bit = U32(1) << lane
        notself = (mm & bit) == 0
        if notself.any():
            j = int(np.argmax(notself))
            raise Fault(f"lane {int(lane[j])} executes it but is not in its membermask 0x{int(mm[j]):08x}",
                        tid=int(E[j]))
        alive = st.alive_bits()[w]
        dead = (mm & ~alive) != 0
        if dead.any():
            j = int(np.argmax(dead))
            miss = int(mm[j] & ~alive[j])
            lanes = [k for k in range(32) if miss >> k & 1]
            raise Fault(f"membermask 0x{int(mm[j]):08x} names lane(s) {lanes[:8]} that have exited or do not "
                        f"exist in this block", tid=int(E[j]))
        key = (w.astype(np.int64) << 32) | mm.astype(np.int64)
        k0 = key[0]
        if (key == k0).all():
            inv = np.zeros(n, np.int64)
            orb = np.array([np.bitwise_or.reduce(bit)], U32)
        else:
            uk, inv = np.unique(key, return_inverse=True)
            orb = np.zeros(len(uk), U32)
            np.bitwise_or.at(orb, inv, bit)
        got = orb[inv]
        ok = got == mm
        if not ok.all():
            present = np.zeros(st.nW, U32)
            np.bitwise_or.at(present, w, bit)
            conflict = ((mm & ~got) & present[w]) != 0
            if conflict.any():
                j = int(np.argmax(conflict))
                raise Fault(f"lanes of warp execute it together with different membermasks (lane "
                            f"{int(lane[j])}: 0x{int(mm[j]):08x})", tid=int(E[j]))
        done = np.flatnonzero(ok)
        if op is not None and len(done):
            op(st, E, done, (lane, w, mm, inv, orb, bit))
        if len(done) == n and gm is None and not gm_used:
            return nxt
        D = E[done]
        st.pc[D] = nxt
        if len(done) < n:
            W = E[~ok]
            st.pc[W] = me
            st.cwait[W] = True
            st.cw_any = True
        return None
    return f


@term("shfl")
def t_shfl(p, ins):
    mods = ins.mods
    if "sync" not in mods:
        raise p.err(ins, "shfl without .sync is not valid for sm_70+")
    mode = [m for m in mods if m in ("up", "down", "bfly", "idx")]
    if len(mode) != 1 or mods[-1] != "b32" or len(mods) != 3:
        raise p.err(ins, "expected shfl.sync.{up,down,bfly,idx}.b32")
    mode = mode[0]
    if len(ins.args) != 5:
        raise p.err(ins, "shfl.sync takes d[|p], a, b, c, membermask")
    d = ins.args[0]
    if d[0] == "pair":
        wd = p.wr(ins, ("name", d[1], 0), "b32")
        wp = p.wr(ins, ("name", d[2], 0), "pred")
    else:
        wd, wp = p.wr(ins, d, "b32"), None
    ra = p.rd(ins, ins.args[1], "b32")
    rb = p.rd(ins, ins.args[2], "b32")
    rc = p.rd(ins, ins.args[3], "b32")
    rm = p.rd(ins, ins.args[4], "b32")
    gm = p.guard_mask(ins)
    me, nxt = p.blk(ins.pc), p.blk(ins.pc + 1)

    def op(st, E, done, info):
        lane, w, mm, inv, orb, bit = info
        D = E[done]
        m = len(D)
        av = num.arr(np.asarray(ra(st, D)), m).astype(U32)
        bv = num.arr(np.asarray(rb(st, D)), m).astype(np.int64) & 31
        cv = num.arr(np.asarray(rc(st, D)), m).astype(np.int64)
        ln = lane[done].astype(np.int64)
        wd_ = w[done]
        mmd = mm[done]
        seg = (cv >> 8) & 31
        cl = cv & 31
        maxl = (ln & seg) | (cl & ~seg)
        minl = ln & seg
        if mode == "up":
            j = ln - bv
            pv = j >= maxl
        elif mode == "down":
            j = ln + bv
            pv = j <= maxl
        elif mode == "bfly":
            j = ln ^ bv
            pv = j <= maxl
        else:
            j = minl | (bv & ~seg)
            pv = j <= maxl
        j = np.where(pv, j, ln)
        inmask = ((mmd.astype(np.int64) >> j) & 1) != 0
        if not inmask.all():
            k = int(np.argmax(~inmask))
            raise Fault(f"shfl.sync: lane {int(ln[k])} reads lane {int(j[k])}, which is not in the membermask "
                        f"0x{int(mmd[k]):08x} (the value is unpredictable)", tid=int(D[k]))
        tab = np.zeros(st.nW * 32, U32)
        tab[wd_ * 32 + ln] = av
        wd(st, D, tab[wd_ * 32 + j])
        if wp is not None:
            wp(st, D, pv)

    return _collective(p, ins, rm, op, gm, me, nxt)


@term("vote")
def t_vote(p, ins):
    mods = ins.mods
    if "sync" not in mods:
        raise p.err(ins, "vote without .sync is not valid for sm_70+")
    mode = [m for m in mods if m in ("all", "any", "uni", "ballot")]
    if len(mode) != 1:
        raise p.err(ins, "expected vote.sync.{all,any,uni,ballot}")
    mode = mode[0]
    t = mods[-1]
    if (mode == "ballot") != (t == "b32") or (mode != "ballot" and t != "pred"):
        raise p.err(ins, "vote.sync.ballot.b32 / vote.sync.{all,any,uni}.pred")
    if len(ins.args) != 3:
        raise p.err(ins, "vote.sync takes d, {!}a, membermask")
    wd = p.wr(ins, ins.args[0], t)
    ra = p.pred_reader(ins, ins.args[1])
    rm = p.rd(ins, ins.args[2], "b32")
    gm = p.guard_mask(ins)
    me, nxt = p.blk(ins.pc), p.blk(ins.pc + 1)

    def op(st, E, done, info):
        lane, w, mm, inv, orb, bit = info
        D = E[done]
        m = len(D)
        pv = num.arr(np.asarray(ra(st, D)), m)
        ball = np.zeros(len(orb), U32)
        np.bitwise_or.at(ball, inv[done], np.where(pv, bit[done], U32(0)))
        bl = ball[inv[done]]
        mmd = mm[done]
        if mode == "ballot":
            wd(st, D, bl)
        elif mode == "all":
            wd(st, D, bl == mmd)
        elif mode == "any":
            wd(st, D, bl != 0)
        else:
            wd(st, D, (bl == 0) | (bl == mmd))

    return _collective(p, ins, rm, op, gm, me, nxt)
