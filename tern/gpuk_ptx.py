"""PTX for gpu kernels (tern/gpuk.py): the same semantics as the simulation (tern/gpuk_sim.py), operation
by operation, in the PTX subset of docs/cuda.md (the contract with tern/ptxsim.py and tern/rt_cuda.c).

    gpuk_ptx.source(prog, prefix="tk_")      # a checked program (gpuk.check) -> one PTX module
    uv run python -m tern.gpuk_ptx kernels.tern -o kernels.ptx

Module: `.version 7.8`, `.target sm_90`, `.address_size 64`. Every kernel is a `.visible .entry` named
prefix + gpuk_msl.ident(name) with one parameter per tern parameter (a buf: `.param .u64`, the global
address of element 0; scalars `.s64 .u64 .s32 .u32 .f32`) and `.reqntid` = its group. gpu fns are
inlined at every call (they take arrays and matrices, and recursion is an error, so this terminates).

Values live in registers: 64-bit integers in .b64, 32-bit and narrower integers in .b32 (an int8 / int16
/ uint8 / uint16 normalized: sign- or zero-extended to 32 bits), float32 and float16 in .f32 (a float16
value is held as the float32 of the same value: every half is exactly a float), logic in .pred, an 8 x 8
matrix in two .f32 per lane (see "Matrices"). Literals are moved into registers once per kernel.

Semantics relied on (PTX ISA 7.8), where tern's definition differs from the instruction's:

- `add sub mul.lo` on .s/.u types wrap (two's complement); unary - is `sub 0, x` (wraps at MIN).
- `div` / `rem` by zero are undefined in PTX, and MIN / -1 overflows: the divisor is replaced by 1
  first in both cases (then MIN / 1 = MIN and the remainder 0, as gpuk_sim._safe_divisor), and a zero
  divisor's result is selected as 0. `div.s` truncates toward zero and `rem.s` takes the dividend's
  sign (C); floordiv / floormod adjust by one where the remainder is nonzero with the divisor's
  opposite sign.
- `shl` / `shr` clamp amounts >= the width; tern takes them modulo the width, so the amount is masked
  with width - 1 first (`shr.s` is arithmetic, `shr.u` logical).
- `clz.b32` / `clz.b64` give the width for 0 (as gpuk_sim.h_clz).
- `cvt.rn.f32.{s,u}{32,64}` rounds to nearest even; `cvt.rzi.{s,u}{32,64}.f32` truncates (it saturates
  out of range and NaN, which the simulation makes an error, so any result is fine there). An integer
  -> float16 goes through float32: exact below 2^24, and above 65520 both roundings give inf, so the
  double rounding never differs from the direct one. float32 -> float16 is `cvt.rn.f16.f32` (then
  widened back exactly with `cvt.f32.f16`).
- Integer narrowing keeps the low bits (`cvt.u32.u64`; `bfe.s32` / `and` to normalize a narrow type).
- float32 + - * / and sqrt are `.rn` (IEEE, single rounding, no contraction: there is no fma).
  float min / max are numpy's fmin / fmax, selected exactly: (a < b | isnan(b)) ? a : b (> for max),
  so the non-NaN operand, and b of two equal ones (+0 / -0, which min.f32 orders). != on floats is
  `setp.neu` (true for NaN, as numpy), the other comparisons are the ordered forms.
- `selp` / both sides of `&` `|` and `select` are always evaluated, left to right, as the simulation.

Control flow and the warp collectives. A collective (shfl.sync, vote.sync, bar.warp.sync) must name
in its membermask exactly the lanes that execute it. The emitter never relies on activemask; it uses
two modes of code:

- "free" code: ordinary structured branches (if / while / for / break / continue / return are `bra`),
  lanes of a warp diverge freely. Used for every kernel without warp collectives (the checker allows
  any threadgroup size then), and inside other kernels for each compound statement (if / while / for /
  block) that contains no collective.
- "sync" code: for statements that contain a collective (simd_* reductions, shuffles, broadcast_first,
  is_first, any / all, simdgroup_barrier, mat_mma, or a call of a gpu fn containing one). Such a kernel
  has threadgroups of whole simdgroups (a checker rule) and no lane leaves the code early, so every
  lane of the warp executes every instruction of sync code (all its branches are warp-uniform, from
  `vote.sync.any`), and every collective uses membermask 0xffffffff. Which threads are active is the
  simulation's mask, kept per thread in a predicate (`act`) exactly as gpuk_sim.SimGen computes `m`:
  entry & ~returned & ~broke & ~continued, and if / while / for update it the same way. Side effects
  (loads, stores, atomics, assignments, barriers) are guarded with @act; reductions take the inactive
  lanes' identity; broadcast_first / is_first find the first active lane from `vote.sync.ballot` of
  act. Inactive lanes compute on registers whose values are discarded (possibly never written).
  A free statement inside sync code is entered with `@!act bra` past it; a break / continue / return
  in it that leaves to sync code sets that loop's / function's predicate and branches to its end.

Matrices (no tensor cores). Lane l of a warp holds elements (mat_row(l), mat_col(l) + e), e = 0, 1, of
each 8 x 8 matrix, Apple's layout as gpuk_sim._lane_layout defines it: with the lane's bits b4..b0,
row = 4 b4 + 2 b2 + b1 and col = 4 b3 + 2 b0. mat_load / mat_load_t / mat_store: each lane loads /
stores its two elements. mat_mma: a lane gathers row mat_row of a (4 shuffles x 2 elements, from the
lanes with its b4 b2 b1) and its two columns of b (8 shuffles x 2, from the lanes with its b3 b0) and
sums the 8 products onto c in float32: every operand and partial sum is an integer within 2^24 (the
exactness rule, checked by the simulation), so every order gives the simulation's exact sum. A mats
array is per-lane local memory, 2 floats per matrix.
"""

import os
import struct
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

from . import parser as P
from .gpuk import ATOMICS, FLOATS, INTS, SIMD_RED, Buf, Mat, const_value, literalish
from .gpuk_msl import ident
from .runtime import TernError

# The PTX target. sm_90 is the default (docs/cuda.md); TERN_PTX_ARCH names another, for a device whose
# compute capability is lower -- the emitter's instructions are all sm_70 or older (vote.sync, shfl.sync,
# bar.warp.sync, activemask, atom), so sm_70 and up accept the same modules. A driver rejects PTX whose
# .target is above the device's capability, so a Turing card (sm_75) needs TERN_PTX_ARCH=sm_75.
# Read per call, not once at import, so a caller that sets the variable after importing this module still
# gets the target it asked for; tern/tc/ptx.tern's arch() has always read it that way, and an emitter whose
# .target depended on import order could not stay byte-identical to it.


def arch():
    return os.environ.get("TERN_PTX_ARCH", "sm_90")


def header():
    return f""".version 7.8
.target {arch()}
.address_size 64
"""


FULL = "0xffffffff"  # the membermask of sync code: every lane of the warp
# builtins that need the lanes of a warp together (the rest are per-lane, even mat_load / mat_store)
SYNC_OPS = {*SIMD_RED, "simd_shuffle_xor", "simd_shuffle", "simd_broadcast_first", "simd_is_first", "simd_any",
            "simd_all", "simdgroup_barrier", "mat_mma"}
LDST = {"int64": "s64", "uint64": "u64", "int32": "s32", "uint32": "u32", "int16": "s16", "uint16": "u16",
        "int8": "s8", "uint8": "u8", "float32": "f32", "float16": "b16", "atomic_uint32": "u32",
        "atomic_int32": "s32"}
SIZE = {"int64": 8, "uint64": 8, "int32": 4, "uint32": 4, "int16": 2, "uint16": 2, "int8": 1, "uint8": 1,
        "float32": 4, "float16": 2, "atomic_uint32": 4, "atomic_int32": 4}
SPACE = {"device": "global", "shared": "shared", "local": "local", "mats": "local"}
PARAM_T = {"int64": "s64", "uint64": "u64", "int32": "s32", "uint32": "u32", "float32": "f32"}
TEMP = {"b64": "rd", "b32": "r", "f32": "f", "pred": "p", "b16": "h"}
CMP_INT = {"<": "lt", "<=": "le", ">": "gt", ">=": "ge", "==": "eq", "!=": "ne"}
CMP_FLOAT = {"<": "lt", "<=": "le", ">": "gt", ">=": "ge", "==": "eq", "!=": "neu"}


def rclass(t):
    """The register class of a tern value type."""
    if t == "logic":
        return "pred"
    if t in FLOATS:
        return "f32"
    return "b64" if INTS[t][0] == 64 else "b32"


def ity(t):
    """The PTX integer type of the operations on t (narrow types are held normalized in 32 bits)."""
    w, s = INTS[t]
    return ("s" if s else "u") + str(max(w, 32))


def bty(t):
    return {"b64": "b64", "b32": "b32", "f32": "f32"}[rclass(t)]


def width(t):
    return max(INTS[t][0], 32)


def f32_bits(v):
    return "0f%08X" % struct.unpack("<I", struct.pack("<f", float(np.float32(v))))[0]


def int_imm(v, t):
    """An integer immediate: the two's complement bits of v in t's register width."""
    w = width(t)
    v &= (1 << w) - 1
    return str(v) if v < (1 << (w - 1)) else hex(v)


@dataclass
class Arr:
    """An array: space device / shared / local / mats, element type, a .b64 register with the address
    of element 0 (a global address, or one in the .shared / .local window)."""
    space: str
    elem: str
    base: str


@dataclass
class Loop:
    mode: str  # "free": exit / next are labels; "sync": brk / cont are predicates
    exit: str = None
    next: str = None
    brk: str = None
    cont: str = None


@dataclass
class Ctx:
    """One function body being emitted (the kernel, or an inlined gpu fn instance)."""
    mode: str  # "free" or "sync"
    end: str  # label after the body
    ret: object = None  # result type
    rv: object = None  # result register(s)
    act: str = None  # sync: the active-thread predicate
    dn: str = None  # sync: returned
    loops: list = field(default_factory=list)
    skip: str = None  # inside a free statement of sync code: the label after it


class Ptx:
    """PTX for a checked program (gpuk.Program): one .entry per kernel, gpu fns inlined."""

    def __init__(self, prog, prefix="", path=None):
        self.prog, self.prefix = prog, prefix
        self.path = path  # the main file (its positions carry no file name)
        self.sync_fn = {}
        self.memo = {}
        for name in prog.order:  # callees first
            self.sync_fn[name] = self.has_sync(prog.fns[name].node.body)
        self.lines_of = {}

    # ------------------------------------------------------------------ analysis
    def has_sync(self, node):
        """Does a statement / expression contain a warp collective (directly or in a called gpu fn)?"""
        k = id(node)
        if k in self.memo:
            return self.memo[k]
        r = False
        if isinstance(node, P.Call) and isinstance(node.func, P.Name):
            n = node.func.name
            r = n in SYNC_OPS or self.sync_fn.get(n, False)
        if not r:
            for f in fields(node):
                v = getattr(node, f.name)
                for c in (v if isinstance(v, list) else [v]):
                    if isinstance(c, P.Node) and self.has_sync(c):
                        r = True
                        break
                if r:
                    break
        self.memo[k] = r
        return r

    # ------------------------------------------------------------------ module
    def source(self, prelude=""):
        out = [prelude + header()] if prelude else [header()]
        for name in self.prog.order:
            fn = self.prog.fns[name]
            if fn.kernel:
                out.append(self.kernel(fn))
        return "\n".join(out)

    # ------------------------------------------------------------------ registers, labels, lines
    def reg(self, cls, hint=None):
        self.n += 1
        name = f"%{TEMP[cls]}{self.n}" if hint is None else f"%v{self.n}_{ident(hint)}"
        self.regs[cls].append(name)
        return name

    def label(self, hint):
        self.n += 1
        return f"L{self.n}_{hint}"

    def put(self, s):
        self.out.append("    " + s)

    def place(self, lab):
        self.out.append(f"{lab}:")

    @property
    def sync(self):
        return self.ctx.mode == "sync" and self.ctx.skip is None

    def ins(self, s, side=False):
        """An instruction; side effects (memory, assignments) are guarded with the active predicate in
        sync code."""
        if side and self.sync:
            self.put(f"@{self.ctx.act} {s};")
        else:
            self.put(f"{s};")

    def comment(self, node, what=""):
        pos = getattr(node, "pos", None)
        if not pos:
            return
        line, file = pos[0], (pos[2] if len(pos) > 2 and pos[2] else self.path)
        text = ""
        if file:
            if file not in self.lines_of:
                try:
                    self.lines_of[file] = Path(file).read_text().splitlines()
                except OSError:
                    self.lines_of[file] = []
            ls = self.lines_of[file]
            if 0 < line <= len(ls):
                text = ls[line - 1].strip()
        where = f"{Path(file).name}:{line}" if file else f"line {line}"
        self.put(f"// {where}: {what}{text}")

    def const(self, v, t):
        """A register holding the literal v of type t (moved once, in the prologue)."""
        cls = rclass(t)
        if cls == "pred":
            key = (cls, bool(v))
        elif cls == "f32":
            key = (cls, f32_bits(v))
        else:
            key = (cls, int_imm(int(v), t))
        r = self.consts.get(key)
        if r is None:
            r = self.reg(cls)
            self.consts[key] = r
            if cls == "pred":
                self.pro.append(f"    setp.eq.u32 {r}, 0, {0 if v else 1};")
            else:
                self.pro.append(f"    mov.{cls} {r}, {key[1]};")
        return r

    def u32(self, v):
        return self.const(v, "uint32")

    def special(self, key):
        """Thread / group positions, computed once in the prologue (uint32 registers)."""
        if key in self.specials:
            return self.specials[key]
        pro = self.pro
        g = self.fn.group

        def sreg(name):
            r = self.reg("b32")
            pro.append(f"    mov.u32 {r}, {name};")
            return r
        kind, ax = key if isinstance(key, tuple) else (key, 0)
        xyz = "xyz"[ax]
        if kind == "nctaid":
            r = self.gdim[ax]                      # the logical extent, not %nctaid (the launch is 1-D)
        elif kind == "ctaid":
            lin = sreg("%ctaid.x")                 # gx gy gz blocks on one axis; unpack
            r = self.reg("b32")
            if ax == 0:
                pro.append(f"    rem.u32 {r}, {lin}, {self.gdim[0]};")
            elif ax == 1:
                q = self.reg("b32")
                pro.append(f"    div.u32 {q}, {lin}, {self.gdim[0]};")
                pro.append(f"    rem.u32 {r}, {q}, {self.gdim[1]};")
            else:
                xy = self.reg("b32")
                pro.append(f"    mul.lo.u32 {xy}, {self.gdim[0]}, {self.gdim[1]};")
                pro.append(f"    div.u32 {r}, {lin}, {xy};")
        elif kind in ("tid", "ntid"):
            r = sreg(f"%{kind}.{xyz}")
        elif kind == "gid":
            c, nt, t = self.special(("ctaid", ax)), self.special(("ntid", ax)), self.special(("tid", ax))
            r = self.reg("b32")
            pro.append(f"    mad.lo.u32 {r}, {c}, {nt}, {t};")
        elif kind == "lindex":  # tid.x + tid.y ntid.x + tid.z ntid.x ntid.y
            tx, ty, tz = (self.special(("tid", a)) for a in range(3))
            r1, r = self.reg("b32"), self.reg("b32")
            pro.append(f"    mad.lo.u32 {r1}, {tz}, {self.u32(g[1])}, {ty};")
            pro.append(f"    mad.lo.u32 {r}, {r1}, {self.u32(g[0])}, {tx};")
        elif kind == "lane":
            r = self.reg("b32")
            pro.append(f"    and.b32 {r}, {self.special('lindex')}, 31;")
        elif kind == "sg":
            r = self.reg("b32")
            pro.append(f"    shr.u32 {r}, {self.special('lindex')}, 5;")
        elif kind == "mrow":  # 4 b4 + 2 b2 + b1 = ((lane >> 2) & 4) | ((lane >> 1) & 3)
            ln = self.special("lane")
            a, b, r = self.reg("b32"), self.reg("b32"), self.reg("b32")
            pro += [f"    shr.u32 {a}, {ln}, 2;", f"    and.b32 {a}, {a}, 4;", f"    shr.u32 {b}, {ln}, 1;",
                    f"    and.b32 {b}, {b}, 3;", f"    or.b32 {r}, {a}, {b};"]
        elif kind == "mcol":  # 4 b3 + 2 b0 = ((lane >> 1) & 4) | ((lane & 1) << 1)
            ln = self.special("lane")
            a, b, r = self.reg("b32"), self.reg("b32"), self.reg("b32")
            pro += [f"    shr.u32 {a}, {ln}, 1;", f"    and.b32 {a}, {a}, 4;", f"    and.b32 {b}, {ln}, 1;",
                    f"    shl.b32 {b}, {b}, 1;", f"    or.b32 {r}, {a}, {b};"]
        else:  # pragma: no cover
            raise KeyError(key)
        self.specials[key] = r
        return r

    # ------------------------------------------------------------------ kernels
    def kernel(self, fn):
        self.fn = fn
        self.n = 0
        self.regs = {c: [] for c in TEMP}
        self.out, self.pro, self.decls = [], [], []
        self.consts, self.specials = {}, {}
        kname = self.prefix + ident(fn.name)
        params, scope = [], {}
        for k, (p, t) in enumerate(fn.params):
            pn = f"{kname}_param_{k}"
            if isinstance(t, Buf):
                params.append(f"    .param .u64 {pn}")
                a, b = self.reg("b64"), self.reg("b64", "buf_" + p)
                self.pro += [f"    ld.param.u64 {a}, [{pn}];", f"    cvta.to.global.u64 {b}, {a};"]
                scope[p] = (Arr("device", t.elem, b), t)
            else:
                params.append(f"    .param .{PARAM_T[t]} {pn}")
                r = self.reg(rclass(t), p)
                self.pro.append(f"    ld.param.{PARAM_T[t]} {r}, [{pn}];")
                scope[p] = (r, t)
        # The logical grid, as three more parameters. CUDA takes 2^31 - 1 blocks on axis 0 but only 65535 on
        # axes 1 and 2, and a launch like the embedding's w2h ([cdiv(D, 256), V] = [1, 177147, 1] for the 3^11
        # vocabulary) is far past that on y while leaving x at 1. So the launch is one dimensional -- gx gy gz
        # blocks on x -- and group_id / grid_groups are derived from these (`special`), which costs a few
        # integer instructions per thread and lifts the limit to 2^31 - 1 blocks in total.
        self.gdim = []
        for i, ax in enumerate("xyz"):
            pn = f"{kname}_grid_{ax}"
            params.append(f"    .param .u32 {pn}")
            r = self.reg("b32", f"grid_{ax}")
            self.pro.append(f"    ld.param.u32 {r}, [{pn}];")
            self.gdim.append(r)

        self.scopes = [scope]
        mode = "sync" if self.sync_fn[fn.name] else "free"
        self.ctx = Ctx(mode, self.label("end"))
        if mode == "sync":
            self.ctx.act, self.ctx.dn = self.reg("pred", "act"), self.reg("pred", "dn")
            self.pro += [f"    setp.eq.u32 {self.ctx.act}, 0, 0;", f"    setp.eq.u32 {self.ctx.dn}, 0, 1;"]
        self.block(fn.node.body.stmts)
        self.place(self.ctx.end)
        self.put("ret;")
        g = fn.group
        head = [f"// gpu kernel {fn.name} ({'sync' if mode == 'sync' else 'free'} code at the top level)",
                f".visible .entry {kname}(", ",\n".join(params), ")", f".reqntid {g[0]}, {g[1]}, {g[2]}", "{"]
        regs = []
        for cls, names in self.regs.items():
            for i in range(0, len(names), 8):
                regs.append(f"    .reg .{cls} {', '.join(names[i:i + 8])};")
        return "\n".join(head + regs + self.decls + self.pro + self.out + ["}", ""])

    # ------------------------------------------------------------------ statements
    def lookup(self, name):
        for s in reversed(self.scopes):
            if name in s:
                return s[name]
        raise KeyError(name)  # pragma: no cover (checked)

    def mask(self, entry):
        """act = entry & ~dn & ~brk & ~cont (gpuk_sim.SimGen.mask_expr)."""
        c = self.ctx
        self.put(f"mov.pred {c.act}, {entry};")
        offs = [c.dn] + ([c.loops[-1].brk, c.loops[-1].cont] if c.loops else [])
        for o in offs:
            t = self.reg("pred")
            self.put(f"not.pred {t}, {o};")
            self.put(f"and.pred {c.act}, {c.act}, {t};")

    def block(self, stmts):
        self.scopes.append({})
        entry = None
        if self.sync:
            entry = self.reg("pred")
            self.put(f"mov.pred {entry}, {self.ctx.act};")
        for s in stmts:
            compound = isinstance(s, (P.If, P.While, P.For, P.Block))
            if compound and self.sync and not self.has_sync(s):
                self.free_stmt(s)
            else:
                self.stmt(s)
            if compound and self.sync:
                self.mask(entry)
        self.scopes.pop()

    def free_stmt(self, s):
        """A statement without collectives in sync code: only the active threads run it, with branches."""
        self.comment(s, "(free) ")
        skip = self.label("skip")
        self.put(f"@!{self.ctx.act} bra {skip};")
        self.ctx.skip = skip
        self.stmt(s, quiet=True)
        self.ctx.skip = None
        self.place(skip)

    def wany(self, p):
        """A warp-uniform predicate: does any lane have p?"""
        q = self.reg("pred")
        self.put(f"vote.sync.any.pred {q}, {p}, {FULL};")
        return q

    def copy(self, v, t):
        if isinstance(t, Mat):
            return tuple(self.copy(x, "float32") for x in v)
        r = self.reg(rclass(t))
        self.put(f"mov.{rclass(t)} {r}, {v};")
        return r

    def assign(self, dst, v, t):
        if isinstance(t, Mat):
            for d, x in zip(dst, v):
                self.ins(f"mov.f32 {d}, {x}", side=True)
        else:
            self.ins(f"mov.{rclass(t)} {dst}, {v}", side=True)

    def stmt(self, s, quiet=False):
        prog = self.prog
        if not quiet and not isinstance(s, P.Block):
            self.comment(s)
        match s:
            case P.Let(name=name, value=value):
                t = prog.vars[id(s)]
                if id(s) in prog.arrays:
                    b, n = prog.arrays[id(s)]
                    self.scopes[-1][name] = (self.array(name, b, n), t)
                    return
                x = self.expr(value)
                if isinstance(t, Mat):
                    v = tuple(self.reg("f32", f"{name}_{e}") for e in range(2))
                else:
                    v = self.reg(rclass(t), name)
                self.assign(v, x, t)
                self.scopes[-1][name] = (v, t)
            case P.Assign(name=name, value=value):
                v, t = self.lookup(name)
                x = self.expr(value)
                self.assign(v, x, t)
            case P.SetIndex(obj=obj, index=index, value=value):
                a, t = self.lookup(obj.name)
                i = self.expr(index)
                x = self.expr(value)
                if a.space == "mats":
                    self.mat_put(a, i, prog.ty[id(index)], x)
                else:
                    self.store(a, i, prog.ty[id(index)], x)
            case P.If():
                (self.if_sync if self.sync else self.if_free)(s)
            case P.While():
                (self.while_sync if self.sync else self.while_free)(s)
            case P.For():
                (self.for_sync if self.sync else self.for_free)(s)
            case P.Break() | P.Continue():
                brk = isinstance(s, P.Break)
                lp = self.ctx.loops[-1]
                if self.sync:  # (the innermost loop is sync code too)
                    p = lp.brk if brk else lp.cont
                    self.put(f"or.pred {p}, {p}, {self.ctx.act};")
                    self.put(f"setp.eq.u32 {self.ctx.act}, 0, 1;")
                elif lp.mode == "free":
                    self.put(f"bra {lp.exit if brk else lp.next};")
                else:  # leaving a free statement for its sync loop
                    self.put(f"setp.eq.u32 {lp.brk if brk else lp.cont}, 0, 0;")
                    self.put(f"bra {self.ctx.skip};")
            case P.Block():
                self.block(s.stmts)
            case P.Return(value=value):
                c = self.ctx
                if value is not None:
                    x = self.expr(value)
                    self.assign(c.rv, x, c.ret)
                if self.sync:
                    self.put(f"or.pred {c.dn}, {c.dn}, {c.act};")
                    self.put(f"setp.eq.u32 {c.act}, 0, 1;")
                elif c.mode == "free":
                    self.put(f"bra {c.end};")
                else:
                    self.put(f"setp.eq.u32 {c.dn}, 0, 0;")
                    self.put(f"bra {c.skip};")
            case _:
                self.expr(s)

    # -- if / while / for, free: branches
    def if_free(self, s):
        c = self.expr(s.cond)
        lelse, lend = self.label("else"), self.label("endif")
        self.put(f"@!{c} bra {lelse};")
        self.block(s.then.stmts)
        if s.orelse is not None:
            self.put(f"bra {lend};")
        self.place(lelse)
        if s.orelse is not None:
            self.block(s.orelse.stmts if isinstance(s.orelse, P.Block) else [s.orelse])
            self.place(lend)

    def while_free(self, s):
        top, ex = self.label("while"), self.label("wend")
        self.place(top)
        c = self.expr(s.cond)
        self.put(f"@!{c} bra {ex};")
        self.ctx.loops.append(Loop("free", exit=ex, next=top))
        self.block(s.body.stmts)
        self.ctx.loops.pop()
        self.put(f"bra {top};")
        self.place(ex)

    def for_free(self, s):
        t = self.prog.vars[id(s)]
        lo, hi = self.expr(s.lo), self.expr(s.hi)
        iv, hv = self.reg(rclass(t), s.var), self.copy(hi, t)
        self.put(f"mov.{rclass(t)} {iv}, {lo};")
        top, nxt, ex = self.label("for"), self.label("fnext"), self.label("fend")
        self.place(top)
        p = self.reg("pred")
        self.put(f"setp.lt.{ity(t)} {p}, {iv}, {hv};")
        self.put(f"@!{p} bra {ex};")
        self.ctx.loops.append(Loop("free", exit=ex, next=nxt))
        self.scopes.append({s.var: (iv, t)})
        self.block(s.body.stmts)
        self.scopes.pop()
        self.ctx.loops.pop()
        self.place(nxt)
        self.put(f"add.{ity(t)} {iv}, {iv}, {self.const(1, t)};")
        self.put(f"bra {top};")
        self.place(ex)

    # -- if / while / for, sync: the simulation's masks, warp-uniform branches
    def if_sync(self, s):
        ctx = self.ctx
        c = self.copy(self.expr(s.cond), "logic")
        mi = self.reg("pred")
        self.put(f"mov.pred {mi}, {ctx.act};")
        self.put(f"and.pred {ctx.act}, {mi}, {c};")
        lelse, lend = self.label("else"), self.label("endif")
        self.put(f"@!{self.wany(ctx.act)} bra {lelse};")
        self.block(s.then.stmts)
        self.place(lelse)
        if s.orelse is not None:
            nc = self.reg("pred")
            self.put(f"not.pred {nc}, {c};")
            m = self.reg("pred")
            self.put(f"and.pred {m}, {mi}, {nc};")
            self.mask(m)
            self.put(f"@!{self.wany(ctx.act)} bra {lend};")
            self.block(s.orelse.stmts if isinstance(s.orelse, P.Block) else [s.orelse])
            self.place(lend)
        self.put(f"mov.pred {ctx.act}, {mi};")

    def loop_sync(self):
        lp = Loop("sync", brk=self.reg("pred", "brk"), cont=self.reg("pred", "cont"))
        self.put(f"setp.eq.u32 {lp.brk}, 0, 1;")
        return lp

    def while_sync(self, s):
        ctx = self.ctx
        mw = self.reg("pred")
        self.put(f"mov.pred {mw}, {ctx.act};")
        lp = self.loop_sync()
        top, ex = self.label("while"), self.label("wend")
        self.place(top)
        self.put(f"setp.eq.u32 {lp.cont}, 0, 1;")
        t1, t2 = self.reg("pred"), self.reg("pred")
        self.put(f"not.pred {t1}, {ctx.dn};")
        self.put(f"not.pred {t2}, {lp.brk};")
        self.put(f"and.pred {ctx.act}, {mw}, {t1};")
        self.put(f"and.pred {ctx.act}, {ctx.act}, {t2};")
        c = self.expr(s.cond)
        self.put(f"and.pred {ctx.act}, {ctx.act}, {c};")
        self.put(f"@!{self.wany(ctx.act)} bra {ex};")
        ctx.loops.append(lp)
        self.block(s.body.stmts)
        ctx.loops.pop()
        self.put(f"bra {top};")
        self.place(ex)
        self.put(f"mov.pred {ctx.act}, {mw};")

    def for_sync(self, s):
        ctx = self.ctx
        t = self.prog.vars[id(s)]
        lo, hi = self.expr(s.lo), self.expr(s.hi)
        iv, hv = self.reg(rclass(t), s.var), self.copy(hi, t)
        self.put(f"mov.{rclass(t)} {iv}, {lo};")
        mw = self.reg("pred")
        self.put(f"mov.pred {mw}, {ctx.act};")
        lp = self.loop_sync()
        top, ex = self.label("for"), self.label("fend")
        self.place(top)
        self.put(f"setp.eq.u32 {lp.cont}, 0, 1;")
        p, t1, t2 = self.reg("pred"), self.reg("pred"), self.reg("pred")
        self.put(f"setp.lt.{ity(t)} {p}, {iv}, {hv};")
        self.put(f"not.pred {t1}, {ctx.dn};")
        self.put(f"not.pred {t2}, {lp.brk};")
        self.put(f"and.pred {ctx.act}, {mw}, {t1};")
        self.put(f"and.pred {ctx.act}, {ctx.act}, {t2};")
        self.put(f"and.pred {ctx.act}, {ctx.act}, {p};")
        self.put(f"@!{self.wany(ctx.act)} bra {ex};")
        mit = self.copy(ctx.act, "logic")
        ctx.loops.append(lp)
        self.scopes.append({s.var: (iv, t)})
        self.block(s.body.stmts)
        self.scopes.pop()
        ctx.loops.pop()
        inc = self.reg("pred")  # iv + 1 where mit & ~dn & ~brk
        self.put(f"not.pred {t1}, {ctx.dn};")
        self.put(f"not.pred {t2}, {lp.brk};")
        self.put(f"and.pred {inc}, {mit}, {t1};")
        self.put(f"and.pred {inc}, {inc}, {t2};")
        self.put(f"@{inc} add.{ity(t)} {iv}, {iv}, {self.const(1, t)};")
        self.put(f"bra {top};")
        self.place(ex)
        self.put(f"mov.pred {ctx.act}, {mw};")

    # ------------------------------------------------------------------ arrays
    def array(self, name, b, n):
        """A shared / local / mats array declared here; local and mats arrays start zeroed (each time the
        declaration runs, as the simulation's)."""
        sym = f"{b.space[:2]}{self.n + 1}_{ident(name)}"
        self.n += 1
        if b.space == "mats":
            nbytes = 8 * n
        else:
            nbytes = SIZE[b.elem] * n
        nbytes = (nbytes + 7) // 8 * 8
        ss = SPACE[b.space]
        self.decls.append(f"    .{ss} .align 8 .b8 {sym}[{nbytes}];")
        base = self.reg("b64", "a_" + name)
        self.pro.append(f"    mov.u64 {base}, {sym};")
        if b.space in ("local", "mats"):
            z = self.const(0, "uint64")
            words = nbytes // 8
            if words <= 16:
                for k in range(words):
                    self.put(f"st.local.u64 [{base}+{8 * k}], {z};")
            else:  # a loop over the 8-byte words
                a, e, p = self.reg("b64"), self.reg("b64"), self.reg("pred")
                top = self.label("zero")
                self.put(f"mov.b64 {a}, {base};")
                self.put(f"add.u64 {e}, {base}, {self.const(nbytes, 'uint64')};")
                self.place(top)
                self.put(f"st.local.u64 [{a}], {z};")
                self.put(f"add.u64 {a}, {a}, {self.const(8, 'uint64')};")
                self.put(f"setp.lt.u64 {p}, {a}, {e};")
                self.put(f"@{p} bra {top};")
        return Arr(b.space, b.elem, base)

    def to64(self, v, t):
        """An index as a 64-bit integer (sign- or zero-extended by its type)."""
        if width(t) == 64:
            return v
        r = self.reg("b64")
        self.put(f"cvt.{'s64.s32' if INTS[t][1] else 'u64.u32'} {r}, {v};")
        return r

    def addr(self, a, i, it, size):
        r = self.reg("b64")
        self.put(f"mad.lo.s64 {r}, {self.to64(i, it)}, {self.const(size, 'int64')}, {a.base};")
        return r

    def load(self, a, i, it):
        ad = self.addr(a, i, it, SIZE[a.elem])
        ss = SPACE[a.space]
        if a.elem == "float16":
            h, r = self.reg("b16"), self.reg("f32")
            self.ins(f"ld.{ss}.b16 {h}, [{ad}]", side=True)
            self.put(f"cvt.f32.f16 {r}, {h};")
            return r
        r = self.reg(rclass(a.elem))
        self.ins(f"ld.{ss}.{LDST[a.elem]} {r}, [{ad}]", side=True)
        return r

    def store_at(self, ss, elem, ad, x):
        if elem == "float16":
            h = self.reg("b16")
            self.put(f"cvt.rn.f16.f32 {h}, {x};")
            self.ins(f"st.{ss}.b16 [{ad}], {h}", side=True)
        else:
            self.ins(f"st.{ss}.{LDST[elem]} [{ad}], {x}", side=True)

    def store(self, a, i, it, x):
        self.store_at(SPACE[a.space], a.elem, self.addr(a, i, it, SIZE[a.elem]), x)

    # ------------------------------------------------------------------ expressions
    def expr(self, e):
        t = self.prog.ty[id(e)]
        if literalish(e):
            return self.const(const_value(e), t)
        match e:
            case P.LogicLit(value=v):
                return self.const(v > 0, "logic")
            case P.Name(name=name):
                return self.lookup(name)[0]
            case P.Unary(operand=o):
                x = self.expr(o)
                r = self.reg(rclass(t))
                if t == "logic":
                    self.put(f"not.pred {r}, {x};")
                elif t in INTS:  # wraps at MIN
                    self.put(f"sub.{ity(t)} {r}, {self.const(0, t)}, {x};")
                else:
                    self.put(f"neg.f32 {r}, {x};")
                return r
            case P.Binary(op=op, left=l, right=r):
                a, b = self.expr(l), self.expr(r)
                return self.binary(op, a, b, self.prog.ty[id(l)])
            case P.Index(obj=obj, index=index):
                arr, _ = self.lookup(obj.name)
                i = self.expr(index)
                if arr.space == "mats":
                    return self.mat_get(arr, i, self.prog.ty[id(index)])
                return self.load(arr, i, self.prog.ty[id(index)])
            case P.Call(func=P.Name(name=name), args=args):
                return self.call(e, name, args, t)
        raise TernError(f"gpu kernel: cannot translate {type(e).__name__} to PTX", e.pos)  # pragma: no cover

    def binary(self, op, a, b, lt):
        if op in ("&", "|"):
            r = self.reg("pred")
            self.put(f"{'and' if op == '&' else 'or'}.pred {r}, {a}, {b};")
            return r
        if op in CMP_INT:
            r = self.reg("pred")
            if lt == "logic":
                self.put(f"xor.pred {r}, {a}, {b};")
                if op == "==":
                    self.put(f"not.pred {r}, {r};")
            elif lt in FLOATS:
                self.put(f"setp.{CMP_FLOAT[op]}.f32 {r}, {a}, {b};")
            else:
                self.put(f"setp.{CMP_INT[op]}.{ity(lt)} {r}, {a}, {b};")
            return r
        r = self.reg(rclass(lt))
        if lt in INTS:
            mn = {"+": "add", "-": "sub", "*": "mul.lo"}[op]
            self.put(f"{mn}.{ity(lt)} {r}, {a}, {b};")
        else:
            mn = {"+": "add", "-": "sub", "*": "mul", "/": "div"}[op]
            self.put(f"{mn}.rn.f32 {r}, {a}, {b};")
        return r

    # -- conversions (gpuk_sim.h_conv)
    def convert(self, x, src, dst):
        if src == dst or (src in FLOATS and dst == "float32"):  # (a float16 is held as its float32)
            return x
        r = self.reg(rclass(dst))
        if src in INTS and dst in INTS:
            ws, wd = width(src), width(dst)
            if INTS[dst][0] < 32:  # keep the low bits, normalized: sign- / zero-extended to 32
                y = x
                if ws == 64:
                    y = self.reg("b32")
                    self.put(f"cvt.u32.u64 {y}, {x};")
                bits = INTS[dst][0]
                if INTS[dst][1]:
                    self.put(f"bfe.s32 {r}, {y}, 0, {bits};")
                else:
                    self.put(f"and.b32 {r}, {y}, {(1 << bits) - 1};")
            elif wd == 64 and ws == 32:
                self.put(f"cvt.{'s64.s32' if INTS[src][1] else 'u64.u32'} {r}, {x};")
            elif wd == 32 and ws == 64:
                self.put(f"cvt.u32.u64 {r}, {x};")
            else:
                self.put(f"mov.{rclass(dst)} {r}, {x};")
            return r
        if src in INTS:  # integer -> float: round to nearest even
            self.put(f"cvt.rn.f32.{ity(src)} {r}, {x};")
            if dst == "float16":
                return self.to_half(r)
            return r
        if dst in INTS:  # float -> integer: truncate (out of range: an error in the simulation)
            self.put(f"cvt.rzi.{ity(dst)}.f32 {r}, {x};")
            return r
        return self.to_half(x)  # float32 -> float16

    def to_half(self, x):
        h, r = self.reg("b16"), self.reg("f32")
        self.put(f"cvt.rn.f16.f32 {h}, {x};")
        self.put(f"cvt.f32.f16 {r}, {h};")
        return r

    # -- integer helpers
    def divide(self, name, a, b, t):
        """floordiv / floormod / quot / rem (gpuk_sim.h_*): divisor 0 -> 0, MIN / -1 -> MIN (rem 0)."""
        ty, cls = ity(t), rclass(t)
        z = self.reg("pred")
        self.put(f"setp.eq.{ty} {z}, {b}, {self.const(0, t)};")
        bad = z
        if INTS[t][1]:
            p1, p2, bad = self.reg("pred"), self.reg("pred"), self.reg("pred")
            self.put(f"setp.eq.{ty} {p1}, {a}, {self.const(-(1 << (width(t) - 1)), t)};")
            self.put(f"setp.eq.{ty} {p2}, {b}, {self.const(-1, t)};")
            self.put(f"and.pred {p1}, {p1}, {p2};")
            self.put(f"or.pred {bad}, {z}, {p1};")
        bb = self.reg(cls)
        self.put(f"selp.{cls} {bb}, {self.const(1, t)}, {b}, {bad};")
        q, r = self.reg(cls), self.reg(cls)
        if name in ("floordiv", "quot"):
            self.put(f"div.{ty} {q}, {a}, {bb};")
        if name != "quot":
            self.put(f"rem.{ty} {r}, {a}, {bb};")
        res = q if name in ("floordiv", "quot") else r
        if INTS[t][1] and name in ("floordiv", "floormod"):  # the remainder's sign differs from the divisor's
            nz, ng, x = self.reg("pred"), self.reg("pred"), self.reg(cls)
            self.put(f"setp.ne.{ty} {nz}, {r}, {self.const(0, t)};")
            self.put(f"xor.{cls} {x}, {r}, {bb};")
            self.put(f"setp.lt.{ty} {ng}, {x}, {self.const(0, t)};")
            self.put(f"and.pred {nz}, {nz}, {ng};")
            adj = self.reg(cls)
            if name == "floordiv":
                self.put(f"sub.{ty} {adj}, {q}, {self.const(1, t)};")
            else:
                self.put(f"add.{ty} {adj}, {r}, {bb};")
            res2 = self.reg(cls)
            self.put(f"selp.{cls} {res2}, {adj}, {res}, {nz};")
            res = res2
        out = self.reg(cls)
        self.put(f"selp.{cls} {out}, {self.const(0, t)}, {res}, {z};")
        return out

    def shift(self, x, k, t, kt, left):
        """bit_shl / bit_shr: the amount modulo the width (shl / shr clamp it instead)."""
        k32 = k
        if width(kt) == 64:
            k32 = self.reg("b32")
            self.put(f"cvt.u32.u64 {k32}, {k};")
        m = self.reg("b32")
        self.put(f"and.b32 {m}, {k32}, {width(t) - 1};")
        r = self.reg(rclass(t))
        w = width(t)
        if left:
            self.put(f"shl.b{w} {r}, {x}, {m};")
        else:
            self.put(f"shr.{ity(t)} {r}, {x}, {m};")
            if w == 64 and ity(t) == "s64":
                # A no-op mask, to keep ptxas off a miscompilation of its own. From -O1 up (so at every
                # level the driver's JIT uses) ptxas rewrites add.s64(shr.s64(x, k), shl.b64(x, 64 - k))
                # into a 64-bit rotate-left by 64 - k, which is only right for shr.u64: the sign bits the
                # arithmetic shift replicated are dropped. In SASS the pair becomes SHF.L.W.U32.HI, and
                # k1 (shr.s64) and k2 (shr.u64) assemble to byte-identical code -- the .s is simply
                # ignored. It needs the amounts to constant-fold and to sum to 64, it is 64-bit only (the
                # 32-bit form is a correct LEA.HI.SX32), and it is not Turing-specific: sm_75 through
                # sm_90 all do it. Combining with add or sub triggers it; or and xor do not.
                #
                # NVIDIA fixed it in CUDA 13.3: ptxas 12.0, 12.9 and 13.2.86 all emit the rotate,
                # 13.3.73 and 13.4.92 emit a correct sign-replicating SHF.R.S. That does not retire
                # this, because nothing here runs ptxas -- rt_cuda.c hands the PTX to the driver's JIT
                # through cuModuleLoadData, and the JIT is the driver's, not the toolkit's. A driver
                # older than the 13.3 generation still miscompiles it (572.16, a 12.8-era JIT, does:
                # measured on hardware). Drop this once the oldest driver worth supporting is past it.
                #
                # The mask perturbs the pass ordering so the rotate matcher misses, and ptxas folds it
                # away afterwards -- the repro kernel is 64 SASS instructions with and without it. That
                # makes this a heuristic, not a semantic fix: or.b64 r, 0 and xor.b64 r, 0 work too,
                # add.s64 r, 0 and max.s64 r, r do not, and a later ptxas could see through all of them.
                # The airtight alternative is cuModuleLoadDataEx with CU_JIT_OPTIMIZATION_LEVEL = 0 in
                # tern/rt_cuda.c, which would turn off every JIT optimisation, not just this one.
                r2 = self.reg(rclass(t))
                self.put(f"and.b64 {r2}, {r}, -1;")
                r = r2
        return r

    def selp(self, c, a, b, t):
        if t == "logic":  # (c & a) | (~c & b)
            nc, x, y, r = self.reg("pred"), self.reg("pred"), self.reg("pred"), self.reg("pred")
            self.put(f"and.pred {x}, {c}, {a};")
            self.put(f"not.pred {nc}, {c};")
            self.put(f"and.pred {y}, {nc}, {b};")
            self.put(f"or.pred {r}, {x}, {y};")
            return r
        r = self.reg(rclass(t))
        self.put(f"selp.{rclass(t)} {r}, {a}, {b}, {c};")
        return r

    def minmax(self, op, a, b, t):
        r = self.reg(rclass(t))
        if t not in FLOATS:
            self.put(f"{op}.{ity(t)} {r}, {a}, {b};")
            return r
        # numpy's fmin / fmax: (a < b | isnan(b)) ? a : b (and > for max): the non-NaN operand, and b for
        # equal operands (+0 / -0), where min.f32 / max.f32 may order the zeros
        p, q = self.reg("pred"), self.reg("pred")
        self.put(f"setp.{'lt' if op == 'min' else 'gt'}.f32 {p}, {a}, {b};")
        self.put(f"setp.nan.f32 {q}, {b}, {b};")
        self.put(f"or.pred {p}, {p}, {q};")
        self.put(f"selp.f32 {r}, {a}, {b}, {p};")
        return r

    # -- calls
    def call(self, e, name, args, t):
        ty = self.prog.ty
        if name in self.prog.fns:
            return self.inline(e, name, args)
        ax = args[0].value if args and name in ("global_id", "local_id", "group_id", "grid_groups",
                                                 "group_size") else 0
        fixed = {"global_id": ("gid", ax), "local_id": ("tid", ax), "group_id": ("ctaid", ax),
                 "grid_groups": ("nctaid", ax), "local_index": "lindex", "lane_id": "lane", "simd_id": "sg",
                 "mat_row": "mrow", "mat_col": "mcol"}
        if name in fixed:
            return self.special(fixed[name])
        if name == "group_size":
            return self.u32(self.fn.group[ax])
        if name == "barrier":  # (every thread of the threadgroup, or none, is active: the simulation)
            self.ins("bar.sync 0", side=True)
            return None
        if name == "simdgroup_barrier":  # sync code: every lane executes it
            self.put(f"bar.warp.sync {FULL};")
            return None
        if name == "gpu_fail":  # (a broken precondition: the kernel traps, so the launch fails)
            self.expr(args[0])
            self.ins("trap", side=True)
            return None
        if name in ("atomic_add", "atomic_or", "atomic_and", "atomic_min", "atomic_max", "atomic_store",
                    "atomic_load"):
            return self.atomic(name, args)
        if name in ("mat_load", "mat_load_t"):
            a = self.lookup(args[0].name)[0]
            o, st = self.expr(args[1]), self.expr(args[2])
            return self.mat_load(a, o, st, name == "mat_load_t")
        if name == "mat_store":
            c = self.expr(args[0])
            a = self.lookup(args[1].name)[0]
            o, st = self.expr(args[2]), self.expr(args[3])
            self.mat_store(c, a, o, st)
            return None
        if name == "mat_zeros":
            z = self.const(0.0, "float32")
            return (z, z)
        if name == "mat_elem":
            return self.expr(args[0])[args[1].value]
        xs = [self.expr(a) for a in args]
        if name in INTS or name in FLOATS:
            return self.convert(xs[0], ty[id(args[0])], name)
        if name == "mat_mma":
            return self.mat_mma(*xs)
        it = t in INTS
        if name == "abs":
            r = self.reg(rclass(t))
            if not it:
                self.put(f"abs.f32 {r}, {xs[0]};")
            elif INTS[t][1]:  # abs(MIN) wraps to MIN
                n, p = self.reg(rclass(t)), self.reg("pred")
                self.put(f"sub.{ity(t)} {n}, {self.const(0, t)}, {xs[0]};")
                self.put(f"setp.lt.{ity(t)} {p}, {xs[0]}, {self.const(0, t)};")
                self.put(f"selp.{rclass(t)} {r}, {n}, {xs[0]}, {p};")
            else:
                return xs[0]
            return r
        if name in ("min", "max"):
            return self.minmax(name, xs[0], xs[1], t)
        if name == "clamp":
            return self.minmax("min", self.minmax("max", xs[0], xs[1], t), xs[2], t)
        if name == "select":
            return self.selp(xs[0], xs[1], xs[2], t)
        if name in ("floordiv", "floormod", "quot", "rem"):
            return self.divide(name, xs[0], xs[1], t)
        if name in ("bit_and", "bit_or", "bit_xor"):
            r = self.reg(rclass(t))
            self.put(f"{name[4:]}.b{width(t)} {r}, {xs[0]}, {xs[1]};")
            return r
        if name == "bit_not":
            r = self.reg(rclass(t))
            self.put(f"not.b{width(t)} {r}, {xs[0]};")
            return r
        if name in ("bit_shl", "bit_shr"):
            return self.shift(xs[0], xs[1], t, ty[id(args[1])], name == "bit_shl")
        if name == "clz":
            c = self.reg("b32")
            self.put(f"clz.b{width(t)} {c}, {xs[0]};")
            if width(t) == 32:
                return c
            r = self.reg("b64")
            self.put(f"cvt.u64.u32 {r}, {c};")
            return r
        if name == "mulhi":
            r = self.reg("b32")
            self.put(f"mul.hi.{ity(t)} {r}, {xs[0]}, {xs[1]};")
            return r
        if name == "sqrt":
            r = self.reg("f32")
            self.put(f"sqrt.rn.f32 {r}, {xs[0]};")
            return r
        if name in SIMD_RED:
            return self.simd_red(name, xs[0], t)
        if name in ("simd_shuffle_xor", "simd_shuffle"):
            return self.shuffle("bfly" if name == "simd_shuffle_xor" else "idx", xs[0], xs[1], t)
        if name == "simd_broadcast_first":
            return self.shuffle("idx", xs[0], self.first_lane(), t)
        if name == "simd_is_first":
            p, r = self.reg("pred"), self.reg("pred")
            self.put(f"setp.eq.u32 {p}, {self.special('lane')}, {self.first_lane()};")
            self.put(f"and.pred {r}, {p}, {self.ctx.act};")
            return r
        if name in ("simd_any", "simd_all"):
            v, r = self.reg("pred"), self.reg("pred")
            if name == "simd_any":  # any(act & c)
                self.put(f"and.pred {v}, {self.ctx.act}, {xs[0]};")
            else:  # all(~act | c)
                self.put(f"not.pred {v}, {self.ctx.act};")
                self.put(f"or.pred {v}, {v}, {xs[0]};")
            self.put(f"vote.sync.{name[5:]}.pred {r}, {v}, {FULL};")
            return r
        raise TernError(f"gpu kernel: cannot translate {name}() to PTX", e.pos)  # pragma: no cover

    def inline(self, e, name, args):
        """A gpu fn call: its body inlined here (in the caller's mode), parameters bound to the arguments."""
        fn = self.prog.fns[name]
        scope = {}
        for a, (p, pt) in zip(args, fn.params):
            if isinstance(pt, Buf):
                scope[p] = (self.lookup(a.name)[0], pt)
            else:
                scope[p] = (self.expr(a), pt)  # (parameters are read-only; the caller cannot run meanwhile)
        self.put(f"// inline gpu fn {name}")
        outer, outer_scopes = self.ctx, self.scopes
        mode = "sync" if self.sync else "free"
        ctx = Ctx(mode, self.label(f"ret_{ident(name)}"), ret=fn.ret)
        if fn.ret is not None:
            if isinstance(fn.ret, Mat):
                ctx.rv = (self.reg("f32", "rv0"), self.reg("f32", "rv1"))
                z = self.const(0.0, "float32")
                for r in ctx.rv:
                    self.put(f"mov.f32 {r}, {z};")
            else:
                ctx.rv = self.reg(rclass(fn.ret), "rv")
                self.put(f"mov.{rclass(fn.ret)} {ctx.rv}, {self.const(0, fn.ret) if fn.ret != 'logic' else self.const(False, 'logic')};")
        if mode == "sync":
            ctx.act, ctx.dn = self.reg("pred", "act"), self.reg("pred", "dn")
            self.put(f"mov.pred {ctx.act}, {outer.act};")
            self.put(f"setp.eq.u32 {ctx.dn}, 0, 1;")
        self.ctx, self.scopes = ctx, [scope]
        self.block(fn.node.body.stmts)
        self.place(ctx.end)
        self.ctx, self.scopes = outer, outer_scopes
        self.put(f"// end of gpu fn {name}")
        return ctx.rv

    # -- atomics
    def atomic(self, name, args):
        a = self.lookup(args[0].name)[0]
        i = self.expr(args[1])
        ad = self.addr(a, i, self.prog.ty[id(args[1])], 4)
        ss = SPACE[a.space]
        s = a.elem == "atomic_int32"
        if name == "atomic_load":  # (no concurrent update: the simulation; ordered after barriers)
            r = self.reg("b32")
            self.ins(f"ld.relaxed.{'gpu' if ss == 'global' else 'cta'}.{ss}.{'s32' if s else 'u32'} {r}, [{ad}]",
                     side=True)
            return r
        v = self.expr(args[2])
        if name == "atomic_store":
            d = self.reg("b32")
            self.ins(f"atom.{ss}.exch.b32 {d}, [{ad}], {v}", side=True)
            return None
        op = name[7:]
        typ = {"add": "u32", "or": "b32", "and": "b32", "min": "s32" if s else "u32", "max": "s32" if s else "u32"}[op]
        self.ins(f"red.{ss}.{op}.{typ} [{ad}], {v}", side=True)
        return None

    # -- simdgroup reductions and lane exchange (sync code: every lane, membermask 0xffffffff)
    def first_lane(self):
        """The first active lane (32 if none): clz(brev(ballot(act)))."""
        b, rb, f = self.reg("b32"), self.reg("b32"), self.reg("b32")
        self.put(f"vote.sync.ballot.b32 {b}, {self.ctx.act}, {FULL};")
        self.put(f"brev.b32 {rb}, {b};")
        self.put(f"clz.b32 {f}, {rb};")
        return f

    def shfl32(self, mode, v, k):
        r = self.reg("b32")
        self.put(f"shfl.sync.{mode}.b32 {r}, {v}, {k}, 31, {FULL};")
        return r

    def shuffle(self, mode, v, k, t):
        """bfly: lane ^ (k & 31); idx: lane k (c = 31: the whole warp, no segments)."""
        if t == "logic":
            u, r = self.reg("b32"), self.reg("pred")
            self.put(f"selp.u32 {u}, 1, 0, {v};")
            self.put(f"setp.ne.u32 {r}, {self.shfl32(mode, u, k)}, 0;")
            return r
        if t == "float32":
            b, r = self.reg("b32"), self.reg("f32")
            self.put(f"mov.b32 {b}, {v};")
            self.put(f"mov.b32 {r}, {self.shfl32(mode, b, k)};")
            return r
        if width(t) == 32:
            return self.shfl32(mode, v, k)
        lo, hi, r = self.reg("b32"), self.reg("b32"), self.reg("b64")
        self.put(f"mov.b64 {{{lo}, {hi}}}, {v};")
        lo2, hi2 = self.shfl32(mode, lo, k), self.shfl32(mode, hi, k)
        self.put(f"mov.b64 {r}, {{{lo2}, {hi2}}};")
        return r

    def simd_red(self, name, v, t):
        op = name[5:]
        act = self.ctx.act
        if t == "logic":  # or: any(act & v); and: all(~act | v)
            x, r = self.reg("pred"), self.reg("pred")
            if op == "or":
                self.put(f"and.pred {x}, {act}, {v};")
            else:
                self.put(f"not.pred {x}, {act};")
                self.put(f"or.pred {x}, {x}, {v};")
            self.put(f"vote.sync.{'any' if op == 'or' else 'all'}.pred {r}, {x}, {FULL};")
            return r
        w, signed = INTS[t]
        ident_v = {"sum": 0, "or": 0, "xor": 0, "and": -1, "max": -(1 << (w - 1)) if signed else 0,
                   "min": (1 << (w - 1)) - 1 if signed else (1 << w) - 1}[op]
        cls = rclass(t)
        x = self.reg(cls)
        self.put(f"selp.{cls} {x}, {v}, {self.const(ident_v, t)}, {act};")  # inactive lanes: the identity
        mn = {"sum": f"add.{ity(t)}", "max": f"max.{ity(t)}", "min": f"min.{ity(t)}", "or": f"or.b{w}",
              "and": f"and.b{w}", "xor": f"xor.b{w}"}[op]
        for m in (16, 8, 4, 2, 1):  # butterfly: every lane ends with the whole warp's result
            y = self.shuffle("bfly", x, self.u32(m), t)
            x2 = self.reg(cls)
            self.put(f"{mn} {x2}, {x}, {y};")
            x = x2
        return x

    # -- matrices: two float32 per lane (row mat_row, columns mat_col + 0, 1)
    def mat_cell(self, a, o, st, e, trans):
        """The array index of this lane's element e: off + row stride + col + e, or (transposed)
        off + (col + e) stride + row, in 64 bits."""
        row, col = self.to64(self.special("mrow"), "uint32"), self.to64(self.special("mcol"), "uint32")
        o64, s64 = self.to64(o, "uint32"), self.to64(st, "uint32")
        c = self.reg("b64")
        self.put(f"add.u64 {c}, {col}, {self.const(e, 'uint64')};")
        i, j = (c, row) if trans else (row, c)
        r = self.reg("b64")
        self.put(f"mad.lo.u64 {r}, {i}, {s64}, {j};")
        self.put(f"add.u64 {r}, {r}, {o64};")
        return r

    def mat_load(self, a, o, st, trans):
        return tuple(self.load(a, self.mat_cell(a, o, st, e, trans), "uint64") for e in range(2))

    def mat_store(self, c, a, o, st):
        for e in range(2):
            ad = self.addr(a, self.mat_cell(a, o, st, e, False), "uint64", SIZE[a.elem])
            self.store_at(SPACE[a.space], a.elem, ad, c[e])

    def mat_get(self, a, i, it):
        ad = self.addr(a, i, it, 8)
        r0, r1 = self.reg("f32"), self.reg("f32")
        self.ins(f"ld.local.f32 {r0}, [{ad}]", side=True)
        self.ins(f"ld.local.f32 {r1}, [{ad}+4]", side=True)
        return (r0, r1)

    def mat_put(self, a, i, it, x):
        ad = self.addr(a, i, it, 8)
        self.ins(f"st.local.f32 [{ad}], {x[0]}", side=True)
        self.ins(f"st.local.f32 [{ad}+4], {x[1]}", side=True)

    def mat_mma(self, a, b, c):
        """d = a b + c: row mat_row of a from the 4 lanes with this lane's bits b4 b2 b1, columns mat_col + 0, 1
        of b from the 8 lanes with its bits b3 b0; float32 products and sums of integers within 2^24."""
        lane = self.special("lane")
        ra, rb = self.reg("b32"), self.reg("b32")
        self.put(f"and.b32 {ra}, {lane}, 22;")  # 0b10110: b4 b2 b1
        self.put(f"and.b32 {rb}, {lane}, 9;")  # 0b01001: b3 b0
        arow = []
        for p in range(4):  # a[row][2p], a[row][2p + 1] from lane (row, col 2p): b3 = p >> 1, b0 = p & 1
            src = self.reg("b32")
            self.put(f"or.b32 {src}, {ra}, {((p >> 1) << 3) | (p & 1)};")
            arow += [self.shuffle("idx", a[0], src, "float32"), self.shuffle("idx", a[1], src, "float32")]
        d0, d1 = c
        for k in range(8):  # b[k][col + e] from lane (row k, col): b4 b2 b1 = the bits of k
            src = self.reg("b32")
            self.put(f"or.b32 {src}, {rb}, {((k >> 2) << 4) | (((k >> 1) & 1) << 2) | ((k & 1) << 1)};")
            bk = (self.shuffle("idx", b[0], src, "float32"), self.shuffle("idx", b[1], src, "float32"))
            out = []
            for d, y in zip((d0, d1), bk):
                m, s = self.reg("f32"), self.reg("f32")
                self.put(f"mul.rn.f32 {m}, {arow[k]}, {y};")
                self.put(f"add.rn.f32 {s}, {d}, {m};")
                out.append(s)
            d0, d1 = out
        return (d0, d1)


def source(prog, prefix="", path=None):
    """PTX for a checked program (tern/gpuk.py check); kernels are named prefix + their name. path: the
    main file, for the source lines in the comments."""
    return Ptx(prog, prefix, path).source()


def compile_file(path, prefix=""):
    """PTX for the gpu kernels / fns of a .tern file of gpu code only (as gpuk_msl.compile_file)."""
    from .gpuk import check, program_funcs
    src = Path(path).read_text()
    prog = P.parse(src, str(path))
    other = [s for s in prog.stmts if not isinstance(s, P.GpuFunc)]
    if other:
        raise TernError("a kernel file holds only gpu kernels and gpu fns", other[0].pos)
    header = (f"// Generated from {Path(path).as_posix()} by `uv run python -m tern.gpuk_ptx {Path(path).as_posix()}`"
              f" (tern/gpuk_ptx.py). Do not edit.\n\n")
    return Ptx(check(program_funcs(prog)), prefix, str(path)).source(header)


def program_source(src, path=None, prefix=""):
    """PTX for the gpu kernels of any tern program (host code and imports too, linked as the compiler
    does), or None if it has none."""
    from .compiler import load_program
    from .gpuk import check, program_funcs
    funcs = program_funcs(load_program(src, path))
    if not funcs:
        return None
    return source(check(funcs), prefix, path)


def main(argv=None):
    import argparse
    import sys
    ap = argparse.ArgumentParser(prog="python -m tern.gpuk_ptx", description="gpu kernels in tern -> PTX")
    ap.add_argument("file")
    ap.add_argument("-o", "--out", help="write the PTX here (default: stdout)")
    ap.add_argument("--prefix", default="", help="prefix of the kernel names (compiled programs use tk_)")
    a = ap.parse_args(argv)
    try:
        text = Path(a.file).read_text()
        try:
            ptx = compile_file(a.file, a.prefix)
        except TernError as e:
            if "holds only gpu kernels" not in str(e):
                raise
            ptx = program_source(text, a.file, a.prefix) or header()
    except TernError as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    if a.out:
        Path(a.out).write_text(ptx)
    else:
        sys.stdout.write(ptx)


if __name__ == "__main__":
    main()
