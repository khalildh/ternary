"""Compile the integer/trit core of tern to ARM64 assembly (Apple Silicon).

    uv run python -m tern.compiler examples/demo.tern --run
    uv run python -m tern.compiler prog.tern -S        # print the assembly

Encodings chosen per value:
- int:  one 64-bit register holding the 40-trit balanced value. + - * are inlined
        with an overflow/range check; only results that leave the 40-trit range
        call the C runtime (tern/rt.c) to wrap. Negation never overflows (the
        range is symmetric), so it is a single `neg`.
- trit: a register holding -1 / 0 / +1. min/max are cmp + csel, negate is neg,
        comparisons are cmp + cset. Trit-wise logic on whole ints goes through
        the (p, n) bit planes in the runtime.
- str:  a pointer to a C string (literals, and the result of tern()).

- trits / ints: pointers to a packed (p, n) trit matrix and an int64 vector in
        the runtime. matvec runs a NEON kernel the compiler emits (see
        _matvec_kernel): AND + CNT over 128 trits per instruction, no multiplies.

Supported: int, trit, str, trits and ints values; let / assignment; top-level
functions (no closures); return, if / else, while, match; the builtins print,
tern, sign, int (trit -> int), abs, min, max, INT_MAX, load_trits, load_ints,
save_ints, matvec, clock_ns. Floats, lists, records and the rest of the model
builtins are interpreter-only for now.
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from . import parser as P
from .runtime import INT_MAX, TernError

RUNTIME_C = Path(__file__).with_name("rt.c")

INT, TRIT, STR, UNIT = "int", "trit", "str", "unit"
TRITS, INTS = "trits", "ints"  # packed trit matrix, int vector (pointers to runtime structs)
CONDS = {"<": "lt", "<=": "le", ">": "gt", ">=": "ge", "==": "eq", "!=": "ne"}


# ------------------------------------------------------------- types


class TVar:
    def __init__(self):
        self.ref = None


def find(t):
    while isinstance(t, TVar) and t.ref is not None:
        t = t.ref
    return t


class Checker:
    """Unification-based inference over the four ground types."""

    BUILTINS = {
        "tern": ([INT], STR), "sign": ([INT], TRIT), "int": ([TRIT], INT),
        "abs": ([INT], INT), "min": ([INT, INT], INT), "max": ([INT, INT], INT),
        "load_trits": ([STR], TRITS), "load_ints": ([STR], INTS), "save_ints": ([STR, INTS], UNIT),
        "matvec": ([TRITS, INTS], INTS), "clock_ns": ([], INT),
    }

    def __init__(self):
        self.types = {}  # id(expr node) -> type
        self.funcs = {}  # name -> (params, ret, node)
        self.deferred = []  # (type, allowed, pos, what)
        self.ret = None
        self.scopes = []

    def unify(self, a, b, pos):
        a, b = find(a), find(b)
        if a is b:
            return
        if isinstance(a, TVar):
            a.ref = b
        elif isinstance(b, TVar):
            b.ref = a
        elif a != b:
            raise TernError(f"type mismatch: {a} vs {b}", pos)

    def resolve(self, node):
        t = find(self.types[id(node)])
        return INT if isinstance(t, TVar) else t  # unconstrained values default to int

    def program(self, prog):
        for s in prog.stmts:
            if isinstance(s, P.Func):
                if s.name in self.funcs or s.name in self.BUILTINS or s.name in ("print", "INT_MAX"):
                    raise TernError(f"{s.name!r} is already defined", s.pos)
                self.funcs[s.name] = ([TVar() for _ in s.params], TVar(), s)
        self.scopes = [{}]
        for s in prog.stmts:
            if not isinstance(s, P.Func):
                self.stmt(s)
        globals_ = self.scopes[0]
        for params, ret, node in self.funcs.values():
            self.scopes, self.ret = [globals_, dict(zip(node.params, params))], ret
            self.block(node.body)
            if isinstance(find(ret), TVar) and not any(isinstance(n, P.Return) for n in walk(node.body)):
                self.unify(ret, UNIT, node.pos)
        for t, allowed, pos, what in self.deferred:
            t = find(t)
            if not isinstance(t, TVar) and t not in allowed:
                raise TernError(f"{what} is not defined on {t}", pos)

    def lookup(self, name, pos):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        if name == "INT_MAX":
            return INT
        raise TernError(f"undefined name {name!r}", pos)

    def block(self, node):
        self.scopes.append({})
        t = UNIT
        for s in node.stmts:
            t = self.stmt(s)
        self.scopes.pop()
        return t

    def stmt(self, s):
        match s:
            case P.Let(name=name, value=value):
                self.scopes[-1][name] = self.expr(value)
            case P.Assign(name=name, value=value, pos=pos):
                self.unify(self.lookup(name, pos), self.expr(value), pos)
            case P.Func(pos=pos):
                raise TernError("the compiler supports top-level functions only", pos)
            case P.Return(value=value, pos=pos):
                if self.ret is None:
                    raise TernError("return outside a function", pos)
                self.unify(self.ret, UNIT if value is None else self.expr(value), pos)
            case P.If(cond=cond, then=then, orelse=orelse):
                self.condition(cond)
                self.block(then)
                if orelse is not None:
                    self.stmt(orelse) if isinstance(orelse, P.If) else self.block(orelse)
            case P.While(cond=cond, body=body):
                self.condition(cond)
                self.block(body)
            case P.Block():
                return self.block(s)
            case _:
                return self.expr(s)
        return UNIT

    def condition(self, node):
        self.unify(self.expr(node), TRIT, node.pos)

    def expr(self, node):
        t = self._expr(node)
        self.types[id(node)] = t
        return t

    def _expr(self, node):
        match node:
            case P.Literal(value=v, pos=pos):
                if isinstance(v, bool) or not isinstance(v, (int, str)):
                    raise TernError(f"the compiler does not support {type(v).__name__} values yet", pos)
                return INT if isinstance(v, int) else STR
            case P.TritLit():
                return TRIT
            case P.Name(name=name, pos=pos):
                if name in self.funcs:
                    raise TernError("functions are not values in compiled code", pos)
                return self.lookup(name, pos)
            case P.Unary(op=op, operand=operand, pos=pos):
                t = self.expr(operand)
                self.deferred.append((t, (INT, TRIT), pos, f"'{op}'"))
                return t
            case P.Binary(op=op, left=left, right=right, pos=pos):
                lt, rt = self.expr(left), self.expr(right)
                self.unify(lt, rt, pos)
                if op in ("&", "|") or op in P.COMPARISONS:
                    self.deferred.append((lt, (INT, TRIT), pos, f"'{op}'"))
                    return TRIT if op in P.COMPARISONS else lt
                self.unify(lt, INT, pos)
                return INT
            case P.Call(func=P.Name(name="print"), args=args):
                for a in args:
                    self.deferred.append((self.expr(a), (INT, TRIT, STR, TRITS, INTS), a.pos, "print"))
                return UNIT
            case P.Call(func=P.Name(name=name), args=args, pos=pos) if name in self.BUILTINS or name in self.funcs:
                params, ret = self.BUILTINS[name] if name in self.BUILTINS else self.funcs[name][:2]
                if len(args) != len(params):
                    raise TernError(f"{name}() takes {len(params)} arguments, got {len(args)}", pos)
                for a, p in zip(args, params):
                    self.unify(self.expr(a), p, a.pos)
                return ret
            case P.Match(subject=subject, arms=arms, pos=pos):
                st, result = self.expr(subject), TVar()
                for arm in arms:
                    if arm.pattern[0] != "wild":
                        self.unify(st, TRIT if arm.pattern[0] == "trit" else INT, pos)
                    body = self.block(arm.body) if isinstance(arm.body, P.Block) else self.expr(arm.body)
                    self.unify(result, body, arm.body.pos)
                return result
            case P.Block():
                return self.block(node)
        raise TernError(f"the compiler does not support {type(node).__name__} yet", node.pos)


def walk(node):
    yield node
    for v in vars(node).values():
        for c in v if isinstance(v, list) else [v]:
            if isinstance(c, P.Arm):
                yield from walk(c.body)
            elif isinstance(c, P.Node):
                yield from walk(c)


# ----------------------------------------------------------- codegen


def mov_imm(reg, value):
    u = value & (2**64 - 1)
    out = [f"movz {reg}, #{u & 0xFFFF}"]
    out += [f"movk {reg}, #{(u >> s) & 0xFFFF}, lsl #{s}" for s in (16, 32, 48) if (u >> s) & 0xFFFF]
    return out


def asm_string(s):
    return '"' + "".join(c if c.isprintable() and c not in '"\\' else f"\\{ord(c):03o}" for c in s) + '"'


class CodeGen:
    def __init__(self, checker):
        self.ck = checker
        self.lines, self.data, self.strings = [], [], {}
        self.labels = 0
        self.scopes = []
        self.frame_slots = 0
        self.epilogue = None

    def emit(self, *instrs):
        self.lines.extend("    " + i for i in instrs)

    def label(self, name):
        self.lines.append(f"{name}:")

    def new_label(self, hint):
        self.labels += 1
        return f"L{hint}{self.labels}"

    # -- storage
    def declare(self, name):
        if self.epilogue == "Lmain_ret":  # main-level variables are globals so functions can see them
            label = f"_g_{name}_{len(self.data)}"
            self.data.append(label)
            self.scopes[-1][name] = ("global", label)
        else:
            self.frame_slots += 1
            self.scopes[-1][name] = ("local", 8 * self.frame_slots)
        return self.scopes[-1][name]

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
            self.emit(f"sub x9, x29, #{loc}")

    def load(self, where):
        self.address(where)
        self.emit("ldr x0, [x9]")

    def store(self, where):
        self.address(where)
        self.emit("str x0, [x9]")

    def push(self):
        self.emit("str x0, [sp, #-16]!")

    def string(self, s):
        if s not in self.strings:
            self.strings[s] = f"l_str{len(self.strings)}"
        label = self.strings[s]
        self.emit(f"adrp x0, {label}@PAGE", f"add x0, x0, {label}@PAGEOFF")

    # -- program
    def program(self, prog):
        globals_ = {}
        self.scopes = [globals_]
        self.function("_main", [], [s for s in prog.stmts if not isinstance(s, P.Func)], "Lmain_ret")
        for name, (_, _, node) in self.ck.funcs.items():
            self.scopes = [globals_, {}]
            self.function(f"_f_{name}", node.params, node.body.stmts, f"Lret_{name}")
        out = [".text", ".globl _main", ".p2align 2"] + self.lines + MATVEC_KERNEL
        out += ["Lerr_unknown:", "    adrp x0, l_unknown@PAGE", "    add x0, x0, l_unknown@PAGEOFF", "    bl _rt_error"]
        out += [".section __TEXT,__cstring", 'l_unknown: .asciz "condition is \'0\' (unknown); use match to handle it"']
        out += [f"{label}: .asciz {asm_string(s)}" for s, label in self.strings.items()]
        if self.data:
            out += [".data", ".p2align 3"] + [f"{label}: .quad 0" for label in self.data]
        return "\n".join(out) + "\n"

    def function(self, symbol, params, stmts, epilogue):
        body_start = len(self.lines)
        self.frame_slots, self.epilogue = 0, epilogue
        for i, p in enumerate(params):
            where = self.declare(p)
            self.emit(f"stur x{i}, [x29, #-{where[1]}]")
        for s in stmts:
            self.stmt(s)
        self.emit("mov x0, #0")
        body = self.lines[body_start:]
        frame = (8 * self.frame_slots + 15) // 16 * 16
        self.lines[body_start:] = [f"{symbol}:"]
        self.emit("stp x29, x30, [sp, #-16]!", "mov x29, sp")
        if frame:
            self.emit(f"sub sp, sp, #{frame}")
        self.lines += body
        self.label(epilogue)
        self.emit("mov sp, x29", "ldp x29, x30, [sp], #16", "ret")

    # -- statements
    def block(self, node):
        self.scopes.append({})
        self.emit("mov x0, #0")
        for s in node.stmts:
            self.stmt(s)
            if not self.is_expr(s):
                self.emit("mov x0, #0")
        self.scopes.pop()

    @staticmethod
    def is_expr(s):
        return not isinstance(s, (P.Let, P.Assign, P.Func, P.Return, P.If, P.While))

    def stmt(self, s):
        match s:
            case P.Let(name=name, value=value):
                self.expr(value)
                self.store(self.declare(name))
            case P.Assign(name=name, value=value):
                self.expr(value)
                self.store(self.resolve(name))
            case P.Return(value=value):
                self.expr(value) if value is not None else self.emit("mov x0, #0")
                self.emit(f"b {self.epilogue}")
            case P.If(cond=cond, then=then, orelse=orelse):
                other, end = self.new_label("else"), self.new_label("endif")
                self.condition(cond, other)
                self.block(then)
                self.emit(f"b {end}")
                self.label(other)
                if orelse is not None:
                    self.stmt(orelse) if isinstance(orelse, P.If) else self.block(orelse)
                self.label(end)
            case P.While(cond=cond, body=body):
                top, end = self.new_label("while"), self.new_label("endwhile")
                self.label(top)
                self.condition(cond, end)
                self.block(body)
                self.emit(f"b {top}")
                self.label(end)
            case P.Block():
                self.block(s)
            case _:
                self.expr(s)

    def condition(self, node, false_label):
        self.expr(node)
        self.emit("cbz x0, Lerr_unknown", "cmp x0, #0", f"b.lt {false_label}")

    # -- expressions (result in x0)
    def type(self, node):
        return self.ck.resolve(node)

    def expr(self, node):
        match node:
            case P.Literal(value=v):
                self.string(v) if isinstance(v, str) else self.emit(*mov_imm("x0", v))
            case P.TritLit(value=v):
                self.emit(*mov_imm("x0", v))
            case P.Name(name=name):
                where = self.resolve(name)
                self.load(where) if where else self.emit(*mov_imm("x0", INT_MAX))
            case P.Unary(op="-", operand=operand):
                self.expr(operand)
                self.emit("neg x0, x0")  # the range is symmetric, so this never overflows
            case P.Unary(op="rot", operand=operand):
                self.expr(operand)
                if self.type(operand) == TRIT:  # - -> 0 -> + -> -
                    self.emit("add x1, x0, #1", "mov x2, #-1", "cmp x0, #1", "csel x0, x2, x1, eq")
                else:
                    self.emit("bl _rt_trot")
            case P.Binary(op=op, left=left, right=right):
                self.expr(left)
                self.push()
                self.expr(right)
                self.emit("mov x1, x0", "ldr x0, [sp], #16")
                self.binary(op, self.type(left))
            case P.Call(func=P.Name(name="print"), args=args):
                for i, a in enumerate(args):
                    if i:
                        self.emit("bl _rt_print_space")
                    self.expr(a)
                    self.emit(f"bl _rt_print_{self.type(a)}")
                self.emit("bl _rt_print_newline", "mov x0, #0")
            case P.Call(func=P.Name(name=name), args=args):
                self.call(name, args)
            case P.Match():
                self.match(node)
            case P.Block():
                self.block(node)

    def binary(self, op, t):
        if op in ("&", "|"):
            if t == TRIT:
                self.emit("cmp x0, x1", f"csel x0, x0, x1, {'lt' if op == '&' else 'gt'}")
            else:
                self.emit(f"bl _rt_{'tmin' if op == '&' else 'tmax'}")
        elif op == "<=>":
            self.emit("cmp x0, x1", "cset x2, gt", "csetm x3, lt", "orr x0, x2, x3")
        elif op in CONDS:
            self.emit("cmp x0, x1", f"cset x0, {CONDS[op]}", "lsl x0, x0, #1", "sub x0, x0, #1")
        elif op == "+":
            self.checked(["adds x2, x0, x1"], "b.vs", "_rt_add")
        elif op == "-":
            self.checked(["subs x2, x0, x1"], "b.vs", "_rt_sub")
        elif op == "*":
            self.checked(["mul x2, x0, x1", "smulh x3, x0, x1", "cmp x3, x2, asr #63"], "b.ne", "_rt_mul")
        else:
            self.emit(f"bl _rt_{ {'/': 'div', '%': 'mod', '<<': 'shl', '>>': 'shr'}[op] }")

    def checked(self, compute, overflow_branch, slow):
        """Inline fast path; call the runtime only when the result leaves the 40-trit range."""
        slow_label, done = self.new_label("slow"), self.new_label("done")
        self.emit(*compute, f"{overflow_branch} {slow_label}", *mov_imm("x9", INT_MAX),
                  "cmp x2, x9", f"b.gt {slow_label}", "cmn x2, x9", f"b.lt {slow_label}",
                  "mov x0, x2", f"b {done}")
        self.label(slow_label)
        self.emit(f"bl {slow}")
        self.label(done)

    def call(self, name, args):
        if name in Checker.BUILTINS:
            for a in args:
                self.expr(a)
                self.push()
            for i in reversed(range(len(args))):
                self.emit(f"ldr x{i}, [sp], #16")
            self.emit(*{
                "tern": ["bl _rt_tern"],
                "sign": ["cmp x0, #0", "cset x1, gt", "csetm x2, lt", "orr x0, x1, x2"],
                "int": [],  # trits are already -1 / 0 / +1
                "abs": ["cmp x0, #0", "cneg x0, x0, lt"],
                "min": ["cmp x0, x1", "csel x0, x0, x1, lt"],
                "max": ["cmp x0, x1", "csel x0, x0, x1, gt"],
                "load_trits": ["bl _rt_load_trits"], "load_ints": ["bl _rt_load_ints"],
                "save_ints": ["bl _rt_save_ints", "mov x0, #0"], "matvec": ["bl _rt_matvec"],
                "clock_ns": ["bl _rt_clock_ns"],
            }[name])
            return
        if len(args) > 8:
            raise TernError(f"{name}(): the compiler passes at most 8 arguments", args[8].pos)
        for a in args:
            self.expr(a)
            self.push()
        for i in reversed(range(len(args))):
            self.emit(f"ldr x{i}, [sp], #16")
        self.emit(f"bl _f_{name}")

    def match(self, node):
        self.expr(node.subject)
        end = self.new_label("endmatch")
        arms = [self.new_label("arm") for _ in node.arms]
        for arm, label in zip(node.arms, arms):
            if arm.pattern[0] == "wild":
                self.emit(f"b {label}")
                break
            self.emit(*mov_imm("x9", arm.pattern[1]), "cmp x0, x9", f"b.eq {label}")
        else:
            self.emit("brk #1")  # unreachable: the parser checked exhaustiveness
        for arm, label in zip(node.arms, arms):
            self.label(label)
            self.block(arm.body) if isinstance(arm.body, P.Block) else self.expr(arm.body)
            self.emit(f"b {end}")
        self.label(end)


def _matvec_kernel():
    """NEON BitLinear: y[r] = sum_c w[r, c] * x[c] for trits w and int8 x, with no multiplies.

    x0 = p rows, x1 = n rows (bit c of a row set where w is + / -), x2 = 8 bit-planes of
    x (two's complement), x3 = rows, x4 = bytes per row (multiple of 16), x5 = out (int64).
    For each 128-trit chunk and each plane b: popcount(p & x_b) - popcount(n & x_b),
    accumulated pairwise into 16-bit lanes of v16+b; per row, sum lanes and apply
    plane weights 2^b (b < 7) and -2^7 with shifts."""
    k = [".globl _tern_matvec_kernel", ".p2align 4", "_tern_matvec_kernel:", "    cbz x3, Lmv_done", "Lmv_row:"]
    k += [f"    movi v{16 + b}.16b, #0" for b in range(8)]
    k += ["    mov x6, #0", "Lmv_chunk:", "    ldr q0, [x0, x6]", "    ldr q1, [x1, x6]", "    add x7, x2, x6"]
    for b in range(8):
        k += ["    ldr q2, [x7]", "    add x7, x7, x4",
              "    and v3.16b, v0.16b, v2.16b", "    and v4.16b, v1.16b, v2.16b",
              "    cnt v3.16b, v3.16b", "    cnt v4.16b, v4.16b",
              "    sub v3.16b, v3.16b, v4.16b", f"    sadalp v{16 + b}.8h, v3.16b"]
    k += ["    add x6, x6, #16", "    cmp x6, x4", "    b.lt Lmv_chunk", "    mov x9, #0"]
    for b in range(8):
        k += [f"    saddlv s5, v{16 + b}.8h", "    fmov w10, s5", "    sxtw x10, w10",
              f"    {'add' if b < 7 else 'sub'} x9, x9, x10, lsl #{b}"]
    k += ["    str x9, [x5], #8", "    add x0, x0, x4", "    add x1, x1, x4",
          "    subs x3, x3, #1", "    b.ne Lmv_row", "Lmv_done:", "    ret"]
    return k


MATVEC_KERNEL = _matvec_kernel()


def compile_source(src):
    prog = P.parse(src)
    checker = Checker()
    checker.program(prog)
    return CodeGen(checker).program(prog)


def build(src, out):
    asm = compile_source(src)
    with tempfile.TemporaryDirectory() as tmp:
        s = Path(tmp) / "prog.s"
        s.write_text(asm)
        subprocess.run(["clang", "-O2", "-o", str(out), str(s), str(RUNTIME_C)], check=True)
    return asm


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("-o", "--output", help="executable path (default: file name without .tern)")
    p.add_argument("-S", action="store_true", help="print the assembly instead of building")
    p.add_argument("--run", action="store_true", help="run the executable after building")
    args = p.parse_args()
    try:
        src = Path(args.file).read_text()
        if args.S:
            print(compile_source(src), end="")
            return
        out = Path(args.output or Path(args.file).with_suffix(""))
        build(src, out)
    except TernError as e:
        sys.exit(f"{args.file}:{e}")
    if args.run:
        sys.exit(subprocess.run([str(out.resolve())]).returncode)


if __name__ == "__main__":
    main()
