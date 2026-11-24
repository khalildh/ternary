"""x86-64 code from the compiler's ARM64 assembly (docs/linux.md "x86-64").

The code generators (tern/compiler.py, tern/tc/gen.tern) write ARM64 assembly in Apple's dialect. On an
x86-64 Linux target, to_x86 translates that text, instruction by instruction, into x86-64 assembly
(GNU as, AT&T syntax, ELF): a static binary translation of the compiler's output, so both compilers get
the target without a second code generator. The translation covers the subset of ARM64 the code
generators emit and raises ValueError on anything else.

Registers. The ARM registers the generated code uses map to:

    x0-x5  rdi rsi rdx rcx r8 r9   (the SysV argument registers: C calls need no shuffling)
    x9     r10
    x19-x23  rbx r12 r13 r14 r15   (callee-saved in both ABIs)
    x29    rbp,  sp  rsp,  d0-d7  xmm0-xmm7
    x6 x7 x10 x15 x24-x28          %fs:tern_xr@tpoff+8*n: a per-thread array (tern/rt_x86.c) the
                                   collector scans; C never touches it, so x24-x28 stay callee-saved
                                   (by the tern code's own prologues) and the others caller-saved
    rax r11 xmm15                  the translation's scratch registers

Calls. `bl` is `call`: x86 pushes the return address where ARM puts it in x30, and the frame record
`stp x29, x30, [sp, #-N]!` is rebuilt so [fp] is the caller's fp and [fp + 8] the return address, as on
ARM (rt_error walks that chain to find source positions). `ret` copies x0 into rax first, so C can call
tern code (printers, loop bodies, rt_call_closure). After a call to a C function x0 = rax, x1 = rdx;
its 7th and 8th integer arguments (x6, x7), when the code set them, go on the stack.

Flags. ARM's arithmetic leaves the flags alone and x86's doesn't, so a backward liveness pass finds the
flags a later instruction reads, and an instruction translated while flags are live uses flag-free forms
(lea, mov, cmov, not). ARM's carry after a subtraction is the inverse of x86's borrow: conditions are
mapped by the kind of instruction that set the flags (a subtraction, an addition, or a float compare,
whose unordered case has its own mapping).

The NEON matvec kernel (tern/kernels.py) is dropped: tern/rt_x86.c has it in C.
"""

import re

from . import target

GPR = {0: "rdi", 1: "rsi", 2: "rdx", 3: "rcx", 4: "r8", 5: "r9", 9: "r10", 19: "rbx", 20: "r12", 21: "r13",
       22: "r14", 23: "r15", 29: "rbp"}
TLS = "tern_xr"
R32 = {"rdi": "edi", "rsi": "esi", "rdx": "edx", "rcx": "ecx", "r8": "r8d", "r9": "r9d", "r10": "r10d",
       "rbx": "ebx", "r12": "r12d", "r13": "r13d", "r14": "r14d", "r15": "r15d", "rbp": "ebp", "rax": "eax",
       "r11": "r11d"}

# ARM condition -> x86 condition code, after a subtraction-like flag setter (cmp, subs, tst)
CC_SUB = {"eq": "e", "ne": "ne", "lt": "l", "ge": "ge", "gt": "g", "le": "le", "hs": "ae", "lo": "b",
          "hi": "a", "ls": "be", "vs": "o", "vc": "no", "mi": "s", "pl": "ns", "cs": "ae", "cc": "b"}
# ... after an addition (cmn, adds, ccmn): ARM's C is x86's CF
CC_ADD = {**CC_SUB, "hs": "b", "lo": "ae", "cs": "b", "cc": "ae", "hi": None, "ls": None}
# ... after fcmp a, b translated as ucomisd b, a: (x86 cc, swapped) or a special case
CC_FCMP = {"gt": ("a", False), "ge": ("ae", False), "lt": ("b", False), "le": ("be", False),
           "mi": ("a", True), "ls": ("ae", True), "hi": ("b", True), "pl": ("be", True), "hs": ("be", True),
           "lo": ("a", True), "vs": ("p", False), "vc": ("np", False), "eq": "eq", "ne": "ne"}
INVERT = {"e": "ne", "ne": "e", "l": "ge", "ge": "l", "g": "le", "le": "g", "ae": "b", "b": "ae", "a": "be",
          "be": "a", "o": "no", "no": "o", "s": "ns", "ns": "s", "p": "np", "np": "p"}

# The runtime's C functions with more than 6 integer parameters: SysV passes the 7th and 8th (x6, x7) on the
# stack, below the ones ARM already passes there (tests/test_x86.py checks the list against the C sources).
STACK_ARGS = {"rt_batch_op", "rt_bl_bwd_gpu", "rt_bl_glu_gpu", "rt_bq_dot", "rt_bq_ew", "rt_bq_norm",
              "rt_bq_norm_bwd", "rt_bq_rope", "rt_bq_tu_update", "rt_gpu_par_reduce", "rt_iattn_gpu",
              "rt_ic_reduce_native", "rt_ihead_gpu", "rt_scatter_wadd_gpu", "rt_spawn", "rt_t_gpu_fused",
              "rt_take_wsum_gpu", "rt_tgpu_bitlinear_bwd", "rt_tgpu_glu_bwd", "rt_tmm_gpu"}

FLAG_READERS = {"cset", "csetm", "csel", "cneg", "cinc", "ccmn", "ccmp"}
FLAG_WRITERS = {"cmp", "cmn", "tst", "adds", "subs", "ands", "fcmp", "ccmn", "ccmp"}


class Line:
    __slots__ = ("kind", "text", "op", "args", "label")

    def __init__(self, kind, text, op=None, args=None, label=None):
        self.kind, self.text, self.op, self.args, self.label = kind, text, op, args, label


def split_args(s):
    """Operands at top level: commas inside [] and {} don't split."""
    out, depth, cur = [], 0, []
    for c in s:
        if c in "[{":
            depth += 1
        elif c in "]}":
            depth -= 1
        if c == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
    if cur:
        out.append("".join(cur).strip())
    # a post-index "[x0], #8" stays one operand
    merged = []
    for a in out:
        if merged and merged[-1].endswith("]") and a.startswith("#") and merged[-1].startswith("["):
            merged[-1] = merged[-1] + ", " + a
        else:
            merged.append(a)
    return merged


def _strip_comment(s):
    """s without a trailing // comment (outside string literals)."""
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c == '"':
            i += 1
            while i < n and s[i] != '"':
                i += 2 if s[i] == "\\" else 1
        elif s.startswith("//", i):
            return s[:i].rstrip()
        i += 1
    return s


def parse(asm):
    lines = []
    for raw in asm.split("\n"):
        s = raw.strip()
        if not s or s.startswith("//"):
            continue
        if s.startswith("."):
            lines.append(Line("dir", raw))
        elif s.endswith(":") and " " not in s:
            lines.append(Line("label", raw, label=s[:-1]))
        elif ":" in s and not s.startswith(("ldr", "str")) and re.match(r"^[A-Za-z_.$][\w.$]*:\s", s):
            lab, rest = s.split(":", 1)  # "label: .asciz ..."
            lines.append(Line("label", lab + ":", label=lab))
            lines.append(Line("dir", "    " + rest.strip()))
        else:
            s = _strip_comment(s)
            op, _, rest = s.partition(" ")
            lines.append(Line("ins", raw, op, split_args(rest) if rest else []))
    return lines


def _target(ln):
    """The branch target label of a branch instruction (or None)."""
    if ln.op == "b" or ln.op.startswith("b."):
        return ln.args[0]
    if ln.op in ("cbz", "cbnz"):
        return ln.args[1]
    return None


def flags_live(lines):
    """live[i]: some later instruction reads the flags line i leaves (before anything sets them)."""
    n = len(lines)
    labels = {ln.label: i for i, ln in enumerate(lines) if ln.kind == "label"}
    before = [False] * (n + 1)
    live = [False] * n
    changed = True
    while changed:
        changed = False
        for i in range(n - 1, -1, -1):
            ln = lines[i]
            if ln.kind != "ins":
                b = before[i + 1]
                live[i] = b
            else:
                op = ln.op
                if op in ("ret", "brk") or op == "b":
                    after = before[labels[ln.args[0]]] if op == "b" and ln.args[0] in labels else False
                else:
                    after = before[i + 1]
                    t = _target(ln)
                    if t is not None and t in labels:
                        after = after or before[labels[t]]
                live[i] = after
                if op in ("bl", "blr"):
                    b = False
                else:
                    reads = op.startswith("b.") or op in FLAG_READERS
                    b = reads or (after and op not in FLAG_WRITERS)
            if b != before[i]:
                before[i] = b
                changed = True
    return live


class X86:
    def __init__(self, lines):
        self.lines = lines
        self.out = []
        self.n = 0  # local labels
        self.defined = {ln.label for ln in lines if ln.kind == "label"}
        self.flags = None  # ("sub" | "add" | "fcmp", fcmp operands, fcmp order emitted (False: b, a))
        self.x67 = False  # x6 / x7 written since the last call or label (a C call's stack arguments)
        self.need_consts = False

    # -- operands

    def label(self):
        self.n += 1
        return f".Lx{self.n}"

    def e(self, *ins):
        for i in ins:
            self.out.append("    " + i)

    @staticmethod
    def regnum(r):
        if r in ("sp", "xzr", "wzr"):
            return None
        if r[0] in "xw" and r[1:].isdigit():
            return int(r[1:])
        return None

    def loc(self, r):
        """x86 operand for ARM register r (64-bit view): '%reg' or a TLS memory operand."""
        if r == "sp":
            return "%rsp"
        n = self.regnum(r)
        if n is None:
            raise ValueError(f"register {r!r}")
        if n in GPR:
            return "%" + GPR[n]
        if n in (8, 11, 12, 13, 14, 16, 17, 18, 30):
            raise ValueError(f"register {r!r} is not mapped")
        if n in (6, 7):
            self.x67 = True if self._writing else self.x67
        return f"%fs:{TLS}@tpoff+{8 * n}" if n else f"%fs:{TLS}@tpoff"

    _writing = False

    def is_mem(self, r):
        return self.loc(r).startswith("%fs")

    def get(self, r, scratch="rax"):
        """r's value in a register (loaded into scratch if it lives in memory)."""
        if r in ("xzr", "wzr"):
            self.e(f"movl $0, %{R32[scratch]}")
            return "%" + scratch
        l = self.loc(r)
        if l.startswith("%fs"):
            self.e(f"movq {l}, %{scratch}")
            return "%" + scratch
        return l

    def src(self, r):
        """r as a source operand (register, memory or $0)."""
        if r in ("xzr", "wzr"):
            return "$0"
        return self.loc(r)

    def put(self, r, reg):
        """Write register reg (e.g. '%rax') into ARM register r."""
        self._writing = True
        l = self.loc(r)
        self._writing = False
        if l != reg:
            self.e(f"movq {reg}, {l}")

    def dst_work(self, d, avoid=()):
        """A register to compute d's new value in: d's own register, unless it is in memory or among avoid."""
        if d in ("xzr", "wzr"):
            return "%rax"
        self._writing = True
        l = self.loc(d)
        self._writing = False
        if l.startswith("%fs") or l in avoid:
            return "%rax"
        return l

    @staticmethod
    def imm(a):
        v = a[1:] if a.startswith("#") else a
        return int(v, 0)

    @staticmethod
    def fits32(v):
        return -(1 << 31) <= v < (1 << 31)

    def const(self, v, reg):
        """reg = v (mod 2^64): movq of a sign-extended 32-bit value, movl of an unsigned one, or movabsq (in
        hex, which tern/tc/x86.tern also prints from the four 16-bit chunks it keeps)."""
        u = v % (1 << 64)
        if u < (1 << 31) or u >= (1 << 64) - (1 << 31):
            self.e(f"movq ${u if u < (1 << 31) else u - (1 << 64)}, {reg}")
        elif u < (1 << 32):
            self.e(f"movl ${u}, %{R32[reg[1:]]}")
        else:
            self.e(f"movabsq $0x{u:x}, {reg}")

    def operand2(self, args, scratch="%r11"):
        """The second source operand of an ALU instruction: register / memory / $imm, with an ARM shift
        (lsl / lsr / asr #k) applied into scratch."""
        a = args[0]
        if a.startswith("#"):
            v = self.imm(a)
            if len(args) > 1:  # "#imm, lsl #12"
                m = re.match(r"lsl #(\d+)", args[1])
                v <<= int(m[1])
            if self.fits32(v):
                return f"${v}"
            self.const(v, scratch)
            return scratch
        if len(args) > 1:
            m = re.match(r"(lsl|lsr|asr) #(\d+)$", args[1])
            if not m:
                raise ValueError(f"operand {args}")
            self.e(f"movq {self.src(a)}, {scratch}")
            self.e(f"{ {'lsl': 'shlq', 'lsr': 'shrq', 'asr': 'sarq'}[m[1]]} ${m[2]}, {scratch}")
            return scratch
        return self.src(a)

    # -- memory operands

    def mem(self, op, base_scratch="%r11"):
        """(x86 memory operand, writeback) for an ARM address operand; writeback: (base reg, offset,
        'pre' | 'post') or None. A base in memory is loaded into r11 (index into rax, folded into r11)."""
        m = re.match(r"^\[([^\]]*)\](!?)(?:, #(-?\w+))?$", op)
        if not m:
            raise ValueError(f"address {op!r}")
        parts = [p.strip() for p in m[1].split(",")]
        base = parts[0]
        pre, post = m[2] == "!", m[3]
        if base == "sp":
            b = "%rsp"
        else:
            b = self.loc(base)
            if b.startswith("%fs"):
                self.e(f"movq {b}, {base_scratch}")
                b = base_scratch
        off, idx, scale = 0, None, 1
        if len(parts) >= 2:
            p = parts[1]
            if p.startswith("#"):
                off = self.imm(p)
            elif "@PAGEOFF" in p:
                off = 0
            else:
                idx = self.loc(p)
                if len(parts) == 3:
                    sm = re.match(r"lsl #(\d)", parts[2])
                    scale = 1 << int(sm[1])
                if idx.startswith("%fs"):
                    self.e(f"movq {idx}, %rax")
                    self.e(f"leaq ({b},%rax,{scale}), {base_scratch}")
                    b, idx, scale = base_scratch, None, 1
        wb = None
        if pre:
            wb = (base, off, "pre")
        elif post is not None:
            wb = (base, self.imm("#" + post), "post")
        if pre:
            addr = f"({b})"
        else:
            o = "" if off == 0 else str(off)
            addr = f"{o}({b},{idx},{scale})" if idx else f"{o}({b})"
        return addr, wb, b

    def writeback(self, wb, b):
        base, off, _ = wb
        if base == "sp":
            self.e(f"leaq {off}(%rsp), %rsp")
            return
        l = self.loc(base)
        if l.startswith("%fs"):
            self.e(f"leaq {off}({b}), %r11", f"movq %r11, {l}")
        else:
            self.e(f"leaq {off}({l}), {l}")

    def pre(self, wb, b):
        if wb and wb[2] == "pre":
            self.writeback(wb, b)

    def post(self, wb, b):
        if wb and wb[2] == "post":
            self.writeback(wb, b)

    # -- conditions

    def cc(self, cond):
        """x86 condition code for ARM cond under the current flags, or a special ("feq" / "fne")."""
        if self.flags is None:
            raise ValueError(f"condition {cond} with unknown flags")
        kind = self.flags[0]
        if kind == "fcmp":
            m = CC_FCMP[cond]
            if m in ("eq", "ne"):
                self.fcmp(False)
                return "f" + m
            code, swapped = m
            self.fcmp(swapped)
            return code
        code = (CC_ADD if kind == "add" else CC_SUB)[cond]
        if code is None:
            raise ValueError(f"condition {cond} after an addition")
        return code

    def fcmp(self, swapped):
        """Make the x86 flags those of ucomisd for the pending fcmp, in the order wanted."""
        _, (a, b), cur = self.flags
        if cur != swapped:
            x, y = (b, a) if swapped else (a, b)  # AT&T: ucomisd y, x compares x with y
            self.e(f"ucomisd {self.freg(y)}, {self.freg(x)}")
            self.flags = ("fcmp", (a, b), swapped)

    def cond_al(self, cond):
        """Set al to cond (0 / 1). Clobbers the flags of an fcmp eq / ne (marked for re-emission)."""
        c = self.cc(cond)
        if c == "feq":
            self.e("setnp %al", "sete %r11b", "andb %r11b, %al")
            self.flags = ("fcmp", self.flags[1], None)
        elif c == "fne":
            self.e("setp %al", "setne %r11b", "orb %r11b, %al")
            self.flags = ("fcmp", self.flags[1], None)
        else:
            self.e(f"set{c} %al")

    def select(self, cond, work, yes):
        """work = yes if cond (work holds the no-value already). yes: register or memory operand."""
        c = self.cc(cond)
        if c == "feq":  # equal and ordered
            self.e(f"movq {work}, %r11")
            self.e(f"movq {yes}, {work}")
            self.e(f"cmovne %r11, {work}", f"cmovp %r11, {work}")
        elif c == "fne":
            self.e(f"cmovne {yes}, {work}", f"cmovp {yes}, {work}")
        else:
            self.e(f"cmov{c} {yes}, {work}")

    # -- floats

    @staticmethod
    def freg(r):
        if r[0] in "dsqv" and r[1:].isdigit() and int(r[1:]) < 15:
            return f"%xmm{int(r[1:])}"
        raise ValueError(f"float register {r!r}")

    # -- the translation

    def run(self):
        live = flags_live(self.lines)
        lines = self.lines
        i, n = 0, len(lines)
        while i < n:
            ln = lines[i]
            if ln.kind == "dir":
                if ln.text.strip() == ".globl _tern_matvec_kernel":  # dropped: tern/rt_x86.c
                    j = i
                    while not (lines[j].kind == "label" and lines[j].label == "Lmv_next"):
                        j += 1
                    while not (lines[j].kind == "ins" and lines[j].op == "ret"):
                        j += 1
                    i = j + 1
                    continue
                self.directive(ln.text)
            elif ln.kind == "label":
                self.out.append(_rename(ln.label) + ":")
                self.flags = None if not live[i] else self.flags
                self.x67 = False
            else:
                try:
                    i = self.ins(ln, live[i], i)
                except ValueError as ex:
                    raise ValueError(f"x86: cannot translate {ln.text.strip()!r}: {ex}") from None
            i += 1
        if self.need_consts:
            self.out += ['.section .rodata,"a",@progbits', ".p2align 4", ".Lx86_sign:", "    .quad 0x8000000000000000, 0",
                         ".Lx86_abs:", "    .quad 0x7fffffffffffffff, 0"]
        self.out.append('.section .note.GNU-stack,"",@progbits')
        return "\n".join(self.out) + "\n"

    def directive(self, text):
        r = target._line(text)
        if r is None or r is False:
            return
        s = _strip_comment(r)
        st = s.strip()
        if st.startswith(".p2align") and self._text:
            pass
        if st in (".text",) or st.startswith(".section"):
            self._text = st == ".text"
        self.out.append(s)

    _text = True

    def ins(self, ln, live, i):
        op, a = ln.op, ln.args
        h = getattr(self, "i_" + op.replace(".", "_"), None)
        if h is None:
            if op.startswith("b."):
                return self.i_bcond(ln, live, i)
            raise ValueError("unknown instruction")
        r = h(a, live, i)
        return i if r is None else r

    # moves and constants

    def i_mov(self, a, live, i):
        d, s = a
        if s.startswith("#"):
            self._writing = True
            dl = self.loc(d)
            self._writing = False
            if dl.startswith("%fs"):
                self.const(self.imm(s), "%rax")
                self.e(f"movq %rax, {dl}")
            else:
                self.const(self.imm(s), dl)
            return
        if d == "sp" or s == "sp":
            self.e(f"movq {self.get(s) if s != 'sp' else '%rsp'}, {self.loc(d) if d != 'sp' else '%rsp'}")
            return
        sv = self.src(s)
        self._writing = True
        dl = self.loc(d)
        self._writing = False
        if sv == "$0":
            self.e(f"movq $0, {dl}")
        elif sv.startswith("%fs") and dl.startswith("%fs"):
            self.e(f"movq {sv}, %rax", f"movq %rax, {dl}")
        elif sv != dl:
            self.e(f"movq {sv}, {dl}")

    def movwide(self, i):
        """movz / movn and the movk's after it, into one constant: (register, value, last line)."""
        lines = self.lines
        ln = lines[i]
        d = ln.args[0]
        v = self.imm(ln.args[1])
        sh = int(ln.args[2].split("#")[1]) if len(ln.args) > 2 else 0
        v = (v << sh) if ln.op == "movz" else ~(v << sh)
        j = i
        while j + 1 < len(lines) and lines[j + 1].kind == "ins" and lines[j + 1].op == "movk" and lines[j + 1].args[0] == d:
            k = lines[j + 1].args
            kv = self.imm(k[1])
            ks = int(k[2].split("#")[1]) if len(k) > 2 else 0
            v = (v & ~(0xFFFF << ks)) | (kv << ks)
            j += 1
        return d, v, j

    def i_movz(self, a, live, i):
        d, v, j = self.movwide(i)
        self.i_mov([d, f"#{v}"], live, i)
        return j

    i_movn = i_movz

    def i_movk(self, a, live, i):
        d = a[0]
        kv, ks = self.imm(a[1]), int(a[2].split("#")[1]) if len(a) > 2 else 0
        w = self.get(d, "rax")
        mask = ~(0xFFFF << ks) & ((1 << 64) - 1)
        if live:
            raise ValueError("movk with live flags")
        self.const(mask, "%r11")
        self.e(f"andq %r11, {w}")
        self.const(kv << ks, "%r11")
        self.e(f"orq %r11, {w}")
        self.put(d, w)

    def i_adrp(self, a, live, i):
        d, sym = a
        sym = _rename(sym.split("@")[0])
        w = self.dst_work(d)
        self.e(f"leaq {sym}(%rip), {w}")
        self.put(d, w)

    # loads and stores

    def i_ldr(self, a, live, i):
        d, m = a
        if d[0] == "d":
            addr, wb, b = self.mem(m)
            self.pre(wb, b)
            self.e(f"movsd {addr}, {self.freg(d)}")
            self.post(wb, b)
            return
        addr, wb, b = self.mem(m)
        self.pre(wb, b)
        w = self.dst_work(d)
        if d[0] == "w":
            self.e(f"movl {addr}, %{R32[w[1:]]}")
        else:
            self.e(f"movq {addr}, {w}")
        self.put(d, w)
        self.post(wb, b)

    def i_ldrb(self, a, live, i):
        d, m = a
        addr, wb, b = self.mem(m)
        self.pre(wb, b)
        w = self.dst_work(d)
        self.e(f"movzbq {addr}, {w}")
        self.put(d, w)
        self.post(wb, b)

    def i_str(self, a, live, i):
        s, m = a
        if s[0] == "d":
            addr, wb, b = self.mem(m)
            self.pre(wb, b)
            self.e(f"movsd {self.freg(s)}, {addr}")
            self.post(wb, b)
            return
        addr, wb, b = self.mem(m)
        self.pre(wb, b)
        if s in ("xzr", "wzr"):
            self.e(f"movq $0, {addr}" if s == "xzr" else f"movl $0, {addr}")
        else:
            v = self.get(s, "rax")
            self.e(f"movq {v}, {addr}" if s[0] == "x" else f"movl %{R32[v[1:]]}, {addr}")
        self.post(wb, b)

    def i_ldp(self, a, live, i):
        d1, d2, m = a
        if d1 == "x29" and d2 == "x30":  # frame record: x86's return address is at [fp + 8] already
            mm = re.match(r"^\[sp\], #(\d+)$", m)
            if not mm:
                raise ValueError("frame record")
            size = int(mm[1])
            if size == 16:
                self.e("popq %rbp")
            else:
                self.e("movq (%rsp), %rbp", "movq 8(%rsp), %r11", f"leaq {size - 8}(%rsp), %rsp",
                       "movq %r11, (%rsp)")
            return
        if d1[0] == "q":
            raise ValueError("vector load")
        addr, wb, b = self.mem(m)
        self.pre(wb, b)
        base_reg = b
        hi = _offset(addr, 8)
        order = [(d2, hi), (d1, addr)] if self.loc_or_none(d1) == base_reg else [(d1, addr), (d2, hi)]
        for d, ad in order:
            if d[0] == "d":
                self.e(f"movsd {ad}, {self.freg(d)}")
            else:
                w = self.dst_work(d)
                self.e(f"movq {ad}, {w}")
                self.put(d, w)
        self.post(wb, b)

    def loc_or_none(self, r):
        try:
            return self.loc(r)
        except ValueError:
            return None

    def i_stp(self, a, live, i):
        s1, s2, m = a
        if s1 == "x29" and s2 == "x30":
            mm = re.match(r"^\[sp, #-(\d+)\]!$", m)
            if not mm:
                raise ValueError("frame record")
            size = int(mm[1])
            if size == 16:
                self.e("pushq %rbp")
            else:
                self.e("movq (%rsp), %r11", f"leaq {8 - size}(%rsp), %rsp", "movq %rbp, (%rsp)",
                       "movq %r11, 8(%rsp)")
            return
        if s1[0] == "q":
            raise ValueError("vector store")
        addr, wb, b = self.mem(m)
        self.pre(wb, b)
        for s, ad in ((s1, addr), (s2, _offset(addr, 8))):
            if s[0] == "d":
                self.e(f"movsd {self.freg(s)}, {ad}")
            elif s in ("xzr",):
                self.e(f"movq $0, {ad}")
            else:
                self.e(f"movq {self.get(s, 'rax')}, {ad}")
        self.post(wb, b)

    # arithmetic

    def alu(self, x86op, a, live, commutative):
        d, s1 = a[0], a[1]
        o2 = self.operand2(a[2:])
        if live:
            raise ValueError(f"{x86op} with live flags")
        w = self.dst_work(d, avoid=() if commutative else (o2,))
        if w == o2 and commutative:
            self.e(f"{x86op} {self.src(s1)}, {w}")
        else:
            if w == o2:
                w = "%rax"
            v1 = self.src(s1)
            if v1 != w:
                self.e(f"movq {v1}, {w}")
            self.e(f"{x86op} {o2}, {w}")
        self.put(d, w)

    def i_add(self, a, live, i):
        if len(a) == 3 and "@PAGEOFF" in a[2]:  # the low half of an adrp pair: adrp loaded the address
            if a[0] != a[1]:
                self.i_mov([a[0], a[1]], live, i)
            return
        if a[1] == "sp" or a[0] == "sp" or live or len(a) == 3 or (len(a) == 4 and re.match(r"lsl #[0-3]$", a[3])):
            self.lea_add(a, sub=False)
            return
        self.alu("addq", a, live, True)

    def i_sub(self, a, live, i):
        if a[1] == "sp" or a[0] == "sp" or live or (len(a) == 3 and a[2].startswith("#")):
            self.lea_add(a, sub=True)
            return
        self.alu("subq", a, live, False)

    def lea_add(self, a, sub):
        """d = s1 +/- s2 (+ shifted) without touching the flags."""
        d, s1, s2 = a[0], a[1], a[2]
        b = "%rsp" if s1 == "sp" else self.get(s1, "rax")
        if d == "sp":
            w = "%rsp"
        else:
            w = self.dst_work(d)
        if s2.startswith("#"):
            v = self.imm(s2)
            if len(a) > 3:
                v <<= int(re.match(r"lsl #(\d+)", a[3])[1])
            v = -v if sub else v
            if not self.fits32(v):
                raise ValueError("immediate")
            self.e(f"leaq {v}({b}), {w}")
        else:
            scale = 1
            if len(a) > 3:
                m = re.match(r"lsl #([0-3])$", a[3])
                if not m:
                    raise ValueError("shift")
                scale = 1 << int(m[1])
            x = self.get(s2, "r11") if s2 != "sp" else "%rsp"
            if sub:
                if x != "%r11":
                    self.e(f"movq {x}, %r11")
                self.e("notq %r11")
                if scale == 1:
                    self.e(f"leaq 1({b},%r11), {w}")
                else:  # b - s*x = b + s*~x + s
                    self.e(f"leaq {scale}({b},%r11,{scale}), {w}")
            else:
                self.e(f"leaq ({b},{x},{scale}), {w}")
        if d != "sp":
            self.put(d, w)

    def i_and(self, a, live, i):
        self.alu("andq", a, live, True)

    def i_orr(self, a, live, i):
        self.alu("orq", a, live, True)

    def i_eor(self, a, live, i):
        self.alu("xorq", a, live, True)

    def i_mul(self, a, live, i):
        if live:
            raise ValueError("mul with live flags")
        d, s1, s2 = a
        w = self.dst_work(d)
        o2 = self.src(s2)
        if w == o2:
            self.e(f"imulq {self.src(s1)}, {w}")
        else:
            if self.src(s1) != w:
                self.e(f"movq {self.src(s1)}, {w}")
            self.e(f"imulq {o2}, {w}")
        self.put(d, w)

    def i_smulh(self, a, live, i):
        if live:
            raise ValueError("smulh with live flags")
        d, s1, s2 = a
        x2 = "%rdx"
        self.e(f"movq {self.src(s1)}, %rax")
        y = self.src(s2)
        self.e("movq %rdx, %r11")
        if y == x2:
            y = "%r11"
        self.e(f"imulq {y}")
        self.e("xchgq %rdx, %r11")  # rdx back; the high half in r11
        self.put(d, "%r11")

    def i_sdiv(self, a, live, i):
        """ARM sdiv: x / 0 = 0, INT_MIN / -1 = INT_MIN (x86's idiv faults on both)."""
        if live:
            raise ValueError("sdiv with live flags")
        d, s1, s2 = a
        zero, minus, done = self.label(), self.label(), self.label()
        self.e("movq %rdx, %r11")
        y = self.src(s2)
        if y == "%rdx":
            y = "%r11"
        self.e(f"movq {self.src(s1)}, %rax")
        self.e(f"cmpq $0, {y}", f"je {zero}", f"cmpq $-1, {y}", f"je {minus}")
        self.e("cqto", f"idivq {y}", f"jmp {done}")
        self.out.append(f"{zero}:")
        self.e("xorl %eax, %eax", f"jmp {done}")
        self.out.append(f"{minus}:")
        self.e("negq %rax")
        self.out.append(f"{done}:")
        self.e("movq %r11, %rdx")
        self.put(d, "%rax")

    def i_msub(self, a, live, i):
        """d = s3 - s1 * s2"""
        if live:
            raise ValueError("msub with live flags")
        d, s1, s2, s3 = a
        self.e(f"movq {self.src(s1)}, %rax", f"imulq {self.src(s2)}, %rax")
        self.e(f"movq {self.src(s3)}, %r11", "subq %rax, %r11")
        self.put(d, "%r11")

    def i_neg(self, a, live, i):
        if live:
            raise ValueError("neg with live flags")
        d, s = a
        w = self.dst_work(d)
        if self.src(s) != w:
            self.e(f"movq {self.src(s)}, {w}")
        self.e(f"negq {w}")
        self.put(d, w)

    def shift(self, x86op, a, live):
        if live:
            raise ValueError("shift with live flags")
        d, s, k = a
        w = self.dst_work(d)
        if self.src(s) != w:
            self.e(f"movq {self.src(s)}, {w}")
        if not k.startswith("#"):
            raise ValueError("shift by register")
        self.e(f"{x86op} ${self.imm(k)}, {w}")
        self.put(d, w)

    def i_lsl(self, a, live, i):
        self.shift("shlq", a, live)

    def i_lsr(self, a, live, i):
        self.shift("shrq", a, live)

    def i_asr(self, a, live, i):
        self.shift("sarq", a, live)

    def i_sxtw(self, a, live, i):
        d, s = a
        w = self.dst_work(d)
        v = self.get("x" + s[1:], "rax")
        self.e(f"movslq %{R32[v[1:]]}, {w}")
        self.put(d, w)

    # flag setters

    def compare(self, a, x86op, kind):
        x = self.src(a[0])
        y = self.operand2(a[1:])
        if x.startswith("%fs") and (y.startswith("%fs")):
            self.e(f"movq {x}, %rax")
            x = "%rax"
        if x.startswith("$"):
            self.e(f"movq {x}, %rax")
            x = "%rax"
        if x86op == "cmpq":
            self.e(f"cmpq {y}, {x}")
        elif x86op == "testq":
            self.e(f"testq {y}, {x}")
        else:  # cmn: x + y
            self.e(f"movq {x}, %rax", f"addq {y}, %rax")
        self.flags = (kind, None, None)

    def i_cmp(self, a, live, i):
        self.compare(a, "cmpq", "sub")

    def i_cmn(self, a, live, i):
        self.compare(a, "cmn", "add")

    def i_tst(self, a, live, i):
        self.compare(a, "testq", "sub")

    def i_subs(self, a, live, i):
        d = a[0]
        o2 = self.operand2(a[2:])
        w = self.dst_work(d, avoid=(o2,))
        if self.src(a[1]) != w:
            self.e(f"movq {self.src(a[1])}, {w}")
        self.e(f"subq {o2}, {w}")
        self.put(d, w)
        self.flags = ("sub", None, None)

    def i_adds(self, a, live, i):
        d = a[0]
        o2 = self.operand2(a[2:])
        w = self.dst_work(d, avoid=(o2,))
        if self.src(a[1]) != w:
            self.e(f"movq {self.src(a[1])}, {w}")
        self.e(f"addq {o2}, {w}")
        self.put(d, w)
        self.flags = ("add", None, None)

    def i_ccmn(self, a, live, i):
        """ccmn x, y, #nzcv, cond: flags = cond ? flags(x + y) : nzcv."""
        x, y, nzcv, cond = a
        c = self.cc(cond)
        if c in ("feq", "fne"):
            raise ValueError("ccmn after a float compare")
        other, done = self.label(), self.label()
        self.e(f"j{INVERT[c]} {other}")
        yv = self.operand2([y])
        self.e(f"movq {self.src(x)}, %rax", f"addq {yv}, %rax", f"jmp {done}")
        self.out.append(f"{other}:")
        v = self.imm(nzcv)
        fl = 0x202 | (0x80 if v & 8 else 0) | (0x40 if v & 4 else 0) | (0x1 if v & 2 else 0) | (0x800 if v & 1 else 0)
        self.e(f"pushq ${fl}", "popfq")
        self.out.append(f"{done}:")
        self.flags = ("add", None, None)

    def i_fcmp(self, a, live, i):
        self.flags = ("fcmp", (a[0], a[1]), None)  # (ucomisd is emitted by the reader, in the order it needs)

    # flag readers

    def i_cset(self, a, live, i):
        d, cond = a
        self.cond_al(cond)
        w = self.dst_work(d)
        self.e(f"movzbq %al, {w}")
        self.put(d, w)

    def i_csetm(self, a, live, i):
        d, cond = a
        self.cond_al(cond)
        self.e("movzbq %al, %rax", "notq %rax", "leaq 1(%rax), %rax")  # -b, flag-free
        self.put(d, "%rax")

    def i_csel(self, a, live, i):
        d, yes, no, cond = a
        if no in ("xzr", "wzr"):
            self.e("movl $0, %eax")
        else:
            self.e(f"movq {self.src(no)}, %rax")
        if yes in ("xzr", "wzr"):
            self.e("movl $0, %r11d")
            y = "%r11"
        else:
            y = self.src(yes)
        self.select(cond, "%rax", y)
        self.put(d, "%rax")

    def i_cneg(self, a, live, i):
        d, s, cond = a
        self.e(f"movq {self.src(s)}, %rax", "movq %rax, %r11", "notq %r11", "leaq 1(%r11), %r11")
        self.select(cond, "%rax", "%r11")
        self.put(d, "%rax")

    def i_cinc(self, a, live, i):
        d, s, cond = a
        self.e(f"movq {self.src(s)}, %rax", "leaq 1(%rax), %r11")
        self.select(cond, "%rax", "%r11")
        self.put(d, "%rax")

    # branches and calls

    def i_b(self, a, live, i):
        self.e(f"jmp {_rename(a[0])}")

    def i_bcond(self, ln, live, i):
        cond = ln.op[2:]
        t = _rename(ln.args[0])
        c = self.cc(cond)
        if c == "feq":
            skip = self.label()
            self.e(f"jp {skip}", f"je {t}")
            self.out.append(f"{skip}:")
        elif c == "fne":
            self.e(f"jne {t}", f"jp {t}")
        else:
            self.e(f"j{c} {t}")
        return i

    def cbranch(self, a, live, jump):
        if live:
            raise ValueError("cbz with live flags")
        r, t = a
        if r[0] == "w":
            v = self.get("x" + r[1:], "rax")
            self.e(f"testl %{R32[v[1:]]}, %{R32[v[1:]]}")
        else:
            v = self.src(r)
            if v.startswith("%fs"):
                self.e(f"cmpq $0, {v}")
            else:
                self.e(f"testq {v}, {v}")
        self.e(f"{jump} {_rename(t)}")
        self.flags = None

    def i_cbz(self, a, live, i):
        self.cbranch(a, live, "jz")

    def i_cbnz(self, a, live, i):
        self.cbranch(a, live, "jnz")

    def call_end(self, i):
        """Emit the return-address label that follows a call (it must be the call's return address), and
        return the index of the last line consumed."""
        nxt = self.lines[i + 1] if i + 1 < len(self.lines) else None
        if nxt is not None and nxt.kind == "label" and nxt.label.startswith("Lpc"):
            self.out.append(_rename(nxt.label) + ":")
            return i + 1
        return i

    def i_bl(self, a, live, i):
        sym = a[0]
        name = _rename(sym)
        if sym in self.defined:  # tern code: its ret leaves x0 in rdi (and rax)
            self.e(f"call {name}")
            j = self.call_end(i)
        else:  # C: arguments 7 and 8 on the stack, the result in rax (rdx)
            stack = self.x67 or name in STACK_ARGS
            if stack:
                self.e("leaq -16(%rsp), %rsp", f"movq %fs:{TLS}@tpoff+48, %r11", "movq %r11, (%rsp)",
                       f"movq %fs:{TLS}@tpoff+56, %r11", "movq %r11, 8(%rsp)")
            if not (name.startswith("rt_") or name.startswith("tern_")):
                self.e("movl $8, %eax")  # (a variadic C function reads al: the vector registers used)
            self.e(f"call {name}")
            j = self.call_end(i)
            if stack:
                self.e("leaq 16(%rsp), %rsp")
            self.e("movq %rax, %rdi", "movq %rdx, %rsi")
        self.flags = None
        self.x67 = False
        return j

    def i_blr(self, a, live, i):
        r = self.get(a[0], "r11")
        self.e(f"call *{r}")
        j = self.call_end(i)
        self.e("movq %rax, %rdi")
        self.flags = None
        self.x67 = False
        return j

    def i_ret(self, a, live, i):
        self.e("movq %rdi, %rax", "ret")

    def i_brk(self, a, live, i):
        self.e("ud2")

    # floats

    def i_fmov(self, a, live, i):
        d, s = a
        if d[0] == "d" and s[0] == "x":
            self.e(f"movq {self.src(s)}, {self.freg(d)}")
        elif d[0] == "x" and s[0] == "d":
            self._writing = True
            dl = self.loc(d)
            self._writing = False
            self.e(f"movq {self.freg(s)}, {dl}")
        elif d[0] == "d" and s[0] == "d":
            if d != s:
                self.e(f"movapd {self.freg(s)}, {self.freg(d)}")
        else:
            raise ValueError("fmov form")

    def i_scvtf(self, a, live, i):
        d, s = a
        self.e(f"cvtsi2sdq {self.src(s)}, {self.freg(d)}")

    def fbin(self, x86op, a, commutative):
        d, s1, s2 = (self.freg(x) for x in a)
        if d == s1:
            self.e(f"{x86op} {s2}, {d}")
        elif d == s2 and commutative:
            self.e(f"{x86op} {s1}, {d}")
        elif d == s2:
            self.e(f"movapd {s2}, %xmm15", f"movapd {s1}, {d}", f"{x86op} %xmm15, {d}")
        else:
            self.e(f"movapd {s1}, {d}", f"{x86op} {s2}, {d}")

    def i_fadd(self, a, live, i):
        self.fbin("addsd", a, True)

    def i_fsub(self, a, live, i):
        self.fbin("subsd", a, False)

    def i_fmul(self, a, live, i):
        self.fbin("mulsd", a, True)

    def i_fdiv(self, a, live, i):
        self.fbin("divsd", a, False)

    def i_fsqrt(self, a, live, i):
        self.e(f"sqrtsd {self.freg(a[1])}, {self.freg(a[0])}")

    def i_fneg(self, a, live, i):
        d, s = self.freg(a[0]), self.freg(a[1])
        if d != s:
            self.e(f"movapd {s}, {d}")
        self.e(f"xorpd .Lx86_sign(%rip), {d}")
        self.need_consts = True

    def i_fabs(self, a, live, i):
        d, s = self.freg(a[0]), self.freg(a[1])
        if d != s:
            self.e(f"movapd {s}, {d}")
        self.e(f"andpd .Lx86_abs(%rip), {d}")
        self.need_consts = True

    def frint(self, a, mode):
        self.e(f"roundsd ${mode}, {self.freg(a[1])}, {self.freg(a[0])}")

    def i_frintm(self, a, live, i):
        self.frint(a, 9)

    def i_frintp(self, a, live, i):
        self.frint(a, 10)

    def i_frintn(self, a, live, i):
        self.frint(a, 8)

    def i_fcvt(self, a, live, i):
        d, s = a
        self.e(f"{'cvtsd2ss' if d[0] == 's' else 'cvtss2sd'} {self.freg(s)}, {self.freg(d)}")


def _offset(addr, k):
    """The x86 memory operand addr + k."""
    m = re.match(r"^(-?\d*)\((.*)\)$", addr)
    off = int(m[1]) if m[1] else 0
    return f"{off + k}({m[2]})"


def _rename(sym):
    return target._SYM.sub(r"\1", sym)


def to_x86(asm):
    """The x86-64 (AT&T, ELF) translation of the compiler's ARM64 Mach-O assembly text."""
    lines = parse(asm)
    # the DWARF sections are dropped as by to_elf
    kept, dropping = [], False
    for ln in lines:
        st = ln.text.strip()
        if ln.kind == "dir":
            if dropping and st.startswith((".section", ".text", ".data")) and not st.startswith(".section __DWARF"):
                dropping = False
            if st.startswith(".section __DWARF"):
                dropping = True
        if not dropping:
            kept.append(ln)
    return X86(kept).run()
