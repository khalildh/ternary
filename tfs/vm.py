"""The interpreter tool: a small machine run step by step by a compiled net beside the integer model (docs/tfs_vm.md).
Its meaning (the spec the net examples/wire/vm_net.tern is checked against), its token layout, a reference interpreter
written independently of the spec, an assembler, the net's token embedding and random sessions.

Tokens, ids LO .. LO + 51:

    LO + 0, 1      <|run|> <|go|>                                                   the model writes these
    LO + 2..12     <|vm_set|> dig add sub mul div mod jz jnz jgt jlt                 (opcodes)
    LO + 13..16    <|vm_a|> .. <|vm_d|>                                              (registers as operands)
    LO + 17..26    <|vm_0|> .. <|vm_9|>                                              (digits: operands, and the trace)
    LO + 27..30    <|vm_wa|> .. <|vm_wd|>        "=r": the record wrote register r    reserved: only forced
    LO + 31..47    <|vm_at0|> .. <|vm_at16|>     "@k": the record's next pc is k
    LO + 48..51    <|vm_halt|> <|vm_done|> <|vm_err|> <|vm_minus|>

    <|run|> OP X Y  OP X Y ... <|go|>   ->   records ... <|vm_halt|> [-] digits of a <|vm_done|>     (or <|vm_err|>)

The spec is positional (a function of the token stream, with no hidden state: the context is the tape). At position p:

- trace mode: the latest <|go|> is after the latest token that is not a trace token (trace tokens: <|go|>, =r, @k,
  <|vm_halt|>, <|vm_minus|>, the digits). Outside trace mode the tool is silent.
- in trace mode, the latest record end m (<|go|>, @k or <|vm_halt|>) has a record, plan(m), computed from the tokens
  up to m only; the tool forces plan(m)[p - m] while p - m < len(plan(m)).
- plan(m) at <|go|> (pc 0) or @k (pc k): the program is the tokens between the latest <|run|> and the latest <|go|>;
  if it is not 3n tokens with n <= 16: error; if pc == n: [halt]; else run instruction pc (its tokens are the latest
  ones at offset 1 + 3 pc + k from the latest <|run|> before them) on registers read from the tape: register r is the
  value its latest =r record wrote (the digits and sign since the record end before it), 0 if that is before the
  latest <|run|>. A write gives [-] digits =r @(pc + 1), a jump @pc'; an error [err].
- plan(m) at <|vm_halt|>: [-] digits of register a, <|vm_done|>.

A transcript that follows the forced tokens gets the whole run: `execute` (an interpreter of the instruction set,
not of the tape) gives the same trace, which the tests check.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

from ternary.paths import ROOT

S = 52
OPS = ["set", "dig", "add", "sub", "mul", "div", "mod", "jz", "jnz", "jgt", "jlt"]
WRITES = OPS[:7]
JUMPS = OPS[7:]
REGS = "abcd"
NI = 16
ND = 6
VMAX = 10 ** ND - 1
EMIT = 27                   # the first reserved token


def _names():
    n = ["<|run|>", "<|go|>"] + [f"<|vm_{o}|>" for o in OPS] + [f"<|vm_{r}|>" for r in REGS]
    n += [f"<|vm_{d}|>" for d in range(10)] + [f"<|vm_w{r}|>" for r in REGS] + [f"<|vm_at{k}|>" for k in range(NI + 1)]
    return n + ["<|vm_halt|>", "<|vm_done|>", "<|vm_err|>", "<|vm_minus|>"]


NAMES = _names()
assert len(NAMES) == S


class Layout:
    def __init__(self, lo):
        self.lo = lo
        self.RUN, self.GO = lo, lo + 1
        self.op = {o: lo + 2 + i for i, o in enumerate(OPS)}
        self.opname = {t: o for o, t in self.op.items()}
        self.reg = [lo + 13 + r for r in range(4)]
        self.digits = [lo + 17 + d for d in range(10)]
        self.wr = [lo + 27 + r for r in range(4)]
        self.at = [lo + 31 + k for k in range(NI + 1)]
        self.HALT, self.DONE, self.ERR, self.MINUS = lo + 48, lo + 49, lo + 50, lo + 51
        self.dval = {t: v for v, t in enumerate(self.digits)}
        self.mk = {self.GO, self.HALT, *self.at}
        self.trace = self.mk | set(self.wr) | set(self.digits) | {self.MINUS}

    def name(self, t):
        return NAMES[t - self.lo]

    def tokens(self):
        return list(NAMES)

    def reserved(self):
        return range(self.lo + EMIT, self.lo + S)

    def number(self, v):
        """The record tokens of a value: [minus] and its decimal digits."""
        return ([self.MINUS] if v < 0 else []) + [self.digits[int(ch)] for ch in str(abs(v))]

    def operand(self, x):
        return self.reg[REGS.index(x)] if isinstance(x, str) else self.digits[x]

    def encode(self, prog):
        """[(op, x, y)] (x, y: 'a'..'d' or a digit 0..9) -> the program's tokens."""
        return [t for op, x, y in prog for t in (self.op[op], self.operand(x), self.operand(y))]

    def program(self, prog):
        return [self.RUN, *self.encode(prog), self.GO]

    def pcv(self, t):
        return t - self.at[0] if t in self.at else 0

    def show(self, toks):
        """A readable rendering of VM tokens (others as their ids)."""
        out = []
        for t in toks:
            if t in self.dval:
                out.append(str(self.dval[t]))
            elif t in self.opname:
                out.append(self.opname[t])
            elif t in self.reg:
                out.append(REGS[self.reg.index(t)])
            elif t in self.wr:
                out.append("=" + REGS[self.wr.index(t)])
            elif t in self.at:
                out.append(f"@{self.at.index(t)}")
            elif self.lo <= t < self.lo + S:
                out.append({self.RUN: "run", self.GO: "go", self.HALT: "halt", self.DONE: "done", self.ERR: "err",
                            self.MINUS: "-"}[t])
            else:
                out.append(f"#{t}")
        return " ".join(out)


def assemble(text):
    """'set a 0; add a b; ...' (';' or newlines between instructions) -> [(op, x, y)]."""
    prog = []
    for part in text.replace("\n", ";").split(";"):
        w = part.split()
        if not w:
            continue
        assert len(w) == 3 and w[0] in OPS, f"vm: bad instruction {part!r}"
        prog.append((w[0], *[x if x in REGS else int(x) for x in w[1:]]))
    return prog


# ---- the reference interpreter (the instruction set, not the tape) ------------------------------------------------

def execute(lay, toks, max_steps=None):
    """The trace after <|go|> for the program tokens `toks` (between <|run|> and <|go|>): the records, then halt and
    the result, or err. max_steps: stop early (a prefix of the trace)."""
    out = []
    if len(toks) % 3 or len(toks) // 3 > NI:
        return [lay.ERR]
    n = len(toks) // 3
    regs = [0] * 4
    pc = steps = 0

    def val(t):
        if t in lay.reg:
            return regs[lay.reg.index(t)]
        return lay.dval[t]

    while max_steps is None or steps < max_steps:
        steps += 1
        if pc == n:
            return out + [lay.HALT] + lay.number(regs[0]) + [lay.DONE]
        o, x, y = toks[3 * pc:3 * pc + 3]
        op = lay.opname.get(o)
        isop = lambda t: t in lay.reg or t in lay.dval  # noqa: E731
        if op is None or not isop(y) or not isop(x) or (op in WRITES and x not in lay.reg):
            return out + [lay.ERR]
        a, b = val(x), val(y)
        if op in WRITES:
            if op in ("div", "mod") and (a < 0 or b < 1):
                return out + [lay.ERR]
            r = {"set": b, "dig": 10 * a + b, "add": a + b, "sub": a - b, "mul": a * b,
                 "div": a // b if b else 0, "mod": a % b if b else 0}[op]
            if abs(r) > VMAX:
                return out + [lay.ERR]
            regs[lay.reg.index(x)] = r
            pc += 1
            out += lay.number(r) + [lay.wr[lay.reg.index(x)], lay.at[pc]]
        else:
            take = {"jz": a == 0, "jnz": a != 0, "jgt": a > 0, "jlt": a < 0}[op]
            pc = b if take else pc + 1
            if not 0 <= pc <= n:
                return out + [lay.ERR]
            out.append(lay.at[pc])
    return out


def run(lay, prog, max_steps=None):
    """(the result or None on an error, the trace) of an assembled program."""
    tr = execute(lay, lay.encode(prog), max_steps)
    if tr[-1] != lay.DONE:
        return None, tr
    h = len(tr) - 1 - tr[::-1].index(lay.HALT)
    ds = tr[h + 1:-1]
    v = int("".join(str(lay.dval[t]) for t in ds if t != lay.MINUS))
    return (-v if ds[0] == lay.MINUS else v), tr


# ---- the spec: the machine read from the tape ---------------------------------------------------------------------

class Spec:
    """feed(t): the token at the next position; returns the token the interpreter forces after it, or None."""

    def __init__(self, lay):
        self.lay = lay
        self.toks = []
        self.last = {}          # kind -> latest position (0: none, BOS)
        self.lrun = []          # latest <|run|> at or before each position
        self.lmk = []           # latest record end at or before each position
        self.rel_at = {}        # (latest position with rel == r) per r
        self.plans = {}

    def _latest(self, kind):
        return self.last.get(kind, 0)

    def feed(self, t):
        lay, p = self.lay, len(self.toks)
        self.toks.append(t)
        if t == lay.RUN:
            self.last["run"] = p
        if t == lay.GO:
            self.last["go"] = p
        if t in lay.mk:
            self.last["mk"] = p
        if t not in lay.trace:
            self.last["brk"] = p
        if t in lay.wr:
            self.last[("wr", lay.wr.index(t))] = p
        self.lrun.append(self._latest("run"))
        self.lmk.append(self._latest("mk"))
        self.rel_at[p - self.lrun[p]] = p
        if t in lay.mk:
            self.plans[p] = self.plan(p)
        if not self._latest("go") - self._latest("brk") >= 1:
            return None
        m = self._latest("mk")
        f = p - m
        pl = self.plans[m]
        return pl[f] if f < len(pl) else None

    def wval(self, j):
        """The value the =r token at j writes: the digits and sign since the record end before it."""
        lay, toks = self.lay, self.toks
        lraw = j - self.lmk[j] - 1
        slot = [toks[max(j - 1 - i, 0)] for i in range(ND + 1)]
        neg = int(1 <= lraw <= ND + 1 and slot[lraw - 1] == lay.MINUS)
        ld = lraw - neg
        v = sum(10 ** i * lay.dval.get(slot[i], 0) for i in range(ND) if ld >= i + 1)
        return -v if neg else v

    def reg(self, r, run):
        j = self._latest(("wr", r))
        return self.wval(j) if j - run >= 1 else 0

    def plan(self, t):
        lay, toks = self.lay, self.toks
        run, go, tk = self._latest("run"), self._latest("go"), toks[t]
        if tk == lay.HALT:
            return lay.number(self.reg(0, run)) + [lay.DONE]
        pc = lay.pcv(tk)
        plen = go - run - 1
        n = sum(1 for k in range(1, NI + 1) if plen >= 3 * k)
        if not (run >= 1 and go - run >= 1 and plen == 3 * n and plen <= 3 * NI) or pc > n:
            return [lay.ERR]
        if pc == n:
            return [lay.HALT]
        o, x, y = (toks[self.rel_at.get(1 + 3 * pc + k, 0)] if pc < NI else toks[0] for k in range(3))

        def val(u):
            if u in lay.reg:
                return self.reg(lay.reg.index(u), run)
            return lay.dval.get(u, 0)

        op = lay.opname.get(o)
        isop = lambda u: u in lay.reg or u in lay.dval  # noqa: E731
        if op is None or not isop(y) or not isop(x) or (op in WRITES and x not in lay.reg):
            return [lay.ERR]
        a, b = val(x), val(y)
        if op in WRITES:
            if op in ("div", "mod") and (a < 0 or b < 1):
                return [lay.ERR]
            r = {"set": b, "dig": 10 * a + b, "add": a + b, "sub": a - b, "mul": a * b,
                 "div": a // b if b else 0, "mod": a % b if b else 0}[op]
            if abs(r) > VMAX:
                return [lay.ERR]
            return lay.number(r) + [lay.wr[lay.reg.index(x)], lay.at[pc + 1]]
        take = {"jz": a == 0, "jnz": a != 0, "jgt": a > 0, "jlt": a < 0}[op]
        npc = b if take else pc + 1
        if not 0 <= npc <= n:
            return [lay.ERR]
        return [lay.at[npc]]


def forced(lay, toks):
    sp = Spec(lay)
    return [sp.feed(t) for t in toks]


def follow(lay, toks, limit=None):
    """toks, then every forced token after them (at most `limit` more)."""
    sp = Spec(lay)
    out = list(toks)
    nxt = None
    for t in toks:
        nxt = sp.feed(t)
    while nxt is not None and (limit is None or len(out) < len(toks) + limit):
        out.append(nxt)
        nxt = sp.feed(nxt)
    return out


# ---- the net -------------------------------------------------------------------------------------------------------

def features(lay):
    """The net's token embedding for vocabulary V (vm_net.tern's feature names)."""
    def table(fnames, V):
        F = np.zeros((V, len(fnames)), np.int64)
        col = {n: i for i, n in enumerate(fnames)}
        ids = np.arange(V)
        for n, i in col.items():
            if n.startswith("code"):
                F[:, i] = 2 * ((ids >> int(n[4:])) & 1) - 1
        F[:, col["BRK"]] = 1
        for t in lay.trace:
            F[t, col["BRK"]] = 0
        F[lay.RUN, col["RUN"]] = 1
        F[lay.GO, col["GO"]] = 1
        F[lay.HALT, col["HALT"]] = 1
        for t in lay.mk:
            F[t, col["MK"]] = 1
        for k, t in enumerate(lay.at):
            F[t, col["AT"]], F[t, col["PCV"]] = 1, k
        for i, o in enumerate(OPS):
            F[lay.op[o], col["OPC"]] = F[lay.op[o], col[f"O{i}"]] = 1
        for r in range(4):
            F[lay.reg[r], col["REG"]] = F[lay.reg[r], col[f"R{r}"]] = 1
            F[lay.wr[r], col[f"WR{r}"]] = 1
        for t, v in lay.dval.items():
            F[t, col["DIG"]], F[t, col["DVAL"]] = 1, v
        F[lay.MINUS, col["MINUS"]] = 1
        return F
    return table


def export(out_dir, lay, V):
    """Build and export the net (runs vm_net.tern in the interpreter, a few seconds)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, "-m", "tern", str(ROOT / "examples/wire/vm_net.tern"), str(lay.lo), str(V),
                        str(out_dir)], capture_output=True, text=True, cwd=ROOT, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-4000:])
    return r.stdout


# ---- programs ------------------------------------------------------------------------------------------------------

def const(r, v):
    """Instructions setting register r to v >= 0 (one per digit: set, then dig)."""
    ds = [int(ch) for ch in str(v)]
    return [("set", r, ds[0])] + [("dig", r, d) for d in ds[1:]]


def two(r, v):
    """Register r = v (0..99) in exactly two instructions (set the tens, dig the units)."""
    return [("set", r, v // 10), ("dig", r, v % 10)]


PROGRAMS = {
    # sum 1..n: b counts down, a accumulates
    "sum": lambda n: two("b", n) + [("add", "a", "b"), ("sub", "b", 1), ("jnz", "b", 2)],
    # n!: a = 1, multiplied by b = n, n - 1, .., 1
    "fact": lambda n: two("b", n) + [("set", "a", 1), ("mul", "a", "b"), ("sub", "b", 1), ("jnz", "b", 3)],
    # fib(n): (a, c) = (c, a + c), n times
    "fib": lambda n: two("b", n) + [("set", "c", 1), ("jz", "b", 9), ("set", "d", "c"), ("add", "c", "a"),
                                    ("set", "a", "d"), ("sub", "b", 1), ("jnz", "b", 4)],
    # gcd(x, y) by Euclid: one of a, b ends at 0, the result is their sum
    "gcd": lambda x, y: two("a", x) + two("b", y) + [("mod", "a", "b"), ("jz", "a", 8), ("mod", "b", "a"),
                                                     ("jnz", "b", 4), ("add", "a", "b")],
}


def random_program(rng, n=None):
    """A random well-formed program (it may loop: run it with a step limit)."""
    n = int(rng.integers(1, NI + 1)) if n is None else n
    prog = []
    for _ in range(n):
        op = OPS[int(rng.integers(len(OPS)))]
        y = REGS[int(rng.integers(4))] if rng.random() < 0.5 else int(rng.integers(10))
        if op in JUMPS:
            x = REGS[int(rng.integers(4))] if rng.random() < 0.8 else int(rng.integers(10))
            y = int(rng.integers(min(n + 1, 10))) if rng.random() < 0.9 else y
        else:
            x = REGS[int(rng.integers(4))]
        prog.append((op, x, y))
    return prog


def session(lay, rng, n_runs=4, vocab=range(1, 20), limit=120, bad=0.2):
    """A random transcript: ordinary tokens and runs (library programs, random ones, some malformed), every forced
    token followed for at most `limit` tokens per run (then the transcript moves on: trace mode ends)."""
    vocab = list(vocab)
    toks = [0]
    for _ in range(n_runs):
        toks += [int(x) for x in rng.choice(vocab, int(rng.integers(0, 3)))]
        r = rng.random()
        if r < 0.3:
            k = list(PROGRAMS)[int(rng.integers(len(PROGRAMS)))]
            args = [int(rng.integers(1, 13))] if k != "gcd" else [int(rng.integers(0, 60)), int(rng.integers(1, 60))]
            p = lay.program(PROGRAMS[k](*args))
        else:
            p = lay.program(random_program(rng))
        if rng.random() < bad:
            k = int(rng.integers(5))
            body = p[1:-1]
            if k == 0 and body:
                body = body[:-1]                                     # not 3n tokens
            elif k == 1:
                body = body + lay.encode(random_program(rng, NI + 1 - len(body) // 3))   # too long
            elif k == 2 and body:
                i = int(rng.integers(len(body)))
                body = body[:i] + [int(rng.choice(vocab + [lay.RUN, lay.op["add"]]))] + body[i + 1:]
            elif k == 3:
                p = p[1:]                                            # no <|run|>
            p = ([lay.RUN] + body + [lay.GO]) if k != 3 else p
        toks = follow(lay, toks + p, limit)
    toks.append(int(rng.choice(vocab)))
    return toks


class VmTool:
    """The interpreter as a tool of tfs/tools.py (KINDS["vm"]): after the filesystem, the calculator and the JSON mask in priority (a
    program quoted from a file is copied, not run)."""
    kind, priority, dirname, mode = "vm", 3, "vm", "force"
    S = S

    @staticmethod
    def size():
        return S

    def __init__(self, lo, V, **_):
        self.lo, self.V = lo, V
        self.lay = Layout(lo)
        self.net = None

    def config(self):
        return {}

    def tokens(self):
        return self.lay.tokens()

    def reserved(self):
        return self.lay.reserved()

    def export(self, d):
        return export(d, self.lay, self.V)

    def load(self, d):
        from . import circuit as CI
        self.net = CI.Circuit(d, features(self.lay), self.V)
        return self.net

    def spec(self):
        return Spec(self.lay)
