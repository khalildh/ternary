"""Translate a `gpu parallel for` body to a Metal Shading Language compute kernel.

One GPU thread runs one iteration. Every tern value in the kernel is a `long`: ints hold the
40-trit balanced value (|x| <= INT_MAX = (3^40 - 1) / 2 < 2^63), trits and logic hold -1 / 0 / +1,
the same encodings as compiled CPU code, so results are bit-identical. The 40-trit wrap is
done exactly, with 64-bit arithmetic only (Metal has no 128-bit integers):

- t_add: |a|, |b| <= INT_MAX, so the true sum is within 2 INT_MAX; if it leaves the range,
  the wrapped result a + b -/+ 3^40 fits in 64 bits, and computing it modulo 2^64 is exact.
- t_mul: split each operand around 3^20 = P, a = a1 P + a0 with |a0| <= (P-1)/2 and
  |a1| <= (P+1)/2. Then a b = a1 b1 P^2 + (a1 b0 + a0 b1) P + a0 b0, and P^2 = 3^40 drops
  out. The cross term is < 6.1e18 (fits), reduce it to c in [-(P-1)/2, (P-1)/2], and
  a b = t_add(c P, a0 b0) mod 3^40, both terms <= INT_MAX.
- / and % round to nearest (ties toward zero) as on the CPU; << and >> are * and / by 3^k.
- & | rot on ints go digit by digit over the 40 balanced trits.

Errors (index out of range, division by zero, negative shift, unknown condition) set `bad`;
the thread then records its iteration with atomic_min and returns without committing.
Writes to a[i] are buffered in a thread-local until the iteration finishes, so a failed
iteration changes nothing: the host re-runs the lowest failing iteration on the CPU
(rt_gpu_lang.m), which reproduces the interpreter's exact error message.

Kernel interface: buffer(0) u = [lo, n, one slot per free variable (scalar value, or array
length)], buffer(1) err (atomic_uint, lowest failing iteration), then one buffer per array
(ints / list: long data; tvec: the p and n bit planes, two buffers).
"""

from . import parser as P
from .runtime import INT_MAX, TernError

INT, TRIT, LOGIC = "int", "trit", "logic"

BUILTINS = {"abs", "min", "max", "sign", "int", "logic", "trit", "len", "tvec_get", "tvec_len"}

PRELUDE = r"""#include <metal_stdlib>
using namespace metal;

constant long TM = 6078832729528464400;            // INT_MAX = (3^40 - 1) / 2
constant ulong MOD3 = 12157665459056928801UL;      // 3^40
constant long P20 = 3486784401;                    // 3^20
constant long H20 = 1743392200;                    // (3^20 - 1) / 2
constant long POW3[40] = {POW3_TABLE};

inline long t_add(long a, long b) {
    if (b > 0 ? a > TM - b : a < -TM - b)
        return as_type<long>(as_type<ulong>(a) + as_type<ulong>(b) - (b > 0 ? MOD3 : -MOD3));
    return a + b;
}
inline long t_sub(long a, long b) { return t_add(a, -b); }
inline long t_bal(long x) {  // x mod 3^20 in [-H20, H20]
    long r = x % P20;
    if (r > H20) r -= P20; else if (r < -H20) r += P20;
    return r;
}
inline long t_mul(long a, long b) {
    long a0 = t_bal(a), b0 = t_bal(b);
    long a1 = (a - a0) / P20, b1 = (b - b0) / P20;
    long c = t_bal(a1 * b0 + a0 * b1);
    return t_add(c * P20, a0 * b0);
}
inline long t_div(long a, long b, thread bool &bad) {
    if (b == 0) { bad = true; return 0; }
    long q = a / b, r = a - q * b;
    long ar = r < 0 ? -r : r, ab = b < 0 ? -b : b;
    if (ar > ab - ar) q += ((r < 0) != (b < 0)) ? -1 : 1;
    return q;
}
inline long t_mod(long a, long b, thread bool &bad) {
    if (b == 0) { bad = true; return 0; }
    long q = a / b, r = a - q * b;
    long ar = r < 0 ? -r : r, ab = b < 0 ? -b : b;
    if (ar > ab - ar) r -= ((r < 0) != (b < 0)) ? -b : b;
    return r;
}
inline long t_shl(long a, long k, thread bool &bad) {
    if (k < 0) { bad = true; return 0; }
    return k >= 40 ? 0 : t_mul(a, POW3[k]);
}
inline long t_shr(long a, long k, thread bool &bad) {
    if (k < 0) { bad = true; return 0; }
    return k >= 40 ? 0 : t_div(a, POW3[k], bad);
}
inline long t_digit(thread long &a) {  // remove and return the lowest balanced trit
    long d = a % 3;
    if (d > 1) d -= 3; else if (d < -1) d += 3;
    a = (a - d) / 3;
    return d;
}
inline long t_rot1(long t) { return t == 1 ? -1 : t + 1; }
inline long t_tritwise(long a, long b, int op) {  // 0: min, 1: max, 2: rot (b unused)
    long r = 0, p = 1;
    for (int k = 0; k < 40; k++) {
        long da = t_digit(a), db = t_digit(b);
        long d = op == 0 ? min(da, db) : op == 1 ? max(da, db) : t_rot1(da);
        r += d * p;
        if (k < 39) p *= 3;
    }
    return r;
}
inline long t_cmp(long a, long b) { return (long)(a > b) - (long)(a < b); }
inline long t_truth(bool b) { return b ? 1 : -1; }
inline long t_get(device const long *x, long len, long i, thread bool &bad) {
    if (i < 0 || i >= len) { bad = true; return 0; }
    return x[i];
}
inline long t_tget(device const ulong *p, device const ulong *n, long len, long i, thread bool &bad) {
    if (i < 0 || i >= len) { bad = true; return 0; }
    return (long)((p[i >> 6] >> (i & 63)) & 1) - (long)((n[i >> 6] >> (i & 63)) & 1);
}
#define CHK if (bad) { atomic_fetch_min_explicit(err, tid, memory_order_relaxed); return; }
""".replace("POW3_TABLE", ", ".join(str(3**k) for k in range(40)))

CMP = {"<": "<", "<=": "<=", ">": ">", ">=": ">=", "==": "==", "!=": "!="}


class Kernel:
    def __init__(self, node, slots, type_of, const_of):
        self.node, self.type_of, self.const_of = node, type_of, const_of
        self.out, self.depth, self.n = [], 1, 0
        self.scopes = [{node.var: "v_i"}]
        self.free = {}  # name -> (kind, slot index, access)
        params = ["device const long *u [[buffer(0)]]", "device atomic_uint *err [[buffer(1)]]"]
        buf = 2
        for k, (name, kind, access) in enumerate(slots):
            self.free[name] = (kind, k, access)
            if kind in ("I", "L"):
                q = "" if access == "w" else "const "
                params.append(f"device {q}long *a{k} [[buffer({buf})]]")
                buf += 1
            elif kind == "T":
                params.append(f"device const ulong *p{k} [[buffer({buf})]]")
                params.append(f"device const ulong *n{k} [[buffer({buf + 1})]]")
                buf += 2
        self.params = params
        self.slots = slots

    def fail(self, msg, pos):
        raise TernError(f"gpu parallel for: {msg}", pos)

    def line(self, s):
        self.out.append("    " * self.depth + s)

    def temp(self, value, check=False):
        self.n += 1
        name = f"t{self.n}"
        self.line(f"long {name} = {value};")
        if check:
            self.line("CHK")
        return name

    def source(self):
        head = [PRELUDE, "kernel void tern_par(" + ", ".join(self.params) + ", uint tid [[thread_position_in_grid]]) {",
                "    if ((long)tid >= u[1]) return;", "    bool bad = false;", "    long v_i = u[0] + (long)tid;"]
        for name, (kind, k, access) in self.free.items():
            if kind == "s":
                head.append(f"    const long s{k} = u[{2 + k}];")
            else:
                head.append(f"    const long len{k} = u[{2 + k}];")
            if access == "w":
                head.append(f"    long w{k} = 0; bool h{k} = false;")
        self.block(self.node.body.stmts)
        tail = [f"    if (h{k}) a{k}[v_i] = w{k};" for _, (_, k, access) in self.free.items() if access == "w"]
        return "\n".join(head + self.out + tail + ["}", ""])

    # -- statements
    def block(self, stmts):
        self.scopes.append({})
        for s in stmts:
            self.stmt(s)
        self.scopes.pop()

    def nested(self, stmts):
        self.line("{")
        self.depth += 1
        self.block(stmts)
        self.depth -= 1
        self.line("}")

    def lookup(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def cond(self, node):
        c = self.temp(self.expr(node))
        self.line(f"if ({c} == 0) bad = true;")  # unknown is an error, as on the CPU
        self.line("CHK")
        return c

    def stmt(self, s):
        match s:
            case P.Let(name=name, value=value):
                v = self.expr(value)
                self.n += 1
                m = f"l{self.n}_{name}"
                self.line(f"long {m} = {v};")
                self.scopes[-1][name] = m
            case P.Assign(name=name, value=value):
                v = self.expr(value)
                self.line(f"{self.lookup(name)} = {v};")
            case P.SetIndex(obj=obj, value=value):
                _, k, _ = self.free[obj.name]
                v = self.expr(value)
                self.line(f"if (v_i < 0 || v_i >= len{k}) bad = true;")
                self.line("CHK")
                self.line(f"w{k} = {v}; h{k} = true;")
            case P.If(cond=cond, then=then, orelse=orelse):
                c = self.cond(cond)
                self.line(f"if ({c} > 0)")
                self.nested(then.stmts)
                if orelse is not None:
                    self.line("else")
                    self.nested(orelse.stmts if isinstance(orelse, P.Block) else [orelse])
            case P.While(cond=cond, body=body):
                self.line("while (true) {")
                self.depth += 1
                c = self.cond(cond)
                self.line(f"if ({c} < 0) break;")
                self.nested(body.stmts)
                self.depth -= 1
                self.line("}")
            case P.Block():
                self.nested(s.stmts)
            case _:
                self.line(f"(void)({self.expr(s)});")

    # -- expressions: return a side-effect-free C expression; checked operations go to temps
    def expr(self, e):
        c = self.const_of(e)
        if c is not None:
            return f"((long){c})" if c >= 0 else f"(-(long){-c})"
        t = self.type_of(e)
        match e:
            case P.Name(name=name):
                local = self.lookup(name)
                if local:
                    return local
                kind, k, _ = self.free[name]
                return f"s{k}"
            case P.Unary(op=op, operand=operand):
                x = self.expr(operand)
                if op == "-":
                    return f"(-{x})"
                return f"t_rot1({x})" if t == TRIT else f"t_tritwise({x}, 0, 2)"
            case P.Binary(op=op, left=left, right=right):
                lt = self.type_of(left)
                a, b = self.expr(left), self.expr(right)
                if op in CMP:
                    return f"t_truth({a} {CMP[op]} {b})"
                if op == "<=>":
                    return f"t_cmp({a}, {b})"
                if op in ("&", "|"):
                    if lt == INT:
                        return f"t_tritwise({a}, {b}, {0 if op == '&' else 1})"
                    return f"{'min' if op == '&' else 'max'}({a}, {b})"
                if op in ("+", "-", "*"):
                    return f"t_{ {'+': 'add', '-': 'sub', '*': 'mul'}[op] }({a}, {b})"
                fn = {"/": "t_div", "%": "t_mod", "<<": "t_shl", ">>": "t_shr"}[op]
                return self.temp(f"{fn}({a}, {b}, bad)", check=True)
            case P.Index(obj=obj, index=index):
                return self.index(obj.name, index)
            case P.Call(func=P.Name(name=name), args=args):
                return self.call(name, args, e)
            case P.Match(subject=subject, arms=arms):
                subj = self.temp(self.expr(subject))
                self.n += 1
                res = f"m{self.n}"
                self.line(f"long {res} = 0;")
                for i, arm in enumerate(arms):
                    if arm.pattern[0] == "wild" or i == len(arms) - 1:
                        self.line("else {" if i else "{")
                    else:
                        self.line(f"{'else ' if i else ''}if ({subj} == (long)({arm.pattern[1]})) {{")
                    self.depth += 1
                    self.line(f"{res} = {self.value(arm.body)};")
                    self.depth -= 1
                    self.line("}")
                    if arm.pattern[0] == "wild":
                        break
                return res
            case P.Block():
                return self.value(e)
        self.fail(f"{type(e).__name__} is not supported on the GPU", e.pos)

    def value(self, body):
        """Value of a match arm: an expression, or a block (its last expression statement, else 0)."""
        if not isinstance(body, P.Block):
            return self.expr(body)
        self.n += 1
        res = f"b{self.n}"
        self.line(f"long {res} = 0;")
        self.line("{")
        self.depth += 1
        self.scopes.append({})
        for i, s in enumerate(body.stmts):
            if i == len(body.stmts) - 1 and not isinstance(s, (P.Let, P.Assign, P.SetIndex, P.If, P.While)):
                self.line(f"{res} = {self.expr(s)};")
            else:
                self.stmt(s)
        self.scopes.pop()
        self.depth -= 1
        self.line("}")
        return res

    def index(self, name, index):
        kind, k, access = self.free[name]
        i = self.expr(index)
        if kind == "T":
            return self.temp(f"t_tget(p{k}, n{k}, len{k}, {i}, bad)", check=True)
        get = f"t_get(a{k}, len{k}, {i}, bad)"
        if access == "w":  # only ever read at the loop index (tern/parallel.py): see the buffered write
            get = f"h{k} ? w{k} : {get}"
        return self.temp(get, check=True)

    def call(self, name, args, e):
        xs = [self.expr(a) if not (isinstance(a, P.Name) and a.name in self.free and self.free[a.name][0] != "s"
                                   and self.lookup(a.name) is None) else a.name for a in args]
        if name == "abs":
            return f"abs({xs[0]})"
        if name in ("min", "max"):
            return f"{name}({xs[0]}, {xs[1]})"
        if name == "sign":
            return f"t_cmp({xs[0]}, 0)"
        if name in ("int", "logic", "trit"):  # trit -> int, trit <-> logic: same encoding
            return xs[0]
        if name in ("len", "tvec_len"):
            return f"len{self.free[args[0].name][1]}"
        if name == "tvec_get":
            k = self.free[args[0].name][1]
            return self.temp(f"t_tget(p{k}, n{k}, len{k}, {xs[1]}, bad)", check=True)
        self.fail(f"{name}() is not supported on the GPU", e.pos)


def kernel(node, slots, type_of, const_of):
    """MSL source for a gpu parallel for (node), given the free-variable slots from par_check."""
    return Kernel(node, slots, type_of, const_of).source()


assert INT_MAX == 6078832729528464400
