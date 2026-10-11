"""Native kernels for fused tensor programs (compiled code; tern/rt_tensor.c fused_run, fz_seg_k).

A fused program (tern/tensor_types.py FuseBuild: [n_in, n_ins, input dtypes..., 6 words per instruction]) runs
in the runtime's engine one instruction at a time over scratch rows of SEG elements. For an integer program of
the common ops the compiler also writes it as a C function, compiled by clang with the program (build: the C
travels inside the assembly as `// FZK ` comment lines, fzk_object): one loop over a run of elements with
every instruction in registers, which clang vectorizes. Inputs that are contiguous runs of their dtype are
read where they are, others (strided, broadcast, packed trits) from rows the engine gathers; rand32 is hashed
in the loop; scalars are read once (and literals are constants); outputs are written where they go (or to rows
the engine stores: packed trits, strided views); reductions are folded in the loop. Every instruction is the
engine's own arithmetic (int64 wrapping, the dtype's saturation after each op, the rshr / shl rules), so the
results are the same bits; the engine keeps its checks, work split, aliasing rules and the op-by-op fallback.

Slots of a narrow dtype (trit ... int32) are int32 values, so the narrow parts of a program run on 4-lane
vectors: an op is computed in int32 when that is exact (comparisons, where, min / max / clamp and casts of int32
values; + - * of values within int16 into trit / int8 / int16), else in int64 and saturated. A comparison of an
int32 value with an int64 scalar is exact too (the scalar clamped to int32, with the out-of-range cases decided
before the loop).

A program with an op the kernel does not cover (floats, qN, division, isqrt, iexp, int128 slots) gets none and
runs in the engine as before. TERN_FZK=0 at compile or run time turns the kernels off (to compare).

    int tfzkN(void *const *in, void *const *out, fzk_acc *acc, int64_t m)   // nonzero: an element failed
"""

import os

D_TRIT, D_I8, D_I16, D_I32, D_I64, D_F32, D_F64, D_I128, D_PTRIT, D_RAND = range(10)
LO = {D_TRIT: -1, D_I8: -128, D_I16: -32768, D_I32: -(1 << 31), D_I64: -(1 << 63), D_PTRIT: -1, D_RAND: 0}
HI = {D_TRIT: 1, D_I8: 127, D_I16: 32767, D_I32: (1 << 31) - 1, D_I64: (1 << 63) - 1, D_PTRIT: 1, D_RAND: (1 << 32) - 1}
INT = (D_TRIT, D_I8, D_I16, D_I32, D_I64)
SMALL = (D_TRIT, D_I8, D_I16, D_PTRIT)  # within int16: + - * of two stay within int32
# the C element type of an input / output row by dtype (a ptrit input is read as decoded trits, rand32 as uint32)
CTYPE = {D_TRIT: "int8_t", D_I8: "int8_t", D_I16: "int16_t", D_I32: "int32_t", D_I64: "int64_t", D_PTRIT: "int8_t",
         D_RAND: "uint32_t"}
FZK_OFF = os.environ.get("TERN_FZK", "") == "0"

HEADER = r"""#include <stdint.h>
typedef struct { unsigned __int128 w; uint64_t i; double f; } fzk_acc;  // rt_tensor.c facc_t
static inline int64_t fzk_rshr(int64_t v, int64_t s) { return s == 0 ? v : s >= 64 ? 0 : (v >> s) + ((v >> (s - 1)) & 1); }
static inline uint32_t fzk_lowbias32(uint32_t x) {
    x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
    return x;
}
#define FZK_A(a, b) (a)
#define FZK_B(a, b) (b)
static inline int64_t fzk_clamp(int64_t v, int64_t lo, int64_t hi) { return v < lo ? lo : v > hi ? hi : v; }
static inline int32_t fzk_clamp32(int32_t v, int32_t lo, int32_t hi) { return v < lo ? lo : v > hi ? hi : v; }
static inline int64_t fzk_bitlen(int64_t v) {
    uint64_t u = v < 0 ? 0 - (uint64_t)v : (uint64_t)v;
    return u ? 64 - __builtin_clzll(u) : 0;
}
"""

CMP = ["<", "<=", ">", ">=", "==", "!="]
SWAP = {0: 2, 1: 3, 2: 0, 3: 1, 4: 4, 5: 5}  # a op b == b swap(op) a


def lit(v):
    return "INT64_MIN" if v == -(1 << 63) else f"{v}LL"


def wide(d):
    return d in (D_I64, D_RAND)


def kernel_c(name, words, outs, scalars=None):
    """C source of the kernel `name` for program words, or None. outs: per output (kind, slot, arg): kind 0 / 1
    a new tensor / a store (arg: the stored dtype), 2 a reduction (arg: 0 sum, 1 max, 2 min, 4 int128 sum).
    scalars: {input index: its value if a compile-time constant, else None} for the scalar inputs."""
    if FZK_OFF:
        return None
    scalars = scalars or {}
    n_in, n_ins = words[0], words[1]
    codes = words[2:2 + n_in]
    if any(c not in INT and c not in (D_PTRIT, D_RAND) for c in codes):
        return None
    dt = list(codes)  # per slot: dtype code
    known = {}  # slot -> constant value (literal scalars)
    for i, v in scalars.items():
        if isinstance(v, int) and not isinstance(v, bool) and codes[i] in INT:
            known[i] = min(max(v, LO[codes[i]]), HI[codes[i]])  # (scalars are saturated to their dtype)
    args, lines, flags, hoisted = [], [], [], set()
    I32 = (LO[D_I32], HI[D_I32])
    I64 = (LO[D_I64], HI[D_I64])
    R = []  # per slot: the range of its values
    for i in range(n_in):
        R.append((known[i], known[i]) if i in known else (LO[codes[i]], HI[codes[i]]))

    def in32(r):
        return I32[0] <= r[0] and r[1] <= I32[1]

    def ty(s):
        return "int32_t" if in32(R[s]) else "int64_t"

    def rshr_v(v, s):
        return v if s == 0 else 0 if s >= 64 else (v >> s) + ((v >> (s - 1)) & 1)

    for q in range(n_ins):
        op, d, a, b, c, src = words[2 + n_in + 6 * q: 2 + n_in + 6 * q + 6]
        if d not in INT:
            return None
        sl = n_in + q
        ops = [x for x in (a, b, c) if x >= 0]
        ra, rb, rc = R[a], R[b] if b >= 0 else None, R[c] if c >= 0 else None
        # ex: the exact result's range (None: unbounded); the op is computed in int32 when it and the
        # operands fit, else in int64 (wrapping forms: the engine's)
        if op == 0:
            ex = (ra[0] + rb[0], ra[1] + rb[1])
        elif op == 1:
            ex = (ra[0] - rb[1], ra[1] - rb[0])
        elif op == 2:
            p = [x * y for x in ra for y in rb]
            ex = (min(p), max(p))
        elif op in (4, 6):
            ex = (min(ra[0], rb[0]), min(ra[1], rb[1]))
        elif op in (5, 7):
            ex = (max(ra[0], rb[0]), max(ra[1], rb[1]))
        elif op == 16:
            ex = (-ra[1], -ra[0])
        elif op == 18:
            ex = (0 if ra[0] <= 0 <= ra[1] else min(abs(ra[0]), abs(ra[1])), max(abs(ra[0]), abs(ra[1])))
        elif op in (17, 19):
            ex = (-1, 1)
        elif op == 21:
            ex = (0, 64)
        elif op == 41:
            ex = (min(rb[0], rc[0]), max(rb[1], rc[1]))
        elif op == 40:
            lo_, hi_ = max(ra[0], rb[0]), max(ra[1], rb[1])
            ex = (min(lo_, rc[0]), min(hi_, rc[1]))
        elif op == 32:
            if b in known:
                if known[b] < 0:
                    return None
                ex = (rshr_v(ra[0], known[b]), rshr_v(ra[1], known[b]))
            else:
                ex = (min(ra[0], 0), max(ra[1], 0))
        elif op == 33:
            sh = known.get(b)
            if sh is not None and sh < 0:
                return None
            ex = (ra[0] << sh, ra[1] << sh) if sh is not None and sh < 64 else None
        elif op == 48:
            if not (src in INT or src in (D_PTRIT, D_RAND)):
                return None
            ex = ra
        elif 56 <= op <= 61:
            if src not in INT and src not in (D_PTRIT, D_RAND):
                return None
            ex = (0, 1)
        else:
            return None
        if d == D_I64:
            val = ex if ex is not None and I64[0] <= ex[0] and ex[1] <= I64[1] else I64
            clamp = False
        else:
            lo_d, hi_d = LO[d], HI[d]
            clamp = ex is None or ex[0] < lo_d or ex[1] > hi_d
            val = (lo_d, hi_d) if ex is None else (min(max(ex[0], lo_d), hi_d), min(max(ex[1], lo_d), hi_d))
        c32 = ex is not None and in32(ex) and all(in32(R[x]) for x in ops if not (op == 41 and x == a))
        if op == 41:
            c32 = c32 and in32(ra)
        ct = "int32_t" if c32 else "int64_t"

        def v(x):
            return f"(({ct})s{x})"
        A, B, Cc = v(a), v(b) if b >= 0 else "", v(c) if c >= 0 else ""
        if op == 0:
            e = f"({A} + {B})" if c32 else f"(int64_t)((uint64_t){A} + (uint64_t){B})"
        elif op == 1:
            e = f"({A} - {B})" if c32 else f"(int64_t)((uint64_t){A} - (uint64_t){B})"
        elif op == 2:
            if c32:
                e = f"({A} * {B})"
            else:  # int32 x int32 -> int64 is exact (a widening multiply, vectorizable); a scalar may fit at run time
                fit = []
                for x in (a, b):
                    if in32(R[x]):
                        continue
                    if x not in scalars or x in known:
                        fit = None
                        break
                    fit.append(f"s{x} == (int32_t)s{x}")
                gen = f"(int64_t)((uint64_t)((int64_t)s{a}) * (uint64_t)((int64_t)s{b}))"
                if fit is None:
                    e = gen
                else:
                    e = f"((int64_t)(int32_t)s{a} * (int64_t)(int32_t)s{b})"
                    if fit:
                        args.append(f"const int f{sl} = {' && '.join(fit)};")
                        e = f"FZK_SEL({e}, {gen})"  # (two loops: all scalars fit, or not)
                        flags.append(f"f{sl}")
        elif op in (4, 6):
            e = f"({B} < {A} ? {B} : {A})"
        elif op in (5, 7):
            e = f"({B} > {A} ? {B} : {A})"
        elif op == 16:
            e = f"(-{A})" if c32 else f"(int64_t)(0 - (uint64_t){A})"
        elif op == 17:
            e = f"(({A} + 2) % 3 - 1)"
        elif op == 18:
            e = f"({A} < 0 ? -{A} : {A})" if c32 else f"({A} < 0 ? (int64_t)(0 - (uint64_t){A}) : {A})"
        elif op == 19:
            e = f"({ct})(({A} > 0) - ({A} < 0))"
        elif op == 21:
            e = f"fzk_bitlen((int64_t)s{a})"
        elif op == 41:
            e = f"(s{a} ? {B} : {Cc})"
        elif op == 40:
            lines.append(f"{ct} x{sl} = {B} > {A} ? {B} : {A};")
            e = f"({Cc} < x{sl} ? {Cc} : x{sl})"
        elif op == 32:  # rshr (a negative amount fails)
            if b in known:
                sh = known[b]
                e = (A if sh == 0 else f"(({ct})0)" if sh >= (32 if c32 else 64) and in32(ra) else
                     f"fzk_rshr((int64_t)s{a}, {sh})" if not c32 else
                     f"(({A} >> {sh}) + (({A} >> {sh - 1}) & 1))" if sh < 32 else "0")
            else:
                lines.append(f"bad |= s{b} < 0;")
                e = f"fzk_rshr((int64_t)s{a}, s{b} < 0 ? 0 : s{b})"
        elif op == 33:  # shl: int64 wraps, narrow saturates (|a| < 2^31: a << 32 fits)
            sh = known.get(b)
            if sh is None:
                lines.append(f"bad |= s{b} < 0;")
            amt = f"(s{b} < 0 ? 0 : s{b})" if sh is None else str(sh)
            if d == D_I64:
                e = (f"((int64_t)((uint64_t)(int64_t)s{a} << {sh}))" if sh is not None and sh < 64 else "((int64_t)0)"
                     if sh is not None else f"({amt} >= 64 ? 0 : (int64_t)((uint64_t)(int64_t)s{a} << {amt}))")
            else:
                e = f"(int64_t)((uint64_t)(int64_t)s{a} << ({amt} > 32 ? 32 : {amt}))"
        elif op == 48:
            e = A
        else:  # comparisons: 0 / 1
            k = op - 56
            if in32(ra) and in32(rb):
                e = f"(int32_t)((int32_t)s{a} {CMP[k]} (int32_t)s{b})"
            else:
                sa, sb = a, b
                if not in32(R[sa]):
                    sa, sb, k = sb, sa, SWAP[k]
                if in32(R[sa]) and sb < n_in and sb in scalars and sb not in known:
                    # an int32 value against an int64 scalar: decided in int32 (the bounds before the loop)
                    args.append(f"const int32_t c{sl} = (int32_t)fzk_clamp(s{sb}, INT32_MIN, INT32_MAX);"
                                f" const int hi{sl} = s{sb} > INT32_MAX, lo{sl} = s{sb} < INT32_MIN;")
                    x = f"((int32_t)s{sa} {CMP[k]} c{sl})"
                    e = {0: f"({x} | hi{sl})", 1: f"({x} & !lo{sl})", 2: f"({x} | lo{sl})", 3: f"({x} & !hi{sl})",
                         4: f"({x} & !hi{sl} & !lo{sl})", 5: f"({x} | hi{sl} | lo{sl})"}[k]
                    e = f"(int32_t){e}"
                else:
                    e = f"(int32_t)((int64_t)s{a} {CMP[op - 56]} (int64_t)s{b})"
        dt.append(d)
        R.append(val)
        if clamp and c32:
            e = f"fzk_clamp32({e}, {LO[d]}, {HI[d]})"
        elif clamp:
            e = f"fzk_clamp((int64_t){e}, {lit(LO[d])}, {lit(HI[d])})"
        lines.append(f"{ty(sl)} s{sl} = ({ty(sl)}){e};")
    used = {w for q in range(n_ins) for w in words[2 + n_in + 6 * q + 2: 2 + n_in + 6 * q + 5] if w >= 0}
    used |= {sl for _, sl, _ in outs}
    pre, body, post = [], [], []
    for i in range(n_in):
        if i not in used:
            continue
        t = CTYPE[codes[i]]
        if i in known:
            pre.insert(0, f"const int64_t s{i} = {lit(known[i])};")
        elif i in scalars:
            pre.insert(0, f"const int64_t s{i} = (int64_t)(({t} *)in[{i}])[0];")
        elif codes[i] == D_RAND:  # rand32: lowbias32(counter), the counter of element x = base + x * step
            pre.append(f"const uint32_t rb{i} = ((const uint32_t *)in[{i}])[0], rs{i} = ((const uint32_t *)in[{i}])[1];")
            body.append(f"int64_t s{i} = (int64_t)fzk_lowbias32(rb{i} + (uint32_t)x * rs{i});")
        else:
            pre.append(f"const {t} *restrict in{i} = (const {t} *)in[{i}];")
            body.append(f"{ty(i)} s{i} = in{i}[x];")
    body += lines
    for k, (kind, sl, arg) in enumerate(outs):
        if dt[sl] == D_I128:
            return None
        if kind == 2:  # a reduction folded here: exact integer sums / max / min of the slot's values
            if arg == 0:
                pre.append(f"uint64_t r{k} = acc[{k}].i;")
                body.append(f"r{k} += (uint64_t)(int64_t)s{sl};")
                post.append(f"acc[{k}].i = r{k};")
            elif arg == 4:  # into int128: 32-bit halves summed in int64 (at most SEG terms per call: exact)
                pre.append(f"int64_t h{k} = 0; uint64_t l{k} = 0;")
                body.append(f"h{k} += (int64_t)s{sl} >> 32; l{k} += (uint64_t)(int64_t)s{sl} & 0xFFFFFFFFu;")
                post.append(f"acc[{k}].w += (unsigned __int128)((__int128)h{k} << 32) + l{k};")
            elif arg in (1, 2):
                pre.append(f"int64_t r{k} = (int64_t)acc[{k}].i;")
                body.append(f"r{k} = (int64_t)s{sl} {'>' if arg == 1 else '<'} r{k} ? (int64_t)s{sl} : r{k};")
                post.append(f"acc[{k}].i = (uint64_t)r{k};")
            else:
                return None
            continue
        if arg not in CTYPE or arg == D_RAND:
            return None
        val = f"s{sl}" if LO[dt[sl]] >= LO[arg] and HI[dt[sl]] <= HI[arg] else \
            f"fzk_clamp((int64_t)s{sl}, {lit(LO[arg])}, {lit(HI[arg])})"
        pre.append(f"{CTYPE[arg]} *restrict o{k} = ({CTYPE[arg]} *)out[{k}];")
        body.append(f"o{k}[x] = ({CTYPE[arg]}){val};")
    # (an output never overlaps an input other than the same element: fused_run's stores_ok, fz_seg_k)
    def loop(sel):
        sub = [ln.replace("FZK_SEL(", f"FZK_{sel}(") for ln in body]
        return ["#pragma clang loop vectorize(assume_safety)", "for (int64_t x = 0; x < m; x++) {",
                *("    " + s for s in sub), "}"]
    if flags:  # the fast products when every scalar factor fits int32, else the general ones
        loops = [f"if ({' && '.join(flags)}) {{", *("    " + s for s in loop("A")), "} else {",
                 *("    " + s for s in loop("B")), "}"]
    else:
        loops = loop("A")
    nsc = len([1 for i in scalars if i in used])
    return "\n".join([f"int {name}(void *const *in, void *const *out, fzk_acc *acc, int64_t m) {{", "    int bad = 0;",
                      *("    " + a for a in pre[:nsc] + args + pre[nsc:]), *("    " + s for s in loops),
                      *("    " + a for a in post), "    return bad;", "}"])
