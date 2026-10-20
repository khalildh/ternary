"""Weight compiler: a trit matrix W (m x k) -> straight-line code for y = W x with no weight data.

With trit weights every output is a signed sum of a subset of the inputs, and rows share
sub-sums, so the additions can be shared. Four compilers (docs/weight_compiler.md):

    naive     one add / sub per nonzero (row with r nonzeros: r - 1 additions)
    cse       greedy signed-pair CSE: repeatedly make the node a + s*b for the signed pair
              (a, b, s) that occurs in the most rows (a row with a at sign sa and b at sign sb
              holds (a, b, sa*sb), so a pair matches its negation too), until no pair repeats
    rsr       blocked Four-Russians / RSR: columns in blocks of b; per block, one node per
              distinct (sign-normalized) pattern the rows use, each built from a smaller
              pattern with one addition; a row then adds one node per block
    rsr+cse   rsr, then the greedy CSE on the rows' sums of block nodes

A compiled layer is a `Program`: temps t_j = node(ta_j) + ts_j * node(tb_j) (nodes 0..k-1 are
the inputs, k + j the temps) and outputs y_i = sum of signed nodes. `adds` counts every
addition / subtraction (negation is folded into signs). `eval` runs it on integer vectors.
`emit_c` / `emit_tern` write it as C or tern source; `bench` times the C against weight-based
kernels. CLI:

    uv run python -m tern.wcomp stats  W.npy|model.npz|w.t5 [--key PAT] [--methods ...]
    uv run python -m tern.wcomp bench  W.npy ... [--batch 1,16] [--method rsr+cse]
    uv run python -m tern.wcomp emit   W.npy --key NAME --method cse -o layer.c|layer.tern
    uv run python -m tern.wcomp sweep  [--sizes 64,128,...] [--nonzero 0.67,0.5,0.33]
"""

import argparse
import ctypes
import fnmatch
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CSE_SRC = Path(__file__).resolve().parent / "wcomp_cse.c"
METHODS = ("naive", "cse", "rsr", "rsr+cse")


# ------------------------------------------------------------------ programs


@dataclass
class Program:
    k: int
    m: int
    ta: np.ndarray  # int32: temp j = node ta[j] + ts[j] * node tb[j]
    tb: np.ndarray
    ts: np.ndarray  # int8 +-1
    rowptr: np.ndarray  # int64 (m + 1): y[i] = sum signs[p] * node cols[p], p in rowptr[i]..rowptr[i+1]
    cols: np.ndarray  # int32
    signs: np.ndarray  # int8 +-1
    method: str = ""
    info: dict = field(default_factory=dict)

    @property
    def ntemps(self):
        return len(self.ta)

    @property
    def row_adds(self):
        return int(np.maximum(np.diff(self.rowptr) - 1, 0).sum())

    @property
    def adds(self):
        """Additions / subtractions in total (a negation is folded into a sign: free)."""
        return self.ntemps + self.row_adds

    def eval(self, X):
        """y = W x for integer X of shape (k,) or (k, B), exactly (int64)."""
        X = np.asarray(X, dtype=np.int64)
        vec = X.ndim == 1
        X2 = X[:, None] if vec else X
        if X2.shape[0] != self.k:
            raise ValueError(f"expected {self.k} inputs, got {X2.shape[0]}")
        v = np.empty((self.k + self.ntemps, X2.shape[1]), np.int64)
        v[: self.k] = X2
        for j, (a, b, s) in enumerate(zip(self.ta.tolist(), self.tb.tolist(), self.ts.tolist())):
            v[self.k + j] = v[a] + v[b] if s > 0 else v[a] - v[b]
        terms = v[self.cols] * self.signs.astype(np.int64)[:, None]
        Y = np.zeros((self.m, X2.shape[1]), np.int64)
        lens = np.diff(self.rowptr)
        nz = np.nonzero(lens)[0]
        if len(nz):
            Y[nz] = np.add.reduceat(terms, self.rowptr[:-1][nz], axis=0)
        return Y[:, 0] if vec else Y

    def encoded_bits(self):
        """Bits of a compact encoding of the program: per temp two operand ids and a sign, per row
        term one id and a sign, ids of ceil(log2(nodes)) bits (row lengths not counted)."""
        L = max(1, math.ceil(math.log2(max(self.k + self.ntemps, 2))))
        return self.ntemps * (2 * L + 1) + len(self.cols) * (L + 1)

    def depth(self):
        """Longest chain of additions to any output (temps as a DAG, row sums as balanced trees)."""
        d = np.zeros(self.k + self.ntemps, np.int64)
        for j, (a, b) in enumerate(zip(self.ta.tolist(), self.tb.tolist())):
            d[self.k + j] = max(d[a], d[b]) + 1
        out = 0
        for i in range(self.m):
            c = self.cols[self.rowptr[i] : self.rowptr[i + 1]]
            if len(c):
                out = max(out, int(d[c].max()) + math.ceil(math.log2(len(c))) if len(c) > 1 else int(d[c].max()))
        return out


def _rows_csr(rows):
    """[(cols, signs)] -> (rowptr, cols, signs)."""
    lens = [len(c) for c, _ in rows]
    rowptr = np.zeros(len(rows) + 1, np.int64)
    rowptr[1:] = np.cumsum(lens)
    cols = np.concatenate([np.asarray(c, np.int32) for c, _ in rows]) if rows else np.zeros(0, np.int32)
    signs = np.concatenate([np.asarray(s, np.int8) for _, s in rows]) if rows else np.zeros(0, np.int8)
    return rowptr, cols.astype(np.int32), signs.astype(np.int8)


def check_trits(W):
    W = np.asarray(W)
    if W.ndim != 2:
        raise ValueError(f"expected a 2-D trit matrix, got shape {W.shape}")
    if W.size and (W.min() < -1 or W.max() > 1 or not np.array_equal(W, np.round(W))):
        raise ValueError("expected trits (-1 / 0 / +1)")
    return W.astype(np.int8)


def compile_naive(W):
    W = check_trits(W)
    m, k = W.shape
    nz = W != 0
    rowptr = np.zeros(m + 1, np.int64)
    rowptr[1:] = np.cumsum(nz.sum(1))
    r, c = np.nonzero(nz)
    e = np.zeros(0, np.int32)
    return Program(k, m, e, e.copy(), np.zeros(0, np.int8), rowptr, c.astype(np.int32),
                   W[r, c].astype(np.int8), "naive")


# ------------------------------------------------------------------ greedy CSE


def cse_py(rowptr, cols, signs, n0, min_count=2):
    """The greedy signed-pair CSE in plain Python (reference; small inputs). Each step recounts
    every pair and merges the most frequent one (ties: the smallest (a, b, s))."""
    rows = [dict(zip(cols[rowptr[i] : rowptr[i + 1]].tolist(), signs[rowptr[i] : rowptr[i + 1]].tolist()))
            for i in range(len(rowptr) - 1)]
    ta, tb, ts = [], [], []
    nn = n0
    while True:
        cnt = {}
        for r in rows:
            ks = sorted(r)
            for i, a in enumerate(ks):
                for b in ks[i + 1 :]:
                    key = (a, b, r[a] * r[b])
                    cnt[key] = cnt.get(key, 0) + 1
        if not cnt:
            break
        best = max(cnt.values())
        if best < max(min_count, 2):
            break
        a, b, s = min(key for key, c in cnt.items() if c == best)
        t = nn
        nn += 1
        ta.append(a), tb.append(b), ts.append(s)
        for r in rows:
            if a in r and b in r and r[a] * r[b] == s:
                sa = r.pop(a)
                r.pop(b)
                r[t] = sa
    out = [(list(r.keys()), list(r.values())) for r in rows]
    rp, c, sg = _rows_csr(out)
    return np.array(ta, np.int32), np.array(tb, np.int32), np.array(ts, np.int8), rp, c, sg


_LIB = None


def _cc():
    for name in (os.environ.get("CC"), "cc", "clang", "gcc"):
        if name and shutil.which(name):
            return shutil.which(name)
    return None


def _build_dir():
    d = Path(os.environ.get("TERN_WCOMP_BUILD", ROOT / "build" / "wcomp"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def cse_lib():
    """The C greedy (tern/wcomp_cse.c), built once with the system compiler; None without one."""
    global _LIB
    if _LIB is not None:
        return _LIB or None
    cc = _cc()
    if cc is None:
        _LIB = False
        return None
    src = CSE_SRC.read_bytes()
    tag = hashlib.sha1(src + cc.encode()).hexdigest()[:12]
    so = _build_dir() / f"wcomp_cse_{tag}.so"
    if not so.exists():
        tmp = so.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run([cc, "-O2", "-shared", "-fPIC", "-o", str(tmp), str(CSE_SRC)], check=True)
        os.replace(tmp, so)
    lib = ctypes.CDLL(str(so))
    P = ctypes.c_void_p
    lib.wc_cse.restype = ctypes.c_int64
    lib.wc_cse.argtypes = [ctypes.c_int32, ctypes.c_int32, P, P, P, ctypes.c_int64, ctypes.c_int32,
                           P, P, P, P, P, P]
    _LIB = lib
    return lib


def cse_c(rowptr, cols, signs, n0, min_count=2):
    lib = cse_lib()
    if lib is None:
        raise RuntimeError("no C compiler for the CSE core (set CC, or use impl='py')")
    m = len(rowptr) - 1
    nnz = int(rowptr[-1])
    if nnz >= 2**31 or n0 + nnz >= 2**31:
        raise ValueError("matrix too large")
    rp = np.ascontiguousarray(rowptr, np.int32)
    c = np.ascontiguousarray(cols, np.int32)
    s = np.ascontiguousarray(signs, np.int8)
    cap = max(nnz // 2, 1)
    ta, tb = np.zeros(cap, np.int32), np.zeros(cap, np.int32)
    ts = np.zeros(cap, np.int8)
    orow = np.zeros(m + 1, np.int32)
    ocol = np.zeros(max(nnz, 1), np.int32)
    osgn = np.zeros(max(nnz, 1), np.int8)
    d = lambda a: a.ctypes.data  # noqa: E731
    n = lib.wc_cse(m, n0, d(rp), d(c), d(s), cap, min_count, d(ta), d(tb), d(ts), d(orow), d(ocol), d(osgn))
    if n < 0:
        raise MemoryError("wc_cse failed (out of memory or bad input)")
    e = int(orow[m])
    return ta[:n].copy(), tb[:n].copy(), ts[:n].copy(), orow.astype(np.int64), ocol[:e].copy(), osgn[:e].copy()


def _cse(rowptr, cols, signs, n0, impl, min_count=2):
    if impl == "auto":
        impl = "c" if cse_lib() is not None else "py"
    return (cse_c if impl == "c" else cse_py)(rowptr, cols, signs, n0, min_count)


def compile_cse(W, impl="auto", min_count=2):
    p = compile_naive(W)
    t0 = time.perf_counter()
    ta, tb, ts, rp, c, s = _cse(p.rowptr, p.cols, p.signs, p.k, impl, min_count)
    return Program(p.k, p.m, ta, tb, ts, rp, c, s, "cse", {"cse_s": time.perf_counter() - t0})


# ------------------------------------------------------------------ blocked Four-Russians / RSR


def _rsr_block(W, j0, b, nn, temps, memo):
    """Nodes for the patterns of columns j0..j0+b-1. Returns (node, sign) per row (node -1: zero
    pattern). memo: canonical pattern tuple -> (node, sign), pattern value = sign * node."""
    blk = W[:, j0 : j0 + b]
    width = blk.shape[1]

    def build(p):
        if p in memo:
            return memo[p]
        nzi = [i for i, v in enumerate(p) if v]
        if len(nzi) == 1:  # canonical: the single entry is +1
            memo[p] = (j0 + nzi[0], 1)
            return memo[p]
        # prefer a sub-pattern (one entry dropped) that already exists; else drop the last entry
        choice = None
        for i in reversed(nzi):
            q = list(p)
            q[i] = 0
            qc, sq = _canon(q)
            if qc in memo:
                choice = (i, qc, sq)
                break
        if choice is None:
            i = nzi[-1]
            q = list(p)
            q[i] = 0
            qc, sq = _canon(q)
            build(qc)
            choice = (i, qc, sq)
        i, qc, sq = choice
        nq, sgq = memo[qc]
        # p = sq * q' + p_i e_i = sq*sgq*node(q') + p_i x_i = (sq*sgq) * (node(q') + sq*sgq*p_i x_i)
        g = sq * sgq
        temps.append((nq, j0 + i, g * p[i]))
        memo[p] = (nn[0], g)
        nn[0] += 1
        return memo[p]

    pats = {}
    out = []
    for row in blk.tolist():
        if not any(row):
            out.append((-1, 0))
            continue
        pc, sg = _canon(row)
        pats.setdefault(pc, None)
        out.append((pc, sg))
    for pc in sorted(pats, key=lambda p: (sum(map(abs, p)), p)):
        build(pc)
    res = []
    for pc, sg in out:
        if pc == -1:
            res.append((-1, 0))
        else:
            nd, s2 = memo[pc]
            res.append((nd, sg * s2))
    return res


def _canon(p):
    """(pattern with first nonzero +1, sign) so that p = sign * canonical."""
    for v in p:
        if v:
            if v > 0:
                return tuple(p), 1
            return tuple(-x for x in p), -1
    return tuple(p), 0


def rsr_cost(W, b):
    """Additions of compile_rsr(W, b) without building it (fast estimate is exact: it builds)."""
    return compile_rsr(W, b).adds


def compile_rsr(W, b=None):
    """Blocked Four-Russians / RSR. b=None picks the block width with the fewest additions."""
    W = check_trits(W)
    m, k = W.shape
    if b is None:
        best = None
        for bb in range(1, 11):
            if bb > max(k, 1):
                break
            p = compile_rsr(W, bb)
            if best is None or p.adds < best.adds:
                best = p
            elif p.adds > best.adds * 1.15:
                break
        return best
    t0 = time.perf_counter()
    temps, nn = [], [k]
    per_row = [[] for _ in range(m)]
    for j0 in range(0, k, b):
        memo = {}
        for i, (nd, s) in enumerate(_rsr_block(W, j0, b, nn, temps, memo)):
            if nd >= 0:
                per_row[i].append((nd, s))
    rows = [([n for n, _ in r], [s for _, s in r]) for r in per_row]
    rp, c, s = _rows_csr(rows)
    t = np.array(temps, np.int64).reshape(-1, 3)
    return Program(k, m, t[:, 0].astype(np.int32), t[:, 1].astype(np.int32), t[:, 2].astype(np.int8),
                   rp, c, s, "rsr", {"b": b, "rsr_s": time.perf_counter() - t0})


def compile_rsr_cse(W, b=None, impl="auto", min_count=2):
    """RSR tables, then the greedy CSE on the rows (sums of block nodes)."""
    W = check_trits(W)
    if b is None:  # CSE helps more with smaller blocks; try a few
        best = None
        for bb in (2, 3, 4, 5):
            if bb <= W.shape[1]:
                p = compile_rsr_cse(W, bb, impl, min_count)
                if best is None or p.adds < best.adds:
                    best = p
        return best
    r = compile_rsr(W, b)
    t0 = time.perf_counter()
    n0 = r.k + r.ntemps
    ta, tb, ts, rp, c, s = _cse(r.rowptr, r.cols, r.signs, n0, impl, min_count)
    return Program(r.k, r.m, np.concatenate([r.ta, ta]), np.concatenate([r.tb, tb]),
                   np.concatenate([r.ts, ts]), rp, c, s, "rsr+cse",
                   {"b": b, "cse_s": time.perf_counter() - t0})


def compile(W, method="cse", **kw):
    t0 = time.perf_counter()
    p = {"naive": compile_naive, "cse": compile_cse, "rsr": compile_rsr, "rsr+cse": compile_rsr_cse}[method](W, **kw)
    p.info["compile_s"] = time.perf_counter() - t0
    return p


# ------------------------------------------------------------------ bounds


def counting_lower_bound(m, k, density=None):
    """Additions that most m x k trit matrices need (counting argument): a program of A two-input
    additions over at most N = k + A nodes, with m signed outputs among its nodes, is one of at
    most (2 N^2)^A (2 N)^m programs, and distinct matrices need distinct programs. With `density`
    (fraction nonzero), count only matrices of that density: log2 C(mk, nnz) 2^nnz."""
    if density is None:
        bits = m * k * math.log2(3)
    else:
        n = m * k
        z = round(density * n)
        bits = (math.lgamma(n + 1) - math.lgamma(z + 1) - math.lgamma(n - z + 1)) / math.log(2) + z
    lo, hi = 0, m * k
    while lo < hi:
        A = (lo + hi) // 2
        N = k + A
        if A * math.log2(2 * N * N) + m * math.log2(2 * N) >= bits:
            hi = A
        else:
            lo = A + 1
    return lo


# ------------------------------------------------------------------ emitters


def _operand(node, k, xname, cast):
    return f"{cast}{xname}[{node}]" if node < k else f"t[{node - k}]"


def node_strips(p, strip_cols):
    """Strip of every node: an input's column // strip_cols; a temp's, the latest of its operands'."""
    st = np.zeros(p.k + p.ntemps, np.int64)
    st[: p.k] = np.arange(p.k) // strip_cols
    for j, (a, b) in enumerate(zip(p.ta.tolist(), p.tb.tolist())):
        st[p.k + j] = max(st[a], st[b])
    return st


def auto_strip_cols(p, batch, l1_bytes=24576):
    """Columns per strip so that one strip's temps (4 * batch bytes each) fit in about l1_bytes."""
    per_col = max(p.ntemps / max(p.k, 1), 1e-9)
    return max(1, int(l1_bytes / (4 * batch) / per_col))


def emit_c(p, name="layer", batch=1, chunk=2048, strip_cols=None):
    """C source: `void NAME(const int8_t *x, int32_t *y, int32_t *t)` (batch 1; t: NAME_TEMPS
    scratch ints), or for batch B a GCC/Clang vector type of B int32 lanes,
    `void NAME(const NAME_v *x, NAME_v *y, NAME_v *t)` with x widened to int32 lanes.
    strip_cols: emit in column strips (temps of a strip, then every row's terms of that strip
    added into y[i]) so a strip's temps stay in cache; "auto" sizes strips for the L1 cache.
    The additions are the same in every order."""
    k = p.k
    out = [f"// generated by tern/wcomp.py: y = W x for a {p.m} x {p.k} trit matrix, method {p.method}, "
           f"{p.adds} additions, no weight data", "#include <stdint.h>",
           f"#define {name.upper()}_TEMPS {max(p.ntemps, 1)}", f"#define {name.upper()}_IN {p.k}",
           f"#define {name.upper()}_OUT {p.m}"]
    if batch == 1:
        T, X, cast = "int32_t", "const int8_t", "(int32_t)"
    else:
        out.append(f"typedef int32_t {name}_v __attribute__((vector_size({4 * batch})));")
        T, X, cast = f"{name}_v", f"const {name}_v", ""
    zero = "0" if batch == 1 else "(" + T + "){0}"
    if strip_cols == "auto":
        strip_cols = auto_strip_cols(p, batch)
    if not strip_cols or strip_cols >= k:
        strip_cols = max(k, 1)
    st = node_strips(p, strip_cols)
    nstrips = int(st.max()) + 1 if len(st) else 1
    temp_order = sorted(range(p.ntemps), key=lambda j: (st[k + j], j))  # topological: operands' strips <= own
    stmts = []
    started = np.zeros(p.m, bool)
    ti = 0
    rows_by_strip = [[] for _ in range(nstrips)]
    for i in range(p.m):
        lo, hi = int(p.rowptr[i]), int(p.rowptr[i + 1])
        per = {}
        for q in range(lo, hi):
            per.setdefault(int(st[int(p.cols[q])]), []).append(q)
        for sidx, qs in per.items():
            rows_by_strip[sidx].append((i, qs))
    for sidx in range(nstrips):
        while ti < len(temp_order) and st[k + temp_order[ti]] == sidx:
            j = temp_order[ti]
            a, b, s_ = int(p.ta[j]), int(p.tb[j]), int(p.ts[j])
            stmts.append(f"t[{j}] = {_operand(a, k, 'x', cast)} {'+' if s_ > 0 else '-'} {_operand(b, k, 'x', cast)};")
            ti += 1
        for i, qs in rows_by_strip[sidx]:
            terms = [("-" if p.signs[q] < 0 else "+", _operand(int(p.cols[q]), k, "x", cast)) for q in qs]
            if started[i]:
                expr = f"y[{i}]"
            else:
                expr = ("-" if terms[0][0] == "-" else "") + terms[0][1]
                terms = terms[1:]
                started[i] = True
            for sg, o in terms:
                expr += f" {sg} {o}"
            stmts.append(f"y[{i}] = {expr};")
    for i in np.nonzero(~started)[0]:
        stmts.append(f"y[{i}] = {zero};")
    nchunks = 0
    body = []
    i = 0
    while i < len(stmts):
        size, j = 0, i
        while j < len(stmts) and (size < chunk or j == i):
            size += stmts[j].count(" + ") + stmts[j].count(" - ") + 1
            j += 1
        body.append(f"static void {name}_{nchunks}({X} *restrict x, {T} *restrict y, {T} *restrict t) {{")
        body.extend("    " + s for s in stmts[i:j])
        body.append("}")
        nchunks += 1
        i = j
    out.extend(body)
    out.append(f"void {name}({X} *restrict x, {T} *restrict y, {T} *restrict t) {{")
    out.extend(f"    {name}_{c}(x, y, t);" for c in range(nchunks))
    out.append("}")
    return "\n".join(out) + "\n"


def emit_tern(p, name="layer", W=None, x=None):
    """tern source: `fn NAME(x)` over a list / ints of k ints, returning ints of m. With W and x,
    also a self-check that prints the result and `W @ x` (tensor reference) and whether they agree."""
    k = p.k

    def opd(n):
        return f"x[{n}]" if n < k else f"t{n - k}"

    lines = [f"# generated by tern/wcomp.py: y = W x for a {p.m} x {p.k} trit matrix, method {p.method},",
             f"# {p.adds} additions, no weight data", f"fn {name}(x) {{"]
    for j, (a, b, s) in enumerate(zip(p.ta.tolist(), p.tb.tolist(), p.ts.tolist())):
        lines.append(f"    let t{j} = {opd(a)} {'+' if s > 0 else '-'} {opd(b)}")
    lines.append(f"    let y = ints_zeros({p.m})")
    for i in range(p.m):
        lo, hi = int(p.rowptr[i]), int(p.rowptr[i + 1])
        if lo == hi:
            continue
        parts = []
        for q in range(lo, hi):
            o = opd(int(p.cols[q]))
            if q == lo:
                parts.append(("-" if p.signs[q] < 0 else "") + o)
            else:
                parts.append(("- " if p.signs[q] < 0 else "+ ") + o)
        # break long sums after an operator (a line ending in an operator continues)
        text, cur = [], parts[0]
        for t in parts[1:]:
            op, o = t.split(" ", 1)
            if len(cur) > 90:
                text.append(cur + " " + op)
                cur = "        " + o
            else:
                cur += " " + t
        text.append(cur)
        lines.append(f"    y[{i}] = " + "\n".join(text))
    lines.append("    return y")
    lines.append("}")
    if W is not None and x is not None:
        W = np.asarray(W)
        rows = ", ".join("[" + ", ".join(str(int(v)) for v in r) + "]" for r in W)
        lines.append(f"let w = tensor([{rows}], \"trit\")")
        lines.append("let xs = [" + ", ".join(str(int(v)) for v in x) + "]")
        lines.append(f"let y = {name}(xs)")
        lines.append("let ref = w @ tensor(xs, \"int8\")")
        lines.append("let ok = [true]")
        lines.append(f"for i in 0..{p.m} {{")
        lines.append("    if y[i] != ref[i] { ok[0] = false }")
        lines.append("}")
        lines.append("print(y)")
        lines.append("print(ok[0])")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ loading weights


def load_matrices(path, key=None):
    """{name: int8 trit matrix} from .npy, .npz (2-D trit arrays; a model's `*.codes`), or .t5.
    key: a glob over the names (e.g. 'layers.0.*')."""
    path = str(path)
    out = {}
    if path.endswith(".npy"):
        out[Path(path).stem] = np.load(path)
    elif path.endswith(".npz"):
        with np.load(path) as z:
            for n in z.files:
                a = z[n]
                if a.ndim == 2 and a.size and a.dtype.kind in "iu" and a.min() >= -1 and a.max() <= 1:
                    out[n] = a
    else:
        from . import storage

        for n, (codes, _) in storage.load(path).items():
            if codes.ndim == 2:
                out[n or Path(path).stem] = codes
    if key:
        out = {n: a for n, a in out.items() if fnmatch.fnmatch(n, key)}
    if not out:
        raise SystemExit(f"{path}: no 2-D trit matrices" + (f" matching {key!r}" if key else ""))
    return {n: check_trits(a) for n, a in out.items()}


# ------------------------------------------------------------------ synthetic matrices


def random_trits(m, k, nonzero=2 / 3, seed=0):
    rng = np.random.default_rng(seed)
    nz = rng.random((m, k)) < nonzero
    return (nz * rng.choice(np.array([-1, 1], np.int8), (m, k))).astype(np.int8)


def structured(kind, m, k, nonzero=2 / 3, seed=0):
    """Test layers with shared structure: 'lowrank' (rows are signed sums of r = 8 random trit
    prototypes, re-ternarized), 'repeat' (m/8 distinct rows, each used 8 times with a random
    sign), 'blockrep' (rows built from a small dictionary of 16-column chunks)."""
    rng = np.random.default_rng(seed)
    if kind == "lowrank":
        r = 8
        U = rng.choice([-1, 0, 1], (m, r))
        V = rng.choice([-1, 0, 1], (r, k))
        S = U @ V
        th = np.quantile(np.abs(S), 1 - nonzero) if nonzero < 1 else 0
        W = np.sign(S) * (np.abs(S) > th)
        return W.astype(np.int8)
    if kind == "repeat":
        base = random_trits(max(m // 8, 1), k, nonzero, seed)
        idx = rng.integers(0, len(base), m)
        return (base[idx] * rng.choice([-1, 1], (m, 1))).astype(np.int8)
    if kind == "blockrep":
        c = 16
        dic = random_trits(32, c, nonzero, seed)
        W = np.zeros((m, k), np.int8)
        for j0 in range(0, k, c):
            pick = rng.integers(0, len(dic), m)
            w = min(c, k - j0)
            W[:, j0 : j0 + w] = dic[pick, :w] * rng.choice([-1, 1], (m, 1))
        return W
    raise ValueError(kind)


# ------------------------------------------------------------------ verification


def verify(p, W, nvec=8, seed=0):
    """p computes W x exactly on random int8 vectors (and the extremes)."""
    W = np.asarray(W, np.int64)
    rng = np.random.default_rng(seed)
    X = rng.integers(-128, 128, (p.k, nvec))
    X[:, 0] = 127
    if nvec > 1:
        X[:, 1] = -128
    return bool(np.array_equal(p.eval(X), W @ X))


def verify_exhaustive(p, W):
    """Every input in {-1, 0, 1}^k (k <= 10): a program computing W on all of them is W."""
    k = p.k
    grid = np.array(np.meshgrid(*[[-1, 0, 1]] * k, indexing="ij")).reshape(k, -1)
    return bool(np.array_equal(p.eval(grid), np.asarray(W, np.int64) @ grid))


# ------------------------------------------------------------------ C benchmark

BENCH_C = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "layer.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static volatile int32_t sink;
// 64-byte aligned: aligned_alloc wants a size that is a multiple of the alignment (macOS returns NULL otherwise)
static void *alloc64(size_t n) { return aligned_alloc(64, (n + 63) / 64 * 64); }

// dense: int8 weights, int8 x, int32 accumulate (the compiler vectorizes the inner loop)
__attribute__((noinline)) static void dense1(const int8_t *restrict W, const int8_t *restrict x, int32_t *restrict y) {
    for (int i = 0; i < M; i++) {
        const int8_t *w = W + (size_t)i * K;
        int32_t acc = 0;
        for (int j = 0; j < K; j++) acc += (int32_t)w[j] * x[j];
        y[i] = acc;
    }
}

// lut: the repo's NEON kernel's method, scalar: 3 trits per index byte (27 patterns); per x,
// a 27-entry table per group of 3 inputs; a row adds one table entry per group
#define G ((K + 2) / 3)
#define KP ((K + 63) / 64 * 64)

#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
#include <immintrin.h>
#define HAVE_VNNI 1
// dense int8 GEMV with AVX-512 VNNI (vpdpbusd: 64 int8 MACs per instruction), the usual layout:
// one 64-byte vector holds 4 consecutive columns of 16 rows, so each lane accumulates one row
// (no horizontal sums); u8 (x + 128) times s8 w, minus 128 * the row sum of W (precomputed)
#define K4 ((K + 3) / 4)
#define MB ((M + 15) / 16)
static int32_t *wsum;
static int8_t *Wp;  // MB x K4 x 64
static void pack_vnni(const int8_t *W) {
    Wp = alloc64((size_t)MB * K4 * 64);
    memset(Wp, 0, (size_t)MB * K4 * 64);
    wsum = calloc((size_t)MB * 16, sizeof *wsum);
    for (int i = 0; i < M; i++)
        for (int j = 0; j < K; j++) {
            Wp[((size_t)(i / 16) * K4 + j / 4) * 64 + (i % 16) * 4 + j % 4] = W[(size_t)i * K + j];
            wsum[i] += W[(size_t)i * K + j];
        }
}
__attribute__((noinline)) static void vnni1(const int8_t *restrict x, int32_t *restrict y, uint8_t *restrict xu) {
    for (int j = 0; j < K; j++) xu[j] = (uint8_t)(x[j] + 128);
    const int32_t *x4 = (const int32_t *)xu;
    for (int rb = 0; rb < MB; rb++) {
        const int8_t *w = Wp + (size_t)rb * K4 * 64;
        __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0;  // 4 chains: dpbusd latency
        int j = 0;
        for (; j + 4 <= K4; j += 4) {
            a0 = _mm512_dpbusd_epi32(a0, _mm512_set1_epi32(x4[j]), _mm512_load_si512(w + 64 * j));
            a1 = _mm512_dpbusd_epi32(a1, _mm512_set1_epi32(x4[j + 1]), _mm512_load_si512(w + 64 * j + 64));
            a2 = _mm512_dpbusd_epi32(a2, _mm512_set1_epi32(x4[j + 2]), _mm512_load_si512(w + 64 * j + 128));
            a3 = _mm512_dpbusd_epi32(a3, _mm512_set1_epi32(x4[j + 3]), _mm512_load_si512(w + 64 * j + 192));
        }
        for (; j < K4; j++) a0 = _mm512_dpbusd_epi32(a0, _mm512_set1_epi32(x4[j]), _mm512_load_si512(w + 64 * j));
        __m512i acc = _mm512_add_epi32(_mm512_add_epi32(a0, a1), _mm512_add_epi32(a2, a3));
        acc = _mm512_sub_epi32(acc, _mm512_slli_epi32(_mm512_loadu_si512(wsum + 16 * rb), 7));
        if (rb * 16 + 16 <= M) _mm512_storeu_si512(y + 16 * rb, acc);
        else _mm512_mask_storeu_epi32(y + 16 * rb, (__mmask16)((1u << (M - 16 * rb)) - 1), acc);
    }
}
#if BATCH > 1
// batched: each weight vector is loaded once for all BATCH inputs
__attribute__((noinline)) static void vnniB(const int8_t (*restrict X)[BATCH], uint8_t *restrict xu, int32_t *restrict Y) {
    for (int j = 0; j < K; j++)
        for (int b = 0; b < BATCH; b++) xu[(size_t)b * K4 * 4 + j] = (uint8_t)(X[j][b] + 128);
    for (int rb = 0; rb < MB; rb++) {
        const int8_t *w = Wp + (size_t)rb * K4 * 64;
        __m512i acc[BATCH];
        for (int b = 0; b < BATCH; b++) acc[b] = _mm512_setzero_si512();
        for (int j = 0; j < K4; j++) {
            __m512i wv = _mm512_load_si512(w + 64 * j);
            for (int b = 0; b < BATCH; b++)
                acc[b] = _mm512_dpbusd_epi32(acc[b], _mm512_set1_epi32(((const int32_t *)(xu + (size_t)b * K4 * 4))[j]), wv);
        }
        __m512i off = _mm512_slli_epi32(_mm512_loadu_si512(wsum + 16 * rb), 7);
        int32_t tmp[16];
        for (int b = 0; b < BATCH; b++) {
            _mm512_storeu_si512(tmp, _mm512_sub_epi32(acc[b], off));
            for (int r = 0; r < 16 && rb * 16 + r < M; r++) Y[(size_t)(rb * 16 + r) * BATCH + b] = tmp[r];
        }
    }
}
#endif
#endif
__attribute__((noinline)) static void lut1(const uint8_t *restrict idx, const int8_t *restrict x, int32_t *restrict y, int16_t *restrict lut) {
    for (int g = 0; g < G; g++) {
        int16_t x0 = 3 * g < K ? x[3 * g] : 0, x1 = 3 * g + 1 < K ? x[3 * g + 1] : 0, x2 = 3 * g + 2 < K ? x[3 * g + 2] : 0;
        int16_t *L = lut + 32 * g;
        for (int e = 0; e < 27; e++) L[e] = (e % 3 - 1) * x0 + (e / 3 % 3 - 1) * x1 + (e / 9 - 1) * x2;
    }
    for (int i = 0; i < M; i++) {
        const uint8_t *r = idx + (size_t)i * G;
        int32_t acc = 0;
        for (int g = 0; g < G; g++) acc += lut[32 * g + r[g]];
        y[i] = acc;
    }
}

#if BATCH > 1
typedef int32_t vB __attribute__((vector_size(4 * BATCH)));
// batched: X[j] holds BATCH lanes
__attribute__((noinline)) static void denseB(const int8_t *restrict W, const int8_t (*restrict X)[BATCH], vB *restrict xv, vB *restrict Y) {
    for (int j = 0; j < K; j++)
        for (int b = 0; b < BATCH; b++) xv[j][b] = X[j][b];
    for (int i = 0; i < M; i++) {
        const int8_t *w = W + (size_t)i * K;
        vB acc = {0};
        for (int j = 0; j < K; j++) acc += (int32_t)w[j] * xv[j];
        Y[i] = acc;
    }
}
__attribute__((noinline)) static void lutB(const uint8_t *restrict idx, const int8_t (*restrict X)[BATCH], vB *restrict Y, vB *restrict lut) {
    for (int g = 0; g < G; g++) {
        vB x0 = {0}, x1 = {0}, x2 = {0};
        for (int b = 0; b < BATCH; b++) {
            x0[b] = 3 * g < K ? X[3 * g][b] : 0;
            x1[b] = 3 * g + 1 < K ? X[3 * g + 1][b] : 0;
            x2[b] = 3 * g + 2 < K ? X[3 * g + 2][b] : 0;
        }
        vB *L = lut + 32 * g;
        for (int e = 0; e < 27; e++) L[e] = (e % 3 - 1) * x0 + (e / 3 % 3 - 1) * x1 + (e / 9 - 1) * x2;
    }
    for (int i = 0; i < M; i++) {
        const uint8_t *r = idx + (size_t)i * G;
        vB acc = {0};
        for (int g = 0; g < G; g++) acc += lut[32 * g + r[g]];
        Y[i] = acc;
    }
}
__attribute__((noinline)) static void compiledB(const int8_t (*restrict X)[BATCH], vB *restrict xv, vB *restrict Y, vB *restrict t) {
    for (int j = 0; j < K; j++)
        for (int b = 0; b < BATCH; b++) xv[j][b] = X[j][b];
    layer(xv, Y, t);
}
#endif

#define TIME(label, call) do { \
    double best = 1e30; \
    for (int trial = 0; trial < 5; trial++) { \
        long reps = 0; double t0 = now(), t1; \
        do { for (int r_ = 0; r_ < 16; r_++) { call; } reps += 16; t1 = now(); } while (t1 - t0 < budget); \
        double ns = (t1 - t0) / reps * 1e9; if (ns < best) best = ns; \
    } \
    printf("%s\"%s\": %.1f", first ? "" : ", ", label, best / BATCH); first = 0; \
} while (0)

int main(int argc, char **argv) {
    double budget = argc > 2 ? atof(argv[2]) : 0.05;
    int8_t *W = malloc((size_t)M * K);
    FILE *f = fopen(argv[1], "rb");
    if (!f || fread(W, 1, (size_t)M * K, f) != (size_t)M * K) { fprintf(stderr, "bad weights\n"); return 1; }
    fclose(f);
    uint8_t *idx = calloc((size_t)M * G, 1);
    for (int i = 0; i < M; i++)
        for (int g = 0; g < G; g++) {
            int e = 0, p = 1;
            for (int q = 0; q < 3; q++, p *= 3) e += (3 * g + q < K ? W[(size_t)i * K + 3 * g + q] + 1 : 1) * p;
            idx[(size_t)i * G + g] = (uint8_t)e;
        }
#ifdef HAVE_VNNI
    pack_vnni(W);
    uint8_t *xu = alloc64((size_t)K4 * 4 * BATCH + 64);
    memset(xu, 128, (size_t)K4 * 4 * BATCH + 64);
#endif
    srand(1);
    int first = 1, bad = 0;
    printf("{");
#if BATCH == 1
    int8_t *x = malloc(K);
    for (int j = 0; j < K; j++) x[j] = (int8_t)(rand() % 255 - 127);
    int32_t *y0 = malloc(4 * M), *y1 = malloc(4 * M), *y2 = malloc(4 * M), *t = malloc(4 * (size_t)LAYER_TEMPS);
    int16_t *lut = malloc(2 * 32 * (size_t)G);
    dense1(W, x, y0); lut1(idx, x, y1, lut); layer(x, y2, t);
    for (int i = 0; i < M; i++) bad |= (y0[i] != y1[i]) | (y0[i] != y2[i]);
    TIME("dense_int8", (dense1(W, x, y0), sink = y0[0]));
#ifdef HAVE_VNNI
    { int32_t *y3 = malloc(4 * (size_t)MB * 16); vnni1(x, y3, xu); for (int i = 0; i < M; i++) bad |= y3[i] != y0[i];
      TIME("dense_vnni", (vnni1(x, y3, xu), sink = y3[0])); }
#endif
    TIME("lut3", (lut1(idx, x, y1, lut), sink = y1[0]));
    TIME("compiled", (layer(x, y2, t), sink = y2[0]));
#else
    int8_t (*X)[BATCH] = malloc((size_t)K * BATCH);
    for (int j = 0; j < K; j++) for (int b = 0; b < BATCH; b++) X[j][b] = (int8_t)(rand() % 255 - 127);
    vB *Y0 = alloc64(sizeof(vB) * M), *Y1 = alloc64(sizeof(vB) * M), *Y2 = alloc64(sizeof(vB) * M);
    vB *xv = alloc64(sizeof(vB) * K), *t = alloc64(sizeof(vB) * LAYER_TEMPS), *lut = alloc64(sizeof(vB) * 32 * G);
    denseB(W, X, xv, Y0); lutB(idx, X, Y1, lut); compiledB(X, xv, Y2, t);
    for (int i = 0; i < M; i++) for (int b = 0; b < BATCH; b++) bad |= (Y0[i][b] != Y1[i][b]) | (Y0[i][b] != Y2[i][b]);
    TIME("dense_int8", (denseB(W, X, xv, Y0), sink = Y0[0][0]));
#ifdef HAVE_VNNI
    { int32_t *Y3 = malloc(4 * (size_t)M * BATCH); vnniB(X, xu, Y3);
      for (int i = 0; i < M; i++) for (int b = 0; b < BATCH; b++) bad |= Y3[(size_t)i * BATCH + b] != Y0[i][b];
      TIME("dense_vnni", (vnniB(X, xu, Y3), sink = Y3[0])); }
#endif
    TIME("lut3", (lutB(idx, X, Y1, lut), sink = Y1[0][0]));
    TIME("compiled", (compiledB(X, xv, Y2, t), sink = Y2[0][0]));
#endif
    printf(", \"agree\": %s}\n", bad ? "false" : "true");
    return bad;
}
"""


def text_size(obj):
    """Bytes of code (.text) in an object file, from `size` (Berkeley format: text data bss)."""
    sz = shutil.which("size")
    if not sz:
        return None
    out = subprocess.run([sz, str(obj)], capture_output=True, text=True)
    if out.returncode != 0:
        return None
    lines = out.stdout.strip().splitlines()
    try:
        return int(lines[-1].split()[0])
    except (IndexError, ValueError):
        return None


def bench(p, W, batch=1, cflags=("-O3", "-march=native"), budget=0.05, workdir=None, timeout=1800, strip_cols=None):
    """Compile the program as C next to dense-int8 and 3-trit-LUT kernels that read W, check they
    all agree, and time them. Returns {ns per vector for each, code bytes, compile seconds}."""
    cc = _cc()
    if cc is None:
        raise RuntimeError("no C compiler")
    W = check_trits(W)
    own = workdir is None
    d = Path(tempfile.mkdtemp(prefix="wcomp_", dir=_build_dir())) if own else Path(workdir)
    try:
        src = emit_c(p, "layer", batch, strip_cols=strip_cols)
        (d / "layer.c").write_text(src)
        T = "int32_t" if batch == 1 else "layer_v"
        X = "const int8_t" if batch == 1 else "const layer_v"
        hdr = [ln for ln in src.split("\n") if ln.startswith(("#include", "#define", "typedef"))]
        (d / "layer.h").write_text("\n".join(hdr) + f"\n#define M {p.m}\n#define K {p.k}\n#define BATCH {batch}\n"
                                   f"void layer({X} *restrict x, {T} *restrict y, {T} *restrict t);\n")
        (d / "bench.c").write_text(BENCH_C)
        W.tofile(d / "w.bin")
        t0 = time.perf_counter()
        subprocess.run([cc, *cflags, "-c", "-o", str(d / "layer.o"), str(d / "layer.c")], check=True,
                       timeout=timeout)
        compile_s = time.perf_counter() - t0
        subprocess.run([cc, *cflags, "-o", str(d / "bench"), str(d / "bench.c"), str(d / "layer.o")],
                       check=True, timeout=timeout)
        out = subprocess.run([str(d / "bench"), str(d / "w.bin"), str(budget)], capture_output=True, text=True,
                             timeout=timeout)
        if out.returncode not in (0, 1):
            raise RuntimeError(f"bench exited with {out.returncode}: {out.stderr}")
        r = json.loads(out.stdout)
        r["code_bytes"] = text_size(d / "layer.o")
        r["cc_s"] = compile_s
        r["source_bytes"] = len(src)
        return r
    finally:
        if own:
            shutil.rmtree(d, ignore_errors=True)


def numpy_ref_ns(W, reps=None):
    """ns per call of the tern interpreter's `trit @ int8` (tern/tensor.py: int64 numpy matmul)."""
    W = check_trits(W)
    x = np.random.default_rng(0).integers(-127, 128, W.shape[1]).astype(np.int8)
    reps = reps or max(3, int(2e7 // max(W.size, 1)))
    best = 1e30
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(reps):
            np.matmul(W.astype(np.int64), x.astype(np.int64))
        best = min(best, (time.perf_counter() - t0) / reps * 1e9)
    return best


# ------------------------------------------------------------------ reports


def packed_bytes(m, k):
    """Bytes of the weights packed at 1.6 bits / trit (.t5: 5 per byte) and 2 bits / trit."""
    return {"t5": math.ceil(m * k / 5), "2bit": math.ceil(m * k / 4)}


def stats(p, W):
    m, k = p.m, p.k
    nnz = int(np.count_nonzero(W))
    return {"method": p.method, "m": m, "k": k, "nnz": nnz, "adds": p.adds, "temps": p.ntemps,
            "adds_per_weight": p.adds / (m * k), "adds_per_nnz": p.adds / max(nnz, 1),
            "compile_s": round(p.info.get("compile_s", 0.0), 3), **({"b": p.info["b"]} if "b" in p.info else {})}


def _fmt_table(rows, cols):
    w = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    out = [" | ".join(c.ljust(w[c]) for c in cols), "-+-".join("-" * w[c] for c in cols)]
    for r in rows:
        out.append(" | ".join(str(r.get(c, "")).ljust(w[c]) for c in cols))
    return "\n".join(out)


def _round(r):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tern.wcomp", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("stats", "bench", "emit"):
        s = sub.add_parser(name)
        s.add_argument("path", help=".npy trit matrix, .npz (a model checkpoint: its 2-D trit arrays), .t5")
        s.add_argument("--key", help="glob over tensor names, e.g. 'layers.0.*'")
        s.add_argument("--json", action="store_true")
        s.add_argument("--transpose", action="store_true", help="use W^T (if the file stores in x out)")
        if name == "stats":
            s.add_argument("--methods", default="naive,cse,rsr,rsr+cse")
            s.add_argument("--no-verify", action="store_true")
        if name == "bench":
            s.add_argument("--method", default="rsr+cse")
            s.add_argument("--batch", default="1,16")
            s.add_argument("--cflags", default="-O3 -march=native")
            s.add_argument("--strip", default="auto", help="column strips: auto (L1-sized), none, or a width")
        if name == "emit":
            s.add_argument("--method", default="cse")
            s.add_argument("--batch", type=int, default=1)
            s.add_argument("-o", "--out", required=True, help="output .c or .tern")
    s = sub.add_parser("sweep", help="synthetic random / structured matrices (docs/weight_compiler.md)")
    s.add_argument("--sizes", default="64,128,256,512,1024")
    s.add_argument("--nonzero", default="0.67,0.5,0.33")
    s.add_argument("--methods", default="naive,cse,rsr,rsr+cse")
    s.add_argument("--structured", action="store_true")
    s.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "sweep":
        rows = []
        kinds = [("random", nz) for nz in map(float, a.nonzero.split(","))]
        if a.structured:
            kinds = [(kd, 2 / 3) for kd in ("lowrank", "repeat", "blockrep")]
        for n in map(int, a.sizes.split(",")):
            for kind, nz in kinds:
                W = random_trits(n, n, nz) if kind == "random" else structured(kind, n, n, nz)
                for meth in a.methods.split(","):
                    p = compile(W, meth)
                    r = stats(p, W)
                    r.update(kind=kind, nonzero=round(float(np.count_nonzero(W)) / W.size, 3),
                             ok=verify(p, W, 4))
                    r["lower_bound_per_weight"] = counting_lower_bound(n, n, r["nonzero"]) / (n * n) \
                        if kind == "random" else ""
                    rows.append(_round(r))
                    print(json.dumps(rows[-1]) if a.json else
                          f"{kind:9s} {n:5d} nz={r['nonzero']:.2f} {meth:8s} adds/w={r['adds_per_weight']:.4f} "
                          f"t={r['compile_s']}s ok={r['ok']}", flush=True)
        return

    mats = load_matrices(a.path, a.key)
    if a.transpose:
        mats = {n: w.T.copy() for n, w in mats.items()}
    if a.cmd == "stats":
        rows = []
        for n, W in mats.items():
            for meth in a.methods.split(","):
                p = compile(W, meth)
                r = {"name": n, **stats(p, W)}
                if not a.no_verify:
                    r["ok"] = verify(p, W, 4)
                r["prog_bits_per_weight"] = round(p.encoded_bits() / W.size, 2)  # vs 1.6 for .t5 weights
                rows.append(_round(r))
                if a.json:
                    print(json.dumps(rows[-1]), flush=True)
        if not a.json:
            print(_fmt_table(rows, ["name", "method", "m", "k", "nnz", "adds", "adds_per_weight", "adds_per_nnz",
                                    "compile_s", "ok", "prog_bits_per_weight"]))
    elif a.cmd == "bench":
        for n, W in mats.items():
            p = compile(W, a.method)
            for bt in map(int, a.batch.split(",")):
                strip = None if a.strip == "none" else a.strip if a.strip == "auto" else int(a.strip)
                r = bench(p, W, bt, tuple(a.cflags.split()), strip_cols=strip)
                r.update(name=n, method=p.method, batch=bt, adds=p.adds, **packed_bytes(*W.shape))
                print(json.dumps(_round(r)), flush=True)
            print(json.dumps({"name": n, "numpy_trit_at_int8_ns": round(numpy_ref_ns(W), 1)}), flush=True)
    elif a.cmd == "emit":
        if len(mats) != 1:
            raise SystemExit(f"emit takes one matrix; pick one with --key (have: {', '.join(mats)})")
        (n, W), = mats.items()
        p = compile(W, a.method)
        base = "w_" + re.sub(r"\W", "_", n)
        src = emit_tern(p, base) if a.out.endswith(".tern") else emit_c(p, base, a.batch)
        Path(a.out).write_text(src)
        print(f"{a.out}: {n} {W.shape[0]}x{W.shape[1]}, {p.method}, {p.adds} additions "
              f"({p.adds / W.size:.3f} per weight; naive {compile_naive(W).adds})")


if __name__ == "__main__":
    sys.exit(main())
