"""ic_reduce_native for the interpreter: the algorithm of tern/rt_ic.c in Python, so interpreted and compiled runs of
tern/std/ic.tern reduce_native agree on every count and on peak (docs/ic.md, "Speed"). The arguments and the control
words are those of rt_ic.c; the tensors are written in place."""

from __future__ import annotations

from .ic_ref import tern_div, wrap
from .runtime import TernError
from .tensor import Tensor

FREE, ROOT, ERA, NUM, CON, DUP2, DUP3, OP2, OP1, REF, SWI = range(11)
ARITY = [0, 1, 0, 0, 2, 2, 3, 2, 1, 0, 3]


def _apply(op, a, b):
    if op == 0:
        return wrap(a + b)
    if op == 1:
        return wrap(a - b)
    if op == 2:
        return wrap(a * b)
    if op in (3, 4, 5, 6, 7, 8):
        return int((a == b, a < b, a > b, a != b, a <= b, a >= b)[op - 3])
    q = tern_div(a, b)
    return wrap(q) if op == 9 else wrap(a - b * q)


def _keeps_ref(k):
    return k in (ERA, NUM, REF, DUP2, DUP3)


def ic_reduce_native(N, P, S, TN, TP, TI, ST):
    for t in (N, P, S, TN, TP, TI, ST):
        if not (isinstance(t, Tensor) and t.dtype == "int64" and t.rank == 1):
            raise TernError("ic_reduce_native: every argument is a tensor[int64, 1]")
    k3, p, s, st = N.a.tolist(), P.a.tolist(), S.a.tolist(), ST.a.tolist()
    tn, tp, ti = TN.a.tolist(), TP.a.tolist(), TI.a.tolist()
    cap, scap = len(k3) // 3, len(s)
    if len(st) < 16 or len(p) < 4 * cap:
        raise TernError("ic_reduce_native: control or ports too short")
    dead = []

    def alloc(kind, v, w):
        n = st[9]
        if n >= 0:
            st[9] = k3[3 * n + 1]
        else:
            n = st[8]
            st[8] += 1
        k3[3 * n], k3[3 * n + 1], k3[3 * n + 2] = kind, v, w
        st[6] += 1
        return n

    def kill(n):
        k3[3 * n] = FREE
        dead.append(n)
        st[6] -= 1

    def link(x, y):
        p[x] = y
        p[y] = x
        if x & 3 == 0 and y & 3 == 0 and x != y:
            a, b = x >> 2, y >> 2
            if k3[3 * a] > ROOT and k3[3 * b] > ROOT:
                n = st[10]
                s[n], s[n + 1] = min(a, b), max(a, b)
                st[10] = n + 2

    def rewire(keys, vals):
        for i, d in enumerate(keys):
            t = p[d]
            j = keys.index(t) if t in keys else -1
            if j >= 0:
                if d < t:
                    link(vals[i], vals[j])
            else:
                link(vals[i], t)

    def need_of(a, b):
        ka, kb = k3[3 * a], k3[3 * b]
        if ka == kb and ka in (CON, DUP2, DUP3) and k3[3 * a + 1] == k3[3 * b + 1]:
            return 0
        if (ka == REF and not _keeps_ref(kb)) or (kb == REF and not _keeps_ref(ka)):
            return ti[3 * (k3[3 * a + 1] if ka == REF else k3[3 * b + 1]) + 1]
        if ka == NUM or kb == NUM:
            if (kb if ka == NUM else ka) in (SWI, OP2, OP1):
                return 1
        return ARITY[ka] + ARITY[kb]

    def interact(a, b):
        ka, kb = k3[3 * a], k3[3 * b]
        st[0] += 1
        if ka == kb and ka in (CON, DUP2, DUP3) and k3[3 * a + 1] == k3[3 * b + 1]:
            st[1] += 1
            kill(a)
            kill(b)
            link(p[4 * a + 1], p[4 * b + 1])
            link(p[4 * a + 2], p[4 * b + 2])
            if ka == DUP3:
                link(p[4 * a + 3], p[4 * b + 3])
            return 0
        if (ka == NUM and kb == SWI) or (kb == NUM and ka == SWI):
            if ka == NUM:
                a, b = b, a
            st[4] += 1
            chosen, other = (4 * a + 1, 4 * a + 2) if k3[3 * b + 1] != 0 else (4 * a + 2, 4 * a + 1)
            e = alloc(ERA, 0, 0)
            rewire([other], [4 * e])
            kill(a)
            kill(b)
            link(p[chosen], p[4 * a + 3])
            return 0
        if (ka == REF and not _keeps_ref(kb)) or (kb == REF and not _keeps_ref(ka)):
            if kb == REF:
                a, b = b, a
            st[5] += 1
            t = k3[3 * a + 1]
            off, ln, root = ti[3 * t], ti[3 * t + 1], ti[3 * t + 2]
            base = [alloc(tn[3 * (off + i)], tn[3 * (off + i) + 1], tn[3 * (off + i) + 2]) for i in range(ln)]
            for i in range(ln):
                for sl in range(4):
                    q = tp[4 * (off + i) + sl]
                    if q >= 0 and 4 * i + sl < q:
                        link(4 * base[i] + sl, 4 * base[q >> 2] + (q & 3))
            kill(a)
            link(4 * base[root >> 2] + (root & 3), 4 * b)
            return 0
        if (ka == NUM and kb in (OP2, OP1)) or (kb == NUM and ka in (OP2, OP1)):
            if ka == NUM:
                a, b = b, a
                ka = k3[3 * a]
            st[4] += 1
            status = 0
            if ka == OP2:
                n = alloc(OP1, k3[3 * a + 1], k3[3 * b + 1])
                rewire([4 * a + 1, 4 * a + 2], [4 * n, 4 * n + 1])
            else:
                op, x = k3[3 * a + 1], 0
                if op in (9, 10) and k3[3 * b + 1] == 0:
                    status = 4
                else:
                    x = _apply(op, k3[3 * a + 2], k3[3 * b + 1])
                n = alloc(NUM, x, 0)
                rewire([4 * a + 1], [4 * n])
            kill(a)
            kill(b)
            return status
        m, k = ARITY[ka], ARITY[kb]
        st[3 if m == 0 or k == 0 else 2] += 1
        ca = [alloc(ka, k3[3 * a + 1], k3[3 * a + 2]) for _ in range(k)]
        cb = [alloc(kb, k3[3 * b + 1], k3[3 * b + 2]) for _ in range(m)]
        for j in range(k):
            for i in range(m):
                link(4 * ca[j] + 1 + i, 4 * cb[i] + 1 + j)
        keys = [4 * a + 1 + i for i in range(m)] + [4 * b + 1 + j for j in range(k)]
        vals = [4 * cb[i] for i in range(m)] + [4 * ca[j] for j in range(k)]
        rewire(keys, vals)
        kill(a)
        kill(b)
        return 0

    def done(code):
        N.a[:] = k3
        P.a[:] = p
        S.a[:] = s
        ST.a[:] = st
        return code

    maxneed = st[14]
    while st[10] > 0:
        a, b = s[st[10] - 2], s[st[10] - 1]
        if not (k3[3 * a] > ROOT and k3[3 * b] > ROOT and p[4 * a] == 4 * b):
            st[10] -= 2
            continue
        need = need_of(a, b)
        if st[8] + need > cap:
            f, n = 0, st[9]
            while n >= 0 and f < need:
                f += 1
                n = k3[3 * n + 1]
            if st[8] + need - f > cap:
                st[13] = st[8] + need
                return done(1)
        if st[10] + 2 * (maxneed + 8) > scap:
            return done(2)
        st[10] -= 2
        dead.clear()
        status = interact(a, b)
        for n in dead:
            k3[3 * n + 1] = st[9]
            st[9] = n
        st[7] = max(st[7], st[6])
        if status:
            return done(status)
        if st[0] > st[11]:
            return done(3)
    return done(0)


BUILTINS = {"ic_reduce_native": ic_reduce_native}


def ic_collapse_native(N, P, OUT, ST):
    """rt_ic.c's rt_ic_collapse_native: the leaves of a tree of superpositions over numbers, with their choices."""
    for t in (N, P, OUT, ST):
        if not (isinstance(t, Tensor) and t.dtype == "int64" and t.rank == 1):
            raise TernError("ic_collapse_native: every argument is a tensor[int64, 1]")
    k3, p = N.a, P.a
    words: list[int] = []
    nonzero = int(ST.a[12]) == 1
    lab: list[int] = []
    br: list[int] = []

    def at(q):
        n, s = q >> 2, q & 3
        k = int(k3[3 * n])
        if s != 0:
            return False
        if k == NUM:
            if nonzero and int(k3[3 * n + 1]) == 0:
                return True
            words.append(int(k3[3 * n + 1]))
            words.append(len(lab))
            for l, b in zip(lab, br):
                words.extend((l, b))
            return True
        if k not in (DUP2, DUP3):
            return False
        l = int(k3[3 * n + 1])
        if l in lab:
            return at(int(p[4 * n + 1 + br[lab.index(l)]]))
        if len(lab) >= 512:
            return False
        for b in range(3 if k == DUP3 else 2):
            lab.append(l)
            br.append(b)
            ok = at(int(p[4 * n + 1 + b]))
            lab.pop()
            br.pop()
            if not ok:
                return False
        return True

    import sys
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 10_000))
    try:
        ok = at(int(p[0]))
    finally:
        sys.setrecursionlimit(old)
    if not ok:
        return -1
    if len(words) > len(OUT.a):
        ST.a[13] = len(words)
        return -2
    OUT.a[: len(words)] = words
    return len(words)


BUILTINS["ic_collapse_native"] = ic_collapse_native




def ic_lane_run(PROG, ARENA, HDR):
    """rt_ic.c's rt_ic_lane_run: the program's nodes from..to-1 evaluated into ARENA, with numpy broadcasting."""
    import numpy as np

    for t in (PROG, ARENA, HDR):
        if not (isinstance(t, Tensor) and t.dtype == "int64" and t.rank == 1):
            raise TernError("ic_lane_run: every argument is a tensor[int64, 1]")
    p = [int(x) for x in PROG.a]
    h = [int(x) for x in HDR.a]
    naxes = h[0]
    sizes = h[1:1 + naxes]
    frm, to, count = h[1 + naxes], h[2 + naxes], h[3 + naxes]
    arena = ARENA.a

    def lanes(mask):
        n = 1
        for k in range(naxes):
            if mask >> k & 1:
                n *= sizes[k]
        return n

    def view(node, axes):
        mask, off = p[8 * node + 4], p[8 * node + 5]
        n = lanes(mask)
        shape = [sizes[k] if mask >> k & 1 else 1 for k in axes]
        return np.asarray(arena[off:off + n], dtype=object).reshape(shape) if axes else np.asarray(arena[off:off + 1], dtype=object)

    for n in range(frm, to):
        op, a, b, c, mo, off, const = p[8 * n:8 * n + 7]
        if op == 19:  # a select fused into its consumer in C; materialized here (the same values)
            op = 14
        if op == 17:
            continue
        if op == 16:
            arena[off] = const
            continue
        if op == 20:  # a table read: the table is p[8n+7] words at arena offset const
            tl = p[8 * n + 7]
            xs = [int(v) for v in arena[p[8 * a + 5]:p[8 * a + 5] + lanes(mo)]]
            for v in xs:
                if not 0 <= v < tl:
                    raise TernError(f"index {v} out of range for length {tl}")
            arena[off:off + len(xs)] = [int(arena[const + v]) for v in xs]
            continue
        axes = [k for k in range(naxes) if mo >> k & 1]
        x, y = view(a, axes), view(b, axes)
        if op <= 10:
            yy = np.broadcast_to(y, np.broadcast_shapes(x.shape, y.shape))
            if op in (9, 10) and np.any(yy == 0):
                raise TernError("division by zero")
            r = np.frompyfunc(lambda u, v: _apply(op, int(u), int(v)), 2, 1)(x, y)
        elif op == 11:
            r = np.frompyfunc(lambda u, v: int(u != 0 and v != 0), 2, 1)(x, y)
        elif op == 12:
            r = np.frompyfunc(lambda u, v: int(u != 0 or v != 0), 2, 1)(x, y)
        elif op == 13:
            r = x + 0 * y
        else:
            cc = view(c, axes)
            r = np.where(np.asarray(cc != 0), x, y)
        shape = [sizes[k] for k in axes]
        r = np.broadcast_to(np.asarray(r, dtype=object), shape if axes else np.asarray(r).shape).reshape(-1)
        arena[off:off + len(r)] = np.asarray(r, dtype=np.int64)
    if count < 0:
        return 0
    mask, off = p[8 * count + 4], p[8 * count + 5]
    return int((arena[off:off + lanes(mask)] != 0).sum())


BUILTINS["ic_lane_run"] = ic_lane_run


_MDD: dict[int, dict] = {}  # ic_mdd_run's states by handle


def _lane_value(op, x, y, z):
    if op <= 10:
        if op in (9, 10) and y == 0:
            raise TernError("division by zero")
        return _apply(op, x, y)
    if op == 11:
        return int(x != 0 and y != 0)
    if op == 12:
        return int(x != 0 or y != 0)
    if op == 13:
        return x
    return x if z != 0 else y


def ic_mdd_run(PROG, ARENA, HDR):
    """rt_ic.c's rt_ic_mdd_run: lane programs on decision diagrams (the same answers; the node numbering differs)."""
    import sys

    for t in (PROG, ARENA, HDR):
        if not (isinstance(t, Tensor) and t.dtype == "int64" and t.rank == 1):
            raise TernError("ic_mdd_run: every argument is a tensor[int64, 1]")
    p = [int(x) for x in PROG.a]
    h = HDR.a
    naxes = int(h[0])
    sizes = [int(x) for x in h[1:1 + naxes]]
    frm, to, query, qnode, qoff, handle = (int(x) for x in h[1 + naxes:7 + naxes])
    if query == 9:
        _MDD.pop(handle, None)
        h[6 + naxes] = 0
        return 0
    if handle == 0:
        handle = max(_MDD, default=0) + 1
        _MDD[handle] = {"nodes": [], "uniq": {}, "memo": {}, "res": {}}
        h[6 + naxes] = handle
    st = _MDD[handle]
    nodes, uniq, memo, res = st["nodes"], st["uniq"], st["memo"], st["res"]
    T = naxes

    def mk(level, key):
        if level < T and all(c == key[0] for c in key):
            return key[0]
        k = (level, key)
        if k not in uniq:
            uniq[k] = len(nodes)
            nodes.append(k)
        return uniq[k]

    def term(v):
        return mk(T, v)

    def lvl(n):
        return nodes[n][0]

    def child(n, i, level):
        return nodes[n][1][i] if lvl(n) == level else n

    def apply(op, a, b, c):
        if op == 13:
            return a
        if op == 14 and lvl(c) == T:
            return a if nodes[c][1] != 0 else b
        if lvl(a) == T and lvl(b) == T and (op != 14 or lvl(c) == T):
            return term(_lane_value(op, nodes[a][1], nodes[b][1], nodes[c][1] if op == 14 else 0))
        key = (op, a, b, c if op == 14 else -1)
        if key in memo:
            return memo[key]
        level = min(lvl(a), lvl(b), lvl(c) if op == 14 else T)
        ch = tuple(apply(op, child(a, i, level), child(b, i, level), child(c, i, level) if op == 14 else -1)
                   for i in range(sizes[level]))
        r = mk(level, ch)
        memo[key] = r
        return r

    def gather(a, toff, tl):
        key = (20, a, toff, tl)
        if key in memo:
            return memo[key]
        if lvl(a) == T:
            v = nodes[a][1]
            if not 0 <= v < tl:
                raise TernError(f"index {v} out of range for length {tl}")
            r = term(int(ARENA.a[toff + v]))
        else:
            level = lvl(a)
            r = mk(level, tuple(gather(c, toff, tl) for c in nodes[a][1]))
        memo[key] = r
        return r

    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 10_000))
    try:
        for n in range(frm, to):
            op = p[8 * n]
            if op == 16:
                res[n] = term(p[8 * n + 6])
            elif op == 17:
                k = p[8 * n + 4].bit_length() - 1
                off = p[8 * n + 5]
                res[n] = mk(k, tuple(term(int(ARENA.a[off + i])) for i in range(sizes[k])))
            elif op == 20:
                res[n] = gather(res[p[8 * n + 1]], p[8 * n + 6], p[8 * n + 7])
            else:
                o = 14 if op == 19 else op
                res[n] = apply(o, res[p[8 * n + 1]], res[p[8 * n + 2]], res[p[8 * n + 3]] if o == 14 else -1)
        if query == 0:
            return 0
        r = res[qnode]
        if query == 1:
            return (1 if nodes[r][1] != 0 else 0) if lvl(r) == T else 2

        def walk(n, level, prefix, out, values):
            if level == T:
                if values:
                    out.append(nodes[n][1])
                elif nodes[n][1] != 0:
                    out.append(prefix)
                return
            for i in range(sizes[level]):
                walk(child(n, i, level), level + 1, prefix * sizes[level] + i, out, values)

        out: list[int] = []
        walk(r, 0, 0, out, query == 2)
        if query == 3:
            return len(out)
        if qoff < 0 or qoff + len(out) > len(ARENA.a):
            raise TernError("ic_mdd_run: the arena is too short")
        ARENA.a[qoff:qoff + len(out)] = out
        return len(out)
    finally:
        sys.setrecursionlimit(old)


BUILTINS["ic_mdd_run"] = ic_mdd_run
