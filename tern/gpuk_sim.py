"""The reference semantics of gpu kernels (tern/gpuk.py): a CPU simulation of a launch.

Every thread of the dispatch runs in lockstep (SIMT): a value is a numpy array over the threads, in the
type's numpy dtype (fixed-width arithmetic wraps exactly as Metal's two's complement integers, float32
is IEEE single precision), and control flow is a mask of the active threads. Python code is generated
per gpu function (SimGen) and run by `Compiled.launch`.

The lockstep order is one valid schedule; what would make a GPU result depend on the schedule is an
error instead (see tern/gpuk.py): races, divergent barriers and simdgroup operations, inactive lanes,
out-of-range indices and conversions, uninitialized threadgroup memory, and matrix accumulators that
may leave the exact range.
"""

import os

import numpy as np

from . import parser as P
from .gpuk import (ATOMIC_OPS, EXACT, FLOATS, IDS, INTS, NP_T, SIMD_RED, TENSOR_FOR, UNSIGNED, Buf, Mat, check,
                   const_value, fits, literalish, show)
from .runtime import TernError


def _lane_layout():
    """Row and first column of a lane's two elements of an 8 x 8 simdgroup matrix (Apple's layout, as
    thread_elements() gives them: element e of lane l is at (row, col + e))."""
    lane = np.arange(32)
    q = lane // 4
    return ((q & 4) + (lane // 2) % 4).astype(np.uint32), ((q & 2) * 2 + (lane % 2) * 2).astype(np.uint32)


MAT_ROW, MAT_COL = _lane_layout()


def _shared_keys(keys, who):
    """Keys touched by more than one distinct `who` in one access (vectorized)."""
    if keys.size < 2:
        return np.zeros(0, np.int64)
    o = np.lexsort((who, keys))
    k, w = keys[o], who[o]
    diff = (k[1:] == k[:-1]) & (w[1:] != w[:-1])
    return np.unique(k[1:][diff])


class Arr:
    """An array of the simulation: device (n,), shared (G, n), local (N, n), mats (S, n, 8, 8).
    Race tracking (device, shared): wr = the thread that wrote an element since the last barrier
    (device: in this launch), -1 none, -3 updated atomically, -4 stored atomically (the value in aval);
    rd = the thread that read it, -1 none, -2 several; rs (shared) = the simdgroup of its readers, -2
    several (for simdgroup_barrier); init (shared): written at all."""

    def __init__(self, name, space, elem, data):
        self.name, self.space, self.elem, self.data = name, space, elem, data
        self.n = data.shape[1] if space == "mats" else data.shape[-1]
        self.wr = self.rd = self.init = None
        if space in ("device", "shared"):
            self.wr = np.full(data.shape, -1, np.int64)
            self.rd = np.full(data.shape, -1, np.int64)
            self.aval = np.zeros(data.shape, data.dtype)
        if space == "shared":
            self.init = np.zeros(data.shape, bool)
            self.rs = np.full(data.shape, -1, np.int64)


class Dispatch:
    """One launch: N = G * T threads. Thread j is local index j % T of threadgroup j // T (threadgroups
    and local positions x fastest); a simdgroup is 32 consecutive local indices."""

    def __init__(self, label, groups, tg):
        self.label = label
        self.G = groups[0] * groups[1] * groups[2]
        self.T = tg[0] * tg[1] * tg[2]
        self.N = self.G * self.T
        j = np.arange(self.N, dtype=np.int64)
        g, t = j // self.T, j % self.T
        self.g, self.t = g, t
        self.lindex = t.astype(np.uint32)
        lid = [t % tg[0], (t // tg[0]) % tg[1], t // (tg[0] * tg[1])]
        tgid = [g % groups[0], (g // groups[0]) % groups[1], g // (groups[0] * groups[1])]
        self.lid = [a.astype(np.uint32) for a in lid]
        self.tgid = [a.astype(np.uint32) for a in tgid]
        self.gid = [(tgid[a] * tg[a] + lid[a]).astype(np.uint32) for a in range(3)]
        self.ngroups = [np.uint32(v) for v in groups]
        self.gsize = [np.uint32(v) for v in tg]
        self.lane = (t % 32).astype(np.uint32)
        self.sg = (t // 32).astype(np.uint32)
        self.S = (self.N + 31) // 32
        self.exited = np.zeros(self.N, bool)
        self.shared = []
        self.fail_code = None  # gpu_fail: the largest code of the launch (raised at its end)

    def fail(self, msg, pos, k=None):
        where = "" if k is None else f" (thread {int(self.t[k])} of threadgroup {int(self.g[k])})"
        raise TernError(f"{self.label}: {msg}{where}", pos)

    def gpu_fail(self, code, m):
        """gpu_fail(code) in the active lanes: recorded; the launch raises when it ends (as the GPU's host)."""
        if np.any(m):
            c = int(np.max(np.broadcast_to(code, (self.N,))[m]))
            self.fail_code = c if self.fail_code is None else max(self.fail_code, c)

    def true(self):
        return np.ones(self.N, bool)

    def false(self):
        return np.zeros(self.N, bool)

    def full(self, v, t):
        return np.array(np.broadcast_to(np.asarray(v, NP_T[t]), (self.N,)))

    def lanes(self, v):
        return np.broadcast_to(v, (self.N,)).reshape(self.S, 32)

    # -- arrays
    def index(self, a, i, m, pos):
        i = np.broadcast_to(i, (self.N,))
        bad = m & (((i < 0) | (i >= a.n)) if np.issubdtype(i.dtype, np.signedinteger) else (i >= a.n))
        if bad.any():
            k = int(np.argmax(bad))
            self.fail(f"index {int(i[k])} out of range for {a.name} (length {a.n})", pos, k)
        return np.where(m, i, 0).astype(np.int64)

    def keys(self, a, sel, i):
        """Element coordinates and the accessing thread ids (shared: local index; device: global)."""
        if a.space == "shared":
            return (self.g[sel], i[sel]), self.t[sel]
        return (i[sel],), sel.astype(np.int64)

    def load(self, a, i, m, pos):
        i = self.index(a, i, m, pos)
        if a.space == "local":
            return a.data[np.arange(self.N), i]
        sel = np.flatnonzero(m)
        ks, me = self.keys(a, sel, i)
        if a.space == "shared" and not a.init[ks].all():
            k = sel[int(np.argmin(a.init[ks]))]
            self.fail(f"reads {a.name}[{int(i[k])}] before any thread wrote it", pos, k)
        w = a.wr[ks]
        bad = (w >= 0) & (w != me)
        if bad.any():
            j = int(np.argmax(bad))
            self.fail(f"race: reads {a.name}[{int(i[sel[j]])}], written by thread {int(w[j])} "
                      + ("since the last barrier" if a.space == "shared" else
                         "in this launch (threads may not share device memory one of them writes)"), pos, sel[j])
        self.mark_read(a, ks, me)
        out = np.zeros(self.N, a.data.dtype)
        out[sel] = a.data[ks]
        return out

    def mark_read(self, a, ks, me):
        cur = a.rd[ks]
        a.rd[ks] = np.where((cur == -1) | (cur == me), me, -2)
        flat = np.ravel_multi_index(ks, a.data.shape)
        many = _shared_keys(flat, me)
        if many.size:
            a.rd.flat[many] = -2
        if a.space == "shared":
            sg = me // 32
            cur = a.rs[ks]
            a.rs[ks] = np.where((cur == -1) | (cur == sg), sg, -2)
            many = _shared_keys(flat, sg)
            if many.size:
                a.rs.flat[many] = -2

    def store(self, a, i, v, m, pos):
        i = self.index(a, i, m, pos)
        v = np.broadcast_to(np.asarray(v, a.data.dtype), (self.N,))
        sel = np.flatnonzero(m)
        if not sel.size:
            return
        if a.space == "local":
            a.data[sel, i[sel]] = v[sel]
            return
        ks, me = self.keys(a, sel, i)
        w, r = a.wr[ks], a.rd[ks]
        ww = (w >= 0) & (w != me)
        rr = (r == -2) | ((r >= 0) & (r != me))
        if (ww | rr).any():
            j = int(np.argmax(ww | rr))
            by = f" by thread {int(w[j])}" if ww[j] else f" by thread {int(r[j])}" if r[j] >= 0 else " by other threads"
            self.fail(f"race: writes {a.name}[{int(i[sel[j]])}], {'written' if ww[j] else 'read'}{by} "
                      + ("since the last barrier" if a.space == "shared" else "in this launch"), pos, sel[j])
        flat = np.ravel_multi_index(ks, a.data.shape)
        many = _shared_keys(flat, me)
        if many.size:
            j = int(np.flatnonzero(np.isin(flat, many))[0])
            self.fail(f"race: several threads write {a.name}[{int(i[sel[j]])}] at once", pos, sel[j])
        a.data[ks] = v[sel]
        a.wr[ks] = me
        if a.init is not None:
            a.init[ks] = True

    def atomic(self, op, a, i, v, m, pos):
        """atomic_add / or / and / min / max (order free: concurrent ones are fine), atomic_store (concurrent
        ones must store one value), atomic_load (no concurrent atomic update: its value would depend on the
        schedule). Mixing them, or with another thread's plain access, since the last barrier is a race."""
        i = self.index(a, i, m, pos)
        sel = np.flatnonzero(m)
        if not sel.size:
            return np.zeros(self.N, a.data.dtype) if op == "atomic_load" else None
        ks, me = self.keys(a, sel, i)
        where = "since the last barrier" if a.space == "shared" else "in this launch"
        if a.space == "shared" and op != "atomic_store" and not a.init[ks].all():
            k = sel[int(np.argmin(a.init[ks]))]
            self.fail(f"{op} on {a.name}[{int(i[k])}] before any thread stored it (atomic_store first, then "
                      f"barrier())", pos, k)
        w, r = a.wr[ks], a.rd[ks]
        other_w = (w >= 0) & (w != me)
        other_r = (r == -2) | ((r >= 0) & (r != me))
        if op == "atomic_load":
            bad = other_w | (w == -3) | (w == -4)
        elif op == "atomic_store":
            v = np.broadcast_to(np.asarray(v, a.data.dtype), (self.N,))[sel]
            bad = other_w | other_r | (w == -3) | ((w == -4) & (a.aval[ks] != v))
            flat = np.ravel_multi_index(ks, a.data.shape)
            o = np.lexsort((v, flat))
            dup = (flat[o][1:] == flat[o][:-1]) & (v[o][1:] != v[o][:-1])
            if dup.any():
                bad = bad | np.isin(flat, flat[o][1:][dup])
        else:
            bad = other_w | other_r | (w == -4)
        if bad.any():
            j = int(np.argmax(bad))
            self.fail(f"race: {op} on {a.name}[{int(i[sel[j]])}], which another thread "
                      f"{'stores or updates atomically' if w[j] in (-3, -4) else 'stores' if op == 'atomic_store' and w[j] == -4 else 'reads or writes'} "
                      f"{where}", pos, sel[j])
        d = a.data
        if op == "atomic_load":
            self.mark_read(a, ks, me)
            out = np.zeros(self.N, d.dtype)
            out[sel] = d[ks]
            return out
        if op == "atomic_store":
            d[ks] = v
            a.aval[ks] = v
            a.wr[ks] = -4
            if a.init is not None:
                a.init[ks] = True
            return None
        vv = np.broadcast_to(np.asarray(v, d.dtype), (self.N,))[sel]
        ufunc = {"atomic_add": np.add, "atomic_or": np.bitwise_or, "atomic_and": np.bitwise_and,
                 "atomic_min": np.minimum, "atomic_max": np.maximum}[op]
        ufunc.at(d, ks, vv)  # (add wraps: order free)
        a.wr[ks] = -3
        return None

    # -- synchronization and simdgroups
    def barrier(self, m, pos):
        m2 = m.reshape(self.G, self.T)
        some, every = m2.any(1), m2.all(1)
        if (some & ~every).any():
            g = int(np.argmax(some & ~every))
            k = g * self.T + int(np.argmin(m2[g]))
            if self.exited[k]:
                self.fail("barrier after some threads of the threadgroup returned (every thread must reach it)",
                          pos, k)
            self.fail("barrier in divergent control flow (every thread of the threadgroup must reach it)", pos, k)
        for a in self.shared:
            a.wr[some] = -1
            a.rd[some] = -1
            a.rs[some] = -1

    def simdgroup_barrier(self, m, pos):
        """Threadgroup memory written or read by a simdgroup's threads is ordered for that simdgroup."""
        m2 = m.reshape(self.S, 32)
        part = m2.any(1) & ~m2.all(1)
        if part.any():
            s = int(np.argmax(part))
            k = s * 32 + int(np.argmin(m2[s]))
            self.fail("simdgroup_barrier in divergent control flow (every lane of the simdgroup must reach it)",
                      pos, k)
        for s in np.flatnonzero(m2.all(1)):
            g, sg = (s * 32) // self.T, ((s * 32) % self.T) // 32
            for a in self.shared:
                w, r = a.wr[g], a.rd[g]
                w[(w >= 0) & (w // 32 == sg)] = -1
                mine = ((r >= 0) & (r // 32 == sg)) | ((r == -2) & (a.rs[g] == sg))
                r[mine] = -1
                a.rs[g][mine] = -1

    def whole(self, m2, what, pos):
        part = m2.any(1) & ~m2.all(1)
        if part.any():
            s = int(np.argmax(part))
            self.fail(f"{what} needs every lane of the simdgroup active", pos, s * 32 + int(np.argmin(m2[s])))

    def simd_red(self, op, v, m, t, pos):
        m2 = m.reshape(self.S, 32)
        if t in ("int64", "uint64"):
            self.whole(m2, f"{op} of 64-bit values", pos)
        dt = NP_T[t]
        v2 = self.lanes(np.asarray(v, dt))
        if t == "logic":
            r = (~m2 | v2).all(1) if op == "simd_and" else (m2 & v2).any(1)
        elif op == "simd_sum":
            r = np.where(m2, v2, dt(0)).sum(1, dtype=dt)
        elif op == "simd_max":
            r = np.where(m2, v2, np.iinfo(dt).min).max(1)
        elif op == "simd_min":
            r = np.where(m2, v2, np.iinfo(dt).max).min(1)
        elif op == "simd_or":
            r = np.bitwise_or.reduce(np.where(m2, v2, dt(0)), axis=1)
        elif op == "simd_and":
            r = np.bitwise_and.reduce(np.where(m2, v2, ~dt(0)), axis=1)
        else:
            r = np.bitwise_xor.reduce(np.where(m2, v2, dt(0)), axis=1)
        return np.repeat(r.astype(dt), 32)

    def shuffle(self, v, src, m, t, pos, xor):
        m2 = m.reshape(self.S, 32)
        lane = np.arange(32)
        k = self.lanes(np.asarray(src, np.uint32)).astype(np.int64)
        if not xor and (m2 & (k > 31)).any():
            self.fail("simd_shuffle: the source lane must be below 32", pos)
        k = np.where(m2, lane ^ (k & 31) if xor else k, lane)
        bad = m2 & ~np.take_along_axis(m2, k, 1)
        if bad.any():
            self.fail("a shuffle reads an inactive lane (its value is undefined)", pos, int(np.argmax(bad.ravel())))
        return np.take_along_axis(self.lanes(np.asarray(v, NP_T[t])), k, 1).ravel()

    def first_lane(self, m):
        return np.argmax(m.reshape(self.S, 32), 1)

    def broadcast_first(self, v, m, t):
        v2 = self.lanes(np.asarray(v, NP_T[t]))
        return np.repeat(v2[np.arange(self.S), self.first_lane(m)], 32)

    def is_first(self, m):
        return m & (self.lane == np.repeat(self.first_lane(m), 32))

    def simd_any(self, c, m):
        return np.repeat((m.reshape(self.S, 32) & self.lanes(c)).any(1), 32)

    def simd_all(self, c, m):
        return np.repeat((~m.reshape(self.S, 32) | self.lanes(c)).all(1), 32)

    # -- simdgroup matrices: (S, 8, 8) float64 arrays holding integers, one matrix per simdgroup
    def sgsel(self, m, what, pos):
        m2 = m.reshape(self.S, 32)
        part = m2.any(1) & ~m2.all(1)
        if part.any():
            s = int(np.argmax(part))
            self.fail(f"{what} in divergent control flow (every lane of a simdgroup must run it together)", pos,
                      s * 32 + int(np.argmin(m2[s])))
        return m2.all(1)

    def uniform(self, v, sel, what, pos):
        v2 = self.lanes(np.asarray(v)).astype(np.int64)
        bad = sel & (v2 != v2[:, :1]).any(1)
        if bad.any():
            self.fail(f"{what} must be the same in every lane of a simdgroup", pos, int(np.argmax(bad)) * 32)
        return v2[:, 0]

    def mat_zeros(self):
        return np.zeros((self.S, 8, 8))

    def mat_set(self, old, new, m, pos):
        return np.where(self.sgsel(m, "a matrix assignment", pos)[:, None, None], new, old)

    def mat_index(self, a, i, m, pos):
        sel = self.sgsel(m, "indexing simdgroup matrices", pos)
        idx = self.uniform(i, sel, "a matrix array's index", pos)
        bad = sel & ((idx < 0) | (idx >= a.n))
        if bad.any():
            s = int(np.argmax(bad))
            self.fail(f"index {int(idx[s])} out of range for {a.name} (length {a.n})", pos, s * 32)
        return sel, np.where(sel, idx, 0)

    def mat_get(self, a, i, m, pos):
        sel, idx = self.mat_index(a, i, m, pos)
        return a.data[np.arange(self.S), idx]

    def mat_put(self, a, i, v, m, pos):
        sel, idx = self.mat_index(a, i, m, pos)
        s = np.flatnonzero(sel)
        a.data[s, idx[s]] = v[s]

    def mat_cells(self, a, off, stride, m, pos, what, trans=False):
        sel = self.sgsel(m, what, pos)
        o = self.uniform(off, sel, f"{what}: the offset", pos)
        st = self.uniform(stride, sel, f"{what}: the stride", pos)
        r = np.arange(8)
        if trans:  # element (i, j) of the matrix is a[off + j stride + i]
            idx = o[:, None, None] + r[None, None, :] * st[:, None, None] + r[None, :, None]
        else:  # (i, j) is a[off + i stride + j]
            idx = o[:, None, None] + r[None, :, None] * st[:, None, None] + r[None, None, :]
        bad = sel[:, None, None] & ((idx < 0) | (idx >= a.n))
        if bad.any():
            s = int(np.argmax(bad.any((1, 2))))
            self.fail(f"{what}: index {int(idx[s][bad[s]][0])} out of range for {a.name} (length {a.n})", pos, s * 32)
        return sel, np.where(sel[:, None, None], idx, 0)

    def mat_load(self, a, off, stride, m, pos, trans):
        what = "mat_load_t" if trans else "mat_load"
        sel, idx = self.mat_cells(a, off, stride, m, pos, what, trans)
        s = np.flatnonzero(sel)
        out = np.zeros((self.S, 8, 8))
        if not s.size:
            return out
        if a.space == "shared":
            g = (s * 32) // self.T
            ks = (np.broadcast_to(g[:, None, None], idx[s].shape), idx[s])
            if not a.init[ks].all():
                self.fail(f"{what} reads {a.name} before every element was written", pos, int(s[0]) * 32)
        else:
            ks = (idx[s],)
        if (a.wr[ks] >= 0).any():
            self.fail(f"race: {what} reads {a.name} where a thread wrote "
                      + ("since the last barrier" if a.space == "shared" else "in this launch"), pos, int(s[0]) * 32)
        a.rd[ks] = -2
        if a.space == "shared":
            sgl = ((s * 32) % self.T) // 32
            cur = a.rs[ks]
            a.rs[ks] = np.where((cur == -1) | (cur == np.broadcast_to(sgl[:, None, None], cur.shape)),
                                np.broadcast_to(sgl[:, None, None], cur.shape), -2)
        v = a.data[ks].astype(np.float64)
        if not (np.isfinite(v).all() and (np.floor(v) == v).all()):
            self.fail(f"{what}: simdgroup matrices hold integers (the exactness rule); {a.name} holds a non-integer",
                      pos, int(s[0]) * 32)
        out[s] = v
        return out

    def mat_mma(self, a, b, c, m, pos):
        sel = self.sgsel(m, "mat_mma", pos)
        bound = np.abs(a) @ np.abs(b) + np.abs(c)
        over = sel[:, None, None] & (bound > EXACT)
        if over.any():
            s = int(np.argmax(over.any((1, 2))))
            self.fail(f"mat_mma: the float accumulator could leave the exact range: sum |a b| + |c| reaches "
                      f"{int(bound[s].max())} > 2^24 (flush it into integers sooner)", pos, s * 32)
        return np.where(sel[:, None, None], a @ b + c, c)

    def mat_elem(self, c, e, t):
        j = np.arange(self.N)
        lane = j % 32
        return c[j // 32, MAT_ROW[lane], MAT_COL[lane] + e].astype(NP_T[t])

    def mat_store(self, c, a, off, stride, m, pos):
        sel, idx = self.mat_cells(a, off, stride, m, pos, "mat_store")
        for s in np.flatnonzero(sel):
            if a.space == "shared":
                ks, me = (np.full(64, (s * 32) // self.T), idx[s].ravel()), (s * 32) % self.T
            else:
                ks, me = (idx[s].ravel(),), s * 32
            w, r = a.wr[ks], a.rd[ks]
            if ((w >= 0) & (w != me)).any() or ((r != -1) & (r != me)).any():
                self.fail(f"race: mat_store writes {a.name} where another thread read or wrote", pos, int(s) * 32)
            a.data[ks] = c[s].ravel().astype(a.data.dtype)
            a.wr[ks] = me
            if a.init is not None:
                a.init[ks] = True


# ---------------------------------------------------------------- numeric helpers of the generated code

def _u(t):
    return NP_T[UNSIGNED.get(t, t)]


def h_neg(a, t):
    if t in INTS:
        return (np.asarray(0, NP_T[t]) - np.asarray(a, NP_T[t])).astype(NP_T[t])
    return -a


def h_shift(a, k, t, left):
    """Shift amounts are taken modulo the width (as arm64); >> is arithmetic for signed types."""
    w = INTS[t][0]
    k = (np.asarray(k).astype(np.uint64) & np.uint64(w - 1)).astype(_u(t))
    a = np.asarray(a, NP_T[t])
    if left:
        return np.left_shift(a.astype(_u(t)), k).astype(NP_T[t])
    return np.right_shift(a, k.astype(NP_T[t]))


def _safe_divisor(a, b, t):
    dt = NP_T[t]
    a, b = np.asarray(a, dt), np.asarray(b, dt)
    z = b == 0
    bb = np.where(z, dt(1), b)
    if INTS[t][1]:  # MIN / -1 overflows: the result wraps to MIN (= MIN / 1), the remainder is 0
        bb = np.where((a == np.iinfo(dt).min) & (bb == -1), dt(1), bb)
    return a, bb.astype(dt), z


def h_floordiv(a, b, t):
    a, bb, z = _safe_divisor(a, b, t)
    return np.where(z, NP_T[t](0), np.floor_divide(a, bb)).astype(NP_T[t])


def h_floormod(a, b, t):
    a, bb, z = _safe_divisor(a, b, t)
    return np.where(z, NP_T[t](0), np.mod(a, bb)).astype(NP_T[t])


def h_quot(a, b, t):
    a, bb, z = _safe_divisor(a, b, t)
    q = np.floor_divide(a, bb)
    if INTS[t][1]:  # toward zero: one more where the floor went below a negative inexact quotient
        q = np.where((np.mod(a, bb) != 0) & ((a < 0) != (bb < 0)), q + NP_T[t](1), q)
    return np.where(z, NP_T[t](0), q).astype(NP_T[t])


def h_rem(a, b, t):
    a, bb, z = _safe_divisor(a, b, t)
    r = np.fmod(a, bb) if INTS[t][1] else np.mod(a, bb)
    return np.where(z, NP_T[t](0), r).astype(NP_T[t])


def h_mulhi(a, b, t):
    w = np.int64 if t == "int32" else np.uint64
    return ((np.asarray(a, NP_T[t]).astype(w) * np.asarray(b, NP_T[t]).astype(w)) >> w(32)).astype(NP_T[t])


def h_abs(a, t):
    if t in INTS:
        a = np.asarray(a, NP_T[t])
        return np.where(a < 0, h_neg(a, t), a).astype(NP_T[t])
    return np.abs(a)


# float min / max: the non-NaN operand, and b of two equal ones (+0 / -0). Spelled out, not np.fmin /
# np.fmax: numpy's own choice between equal zeros depends on the machine (x86 gives b, ARM64 orders them)
def h_min(a, b, t):
    if t in FLOATS:
        a, b = np.asarray(a), np.asarray(b)
        return np.where((a < b) | np.isnan(b), a, b)[()]
    return np.minimum(a, b)


def h_max(a, b, t):
    if t in FLOATS:
        a, b = np.asarray(a), np.asarray(b)
        return np.where((a > b) | np.isnan(b), a, b)[()]
    return np.maximum(a, b)


def h_clz(a, t):
    w = INTS[t][0]
    x = np.asarray(a, NP_T[t]).astype(_u(t)).astype(np.uint64)
    n = np.zeros(np.shape(x), np.int64)
    top = np.uint64((1 << w) - 1)
    for s in (32, 16, 8, 4, 2, 1):
        if s >= w:
            continue
        hi = ((x >> np.uint64(w - s)) == 0) & (x != 0)
        n = np.where(hi, n + s, n)
        x = np.where(hi, (x << np.uint64(s)) & top, x)
    n = np.where(np.asarray(a) == 0, w, n)
    return n.astype(NP_T[t])


def h_conv(x, src, dst, m, X, pos):
    """Explicit conversions: integers wrap (two's complement); float -> integer truncates toward zero
    and must be in range (an error otherwise); integer / float -> float rounds to nearest even."""
    x = np.asarray(x, NP_T[src])
    if dst in INTS and src in FLOATS:
        w, signed = INTS[dst]
        lo, hi = (-(2.0 ** (w - 1)), 2.0 ** (w - 1)) if signed else (0.0, 2.0 ** w)
        f = np.trunc(np.broadcast_to(x, (X.N,)).astype(np.float64))
        ok = (f >= lo) & (f < hi)  # (nan is never in range)
        bad = m & ~ok
        if bad.any():
            k = int(np.argmax(bad))
            X.fail(f"{dst}(x): {float(np.broadcast_to(x, (X.N,))[k])!r} is out of range (a float converts to an "
                   f"integer only within the integer's range)", pos, k)
        return np.where(ok, f, 0).astype(NP_T[dst])
    if dst == "float16" and src in INTS:
        return x.astype(np.float64).astype(np.float16)  # (exact below 2^53, and beyond that it is inf anyway)
    return x.astype(NP_T[dst])


# ---------------------------------------------------------------- code generation

class SimGen:
    """Python source simulating a checked program's gpu functions (see Dispatch)."""

    def __init__(self, prog):
        self.prog = prog
        self.consts = []
        self.n = 0
        self.src = []
        self.fid = {name: k for k, name in enumerate(prog.fns)}  # Python function F<k> per gpu function

    def const(self, v):
        self.consts.append(v)
        return f"K[{len(self.consts) - 1}]"

    def fresh(self, p="t"):
        self.n += 1
        return f"{p}{self.n}"

    def line(self, s):
        self.out.append("    " * self.depth + s)

    def gen(self):
        for fn in self.prog.fns.values():
            self.function(fn)
        return "\n".join(self.src)

    def function(self, fn):
        self.fn = fn
        self.out, self.depth = [], 1
        self.scopes = [{}]
        self.loops = []
        ps = []
        for p, t in fn.params:
            self.scopes[0][p] = (f"p_{p}", t)
            ps.append(f"p_{p}")
        if fn.kernel:
            self.src.append(f"def F{self.fid[fn.name]}(X{''.join(', ' + p for p in ps)}):")
            self.line("m = X.true()")
            self.line("dn = X.exited")
        else:
            self.src.append(f"def F{self.fid[fn.name]}(X, m{''.join(', ' + p for p in ps)}):")
            self.line("dn = X.false()")
            if isinstance(fn.ret, Mat):
                self.line("rv = X.mat_zeros()")
            elif fn.ret is not None:
                self.line(f"rv = X.full(0, {fn.ret!r})")
        self.block(fn.node.body.stmts)
        self.line("return rv" if fn.ret is not None and not fn.kernel else "return None")
        self.src += self.out + [""]

    def pos(self, node):
        return self.const(node.pos)

    def lookup(self, name):
        for s in reversed(self.scopes):
            if name in s:
                return s[name]
        raise KeyError(name)  # pragma: no cover (checked)

    def mask_expr(self, entry):
        e = f"{entry} & ~dn"
        if self.loops:
            b, c = self.loops[-1]
            e += f" & ~{b} & ~{c}"
        return e

    def block(self, stmts):
        self.scopes.append({})
        entry = self.fresh("e")
        self.line(f"{entry} = m")
        for s in stmts:
            self.stmt(s)
            if isinstance(s, (P.If, P.While, P.For, P.Block)):
                self.line(f"m = {self.mask_expr(entry)}")
        self.scopes.pop()

    def stmt(self, s):
        prog = self.prog
        match s:
            case P.Let(name=name, value=value):
                t = prog.vars[id(s)]
                v = self.fresh("v") + "_" + name
                if id(s) in prog.arrays:
                    b, n = prog.arrays[id(s)]
                    shape = {"shared": f"(X.G, {n})", "local": f"(X.N, {n})", "mats": f"(X.S, {n}, 8, 8)"}[b.space]
                    dt = "np.float64" if b.space == "mats" else f"NP_T[{b.elem!r}]"
                    self.line(f"{v} = Arr({name!r}, {b.space!r}, {b.elem!r}, np.zeros({shape}, {dt}))")
                    if b.space == "shared":
                        self.line(f"X.shared.append({v})")
                else:
                    x = self.expr(value)
                    self.line(f"{v} = {x}" if isinstance(t, Mat) else f"{v} = X.full({x}, {t!r})")
                self.scopes[-1][name] = (v, t)
            case P.Assign(name=name, value=value):
                v, t = self.lookup(name)
                x = self.expr(value)
                if isinstance(t, Mat):
                    self.line(f"{v} = X.mat_set({v}, {x}, m, {self.pos(s)})")
                else:
                    self.line(f"{v} = np.where(m, {x}, {v})")
            case P.SetIndex(obj=obj, index=index, value=value):
                a, t = self.lookup(obj.name)
                i = self.expr(index)
                x = self.expr(value)
                fn = "X.mat_put" if t.space == "mats" else "X.store"
                self.line(f"{fn}({a}, {i}, {x}, m, {self.pos(s)})")
            case P.If(cond=cond, then=then, orelse=orelse):
                c = self.expr(cond)
                mi = self.fresh("mi")
                self.line(f"{mi} = m")
                self.line(f"m = {mi} & {c}")
                self.line("if m.any():")
                self.depth += 1
                self.block(then.stmts)
                self.depth -= 1
                if orelse is not None:
                    self.line(f"m = {mi} & ~{c}")
                    self.line(f"m = {self.mask_expr('m')}")
                    self.line("if m.any():")
                    self.depth += 1
                    self.block(orelse.stmts if isinstance(orelse, P.Block) else [orelse])
                    self.depth -= 1
                self.line(f"m = {mi}")
            case P.While(cond=cond, body=body):
                mw, b, c0 = self.fresh("mw"), self.fresh("brk"), self.fresh("cont")
                self.line(f"{mw} = m")
                self.line(f"{b} = X.false()")
                self.line("while True:")
                self.depth += 1
                self.line(f"{c0} = X.false()")
                self.line(f"m = {mw} & ~dn & ~{b}")
                c = self.expr(cond)
                self.line(f"m = m & {c}")
                self.line("if not m.any():")
                self.line("    break")
                self.loops.append((b, c0))
                self.block(body.stmts)
                self.loops.pop()
                self.depth -= 1
                self.line(f"m = {mw}")
            case P.For(var=var, lo=lo, hi=hi, body=body):
                t = prog.vars[id(s)]
                lo_, hi_ = self.expr(lo), self.expr(hi)
                iv, hv, mw, b, c0, mit = (self.fresh(p) for p in ("i", "hi", "mw", "brk", "cont", "mit"))
                self.line(f"{iv} = X.full({lo_}, {t!r})")
                self.line(f"{hv} = {hi_}")
                self.line(f"{mw} = m")
                self.line(f"{b} = X.false()")
                self.line("while True:")
                self.depth += 1
                self.line(f"{c0} = X.false()")
                self.line(f"m = {mw} & ~dn & ~{b} & ({iv} < {hv})")
                self.line("if not m.any():")
                self.line("    break")
                self.line(f"{mit} = m")
                self.loops.append((b, c0))
                self.scopes.append({var: (iv, t)})
                self.block(body.stmts)
                self.scopes.pop()
                self.loops.pop()
                self.line(f"{iv} = np.where({mit} & ~dn & ~{b}, {iv} + {self.const(NP_T[t](1))}, {iv})")
                self.depth -= 1
                self.line(f"m = {mw}")
            case P.Break():
                self.line(f"{self.loops[-1][0]} |= m")
                self.line("m = X.false()")
            case P.Continue():
                self.line(f"{self.loops[-1][1]} |= m")
                self.line("m = X.false()")
            case P.Block():
                self.block(s.stmts)
            case P.Return(value=value):
                if value is not None:
                    x = self.expr(value)
                    if isinstance(self.fn.ret, Mat):
                        self.line(f"rv = np.where(X.sgsel(m, 'return', {self.pos(s)})[:, None, None], {x}, rv)")
                    else:
                        self.line(f"rv = np.where(m, {x}, rv)")
                self.line("dn |= m")
                self.line("m = X.false()")
            case _:
                self.expr(s)

    def tmp(self, code):
        v = self.fresh()
        self.line(f"{v} = {code}")
        return v

    def expr(self, e):
        t = self.prog.ty[id(e)]
        if literalish(e):
            return self.const(NP_T[t](const_value(e)))
        match e:
            case P.LogicLit(value=v):
                return self.const(np.bool_(v > 0))
            case P.Name(name=name):
                return self.lookup(name)[0]
            case P.Unary(operand=o):
                x = self.expr(o)
                return self.tmp(f"~{x}" if t == "logic" else f"h_neg({x}, {t!r})")
            case P.Binary(op=op, left=l, right=r):
                a, b = self.expr(l), self.expr(r)
                return self.tmp(f"({a} {op} {b})")
            case P.Index(obj=obj, index=index):
                a, at = self.lookup(obj.name)
                i = self.expr(index)
                fn = "X.mat_get" if at.space == "mats" else "X.load"
                return self.tmp(f"{fn}({a}, {i}, m, {self.pos(e)})")
            case P.Call(func=P.Name(name=name), args=args):
                return self.call(e, name, args, t)
        raise TernError(f"gpu kernel: cannot simulate {type(e).__name__}", e.pos)  # pragma: no cover

    def call(self, e, name, args, t):
        pos = self.pos(e)
        ty = self.prog.ty
        if name in self.prog.fns:
            xs = [self.lookup(a.name)[0] if isinstance(ty[id(a)], Buf) else self.expr(a) for a in args]
            return self.tmp(f"F{self.fid[name]}(X, m{''.join(', ' + x for x in xs)})")
        ax = args[0].value if args and name in (*IDS, "group_size") else 0
        fixed = {"global_id": f"X.gid[{ax}]", "local_id": f"X.lid[{ax}]", "group_id": f"X.tgid[{ax}]",
                 "grid_groups": f"X.ngroups[{ax}]", "group_size": f"X.gsize[{ax}]", "local_index": "X.lindex",
                 "lane_id": "X.lane", "simd_id": "X.sg", "mat_row": "MAT_ROW[X.lane]", "mat_col": "MAT_COL[X.lane]"}
        if name in fixed:
            return fixed[name]
        if name in ("barrier", "simdgroup_barrier"):
            self.line(f"X.{name}(m, {pos})")
            return "None"
        if name == "gpu_fail":
            self.line(f"X.gpu_fail({self.expr(args[0])}, m)")
            return "None"
        if name in ATOMIC_OPS or name == "atomic_store":
            a = self.lookup(args[0].name)[0]
            i, v = self.expr(args[1]), self.expr(args[2])
            self.line(f"X.atomic({name!r}, {a}, {i}, {v}, m, {pos})")
            return "None"
        if name == "atomic_load":
            a = self.lookup(args[0].name)[0]
            i = self.expr(args[1])
            return self.tmp(f"X.atomic('atomic_load', {a}, {i}, None, m, {pos})")
        if name in ("mat_load", "mat_load_t"):
            a = self.lookup(args[0].name)[0]
            o, st = self.expr(args[1]), self.expr(args[2])
            return self.tmp(f"X.mat_load({a}, {o}, {st}, m, {pos}, {name == 'mat_load_t'})")
        if name == "mat_store":
            c = self.expr(args[0])
            a = self.lookup(args[1].name)[0]
            o, st = self.expr(args[2]), self.expr(args[3])
            self.line(f"X.mat_store({c}, {a}, {o}, {st}, m, {pos})")
            return "None"
        if name == "mat_zeros":
            return self.tmp("X.mat_zeros()")
        if name == "mat_elem":
            c = self.expr(args[0])
            return self.tmp(f"X.mat_elem({c}, {args[1].value}, {t!r})")
        xs = [self.expr(a) for a in args]
        if name in INTS or name in FLOATS:
            return self.tmp(f"h_conv({xs[0]}, {ty[id(args[0])]!r}, {name!r}, m, X, {pos})")
        if name == "mat_mma":
            return self.tmp(f"X.mat_mma({xs[0]}, {xs[1]}, {xs[2]}, m, {pos})")
        simple = {"abs": "h_abs({0}, {T})", "min": "h_min({0}, {1}, {T})", "max": "h_max({0}, {1}, {T})",
                  "clamp": "h_min(h_max({0}, {1}, {T}), {2}, {T})", "select": "np.where({0}, {1}, {2})",
                  "floordiv": "h_floordiv({0}, {1}, {T})", "floormod": "h_floormod({0}, {1}, {T})",
                  "quot": "h_quot({0}, {1}, {T})", "rem": "h_rem({0}, {1}, {T})",
                  "bit_and": "({0} & {1})", "bit_or": "({0} | {1})", "bit_xor": "({0} ^ {1})", "bit_not": "(~{0})",
                  "bit_shl": "h_shift({0}, {1}, {T}, True)", "bit_shr": "h_shift({0}, {1}, {T}, False)",
                  "clz": "h_clz({0}, {T})", "mulhi": "h_mulhi({0}, {1}, {T})", "sqrt": "np.sqrt(np.asarray({0}, np.float32))"}
        if name in simple:
            return self.tmp(simple[name].format(*xs, T=repr(t)))
        if name in SIMD_RED:
            return self.tmp(f"X.simd_red({name!r}, {xs[0]}, m, {t!r}, {pos})")
        if name in ("simd_shuffle_xor", "simd_shuffle"):
            return self.tmp(f"X.shuffle({xs[0]}, {xs[1]}, m, {t!r}, {pos}, {name == 'simd_shuffle_xor'})")
        if name == "simd_broadcast_first":
            return self.tmp(f"X.broadcast_first({xs[0]}, m, {t!r})")
        if name == "simd_is_first":
            return self.tmp("X.is_first(m)")
        if name == "simd_any":
            return self.tmp(f"X.simd_any({xs[0]}, m)")
        if name == "simd_all":
            return self.tmp(f"X.simd_all({xs[0]}, m)")
        raise TernError(f"gpu kernel: cannot simulate {name}()", e.pos)  # pragma: no cover


class Compiled:
    """A checked program with its simulation code: launches kernels in the interpreter."""

    def __init__(self, funcs):
        self.prog = check(funcs)
        g = SimGen(self.prog)
        self.source = g.gen()
        self.fid = g.fid
        self.ns = {"np": np, "Arr": Arr, "NP_T": NP_T, "K": g.consts, "MAT_ROW": MAT_ROW, "MAT_COL": MAT_COL,
                   "h_neg": h_neg, "h_shift": h_shift, "h_floordiv": h_floordiv, "h_floormod": h_floormod,
                   "h_quot": h_quot, "h_rem": h_rem, "h_mulhi": h_mulhi,
                   "h_abs": h_abs, "h_min": h_min, "h_max": h_max, "h_clz": h_clz, "h_conv": h_conv}
        exec(compile(self.source, "<gpu kernels>", "exec"), self.ns)

    def launch_ptx(self, name, groups, fn, vals):
        """TERN_GPUK_BACKEND=ptx (tests: docs/cuda.md): the launch as the CUDA backend runs it, in the PTX
        simulator, on the same arrays (written in place) and scalars."""
        from . import gpuk_msl, gpuk_ptx, ptxsim
        if not hasattr(self, "ptx"):
            self.ptx = gpuk_ptx.source(self.prog, prefix="tk_")
        params = [v.data if isinstance(v, Arr) else float(v) if isinstance(v, np.floating) else int(v) for v in vals]
        block = tuple(fn.group) + (1,) * (3 - len(fn.group))
        # as tern/rt_cuda.c launches it: one dimensional, with the logical extents after the parameters
        g = tuple(groups) + (1,) * (3 - len(groups))
        params = params + [int(g[0]), int(g[1]), int(g[2])]
        try:
            ptxsim.run(self.ptx, "tk_" + gpuk_msl.ident(name), grid=(g[0] * g[1] * g[2], 1, 1), block=block,
                       params=params)
        except ptxsim.PtxError as e:
            raise TernError(f"gpu kernel {name} (PTX): {e}") from None

    def launch(self, name, groups, args, pos=None):
        """Run kernel `name` on `groups` threadgroups (1..3 ints) with args (tensors for buffers, ints /
        floats for scalars). Tensors are written in place."""
        from .tensor import Tensor
        fn = self.prog.fns[name]
        if len(args) != len(fn.params):
            raise TernError(f"launch: kernel {name} takes {len(fn.params)} arguments after the groups, got "
                            f"{len(args)}", pos)
        if not 1 <= len(groups) <= 3 or any(type(g) is not int or g < 0 for g in groups):
            raise TernError(f"launch {name}: groups is an int or a list of 1 to 3 ints >= 0 (threadgroups per axis)",
                            pos)
        groups = tuple(groups) + (1,) * (3 - len(groups))
        vals, seen = [], {}
        for (p, t), a in zip(fn.params, args):
            if isinstance(t, Buf):
                if not isinstance(a, Tensor):
                    raise TernError(f"launch {name}: {p} is {show(t)}, the argument must be a tensor", pos)
                if a.dtype not in TENSOR_FOR[t.elem]:
                    raise TernError(f"launch {name}: {p} is {show(t)}, which takes a tensor of dtype "
                                    f"{' or '.join(TENSOR_FOR[t.elem])}, got tensor[{a.dtype}, {a.rank}]", pos)
                if not a.a.flags.c_contiguous:
                    raise TernError(f"launch {name}: {p} must be contiguous (contiguous(t) makes a copy)", pos)
                flat = a.a.reshape(-1).view(NP_T[t.elem])
                key = (flat.__array_interface__["data"][0], flat.nbytes, t.elem)
                if key not in seen:  # a buffer passed twice is one array (one race tracker)
                    seen[key] = Arr(p, "device", t.elem, flat)
                vals.append(seen[key])
            elif t in INTS:
                if type(a) is not int:
                    raise TernError(f"launch {name}: {p} is {t}, the argument must be an int", pos)
                if not fits(a, t):
                    raise TernError(f"launch {name}: {p} = {a} does not fit {t}", pos)
                vals.append(NP_T[t](a))
            else:
                if type(a) is not float:
                    raise TernError(f"launch {name}: {p} is float32, the argument must be a float", pos)
                vals.append(np.float32(a))
        if groups[0] * groups[1] * groups[2] == 0:
            return
        if os.environ.get("TERN_GPUK_BACKEND") == "ptx":  # the PTX of tern/gpuk_ptx.py, run in tern/ptxsim.py
            return self.launch_ptx(name, groups, fn, vals)
        X = Dispatch(f"gpu kernel {name}", groups, fn.group)
        with np.errstate(all="ignore"):
            self.ns[f"F{self.fid[name]}"](X, *vals)
        if X.fail_code is not None:
            raise TernError(fail_message(name, X.fail_code), pos)


def fail_message(name, code):
    """The error of a launch whose threads called gpu_fail (tern/rt_gpu_lang.m gk_fail_msg: the same text)."""
    return f"gpu kernel {name}: gpu_fail({code}) (a broken precondition: no exact result)"
