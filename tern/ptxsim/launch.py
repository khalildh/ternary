"""Running a launch: parameters and buffers, waves of blocks, and the scheduler."""

import os

import numpy as np

from .machine import ALL, GARBAGE, LOCAL_GARBAGE, gidx
from .mem import Fault, GAP, LOCAL_START, Region, SHARED_START, Space
from .num import F, U32
from .parse import TYPES, PtxError


class State:
    """The threads of one wave (whole blocks) of a launch."""

    def alive_bits(self):
        if not self.any_exit:
            return self.exist_bits
        if self._alive is None or self._alive_n != self.n_exit_events:
            live = np.flatnonzero(~self.exited)
            bits = np.zeros(self.nW, U32)
            np.bitwise_or.at(bits, self.wid[live], U32(1) << self.lane[live])
            self._alive, self._alive_n = bits, self.n_exit_events
        return self._alive


def _dim3(x, what):
    if isinstance(x, (int, np.integer)):
        x = (x,)
    x = tuple(int(v) for v in x)
    if not 1 <= len(x) <= 3 or any(v < 1 for v in x):
        raise PtxError(f"{what} must be 1 to 3 positive integers, not {x}")
    return x + (1,) * (3 - len(x))


WAVE_THREADS = 8192
WAVE_BYTES = 256 << 20
MAX_SHARED = 48 * 1024


def launch(prog, grid, block, params, max_steps=None):
    grid = _dim3(grid, "grid")
    block = _dim3(block, "block")
    entry = prog.entry
    tpb = block[0] * block[1] * block[2]
    if tpb > 1024 or block[2] > 64:
        raise PtxError(f"launch {entry.name}: block {block} has more than 1024 threads (or z > 64)")
    if grid[1] > 65535 or grid[2] > 65535 or grid[0] > 2 ** 31 - 1:
        raise PtxError(f"launch {entry.name}: grid {grid} is too large")
    if entry.reqntid is not None and tuple(entry.reqntid) != block:
        raise PtxError(f"launch {entry.name}: block {block} does not match .reqntid {entry.reqntid}")
    if entry.maxntid is not None and tpb > entry.maxntid[0] * entry.maxntid[1] * entry.maxntid[2]:
        raise PtxError(f"launch {entry.name}: block {block} exceeds .maxntid {entry.maxntid}")
    shared_bytes = sum(prog.var_info[k].size for k in prog.shared)
    if shared_bytes > MAX_SHARED:
        raise PtxError(f"launch {entry.name}: {shared_bytes} bytes of .shared memory (the static limit is "
                       f"48 KB)")
    params = list(params)
    if len(params) != len(entry.params):
        raise PtxError(f"launch {entry.name}: {len(params)} parameter(s) given, the entry takes "
                       f"{len(entry.params)}")

    # kernel parameters and the global space
    kp = bytearray(prog.kparam_size)
    gsp = Space("global", "flat")
    for v, base, init in prog.ginit:
        gsp.add(Region(base, v.size, init.copy(), f".global variable {v.name}"))
    cursor = (prog.gend + 4095) // 4096 * 4096
    copy_back = []
    for i, (pv, val) in enumerate(zip(entry.params, params)):
        off = prog.kparams[id(pv)]
        if isinstance(val, np.ndarray):
            if pv.type not in ("u64", "s64", "b64") or pv.count != 1:
                raise PtxError(f"launch {entry.name}: parameter {i} ({pv.name}) is .{pv.type}, not a "
                               f"buffer address (.u64)")
            if not val.flags.writeable:
                raise PtxError(f"launch {entry.name}: buffer parameter {i} is read-only")
            buf = val if val.flags.c_contiguous else np.ascontiguousarray(val)
            if buf is not val:
                copy_back.append((val, buf))
            raw = buf.reshape(-1).view(np.uint8)
            base = cursor
            gsp.add(Region(base, raw.size, raw, f"buffer parameter {i} ({pv.name})"))
            cursor = (base + raw.size + 255) // 256 * 256 + GAP
            kp[off:off + 8] = int(base).to_bytes(8, "little")
            continue
        kp[off:off + pv.size] = _param_bytes(entry, i, pv, val)
    gsp.finish()
    csp = Space("const", "flat")
    for v, base, init in prog.cinit:
        csp.add(Region(base, v.size, init.copy(), f".const variable {v.name}"))
    csp.finish()
    kp = bytes(kp)

    # waves of whole blocks
    nblocks = grid[0] * grid[1] * grid[2]
    per_thread = sum(np.dtype(d).itemsize for d in prog.reg_dt) + sum(prog.fparam_size) + \
        (prog.local_end - LOCAL_START) + 64
    wt = int(os.environ.get("TERN_PTXSIM_WAVE", "0") or 0) or WAVE_THREADS
    wt = min(wt, max(tpb, WAVE_BYTES // per_thread))
    wb = max(1, min(nblocks, wt // tpb))
    if max_steps is None:
        max_steps = int(os.environ.get("TERN_PTXSIM_MAX_STEPS", "0") or 0) or 20_000_000
    total = {"steps": 0, "waves": 0}
    for b0 in range(0, nblocks, wb):
        nb = min(wb, nblocks - b0)
        st = _make_state(prog, grid, block, b0, nb, kp, gsp, csp)
        total["steps"] += run_wave(prog, st, max_steps)
        total["waves"] += 1
    for val, buf in copy_back:
        val[...] = buf
    return total


def _param_bytes(entry, i, pv, val):
    t = pv.type
    where = f"launch {entry.name}: parameter {i} ({pv.name}, .{t})"
    if pv.count != 1 or pv.vec != 1:
        if isinstance(val, (bytes, bytearray)) and len(val) == pv.size:
            return bytes(val)
        raise PtxError(f"{where}: pass {pv.size} bytes")
    k, b = TYPES[t]
    if isinstance(val, (bool, np.bool_)):
        val = int(val)
    if k == "f":
        if not isinstance(val, (int, float, np.integer, np.floating)):
            raise PtxError(f"{where}: expected a number, not {type(val).__name__}")
        return np.array(val, F[b]).tobytes()
    if isinstance(val, (float, np.floating)):
        raise PtxError(f"{where}: expected an integer, not {val!r}")
    if not isinstance(val, (int, np.integer)):
        raise PtxError(f"{where}: expected an integer, not {type(val).__name__}")
    v = int(val)
    if not -(1 << (b - 1)) <= v < (1 << b):
        raise PtxError(f"{where}: {v} does not fit in {b} bits")
    return (v % (1 << b)).to_bytes(b // 8, "little")


def _make_state(prog, grid, block, b0, nb, kp, gsp, csp):
    st = State()
    tpb = block[0] * block[1] * block[2]
    T = nb * tpb
    st.T, st.tpb, st.nb, st.wave0 = T, tpb, nb, b0
    st.tpb_r32 = (tpb + 31) // 32 * 32
    st.ar = np.arange(T, dtype=np.int64)
    li = st.ar % tpb
    bl = st.ar // tpb
    st.blk = bl
    wpb = (tpb + 31) // 32
    st.wid = bl * wpb + li // 32
    st.lane = (li % 32).astype(U32)
    st.nW = nb * wpb
    st.exist_bits = np.zeros(st.nW, U32)
    np.bitwise_or.at(st.exist_bits, st.wid, U32(1) << st.lane)
    B = bl + b0
    gx, gy, gz = grid
    bx, by, bz = block
    st.grid, st.block = grid, block
    u = U32
    lane64 = st.lane.astype(np.uint64)
    st.S = {
        "%tid.x": (li % bx).astype(u), "%tid.y": ((li // bx) % by).astype(u),
        "%tid.z": (li // (bx * by)).astype(u),
        "%ntid.x": u(bx), "%ntid.y": u(by), "%ntid.z": u(bz),
        "%ctaid.x": (B % gx).astype(u), "%ctaid.y": ((B // gx) % gy).astype(u),
        "%ctaid.z": (B // (gx * gy)).astype(u),
        "%nctaid.x": u(gx), "%nctaid.y": u(gy), "%nctaid.z": u(gz),
        "%laneid": st.lane, "%warpid": (li // 32).astype(u), "%nwarpid": u(wpb),
        "%lanemask_eq": (np.uint64(1) << lane64).astype(u),
        "%lanemask_lt": ((np.uint64(1) << lane64) - np.uint64(1)).astype(u),
        "%lanemask_le": ((np.uint64(2) << lane64) - np.uint64(1)).astype(u),
        "%smid": u(0), "%nsmid": u(1), "%gridid": u(0),
    }
    st.S["%lanemask_gt"] = ~st.S["%lanemask_le"]
    st.S["%lanemask_ge"] = ~st.S["%lanemask_lt"]
    st.R = []
    for dt in prog.reg_dt:
        if dt == np.bool_:
            st.R.append(np.zeros(T, np.bool_))
        else:
            st.R.append(np.full(T, (1 << (8 * np.dtype(dt).itemsize)) // 255 * GARBAGE, dt))
    st.P = [np.full((T, sz), GARBAGE, np.uint8) for sz in prog.fparam_size]
    st.RP = [np.full(T, -1, np.int32) for _ in prog.funcs]
    st.kp = kp
    st.pc = np.full(T, prog.entry_block, np.int32)
    st.exited = np.zeros(T, bool)
    st.atbar = np.zeros(T, bool)
    st.cwait = np.zeros(T, bool)
    st.barid = np.zeros(T, np.int64)
    st.barpc = np.zeros(T, np.int64)
    st.any_exit = st.cw_any = st.bar_pending = False
    st._alive, st._alive_n, st.n_exit_events = None, -1, 0
    ssp = Space("shared", "block")
    sstride = max(16, (prog.shared_end - SHARED_START + 15) // 16 * 16)
    ssp.stride = sstride
    ssp.arr = np.full((nb, sstride), GARBAGE, np.uint8)
    for k, base in prog.shared.items():
        v = prog.var_info[k]
        ssp.add(Region(base, v.size, None, f".shared variable {v.name}", col0=base - SHARED_START))
    ssp.finish()
    lsp = Space("local", "thread")
    lstride = max(16, (prog.local_end - LOCAL_START + 15) // 16 * 16)
    lsp.stride = lstride
    lsp.arr = np.full((T, lstride) if prog.uses_local else (1, 16), LOCAL_GARBAGE, np.uint8)
    for k, base in prog.local.items():
        v = prog.var_info[k]
        lsp.add(Region(base, v.size, None, f".local variable {v.name}", col0=base - LOCAL_START))
    lsp.finish()
    st.spaces = {"global": gsp, "const": csp, "shared": ssp, "local": lsp}
    return st


def thread_desc(st, tid):
    tid = int(tid)
    B = st.wave0 + tid // st.tpb
    li = tid % st.tpb
    gx, gy, _ = st.grid
    bx, by, _ = st.block
    return (f"block ({B % gx},{(B // gx) % gy},{B // (gx * gy)}) thread ({li % bx},{(li // bx) % by},"
            f"{li // (bx * by)})")


def _fault_error(prog, st, g, ins, e):
    tid = e.tid
    if tid is None:
        gi = gidx(st, g)
        tid = int(gi[e.pos]) if e.pos is not None and e.pos < len(gi) else int(gi[0])
    where = f"{ins.func.name} line {ins.line}: `{ins.text}`" if ins is not None else prog.entry.name
    return PtxError(f"ptxsim: {where}: {thread_desc(st, tid)}: {e.msg}")


def _release_barriers(prog, st):
    nb, tpb = st.nb, st.tpb
    ab = st.atbar.reshape(nb, tpb)
    ex = st.exited.reshape(nb, tpb)
    ready = np.flatnonzero((ab | ex).all(1) & ab.any(1))
    if len(ready) == 0:
        return False
    for b in ready:
        rows = slice(b * tpb, (b + 1) * tpb)
        at = st.atbar[rows]
        ats = np.flatnonzero(at) + b * tpb
        ids = st.barid[ats]
        pcs = st.barpc[ats]
        first = int(ats[0])
        if (ids != ids[0]).any():
            j = int(ats[int(np.argmax(ids != ids[0]))])
            raise PtxError(f"ptxsim: {prog.entry.name}: deadlock: the threads of a block wait at different "
                           f"barriers ({int(ids[0])} and {int(st.barid[j])}): {thread_desc(st, first)} and "
                           f"{thread_desc(st, j)}")
        if (pcs >= 0).any() and (pcs != pcs[0]).any():
            j = int(ats[int(np.argmax(pcs != pcs[0]))])

            def d(k):
                bp = int(st.barpc[k])
                return f"line {prog.code[bp].line}" if bp >= 0 else "a barrier.sync"
            raise PtxError(f"ptxsim: {prog.entry.name}: bar.sync (= barrier.sync.aligned) reached at different "
                           f"instructions by the threads of a block ({d(first)}: {thread_desc(st, first)}; "
                           f"{d(j)}: {thread_desc(st, j)}); barrier.sync allows that")
        st.atbar[rows] = False
    st.bar_pending = bool(st.atbar.any())
    return True


def _deadlock(prog, st):
    parts = []
    for name, m in (("at a barrier", st.atbar), ("at a warp collective", st.cwait)):
        idx = np.flatnonzero(m & ~st.exited)
        if len(idx):
            where = []
            for k in idx[:1]:
                if name.endswith("collective"):
                    ins = prog.code[prog.blocks[int(st.pc[k])].first]
                else:
                    bp = int(st.barpc[k])
                    ins = prog.code[bp] if bp >= 0 else prog.code[max(0, prog.blocks[int(st.pc[k])].first - 1)]
                where.append(f"line {ins.line} `{ins.text}`")
            parts.append(f"{len(idx)} thread(s) wait {name} ({'; '.join(where)}), e.g. {thread_desc(st, idx[0])}")
    return PtxError(f"ptxsim: {prog.entry.name}: deadlock: no thread can run: " + "; ".join(parts))


def _blocked(st):
    b = st.exited
    if st.bar_pending:
        b = b | st.atbar
    if st.cw_any:
        if st.cwait.any():
            b = b | st.cwait
        else:
            st.cw_any = False
    return b


def _schedule(prog, st):
    run = ~_blocked(st)
    if not run.any():
        if st.exited.all():
            return None
        if not (st.bar_pending and _release_barriers(prog, st)):
            raise _deadlock(prog, st)
        run = ~_blocked(st)
        if not run.any():
            raise _deadlock(prog, st)
    p = int(st.pc[run].min())
    sel = run & (st.pc == p)
    cnt = int(np.count_nonzero(sel))
    tot = int(np.count_nonzero(run))
    g = ALL if cnt == st.T else np.flatnonzero(sel)
    return g, p, cnt == tot


def run_wave(prog, st, max_steps):
    blocks = prog.blocks
    cur = prog.entry_block
    g, gall = ALL, True
    steps = 0
    pc = st.pc
    with np.errstate(all="ignore"):
        while True:
            b = blocks[cur]
            ins = None
            try:
                for ins, fn in b.body:
                    fn(st, g)
                ins = b.term_ins
                nxt = b.term(st, g)
            except Fault as e:
                raise _fault_error(prog, st, g, ins, e) from None
            except PtxError:
                raise
            except Exception as e:  # a simulator bug: say where
                where = f"{ins.func.name} line {ins.line}: `{ins.text}`" if ins is not None else ""
                raise PtxError(f"ptxsim: internal error at {where}: {type(e).__name__}: {e}") from e
            steps += 1
            if steps > max_steps:
                raise PtxError(f"ptxsim: {prog.entry.name}: more than {max_steps} basic-block steps in one wave "
                               f"(an infinite loop? TERN_PTXSIM_MAX_STEPS raises the limit)")
            if nxt is not None:
                if gall:
                    cur = nxt
                    continue
                pc[g] = nxt
            r = _schedule(prog, st)
            if r is None:
                return steps
            g, cur, gall = r
