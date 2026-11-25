"""The in-circuit learning tick as ReGLU gates (docs/reglu_incircuit_learn.md): one function, the same every tick, whose
units are the per-row pieces of tfs/reglu_tick_ref.py (the forward of one (token, layer), the head of one token, the
backward of one (token, layer), the weight-gradient terms of one (token, layer), the rule on a few rows, and the scalar
unit: the schedule, the PRNG keys, the clip factor and the decode of the next tick's tasks). A unit sees memory only
through its ports: blocks the executor gathers at the addresses of the state's registers before the tick and scatters
after it. Every port has a declared domain; a disabled unit reads the benign page (every port at its domain's value
nearest 0), its violations are multiplied by its enable before they reach `dom`, and its writes are dropped.

`tick_circuit(sh)` builds the whole tick (one program). Its S unit also computes, for the next tick, every port's
address and zero-page bit (tfs/reglu_mem_layout.py), and for this tick every write enable; the executor
tfs/reglu_mem.py runs it over the memory, and tests/test_reglu_tick.py checks it against tfs/reglu_tick_ref.py tick by
tick.

Python, not tern: it drives the Python lowering (tfs/flat_reglu.py via tfs/reglu_block_ops.py); see the doc for the
leaner builder this would move to.
"""
import math

import numpy as np

from tern import intref_hybrid as HY
from . import reglu_block_parts as P
from . import reglu_hybrid_parts as HP
from . import reglu_tick_ref as TR
from .flat_reglu import Network
from .reglu_block_ops import IV, Lo, cat, stack
from .reglu_hybrid import E_MAX, G_MAX
from . import reglu_mem_layout as ML
from . import reglu_agent as AG
from . import reglu_zunit as ZS
from ternary.paths import ROOT

I32M = (1 << 31) - 1
M32 = (1 << 32) - 1
M36 = (1 << P.LIMB) - 1
UNITS = ('F', 'H', 'B', 'DW', 'U')


def amax(D):
    return ((math.isqrt(D) + 1) * G_MAX << 9) // 127


def pow2_above(v):
    """the smallest 2^k - 1 >= |v| (a region's declared range)."""
    return (1 << max(int(abs(v)), 1).bit_length()) - 1


# ---------------------------------------------------------------- a circuit whose ports are declared while it is built


class LazyCircuit:
    """reglu_block.Circuit with ports declared inside fn (port(name, shape, lo, hi) -> IV), so a port's domain can be
    the interval of the wires that write its region."""

    def __init__(self, fn):
        L = Lo()
        self.in_layout, chunks, at_ = {}, [], [0]

        def port(name, shape, lo, hi):
            assert name not in self.in_layout, name
            k = int(np.prod(shape))
            w = L.inputs(k)
            chunks.append(w)
            self.in_layout[name] = (at_[0], at_[0] + k, tuple(shape), int(lo), int(hi))
            at_[0] += k
            return IV(w.reshape(shape), lo, hi)
        outs = fn(L, port)
        inp = np.concatenate(chunks)
        self.out_layout, ws, at = {}, [], 0
        for name, v in outs.items():
            w = np.asarray(v.w, np.int64).reshape(-1)
            self.out_layout[name] = (at, at + len(w), tuple(np.shape(v.w)), v.lo, v.hi)
            ws.append(w)
            at += len(w)
        self.spans = L.spans
        prog = L.b.finish(inp, np.concatenate(ws))
        self.net = Network(prog, {'x': np.zeros(len(inp), np.int64)}, {}, {}, dict(format='reglu-tick-v0'))
        self.gates = len(prog['ow'])
        self.retained = L.b.retained
        self.size = L.b.size
        self.wires = len(prog['initial'])
        self.edges = len(prog['li']) + len(prog['gi'])

    def benign(self):
        """every port at its domain's value nearest 0 (what a disabled unit reads)."""
        return {n: np.full(s, min(max(0, lo), hi), np.int64) for n, (a, b, s, lo, hi) in self.in_layout.items()}

    def run(self, vals):
        x = np.zeros(len(self.net.program['fw']), np.int64)
        for name, (a, b, shape, lo, hi) in self.in_layout.items():
            v = np.asarray(vals[name], np.int64)
            v = (np.broadcast_to(v, shape) if v.size == 1 else v).reshape(-1)      # (0: the zero page)
            if v.size != b - a:
                raise ValueError(f'{name}: size {v.size}, port {b - a}')
            if v.size and (v.min() < lo or v.max() > hi):
                raise ValueError(f'{name} outside its port domain [{lo}, {hi}]: [{v.min()}, {v.max()}]')
            x[a:b] = v
        y = self.net.step(x)
        return {name: y[a:b].reshape(shape) for name, (a, b, shape, _, _) in self.out_layout.items()}

    def stage_counts(self):
        remap = np.full(self.size, -1, np.int64)
        remap[self.retained] = np.arange(len(self.retained))
        ow = self.net.program['ow']
        out = {}
        spans = self.spans + [('end', self.size)]
        for (name, lo), (_, hi) in zip(spans, spans[1:]):
            if name == 'end':
                continue
            w = remap[lo:hi]
            w = w[w >= 0]
            out[name] = out.get(name, 0) + int(np.isin(w, ow).sum())
        return out

    def port_cells(self):
        return sum(b - a for a, b, _, _, _ in self.in_layout.values()), sum(b - a for a, b, _, _, _ in
                                                                            self.out_layout.values())


# ---------------------------------------------------------------- per-row ops


def bc(x, shape):
    return IV(np.broadcast_to(x.w, shape).copy(), x.lo, x.hi)


def key_off(L, key, off):
    """(key + off) mod 2^32: the stream of elements off, off + 1, ... (rnd32's index offset folded into its key)."""
    if off.lo == off.hi == 0:
        return key
    s = L.add(key, off)
    if s.hi <= M32:
        return s
    return L.fact(L.sub(s, L.mulc(L.ge(s, 1 << 32), 1 << 32)), 0, M32)


def rope1(L, x, cs, H, sign, lim=None):
    """HY.rope / rope_bwd of one row (D,) with its position's table row cs (hd, 2)."""
    D = x.shape[0]
    DH = D // H
    hd = DH // 2
    v = x.reshape(H, DH)
    x1, x2 = v[:, :hd], v[:, hd:]
    c = IV(np.broadcast_to(cs.w[None, :, 0], (H, hd)).copy(), cs.lo, cs.hi)
    s = IV(np.broadcast_to(cs.w[None, :, 1], (H, hd)).copy(), cs.lo, cs.hi)
    if sign > 0:
        o1, o2 = L.sub(L.mul(x1, c), L.mul(x2, s)), L.add(L.mul(x1, s), L.mul(x2, c))
    else:
        o1, o2 = L.add(L.mul(x1, c), L.mul(x2, s)), L.sub(L.mul(x2, c), L.mul(x1, s))
    o = cat([L.rshr_c(o1, 14), L.rshr_c(o2, 14)], 1).reshape(D)
    return L.clip(o, -lim, lim) if sign > 0 else L.satc(o)


def levels(L, z, H, Lv):
    """HY.levels (KVQ = Lv > 1) of one row: per head M = max |z|, n = (2 Lv |z| + M) // max(2 M, 1), s = (2 M + Lv)
    // (2 Lv), z^ = sign(z) n s."""
    D = z.shape[0]
    DH = D // H
    v = z.reshape(H, DH)
    az = L.absval(v)
    M = L.maxax(az)
    Mb = bc(M.reshape(H, 1), (H, DH))
    n, _ = L.udiv(L.add(L.mulc(az, 2 * Lv), Mb), L.maxk(L.mulc(Mb, 2), 1), qmax=Lv)
    s = L.udiv_c(L.addk(L.mulc(M, 2), Lv), 2 * Lv)[0]
    return L.mul(L.mul(L.sign(v), n), bc(s.reshape(H, 1), (H, DH))).reshape(D)


def kvq(L, z, H, KVQ):
    return HP.ternary(L, z.reshape(1, -1), H).reshape(-1) if KVQ == 1 else levels(L, z, H, KVQ)


def heads_t(x, H):
    """(T, D) -> (H, T, DH)."""
    T, D = x.shape
    return x.reshape(T, H, D // H).transpose(1, 0, 2)


def attend1(L, q, Kw, Vw, keep, H):
    """tfs/reglu_tick_ref.attend1 in gates: keep (T,) the key bits [j <= pos]."""
    T, D = Kw.shape
    DH = D // H
    kh, vh = heads_t(Kw, H), heads_t(Vw, H)
    qb = bc(q.reshape(H, 1, DH), (H, T, DH))
    S = L.rshr_c(L.mulc(L.sumax(L.mul(qb, kh)), HY.isq(DH)), 23)               # (H, T)
    kb = bc(keep.reshape(1, T), (H, T))
    Sm = L.select(kb, S, L.const(np.full((H, T), S.lo)))
    mx = L.maxax(Sm)
    e = L.mul(L.iexp_neg(L.sub(bc(mx.reshape(H, 1), (H, T)), Sm)), kb)
    Ss = L.assume(L.sumax(e), P.EXP0, T << 30)
    num = L.add(L.mulc(e, 1 << 15), bc(L.shr_c(Ss, 1).reshape(H, 1), (H, T)))
    p = L.fact(L.udiv(num, bc(Ss.reshape(H, 1), (H, T)))[0], 0, 1 << 15)
    O = L.sumax(L.mul(bc(p.reshape(H, T, 1), (H, T, DH)), vh), axis=1)          # (H, DH)
    return L.clip(L.rshr_c(O, 11), -I32M, I32M).reshape(D), p


def attn_bwd1(L, q, Kw, Vw, dO, p, keep, H):
    """tfs/reglu_tick_ref.attn_bwd1 in gates: (dq (D,), tK (T, D), tV (T, D))."""
    T, D = Kw.shape
    DH = D // H
    kh, vh = heads_t(Kw, H), heads_t(Vw, H)
    dh = bc(dO.reshape(H, 1, DH), (H, T, DH))
    kb = bc(keep.reshape(1, T), (H, T))
    dP = L.satc(L.mul(L.rshr_c(L.sumax(L.mul(vh, dh)), 12), kb))
    rd = L.rshr_c(L.sumax(L.mul(p, dP)), 15)
    dS = L.rshr_c(L.mul(p, L.sub(dP, bc(rd.reshape(H, 1), (H, T)))), 15)
    dS = L.rshr_c(L.mulc(dS, HY.isq(DH)), 15)
    dS3 = bc(dS.reshape(H, T, 1), (H, T, DH))
    dq = L.satc(L.rshr_c(L.sumax(L.mul(dS3, kh), axis=1), 12)).reshape(D)
    tK = L.mul(dS3, bc(q.reshape(H, 1, DH), (H, T, DH))).transpose(1, 0, 2).reshape(T, D)
    tV = L.mul(bc(p.reshape(H, T, 1), (H, T, DH)), dh).transpose(1, 0, 2).reshape(T, D)
    return dq, tK, tV


def pick_row(L, A, oh, checked=False):
    """sum_j oh_j A[j] over the rows of A (T, D) for bits oh (T,) with at most one set: the result's interval is one
    row's (with 0), not T times it. onehot_list's bits [x == j] have at most one set for any x (proved by
    construction, no gates). checked=True for other bits: the pick is taken only where sum oh = 1, else it is 0 and
    the violation counts in dom."""
    T, D = A.shape
    if checked:
        ok = L.eq(L.sumax(oh), 1)
        L.viol.append(L.bnot(ok).reshape(-1))
        oh = L.mul(oh, bc(ok, oh.shape))
    prods = L.mul(A, bc(oh.reshape(T, 1), (T, D)))
    return IV(L.o.sumaxis([(prods.w, 1)], axis=0), min(A.lo, 0), max(A.hi, 0))


def select_oh(L, vals, oh):
    """sum_k oh_k vals[k] for a list of same-shape IVs and bits oh (list of IV scalars) with at most one set
    (onehot_list's): the interval is one value's (with 0), as pick_row."""
    if len(vals) == 1:
        return vals[0]
    prods = [L.mul(v, b) for v, b in zip(vals, oh)]
    w = L.o.lin(*[(x.w, 1) for x in prods])
    return IV(w, min(0, min(v.lo for v in vals)), max(0, max(v.hi for v in vals)))


def onehot_list(L, x, n):
    """[x == k] for k < n (bits)."""
    return [L.eq(x, k) for k in range(n)]


def dw_site(L, u, X8, pm, nm, G, key):
    """one site's lin_dw terms of one token: q8 of u (n,) against (k, M) from the batch's running max / min, G + q8 x
    X8 (n, in); (G', k, M)."""
    n = u.shape[0]
    M0 = L.maximum(pm, L.neg(nm))
    k = L.relu(L.addk(L.bitlen(M0), -HY.W_BITS))
    kr = k.reshape(1, n)
    u2 = L.fact(L.rshr_v(u.reshape(1, n), kr), -(1 << HY.W_BITS), 1 << HY.W_BITS)
    Mp = L.rshr_v(pm.reshape(1, n), kr)
    Mn = L.neg(L.rshr_v(nm.reshape(1, n), kr))
    M = L.fact(L.maxk(L.maximum(Mp, Mn), 1), 1, 1 << HY.W_BITS)
    au2 = L.absval(u2)
    q0, rem = L.udiv(L.mulc(au2, 127), M, qmax=127)
    h = L.hash(key, np.arange(n).reshape(1, n))
    bump = P.sr_bump(L, h, rem, M)
    q = L.mul(L.fact(L.add(q0, bump), 0, 127), L.sign(u2)).reshape(n)
    ni = X8.shape[0]
    G2 = L.add(G, L.mul(bc(q.reshape(n, 1), (n, ni)), bc(X8.reshape(1, ni), (n, ni))))
    return G2, k, M.reshape(n)


def grad_tail(L, G, k, M, A, cube_sqd=0):
    """lin_dw's tail on one raw row (1, n) with its channel's k, M (scalars)."""
    n = G.shape[1]
    Mc = L.rshr_c(L.mulc(M, cube_sqd), 14) if cube_sqd else M
    z = L.mul(G, bc(Mc.reshape(1, 1), (1, n)))
    sh = L.addk(k, HY.F_GW - A - 24)
    sneg = L.relu(L.neg(sh))
    zr = L.rshr_v(z, sneg.reshape(1, 1)) if sneg.hi > 0 else z
    if sh.hi > 0:
        spos = L.relu(sh)
        zl = L.shl_v(L.clip(z, -(1 << 50), 1 << 50), spos.reshape(1, 1))
        zr = L.select(bc(L.ge(sh, 0).reshape(1, 1), (1, n)), zl, zr)
    return L.satc(L.rdivs(zr, 127))


def sq_limbs(L, G):
    """(sum h^2, sum h l, sum l^2) over |G|'s 16-bit halves (G (1, n), |G| < 2^31)."""
    aG = L.absval(G.reshape(-1))
    h, l_ = L.udiv_c(aG, 1 << 16)
    return stack([L.sumax(L.mul(h, h)), L.sumax(L.mul(h, l_)), L.sumax(L.mul(l_, l_))])


def s2_of(L, A, Bm, C, sh):
    """floor((A 2^32 + Bm 2^17 + C) / 2^sh), 17 < sh <= 32, with Bm split at 2^(sh - 17) so no wire nears 2^62:
    A 2^(32 - sh) + floor(Bm / 2^(sh - 17)) + floor(((Bm mod 2^(sh - 17)) 2^17 + C) / 2^sh)."""
    bh, bl = L.udiv_c(Bm, 1 << (sh - 17))
    low = L.udiv_c(L.add(L.mulc(bl, 1 << 17), C), 1 << sh)[0]
    return L.lin((L.mulc(A, 1 << (32 - sh)), 1), (bh, 1), (low, 1))


# ---------------------------------------------------------------- the tick


def tensor_lists(sh):
    """(wide tensors, C tensors, gains): the rule's slot kinds and the tensors each serves."""
    wide = [n for n, _, _ in sh.mats if not n.endswith('.C')]
    ctens = [n for n, _, _ in sh.mats if n.endswith('.C')]
    return wide, ctens, list(sh.gains)


def tick_fn(sh, B_out=None):
    """the tick's function on (L, port). B_out: a dict that receives build-time bounds (for the tests)."""
    c = sh.cfg
    V, D, NL, H, F, T, N, KVQ = sh.V, sh.D, sh.NL, sh.H, sh.F, sh.T, sh.N, c.KVQ
    DH = sh.DH
    AM = amax(D)
    SQ = HY.sqd(sh.D0)
    mats = {n: (r, cc) for n, r, cc in sh.mats}
    wide, ctens, gains = tensor_lists(sh)
    tb = np.asarray(sh.table)
    W8B = (-127, 127)
    info = B_out if B_out is not None else {}
    lay0 = ML.Layout(sh)
    zsrc = None
    if getattr(sh, 'zunit', False):
        zsrc = {part: ZS.build(part, ROOT / 'build' / 'zunit') for part in ('S', 'U')}
    agent_src = None
    if getattr(sh, 'answer', False):
        assert sh.latent == AG.D.CUT, 'answering: the latent shift is the skill\'s, after block CUT'
        agent_src = AG.sources()

    def fn(L, port):
        out = {}
        reg = {}

        def R_(name, lo, hi, shape=()):
            reg[name] = port('reg.' + name, shape, lo, hi)
            return reg[name]

        # ---------------- registers (the state's scalars; the decode of the previous tick)
        t = R_('t', 0, 1 << 20)
        tau = R_('tau', 0, sh.ticks - 1)
        dom = R_('dom', 0, 1 << 40)
        ZU = bool(getattr(sh, 'zunit', False))
        units = UNITS + (('Z',) if ZU else ())
        en = {u: R_('en.' + u, 0, 1) for u in units}
        Fl, Fpos = R_('F.l', 0, NL - 1), R_('F.pos', 0, T - 1)
        Nall = N + lay0.NA                   # (with the answer rows)
        R_('F.i', 0, Nall - 1)               # (an address only)
        Hi = R_('H.i', 0, Nall - 1)
        Bl, Bpos, Bi = R_('B.l', 0, NL - 1), R_('B.pos', 0, T - 1), R_('B.i', 0, N - 1)
        Di, Dl = R_('DW.i', 0, N - 1), R_('DW.l', 0, NL - 1)
        R_('U.sweep', 0, 1)
        slot_regs = []
        for kind, tens, k in (('w', wide, sh.kw), ('c', ctens, sh.kc)):
            for s in range(k):
                rows = max(mats[n][0] for n in tens)
                slot_regs.append((kind, s, tens, R_(f'U.{kind}{s}.tid', 0, len(tens) - 1),
                                  R_(f'U.{kind}{s}.r', 0, rows - 1), R_(f'U.{kind}{s}.ok', 0, 1)))
                R_(f'U.{kind}{s}.g', 0, sum(mats[n][0] for n in tens) - 1)
        gtid = R_('U.g.tid', 0, len(gains) - 1)
        R_('U.g.ok', 0, 1)
        ANS = bool(getattr(sh, 'answer', False))
        MMAX = 3 if ZU else 2 if ANS else 1          # (the modes: idle, train, answer, fill the buffer)
        mode, traj = R_('mode', 0, MMAX), R_('traj', ML.CAND, ML.NV - 1)
        if ZU:
            zrow, zpos = R_('zrow', 0, 15), R_('zpos', 0, T - 1)
            R_('zctr', 0, 1 << 21)
            R_('zhalf', 0, 1)
            R_('bufoff', 0, 1)
        R_('tpar', 0, 1)
        R_('tparw', 0, 1)
        R_('wver', 0, ML.NV - 1)
        if ANS:
            dmode, aver = R_('dmode', 0, 2), R_('aver', 0, 1)
            for k_ in ('F.ans', 'H.train', 'H.ans', 'A.shiftw'):
                R_(k_, 0, 1)
            R_('A.i', 0, N + lay0.NA - 1)
        viol = {}

        def unit(name):
            L.stage(name)
            viol[name] = len(L.viol)

        # ---------------- S: schedule, keys, decode of tau + 1 (the clip factor is computed in U's stage)
        unit('S')
        t1 = L.addk(t, 1)
        sc = P.sched(L, L.assume(L.addk(t, -sh.t0), 0, 1 << 20) if getattr(sh, 't0', 0) else t, sh.steps, sh.warmup)
        lr = P.scaled(L, sh.lr, sc)
        lrwd = L.udiv_c(lr, HY.WD_DIV)[0]
        c0 = L.mulc(t1, HY.CTR_STRIDE)
        ekey = {(j, w): L.key(sh.se, L.addk(c0, 2 * j + w)) for j in range(4 * NL + 1) for w in (0, 1)}
        rkey = {n: L.key(sh.seed + ((1000 + HY.rule_index(c, n)) << 32), t1) for n in list(mats) + gains}
        # the mode: training ticks advance tau; an idle tick holds it at 0; the judge's request (a protected region the
        # program only reads) takes effect at a step boundary
        mode_req = port('S.mode_req', (1,), 0, MMAX).reshape(())
        tr = L.eq(mode, 1) if MMAX > 1 else mode
        last = L.band(L.eq(tau, sh.ticks - 1), tr)
        tau1 = L.fact(L.mul(L.mul(L.addk(tau, 1), L.bnot(last)), tr), 0, sh.ticks - 1)
        if ZU:      # the fill mode: tau runs over the batch's 640 cells only (the first batch of a run)
            fill = L.eq(mode, 3)
            NC = 16 * T
            lastf = L.band(L.eq(tau, NC - 1), fill)
            tau1 = L.fact(L.lin((tau1, 1), (L.mul(L.mul(L.addk(L.mink(tau, NC - 1), 1), L.bnot(lastf)), fill), 1)),
                          0, sh.ticks - 1)
        if ANS:     # the agent answers: its state machine (tfs/reglu_agent.py), holding while it does not
            an = L.eq(mode, 2)
            alog = port('S.alog', (V,), -I32M, I32M)
            anext, ainfo = AG.agent_part(L, R_, port, agent_src, alog, dmode, an, NL, D)
            out.update({'reg.' + k_: v for k_, v in anext.items()})
            ph1 = anext['a.phase']
            bterms = [(L.eq(mode, 0), 1), (L.band(tr, L.eq(tau1, 0)), 1), (L.band(an, L.eq(ph1, 0)), 1)]
            if ZU:
                bterms.append((L.band(fill, L.eq(tau1, 0)), 1))
            boundary = L.lin(*bterms)
        else:
            boundary = L.eq(tau1, 0)
        mode1 = L.select(boundary, mode_req, mode)
        t_1 = L.add(t, last)
        nxt = decode_gates(L, sh, tau1)
        tr1 = L.eq(mode1, 1) if MMAX > 1 else mode1
        for u in UNITS:
            nxt['en.' + u] = L.mul(nxt['en.' + u], tr1)
        tp = L.udiv_c(t_1, 2)[1]
        nxt.update(mode=mode1, traj=traj, tpar=tp, tparw=L.bnot(tp), wver=traj)
        if ZU:      # the Z unit's next cell: during a step's weight-gradient sweep, the next step's batch (its draws
            # for run step t - t0 + 1, into the other half); in fill mode, this step's (into this half)
            fill1 = L.eq(mode1, 3)
            dT = L.relu(L.addk(tau1, -sh.FB))
            zT = L.band(tr1, L.ge(tau1, sh.FB), L.bnot(L.ge(tau1, sh.FB + 16 * T)))
            zF = L.band(fill1, L.bnot(L.ge(tau1, 16 * T)))
            d = L.fact(L.mink(L.select(fill1, tau1, dT), 16 * T - 1), 0, 16 * T - 1)
            zr, zp = L.udiv_c(d, T)
            rel = L.assume(L.addk(t_1, 1 - sh.t0), 1, 1 << 20)
            nxt.update({'en.Z': L.lin((zT, 1), (zF, 1)), 'zrow': L.fact(zr, 0, 15), 'zpos': zp,
                        'zctr': L.select(fill1, rel, L.addk(rel, 1)), 'zhalf': L.select(fill1, tp, L.bnot(tp)),
                        'bufoff': tp})
            zs = ZS.splice(L, *zsrc['S'], dict(zrow=nxt['zrow'], zpos=nxt['zpos'], zctr=nxt['zctr'],
                                               zF=port('S.zF', (1,), 0, (1 << 32) - 1).reshape(())))
            for k_, v in zs.items():
                out['reg.' + k_] = v
        if ANS:     # the next tick's answer tasks: F on a block phase, H on finish, at the actor's owner-block row
            an1 = L.eq(mode1, 2)
            ansF = L.band(an1, L.ge(ph1, 1), L.bnot(L.ge(ph1, NL + 1)))
            ansH = L.band(an1, L.eq(ph1, NL + 1))
            own, loc = anext['a.ctx_owner'], anext['a.ctx_local']
            beyond = L.band(L.lin((ansF, 1), (ansH, 1)), L.lin((L.ge(own, lay0.owners), 1), (L.ge(loc, lay0.owner_slots), 1)))
            L.viol.append(beyond.reshape(-1))     # (an actor past its owner block: a fault, never another's keys)
            oc, lc_ = L.mink(own, lay0.owners - 1), L.mink(loc, lay0.owner_slots - 1)
            ai = L.fact(L.lin((L.mulc(oc, T), 1), (lc_, 1), (L.const(N), 1)), N, N + lay0.NA - 1)
            nxt['F.l'] = L.select(ansF, L.fact(L.addk(L.mink(L.maxk(ph1, 1), NL), -1), 0, NL - 1), nxt['F.l'])
            nxt['F.pos'] = L.select(ansF, L.fact(lc_, 0, T - 1), nxt['F.pos'])
            nxt['F.i'] = L.select(ansF, ai, nxt['F.i'])
            nxt['H.i'] = L.select(ansH, ai, nxt['H.i'])
            nxt['H.train'] = nxt['en.H']
            nxt['en.F'] = L.lin((nxt['en.F'], 1), (ansF, 1))
            nxt['en.H'] = L.lin((nxt['en.H'], 1), (ansH, 1))
            first = L.band(an1, L.eq(anext['a.at'], 0), L.eq(ph1, 0))
            aver1 = L.select(first, port('S.ptr', (1,), 0, 1).reshape(()), aver)
            nxt.update({'F.ans': ansF, 'H.ans': ansH, 'A.i': ai, 'A.shiftw': L.band(an1, L.eq(ph1, 1)),
                        'aver': aver1, 'dmode': dmode, 'wver': L.select(an1, aver1, traj)})
            if ZU:
                nxt['bufoff'] = L.select(an1, L.const(np.ones((), np.int64)), tp)
            out['A.shift'] = ainfo['delta']
            out['reg.a_stopped'] = L.mul(ainfo['stopped'], an)       # (the phase machine's stop: for the host)
        out['reg.t'], out['reg.tau'] = t_1, tau1
        for k_, v in nxt.items():
            out['reg.' + k_] = v
        lay = lay0

        def affine(spec, regs):
            terms = [(regs[r], c_) for c_, r in spec['terms'] if regs[r].hi != 0 or regs[r].lo != 0]
            return L.addk(L.lin(*terms), spec['const']) if terms else L.const(spec['const'])

        def cond(cd, regs):
            if cd[0] == 'reg':
                return regs[cd[1]]
            if cd[0] == 'not':
                return L.bnot(regs[cd[1]])
            v = regs[cd[1]]
            return {'eq': lambda: L.eq(v, cd[2]), 'lt': lambda: L.bnot(L.ge(v, cd[2])), 'ge': lambda: L.ge(v, cd[2])}[cd[0]]()
        for name, spec in lay.reads.items():
            if spec.get('computed'):
                continue
            out['reg.addr.' + name] = affine(spec, nxt)
            if spec['zp'] is not None:
                out['reg.zp.' + name] = cond(spec['zp'], nxt)
        for name, spec in lay.writes.items():
            out['reg.waddr.' + name] = affine(spec, nxt)
            out['wen.' + name] = L.band(*[cond(cd, reg) for cd in spec['en']]) if len(spec['en']) > 1 else \
                cond(spec['en'][0], reg)

        def lkeys(l_oh, w):
            """the error keys of the four sites of the layer selected by l_oh."""
            return [select_oh(L, [ekey[(4 * l + s, w)] for l in range(NL)], l_oh) for s in range(4)]

        # ---------------- F: the forward of one (token, layer)
        unit('F')
        loh = onehot_list(L, Fl, NL)
        l0 = loh[0]
        lat = loh[sh.latent] if sh.latent is not None else L.zeros(())
        x = port('F.x', (D,), -I32M, I32M)
        ftok = port('F.tok', (), 0, V - 1)
        if ANS:     # (answering: the token the agent chose at begin, latched in its registers)
            ftok = L.select(reg['F.ans'], reg['a.ctx_token'], ftok)
        toh = stack(onehot_list(L, ftok, V))       # (the token's row by its one-hot: no
        E8 = pick_row(L, port('F.E8', (V, D), *W8B), toh)                  # data-dependent address)
        eE = pick_row(L, port('F.eE', (V, 1), 1, E_MAX), toh).reshape(())
        x0 = L.clip(L.rshr_c(L.mul(E8, bc(eE, (D,))), 16), -I32M, I32M)
        xin = L.select(bc(l0, (D,)), x0, x)
        ga, gm = port('F.ga', (D,), -G_MAX, G_MAX), port('F.gm', (D,), -G_MAX, G_MAX)
        Wt = {s: port(f'F.W{s}', (mats[f'0.{s}'][0], mats[f'0.{s}'][1]), *W8B) for s in ('qkv', 'o', 'xy', 'C')}
        et = {s: port(f'F.e{s}', (mats[f'0.{s}'][0],), 1, E_MAX) for s in ('qkv', 'o', 'xy', 'C')}
        h1 = P.inorm(L, xin.reshape(1, D), ga, sh.D0, amax=AM)
        qkv = HP.lin(L, h1['q'], h1['a'], Wt['qkv'], et['qkv'], 20, HY.QKV_MAX).reshape(3 * D)
        cs = port('F.cs', (DH // 2, 2), int(tb.min()), int(tb.max()))
        q = rope1(L, qkv[:D], cs, H, 1, HY.QKV_MAX)
        kk = kvq(L, rope1(L, qkv[D:2 * D], cs, H, 1, HY.QKV_MAX), H, KVQ)
        vv = kvq(L, qkv[2 * D:], H, KVQ)
        KV = (min(kk.lo, vv.lo), max(kk.hi, vv.hi))
        Kw, Vw = port('F.K', (T, D), *KV), port('F.V', (T, D), *KV)
        poh = stack(onehot_list(L, Fpos, T))
        Kw = L.select(bc(poh.reshape(T, 1), (T, D)), bc(kk.reshape(1, D), (T, D)), Kw)
        Vw = L.select(bc(poh.reshape(T, 1), (T, D)), bc(vv.reshape(1, D), (T, D)), Vw)
        keep = stack([L.ge(Fpos, j) for j in range(T)])
        O, pr = attend1(L, q, Kw, Vw, keep, H)
        o8, ao = HP.quant(L, O.reshape(1, D))
        xm = HP.lin(L, o8, ao, Wt['o'], et['o'], 16, I32M, res=xin.reshape(1, D))
        h2 = P.inorm(L, xm, gm, sh.D0, amax=AM)
        pc = HP.lin(L, h2['q'], h2['a'], Wt['xy'], et['xy'], 16, HY.P_MAX)
        c8, ac, nn = HP.codes(L, pc, F)
        xy, axy = HP.pair(L, c8, ac, F)
        x2 = HP.cube(L, xy, axy, Wt['C'], et['C'], xm, sh.D0).reshape(D)
        shift = port('F.shift', (D,), -I32M, I32M)
        raw = L.add(x2, L.mul(shift, bc(lat, (D,))))
        inside = L.band(L.ge(raw, -I32M + 1), L.bnot(L.ge(raw, I32M)))
        mask = L.select(bc(lat, (D,)), inside, L.const(np.ones(D, np.int64)))
        xo = L.clip(raw, -I32M, I32M)
        tape = dict(x0=x0, h1z=h1['z'].reshape(D), h1s=h1['s'].reshape(()), h1r=h1['r'].reshape(()),
                    hq=h1['q'].reshape(D), ha=h1['a'].reshape(()), q=q, p=pr, o8=o8.reshape(D), ao=ao.reshape(()),
                    xm=xm.reshape(D), h2z=h2['z'].reshape(D), h2s=h2['s'].reshape(()), h2r=h2['r'].reshape(()),
                    mq=h2['q'].reshape(D), ma=h2['a'].reshape(()), pc=pc.reshape(2 * F), c8=c8.reshape(2 * F),
                    ac=ac.reshape(2), nn=nn.reshape(2), xy=xy.reshape(F * F), axy=axy.reshape(()), mask=mask,
                    K=kk, V=vv, x=xo)
        for k_, v in tape.items():
            out['F.' + k_] = v
        info['tape'] = {k_: (v.lo, v.hi) for k_, v in tape.items()}

        # ---------------- H: the head of one token
        unit('H')
        xf = port('H.x', (D,), xo.lo, xo.hi)
        gf = port('H.gf', (D,), -G_MAX, G_MAX)
        WE, eEv = port('H.E8', (V, D), *W8B), port('H.eE', (V,), 1, E_MAX)
        tgt = port('H.tgt', (), -1, V - 1)
        hf = P.inorm(L, xf.reshape(1, D), gf, sh.D0, amax=AM)
        logits = HP.lin(L, hf['q'], hf['a'], WE, eEv, 16, I32M)
        keepT = L.ge(tgt, 0)
        dl = L.mul(P.softmax_grad(L, logits, L.relu(tgt).reshape(1)), bc(keepT.reshape(1, 1), (1, V)))
        kh = key_off(L, ekey[(4 * NL, 0)], L.mulc(Hi, V))
        dhh = HP.lin_dx(L, dl, eEv, WE, None, None, key=kh)
        dxh, dgf = P.inorm_bwd(L, xf.reshape(1, D), gf, dhh, hf, sh.D0)
        uE = L.mul(dl.reshape(V), bc(hf['a'].reshape(()), (V,)))
        pmE, nmE = port('H.pm', (V,), 0, uE.hi), port('H.nm', (V,), uE.lo, 0)
        gab = pow2_above(N * max(-dgf.lo, dgf.hi))
        gacc = port('H.gacc', (D,), -gab, gab)
        if ANS:
            out['H.logits'] = logits.reshape(V)
        out.update({'H.dx': dxh.reshape(D), 'H.fq': hf['q'].reshape(D), 'H.uE': uE, 'H.pm': L.maximum(pmE, uE),
                    'H.nm': L.minimum(nmE, uE), 'H.gacc': L.add(gacc, dgf)})
        info['uE'] = (uE.lo, uE.hi)

        # ---------------- B: the backward of one (token, layer)
        unit('B')
        boh = onehot_list(L, Bl, NL)
        blat = boh[sh.latent] if sh.latent is not None else L.zeros(())
        top = boh[NL - 1]
        tp = {k_: port('B.' + k_, v.shape, v.lo, v.hi) for k_, v in tape.items()
              if k_ in ('h1z', 'h1s', 'h1r', 'ha', 'q', 'p', 'ao', 'xm', 'h2z', 'h2s', 'h2r', 'ma', 'pc', 'c8',
                        'ac', 'nn', 'axy', 'mask')}
        bx = port('B.x', (D,), -I32M, I32M)
        dxh_in, dxb_in = port('B.dxh', (D,), -I32M, I32M), port('B.dxb', (D,), -I32M, I32M)
        dx = L.select(bc(top, (D,)), dxh_in, dxb_in)
        dx = L.select(bc(blat, (D,)), L.mul(dx, tp['mask']), dx).reshape(1, D)
        bW = {s: port(f'B.W{s}', Wt[s].shape, *W8B) for s in Wt}
        be = {s: port(f'B.e{s}', et[s].shape, 1, E_MAX) for s in et}
        bga, bgm = port('B.ga', (D,), -G_MAX, G_MAX), port('B.gm', (D,), -G_MAX, G_MAX)
        dk_ = lkeys(boh, 0)
        off = lambda n: L.mulc(Bi, n)  # noqa: E731
        dxy = HP.lin_dx(L, dx, be['C'], bW['C'], None, None, cube_sqd=SQ, key=key_off(L, dk_[3], off(D)))
        uc = L.mul(dx.reshape(D), bc(tp['axy'], (D,)))
        dp = HP.codes_bwd(L, dxy, tp['c8'].reshape(1, 2 * F), tp['ac'].reshape(1, 2), tp['pc'].reshape(1, 2 * F),
                          tp['nn'].reshape(1, 2), F)
        dhm = HP.lin_dx(L, dp, be['xy'], bW['xy'], None, None, key=key_off(L, dk_[2], off(2 * F)))
        ux = L.mul(dp.reshape(2 * F), bc(tp['ma'], (2 * F,)))
        fw2 = dict(s=tp['h2s'].reshape(1), z=tp['h2z'].reshape(1, D), r=tp['h2r'].reshape(1))
        dxb, dgm = P.inorm_bwd(L, tp['xm'].reshape(1, D), bgm, dhm, fw2, sh.D0)
        dx = L.satc(L.add(dx, dxb))
        dO = HP.lin_dx(L, dx, be['o'], bW['o'], None, None, key=key_off(L, dk_[1], off(D)))
        uo = L.mul(dx.reshape(D), bc(tp['ao'], (D,)))
        bK, bV = port('B.K', (T, D), *KV), port('B.V', (T, D), *KV)
        bkeep = stack([L.ge(Bpos, j) for j in range(T)])
        dq, tK, tV = attn_bwd1(L, tp['q'], bK, bV, dO.reshape(D), tp['p'], bkeep, H)
        akb, avb = pow2_above(T * max(-tK.lo, tK.hi)), pow2_above(T * max(-tV.lo, tV.hi))
        aK = L.add(port('B.aK', (T, D), -akb, akb), tK)
        aV = L.add(port('B.aV', (T, D), -avb, avb), tV)
        bpoh = stack(onehot_list(L, Bpos, T))
        dkp = L.satc(L.rshr_c(pick_row(L, aK, bpoh), 12))
        dvp = L.satc(L.rshr_c(pick_row(L, aV, bpoh), 15))
        bcs = port('B.cs', (DH // 2, 2), int(tb.min()), int(tb.max()))
        dqkv = cat([rope1(L, dq, bcs, H, -1), rope1(L, dkp, bcs, H, -1), dvp]).reshape(1, 3 * D)
        dha = HP.lin_dx(L, dqkv, be['qkv'], bW['qkv'], None, None, key=key_off(L, dk_[0], off(3 * D)))
        uq = L.mul(dqkv.reshape(3 * D), bc(tp['ha'], (3 * D,)))
        fw1 = dict(s=tp['h1s'].reshape(1), z=tp['h1z'].reshape(1, D), r=tp['h1r'].reshape(1))
        dxb, dga = P.inorm_bwd(L, bx.reshape(1, D), bga, dha, fw1, sh.D0)
        dx = L.satc(L.add(dx, dxb)).reshape(D)
        ub = {}
        for s, u in (('qkv', uq), ('o', uo), ('xy', ux), ('C', uc)):
            pm, nm = port(f'B.pm{s}', u.shape, 0, u.hi), port(f'B.nm{s}', u.shape, u.lo, 0)
            out[f'B.u{s}'], out[f'B.pm{s}'], out[f'B.nm{s}'] = u, L.maximum(pm, u), L.minimum(nm, u)
            ub[s] = (u.lo, u.hi)
        for g_, dg in (('ga', dga), ('gm', dgm)):
            gb = pow2_above(N * max(-dg.lo, dg.hi))
            out[f'B.g{g_}'] = L.add(port(f'B.g{g_}', (D,), -gb, gb), dg)
        deb = pow2_above(N * I32M)
        boh = stack(onehot_list(L, port('B.tok', (), 0, V - 1), V))
        dEo = L.add(port('B.dE', (V, D), -deb, deb), L.mul(bc(boh.reshape(V, 1), (V, D)), bc(dx.reshape(1, D), (V, D))))
        out.update({'B.dx': dx, 'B.aK': aK, 'B.aV': aV, 'B.dE': dEo})
        info['u'] = ub

        # ---------------- DW: the weight-gradient terms of one (token, layer) (and the head's)
        unit('DW')
        woh = onehot_list(L, Dl, NL)
        wk = lkeys(woh, 1)
        X8 = {'qkv': ('hq', tape['hq']), 'o': ('o8', tape['o8']), 'xy': ('mq', tape['mq']), 'C': ('xy', tape['xy'])}
        Gb = {}
        sites = [(s, ub[s], X8[s][1], mats[f'0.{s}'], wk[j]) for j, s in enumerate(('qkv', 'o', 'xy', 'C'))]
        sites.append(('E', (uE.lo, uE.hi), hf['q'].reshape(D), mats['E'], ekey[(4 * NL, 1)]))
        for s, (ulo, uhi), x8, (rows, cols), key in sites:
            u = port(f'DW.u{s}', (rows,), ulo, uhi)
            xi = port(f'DW.X{s}', (cols,), x8.lo, x8.hi)
            pm, nm = port(f'DW.pm{s}', (rows,), 0, uhi), port(f'DW.nm{s}', (rows,), ulo, 0)
            gb = pow2_above(N * 127 * max(-x8.lo, x8.hi))
            G = port(f'DW.G{s}', (rows, cols), -gb, gb)
            Gb[s] = gb
            G2, k_, M_ = dw_site(L, u, xi, pm, nm, G, key_off(L, key, L.mulc(Di, rows)))
            out[f'DW.G{s}'], out[f'DW.k{s}'], out[f'DW.M{s}'] = G2, k_.reshape(rows), M_
        kb_ = (out['DW.kqkv'].lo, max(out[f'DW.k{s}'].hi for s in ('qkv', 'o', 'xy', 'C', 'E')))

        # ---------------- U: the rule's slots (sweep 0: gradient rows and their squares; sweep 1: the rule)
        unit('U')
        s2b = {}
        for n, (rows, cols) in list(mats.items()) + [(g_, (1, D)) for g_ in gains]:
            per = (cols << 30, cols << 31, cols << 32)
            s2b[n] = [pow2_above(rows * v) for v in per]
        nsl = max(sh.kw, sh.kc)
        S2in = {n: port(f'U.S2.{n}', (nsl if n in mats else 1, 3), 0, max(s2b[n])) for n in s2b}
        S2 = None
        for n in s2b:
            tot = L.sumax(S2in[n].T, axis=-1) if S2in[n].shape[0] > 1 else S2in[n].reshape(3)
            v = s2_of(L, tot[0], tot[1], tot[2], 2 * (HY.F_GW if n in mats else HY.F_GG) - 2 * HY.CLIP_F)
            S2 = v if S2 is None else L.add(S2, v)
        nt = N << HY.CLIP_F
        over = L.ge(S2, nt * nt + 1)
        qg = L.fact(L.udiv(L.const(nt << 16), L.maxk(L.isqrt(S2), 1))[0], 0, 1 << 16)
        gmul = L.select(over, qg, L.const(1 << 16))
        for kind, s, tens, tid, r, ok in slot_regs:
            cols = D if kind == 'w' else F * F
            pre = f'U.{kind}{s}.'
            toh = onehot_list(L, tid, len(tens))
            Gr = port(pre + 'G', (1, cols), -max(Gb.values()), max(Gb.values()))
            kr, Mr = port(pre + 'k', (), *kb_), port(pre + 'M', (), 1, 1 << HY.W_BITS)
            g = grad_tail(L, Gr, kr, Mr, 24 if kind == 'w' else 40, 0 if kind == 'w' else SQ)
            if kind == 'w':
                g = L.satc(L.add(g, L.rshr_c(port(pre + 'dE', (1, D), -deb, deb), 4)))
            S2r = L.add(port(pre + 'S2', (3,), 0, max(max(s2b[n]) for n in tens)), sq_limbs(L, g))
            out[pre + 'S2'] = S2r
            Pm, mm = port(pre + 'P', (1, cols), -HY.QMAX16, HY.QMAX16), port(pre + 'm', (1, cols), -32767, 32767)
            e = port(pre + 'e', (1,), 1, E_MAX)
            nst = dict(r2lo=port(pre + 'r2lo', (1,), 0, M36), r2hi=port(pre + 'r2hi', (1,), 0, M36),
                       c=port(pre + 'c', (), 0, 1 << 32))
            key = key_off(L, select_oh(L, [rkey[n] for n in tens], toh), L.mulc(r, cols))
            Pn, mn, en_, o, _ = HP.srm_update(L, Pm, g, nst, mm, lr, lrwd, gmul, None, t1, e=e, key=key)
            out.update({pre + 'P': Pn, pre + 'm': mn, pre + 'e': en_, pre + 'r2lo': o['r2lo'], pre + 'r2hi': o['r2hi'],
                        pre + 'c': o['c'], pre + 'W8': HP.w8(L, Pn)})
        gtoh = onehot_list(L, gtid, len(gains))
        pre = 'U.g.'
        gab_ = max(pow2_above(N * max(-dgf.lo, dgf.hi)), max(pow2_above(N * max(-d.lo, d.hi)) for d in (dga, dgm)))
        gG = L.satc(port(pre + 'G', (1, D), -gab_, gab_))
        out[pre + 'S2'] = sq_limbs(L, gG)
        gP, gm_ = port(pre + 'P', (1, D), -G_MAX, G_MAX), port(pre + 'm', (1, D), -32767, 32767)
        gst = dict(r2lo=port(pre + 'r2lo', (1,), 0, M36), r2hi=port(pre + 'r2hi', (1,), 0, M36),
                   c=port(pre + 'c', (), 0, 1 << 32))
        gkey = select_oh(L, [rkey[n] for n in gains], gtoh)
        Pn, mn, _, o, _ = HP.srm_update(L, gP, gG, gst, gm_, lr, L.zeros(()), gmul, None, t1, f=16, key=gkey)
        out.update({pre + 'P': L.assume(Pn, -G_MAX, G_MAX), pre + 'm': mn, pre + 'r2lo': o['r2lo'],   # (the gains'
                    pre + 'r2hi': o['r2hi'], pre + 'c': o['c']})

        if ZU:      # ---------------- Z: the labeler and the copy, one buffer cell (tfs/tbuild/z.tern)
            unit('Z')
            zo = ZS.splice(L, *zsrc['U'], {'zrow': zrow, 'zpos': zpos, 'Z.entry': port('Z.entry', (5,), 0, 30),
                                           'Z.ctok': port('Z.ctok', (), 0, V - 1),
                                           'Z.ctgt': port('Z.ctgt', (), -1, V - 1), 'Z.csi': port('Z.csi', (), 0, 31)})
            if 'dom' in zo:
                L.viol.append(zo.pop('dom').reshape(-1))
            out.update(zo)

        # ---------------- dom: each unit's violations count only while the unit is enabled
        L.stage('dom')
        order = ['S', 'F', 'H', 'B', 'DW', 'U'] + (['Z'] if ZU else [])
        ends = [viol[u] for u in order[1:]] + [len(L.viol)]
        total = dom
        for u, a, b in zip(order, [viol[u] for u in order], ends):
            if b > a:
                d = L.sumax(cat([v.reshape(-1) for v in L.viol[a:b]]))
                total = L.add(total, d if u == 'S' else L.mul(d, en[u]))
                out['obs.dom.' + u] = d                 # (the unit's violations, enabled or not: observers)
        out['reg.dom'] = total
        info['regs'] = list(reg)
        return out
    return fn


def decode_gates(L, sh, tau):
    """tfs/reglu_tick_ref.decode in gates for the tick index tau (a wire in [0, ticks]; ticks wraps to 0): the
    enables and the task registers (absent tasks: 0), with each U slot's tensor index, row and validity."""
    T, NL, B_, N = sh.T, sh.NL, sh.B, sh.N
    TL = T * NL
    if tau.hi >= sh.ticks:
        tau = L.mul(tau, L.bnot(L.eq(tau, sh.ticks)))
    o = {}
    inF = L.bnot(L.ge(tau, B_ * TL))
    b, r = L.udiv_c(tau, TL)
    pos, l = L.udiv_c(r, NL)
    o['en.F'] = inF
    o['F.l'], o['F.pos'] = L.mul(l, inF), L.mul(pos, inF)
    o['F.i'] = L.mul(L.lin((L.mulc(b, T), 1), (pos, 1)), inF)
    o['F.i'] = L.fact(o['F.i'], 0, N - 1)
    o['F.pos'] = L.fact(o['F.pos'], 0, T - 1)
    o['F.l'] = L.fact(o['F.l'], 0, NL - 1)
    tm = L.relu(L.addk(tau, -1))
    hb, hr = L.udiv_c(tm, TL)
    hp, hl = L.udiv_c(hr, NL)
    inH = L.band(L.ge(tau, 1), L.bnot(L.ge(tau, B_ * TL + 1)), L.eq(hl, NL - 1))
    o['en.H'] = inH
    o['H.i'] = L.fact(L.mul(L.lin((L.mulc(hb, T), 1), (hp, 1)), inH), 0, N - 1)
    tb_ = L.relu(L.addk(tau, -(TL + 1)))
    bb, br = L.udiv_c(tb_, TL)
    bp, bl = L.udiv_c(br, NL)
    inB = L.band(L.ge(tau, TL + 1), L.bnot(L.ge(tau, sh.FB)))
    o['en.B'] = inB
    o['B.pos'] = L.fact(L.mul(L.lin((L.const(T - 1), 1), (bp, -1)), inB), 0, T - 1)
    o['B.l'] = L.fact(L.mul(L.lin((L.const(NL - 1), 1), (bl, -1)), inB), 0, NL - 1)
    o['B.i'] = L.fact(L.mul(L.lin((L.mulc(bb, T), 1), (L.const(T - 1), 1), (bp, -1)), inB), 0, N - 1)
    td = L.relu(L.addk(tau, -sh.FB))
    inD = L.band(L.ge(tau, sh.FB), L.bnot(L.ge(tau, sh.FB + sh.DW)))
    di, dl = L.udiv_c(td, NL)
    o['en.DW'] = inD
    o['DW.i'] = L.fact(L.mul(di, inD), 0, N - 1)
    o['DW.l'] = L.fact(L.mul(dl, inD), 0, NL - 1)
    tu = L.relu(L.addk(tau, -(sh.FB + sh.DW)))
    inU = L.ge(tau, sh.FB + sh.DW)
    sw = L.ge(tu, sh.Us)
    u = L.fact(L.sub(tu, L.mulc(sw, sh.Us)), 0, sh.Us)
    o['en.U'] = inU
    o['U.sweep'] = L.mul(sw, inU)
    mats = {n: r for n, r, _ in sh.mats}
    wide, ctens, gains = tensor_lists(sh)
    for kind, tens, k in (('w', wide, sh.kw), ('c', ctens, sh.kc)):
        bounds = np.cumsum([0] + [mats[n] for n in tens])
        for s in range(k):
            g = L.lin((L.mulc(u, k), 1), (L.const(s), 1))
            ge = [L.ge(g, int(v)) for v in bounds[1:]]          # g >= end of tensor j
            tid = L.lin(*[(x, 1) for x in ge[:-1]]) if len(ge) > 1 else L.zeros(())
            st_ = L.const(0)
            for j, x in enumerate(ge[:-1]):
                st_ = L.add(st_, L.mulc(x, int(mats[tens[j]])))
            ok = L.band(inU, L.bnot(ge[-1]))
            o[f'U.{kind}{s}.tid'] = L.fact(L.mul(tid, ok), 0, len(tens) - 1)
            o[f'U.{kind}{s}.r'] = L.fact(L.mul(L.sub(g, st_), ok), 0, max(mats[n] for n in tens) - 1)
            o[f'U.{kind}{s}.ok'] = ok
            o[f'U.{kind}{s}.g'] = L.fact(L.mul(g, ok), 0, int(bounds[-1]) - 1)
    gk = L.band(inU, L.bnot(L.ge(u, len(gains))))
    o['U.g.tid'] = L.fact(L.mul(u, gk), 0, len(gains) - 1)
    o['U.g.ok'] = gk
    return o


def tick_circuit(sh, info=None):
    return LazyCircuit(tick_fn(sh, info))


# ---------------------------------------------------------------- the executor's side, against the reference memory


def regs_of(sh, tau):
    """the registers of tick tau (what decode_gates computed at tau - 1)."""
    tasks = TR.decode(sh, tau)
    r = {f'en.{u}': int(u in tasks) for u in UNITS}
    for u, keys in (('F', ('l', 'pos', 'i')), ('H', ('i',)), ('B', ('l', 'pos', 'i')), ('DW', ('i', 'l'))):
        for k in keys:
            r[f'{u}.{k}'] = tasks[u][k] if u in tasks else 0
    U = tasks.get('U')
    r['U.sweep'] = U['sweep'] if U else 0
    wide, ctens, gains = tensor_lists(sh)
    for kind, tens, rows, k in (('w', wide, sh.wide, sh.kw), ('c', ctens, sh.crow, sh.kc)):
        for s in range(k):
            g = U['u'] * k + s if U else 0
            ok = bool(U) and g < len(rows)
            n, rr = rows[g] if ok else (tens[0], 0)
            r[f'U.{kind}{s}.tid'], r[f'U.{kind}{s}.r'], r[f'U.{kind}{s}.ok'] = tens.index(n), rr, int(ok)
            r[f'U.{kind}{s}.g'] = g if ok else 0
    gk = bool(U) and U['u'] < len(gains)
    r['U.g.tid'], r['U.g.ok'] = (U['u'] if gk else 0), int(gk)
    return r, tasks


def dry_run(sh, info=None):
    """an interval-only pass over the tick at a shape: tick_fn runs with no gate forms kept (the builder's parts are
    dropped, so memory stays near the wires' value table), and an interval past the lowering's bound is recorded with
    its site in this file and clamped instead of raised, so one pass lists every site. A clamped interval can hide a
    later one that depends on it: fix and run again until the list is empty. Returns [(line, source, lo, hi)]."""
    import traceback
    from . import reglu_block_ops as BO
    hits, seen = [], set()
    orig = BO.IV.__init__

    def lenient(self, w, lo, hi):
        lo, hi = int(lo), int(hi)
        if lo < -BO.LIM or hi > BO.LIM:
            fr = [f for f in traceback.extract_stack()[:-1] if f.filename.endswith('reglu_tick.py')]
            site = (fr[-1].lineno, fr[-1].line) if fr else (None, None)
            if site not in seen:
                seen.add(site)
                hits.append((*site, lo, hi))
            lo, hi = max(lo, -BO.LIM), min(hi, BO.LIM)
            lo = min(lo, hi)
        orig(self, w, lo, hi)

    class Dropped(list):
        def append(self, x):
            pass
    BO.IV.__init__ = lenient
    try:
        L = Lo()
        L.b.parts = Dropped()
        tick_fn(sh, info)(L, lambda name, shape, lo, hi: IV(L.inputs(int(np.prod(shape))).reshape(shape), lo, hi))
    finally:
        BO.IV.__init__ = orig
    return hits
