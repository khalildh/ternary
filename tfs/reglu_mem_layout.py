"""The addressed memory of the in-circuit learning tick (docs/reglu_incircuit_learn.md, "Addressed memory"): its regions
and every port's binding. A read port reads `len` cells of one region from the cell offset in its address register; a
write port writes them from its address register when its enable output is 1. Every address is affine in the task
registers: sum(coef * reg) + const, computed by the tick's S unit for the next tick (`addr.<port>`, `waddr.<port>`),
as are the zero-page bits (`zp.<port>`: the read sees zeros, how a sum or a running extreme starts over) and the write
enables (`wen.<port>`, from the current tick's registers).

The parameters and their rule state are kept in NV = 5 versions (0, 1: the live double buffer; 2: the candidate;
3, 4: the confirmation replicates); training reads and writes version `traj`. Versions 0 and 1, the RoPE table (ROM)
and the judge's region are protected: the executor refuses any write there and counts a fault.

The layout differs from tfs/reglu_tick_ref.py's memory (one region per tensor kind instead of per tensor, so a rule
slot's port reaches any of its tensors by address); `ref_region` maps the reference memory onto it.

Python: the binding tables of the C executor (tfs/reglu_mem.c, run by tfs/reglu_mem.py) and of the tick's gates.
"""
import numpy as np

from tern import intref_hybrid as HY

NV = 5
LIVE = (0, 1)
CAND = 2
TAPE = (('h1z', 'D'), ('h1s', 1), ('h1r', 1), ('hq', 'D'), ('ha', 1), ('q', 'D'), ('p', 'HT'), ('o8', 'D'), ('ao', 1),
        ('xm', 'D'), ('h2z', 'D'), ('h2s', 1), ('h2r', 1), ('mq', 'D'), ('ma', 1), ('pc', '2F'), ('c8', '2F'),
        ('ac', 2), ('nn', 2), ('xy', 'F2'), ('axy', 1), ('mask', 'D'))
SITES = ('qkv', 'o', 'xy', 'C')
UREG = {'qkv': 'uq', 'o': 'uo', 'xy': 'ux', 'C': 'uc'}
XREG = {'qkv': 'hq', 'o': 'o8', 'xy': 'mq', 'C': 'xy'}


class Layout:
    def __init__(self, sh, owner_slots=40, owners=16, mode_switch='boundary'):
        """owner_slots, owners: the answer mode's K/V blocks (one per actor, a fault beyond either: docs, "The unified
        program"; recorded, not yet allocated: answer mode is not built). mode_switch: 'boundary' (the mode changes
        only at a step boundary, built) or 'co-schedule' (answers on idle units during the DW and U sweeps: not built)."""
        if mode_switch != 'boundary':
            raise NotImplementedError('only mode switches at step boundaries are built')
        self.owner_slots, self.owners, self.mode_switch = owner_slots, owners, mode_switch
        self.sh = sh
        self.answer = bool(getattr(sh, 'answer', False))
        self.zunit = bool(getattr(sh, 'zunit', False))      # the Z units: the buffer in two halves, written in-circuit
        self.zdims = getattr(sh, 'zdims', None)              # (repair table rows, corpus rows): the Z ROMs' sizes
        if self.answer and owner_slots > sh.T:
            raise NotImplementedError('owner blocks wider than the training window')
        V, D, NL, H, F, T, N = sh.V, sh.D, sh.NL, sh.H, sh.F, sh.T, sh.N
        F2 = F * F
        DH = sh.DH
        self.F2 = F2
        self.NA = owners * T if self.answer else 0      # the answer rows: owner o's local position j at N + o T + j
        Nt = N + self.NA
        Nb = Nt + (N if self.zunit else 0)               # the buffer's rows: two halves of N, then the answer rows
        mats = {n: r for n, r, _ in sh.mats}
        self.wide = [n for n, _, _ in sh.mats if not n.endswith('.C')]
        self.ctens = [n for n, _, _ in sh.mats if n.endswith('.C')]
        self.gains = list(sh.gains)
        self.ws, acc = {}, 0
        for n in self.wide:
            self.ws[n] = acc
            acc += mats[n]
        self.RW, self.RC, self.NG = acc, NL * D, len(self.gains)
        self.LS = 3 * D + D + 2 * F                       # wide rows per layer
        self.OFF = {'qkv': 0, 'o': 3 * D, 'xy': 4 * D}
        self.ROWS = {'qkv': 3 * D, 'o': D, 'xy': 2 * F, 'C': D}
        self.tidx = {n: i for i, n in enumerate(self.wide + self.ctens + self.gains)}
        self.NT = len(self.tidx)
        self.nsl = max(sh.kw, sh.kc)
        w = dict(D=D, HT=H * T, **{'2F': 2 * F, 'F2': F2})
        self.tape_w = {k: (w[v] if isinstance(v, str) else v) for k, v in TAPE}
        RW, RC, NG = self.RW, self.RC, self.NG
        R = {}
        for k in ('P', 'm', 'W8'):
            R[k + 'w'] = (NV, RW, D)
            R[k + 'c'] = (NV, RC, F2)
        R.update(Pg=(NV, NG, D), mg=(NV, NG, D), ew=(NV, RW), ec=(NV, RC),
                 **{'r2lo/w': (NV, RW), 'r2hi/w': (NV, RW), 'r2lo/c': (NV, RC), 'r2hi/c': (NV, RC),
                    'r2lo/g': (NV, NG), 'r2hi/g': (NV, NG)}, c=(NV, self.NT, 2))
        self.versioned = set(R)
        R.update(x=(Nt, NL + 1, D), K=(NL, Nt, D), Vv=(NL, Nt, D), fq=(N, D), uE=(N, V), dxh=(N, D), dxb=(N, D),
                 aK=(NL, T, D), aV=(NL, T, D), uq=(N, NL, 3 * D), uo=(N, NL, D), ux=(N, NL, 2 * F), uc=(N, NL, D),
                 dE=(V, D), Gw=(RW, D), Gc=(RC, F2), kw=(RW,), Mw=(RW,), kc=(RC,), Mc=(RC,), gacc=(NG, D),
                 S2w=(len(self.wide), self.nsl, 3), S2c=(len(self.ctens), self.nsl, 3), S2g=(NG, 1, 3),
                 tok=(Nb,), tgt=(Nb,), shift=(Nb, D), rope=(T, DH // 2, 2), judge=(4,), alog=(V,))
        R['pm/E'] = R['nm/E'] = (V,)
        for s in SITES:
            R['pm/' + s] = R['nm/' + s] = (NL * self.ROWS[s],)
        for k, wd in self.tape_w.items():
            R[k] = (Nt, NL, wd)
        self.regions = R
        if self.zunit:          # the Z units' ROMs: the TRAIN repair table, the agent's corpus (tokens, targets, shift index)
            nt, nr = self.zdims
            R.update(zentry=(nt, 5), zctok=(nr, T), zctgt=(nr, T), zcsi=(nr, T))
        self.rom = {'rope'} | ({'zentry', 'zctok', 'zctgt', 'zcsi'} if self.zunit else set())
        self.judge = {'judge'}            # [mode request, reserved...]: the judge's configuration
        self.reads, self.writes = {}, {}
        self._bind()

    def size(self, r):
        return int(np.prod(self.regions[r]))

    def protected(self, r):
        """the protected cell ranges [(a, b)] of region r."""
        if r in self.rom or r in self.judge:
            return [(0, self.size(r))]
        if r in self.versioned:
            per = self.size(r) // NV
            return [(v * per, (v + 1) * per) for v in LIVE]
        return []

    def _vs(self, r):
        return self.size(r) // NV          # a versioned region's cells per version

    def _bind(self):
        sh = self.sh
        V, D, NL, T, N = sh.V, sh.D, sh.NL, sh.T, sh.N
        F2, DH, NG, LS = self.F2, sh.DH, self.NG, self.LS
        rd, wr = self.reads, self.writes

        def R(port, region, terms=(), const=0, zp=None):
            rd[port] = dict(region=region, terms=list(terms), const=int(const), zp=zp)

        def W(port, region, terms=(), const=0, en=()):
            wr[port] = dict(region=region, terms=list(terms), const=int(const), en=list(en))
        tv = lambda r: [(self._vs(r), 'traj')]  # noqa: E731
        wv = lambda r: [(self._vs(r), 'wver')]  # noqa: E731   (the forward's weights: traj, or the pinned live one)
        Nt = N + self.NA
        # ---------------- F
        R('F.x', 'x', [((NL + 1) * D, 'F.i'), (D, 'F.l')])
        R('F.E8', 'W8w', wv('W8w'))
        R('F.eE', 'ew', wv('ew'))
        bo = [(N, 'bufoff')] if self.zunit else []       # (the buffer half; the answer rows follow both halves)
        R('F.tok', 'tok', [(1, 'F.i')] + bo)
        R('F.ga', 'Pg', wv('Pg') + [(2 * D, 'F.l')])
        R('F.gm', 'Pg', wv('Pg') + [(2 * D, 'F.l')], D)
        for p in ('F', 'B'):
            for s in ('qkv', 'o', 'xy'):
                R(f'{p}.W{s}', 'W8w', wv('W8w') + [(LS * D, f'{p}.l')], (V + self.OFF[s]) * D)
                R(f'{p}.e{s}', 'ew', wv('ew') + [(LS, f'{p}.l')], V + self.OFF[s])
            R(f'{p}.WC', 'W8c', wv('W8c') + [(D * F2, f'{p}.l')])
            R(f'{p}.eC', 'ec', wv('ec') + [(D, f'{p}.l')])
            R(f'{p}.cs', 'rope', [(DH, f'{p}.pos')])
            for k, rg in (('K', 'K'), ('V', 'Vv')):
                R(f'{p}.{k}', rg, [(Nt * D, f'{p}.l'), (D, f'{p}.i'), (-D, f'{p}.pos')])
        R('F.shift', 'shift', [(D, 'F.i')] + [(c * D, r) for c, r in bo])
        en = [('reg', 'en.F')]
        W('F.x0', 'x', [((NL + 1) * D, 'F.i')], 0, en + [('eq', 'F.l', 0)])
        W('F.x', 'x', [((NL + 1) * D, 'F.i'), (D, 'F.l')], D, en)
        for k, wd in self.tape_w.items():
            W('F.' + k, k, [(NL * wd, 'F.i'), (wd, 'F.l')], 0, en)
        W('F.K', 'K', [(Nt * D, 'F.l'), (D, 'F.i')], 0, en)
        W('F.V', 'Vv', [(Nt * D, 'F.l'), (D, 'F.i')], 0, en)
        # ---------------- H
        R('H.x', 'x', [((NL + 1) * D, 'H.i')], NL * D)
        R('H.gf', 'Pg', wv('Pg'), (NG - 1) * D)
        R('H.E8', 'W8w', wv('W8w'))
        R('H.eE', 'ew', wv('ew'))
        R('H.tgt', 'tgt', [(1, 'H.i')] + bo)
        h0 = ('eq', 'H.i', 0)
        R('H.pm', 'pm/E', zp=h0)
        R('H.nm', 'nm/E', zp=h0)
        R('H.gacc', 'gacc', (), (NG - 1) * D, zp=h0)
        en = [('reg', 'en.H')] + ([('reg', 'H.train')] if self.answer else [])
        W('H.dx', 'dxh', [(D, 'H.i')], 0, en)
        W('H.fq', 'fq', [(D, 'H.i')], 0, en)
        W('H.uE', 'uE', [(V, 'H.i')], 0, en)
        W('H.pm', 'pm/E', (), 0, en)
        W('H.nm', 'nm/E', (), 0, en)
        W('H.gacc', 'gacc', (), (NG - 1) * D, en)
        # ---------------- B
        first = ('eq', 'B.i', T - 1)
        for k, wd in self.tape_w.items():
            if k not in ('hq', 'o8', 'mq', 'xy'):
                R('B.' + k, k, [(NL * wd, 'B.i'), (wd, 'B.l')])
        R('B.x', 'x', [((NL + 1) * D, 'B.i'), (D, 'B.l')])
        R('B.dxh', 'dxh', [(D, 'B.i')])
        R('B.dxb', 'dxb', [(D, 'B.i')])
        R('B.ga', 'Pg', wv('Pg') + [(2 * D, 'B.l')])
        R('B.gm', 'Pg', wv('Pg') + [(2 * D, 'B.l')], D)
        R('B.aK', 'aK', [(T * D, 'B.l')], zp=('eq', 'B.pos', T - 1))
        R('B.aV', 'aV', [(T * D, 'B.l')], zp=('eq', 'B.pos', T - 1))
        R('B.gga', 'gacc', [(2 * D, 'B.l')], zp=first)
        R('B.ggm', 'gacc', [(2 * D, 'B.l')], D, zp=first)
        for s in SITES:
            R(f'B.pm{s}', 'pm/' + s, [(self.ROWS[s], 'B.l')], zp=first)
            R(f'B.nm{s}', 'nm/' + s, [(self.ROWS[s], 'B.l')], zp=first)
        R('B.dE', 'dE', zp=first)
        R('B.tok', 'tok', [(1, 'B.i')] + bo)
        en = [('reg', 'en.B')]
        W('B.dx', 'dxb', [(D, 'B.i')], 0, en)
        W('B.aK', 'aK', [(T * D, 'B.l')], 0, en)
        W('B.aV', 'aV', [(T * D, 'B.l')], 0, en)
        for s in SITES:
            wd = self.regions[UREG[s]][2]
            W(f'B.u{s}', UREG[s], [(NL * wd, 'B.i'), (wd, 'B.l')], 0, en)
            W(f'B.pm{s}', 'pm/' + s, [(self.ROWS[s], 'B.l')], 0, en)
            W(f'B.nm{s}', 'nm/' + s, [(self.ROWS[s], 'B.l')], 0, en)
        W('B.gga', 'gacc', [(2 * D, 'B.l')], 0, en)
        W('B.ggm', 'gacc', [(2 * D, 'B.l')], D, en)
        W('B.dE', 'dE', (), 0, en + [('eq', 'B.l', 0)])
        # ---------------- DW
        d0 = ('eq', 'DW.i', 0)
        en = [('reg', 'en.DW')]
        for s in SITES:
            wd, xw = self.regions[UREG[s]][2], self.tape_w[XREG[s]]
            R(f'DW.u{s}', UREG[s], [(NL * wd, 'DW.i'), (wd, 'DW.l')])
            R(f'DW.X{s}', XREG[s], [(NL * xw, 'DW.i'), (xw, 'DW.l')])
            R(f'DW.pm{s}', 'pm/' + s, [(self.ROWS[s], 'DW.l')])
            R(f'DW.nm{s}', 'nm/' + s, [(self.ROWS[s], 'DW.l')])
            if s == 'C':
                g = ('Gc', [(D * F2, 'DW.l')], 0)
                k = ('kc', [(D, 'DW.l')], 0)
                m = ('Mc', [(D, 'DW.l')], 0)
            else:
                g = ('Gw', [(LS * D, 'DW.l')], (V + self.OFF[s]) * D)
                k = ('kw', [(LS, 'DW.l')], V + self.OFF[s])
                m = ('Mw', [(LS, 'DW.l')], V + self.OFF[s])
            R(f'DW.G{s}', *g, zp=d0)
            W(f'DW.G{s}', *g, en)
            W(f'DW.k{s}', *k, en)
            W(f'DW.M{s}', *m, en)
        R('DW.uE', 'uE', [(V, 'DW.i')])
        R('DW.XE', 'fq', [(D, 'DW.i')])
        R('DW.pmE', 'pm/E')
        R('DW.nmE', 'nm/E')
        R('DW.GE', 'Gw', zp=d0)
        e0 = en + [('eq', 'DW.l', 0)]
        W('DW.GE', 'Gw', (), 0, e0)
        W('DW.kE', 'kw', (), 0, e0)
        W('DW.ME', 'Mw', (), 0, e0)
        # ---------------- U
        en = [('reg', 'en.U')]
        par_r, par_w = [(1, 'tpar')], [(1, 'tparw')]      # c[t mod 2] read, c[(t + 1) mod 2] written
        for kind, k_, wd, sfx, nbase in (('w', sh.kw, D, 'w', 0), ('c', sh.kc, F2, 'c', len(self.wide))):
            for s in range(k_):
                pre = f'U.{kind}{s}.'
                g, tid, r = pre + 'g', pre + 'tid', pre + 'r'
                ok = [('reg', pre + 'ok')]
                R(pre + 'G', 'G' + sfx, [(wd, g)])
                R(pre + 'k', 'k' + sfx, [(1, g)])
                R(pre + 'M', 'M' + sfx, [(1, g)])
                if kind == 'w':
                    R(pre + 'dE', 'dE', [(D, g)], zp=('ge', g, V))
                R(pre + 'S2', 'S2' + sfx, [(self.nsl * 3, tid)], 3 * s, zp=('lt', r, k_))
                W(pre + 'S2', 'S2' + sfx, [(self.nsl * 3, tid)], 3 * s, en + ok + [('not', 'U.sweep')])
                for q, rg, wq in (('P', 'P' + sfx, wd), ('m', 'm' + sfx, wd), ('W8', 'W8' + sfx, wd),
                                  ('e', 'e' + sfx, 1), ('r2lo', 'r2lo/' + sfx, 1), ('r2hi', 'r2hi/' + sfx, 1)):
                    if q != 'W8':
                        R(pre + q, rg, tv(rg) + [(wq, g)])
                    W(pre + q, rg, tv(rg) + [(wq, g)], 0, en + ok + [('reg', 'U.sweep')])
                R(pre + 'c', 'c', tv('c') + [(2, tid)] + par_r, 2 * nbase)
                W(pre + 'c', 'c', tv('c') + [(2, tid)] + par_w, 2 * nbase, en + ok + [('reg', 'U.sweep'), ('eq', r, 0)])
        pre, ok = 'U.g.', [('reg', 'U.g.ok')]
        R(pre + 'G', 'gacc', [(D, 'U.g.tid')])
        R(pre + 'P', 'Pg', tv('Pg') + [(D, 'U.g.tid')])
        R(pre + 'm', 'mg', tv('mg') + [(D, 'U.g.tid')])
        for q in ('r2lo', 'r2hi'):
            R(pre + q, q + '/g', tv(q + '/g') + [(1, 'U.g.tid')])
        R(pre + 'c', 'c', tv('c') + [(2, 'U.g.tid')] + par_r, 2 * (len(self.wide) + len(self.ctens)))
        W(pre + 'S2', 'S2g', [(3, 'U.g.tid')], 0, en + ok + [('not', 'U.sweep')])
        for q, rg, wq in (('P', 'Pg', D), ('m', 'mg', D), ('r2lo', 'r2lo/g', 1), ('r2hi', 'r2hi/g', 1)):
            W(pre + q, rg, tv(rg) + [(wq, 'U.g.tid')], 0, en + ok + [('reg', 'U.sweep')])
        W(pre + 'c', 'c', tv('c') + [(2, 'U.g.tid')] + par_w, 2 * (len(self.wide) + len(self.ctens)),
          en + ok + [('reg', 'U.sweep')])
        for n in self.wide:
            R(f'U.S2.{n}', 'S2w', (), self.wide.index(n) * self.nsl * 3)
        for n in self.ctens:
            R(f'U.S2.{n}', 'S2c', (), self.ctens.index(n) * self.nsl * 3)
        for n in self.gains:
            R(f'U.S2.{n}', 'S2g', (), self.gains.index(n) * 3)
        # ---------------- S: the judge's mode request and live pointer (read only); the agent's logits
        R('S.mode_req', 'judge')
        if self.answer:
            R('S.ptr', 'judge', (), 1)
            R('S.alog', 'alog')
            W('H.logits', 'alog', (), 0, [('reg', 'en.H'), ('reg', 'H.ans')])
            W('A.shift', 'shift', [(D, 'A.i')], N * D if self.zunit else 0, [('reg', 'A.shiftw')])
        if self.zunit:          # the Z units: the generator's addresses come from its circuit (computed), the writes
            for p, rg in (('Z.entry', 'zentry'), ('Z.ctok', 'zctok'), ('Z.ctgt', 'zctgt'), ('Z.csi', 'zcsi')):
                R(p, rg)
                rd[p]['computed'] = True
            R('S.zF', 'judge', (), 2)
            cell = [(N, 'zhalf'), (T, 'zrow'), (1, 'zpos')]
            en = [('reg', 'en.Z')]
            W('Z.tok', 'tok', cell, 0, en)
            W('Z.tgt', 'tgt', cell, 0, en)
            W('Z.shift', 'shift', [(c * D, r) for c, r in cell], 0, en)

    # ------------------------------------------------------------ the reference memory on this layout
    def ref_region(self, M, r, traj=CAND, out=None):
        """region r's cells from tfs/reglu_tick_ref.py's memory M (versioned regions: version traj; the other versions
        are left as in `out`, or zero)."""
        sh = self.sh
        a = np.zeros(self.regions[r], np.int64) if out is None else out.reshape(self.regions[r]).copy()
        mats = {n: rr for n, rr, _ in sh.mats}
        if r in self.versioned:
            v = a[traj]
            k = r.split('/')[0] if '/' in r else r[:-1]
            kind = r[-1]
            if r == 'c':
                for n, i in self.tidx.items():
                    v[i] = M['c/' + n]
            elif kind in 'wc':
                tens = self.wide if kind == 'w' else self.ctens
                base = self.ws if kind == 'w' else {n: i * sh.D for i, n in enumerate(self.ctens)}
                for n in tens:
                    if k in ('r2lo', 'r2hi'):
                        vals = [(int(x) & M36) if k == 'r2lo' else (int(x) >> 36) for x in M['r2/' + n]]
                    else:
                        vals = M[{'P': 'P/', 'm': 'm/', 'W8': 'W8/', 'e': 'e/'}[k] + n]
                    v[base[n]:base[n] + mats[n]] = np.asarray(vals, np.int64).reshape(v[base[n]:base[n] + mats[n]].shape)
            else:                                               # gains
                for i, n in enumerate(self.gains):
                    if k in ('r2lo', 'r2hi'):
                        x = int(M['r2/' + n][0])
                        v[i] = (x & M36) if k == 'r2lo' else (x >> 36)
                    else:
                        v[i] = np.asarray(M[{'P': 'P/', 'm': 'm/'}[k] + n]).reshape(-1)
            return a
        if r in ('Gw', 'kw', 'Mw'):
            for n in self.wide:
                a[self.ws[n]:self.ws[n] + mats[n]] = M[r[0] + '/' + n]
        elif r in ('Gc', 'kc', 'Mc'):
            for i, n in enumerate(self.ctens):
                a[i * sh.D:(i + 1) * sh.D] = M[r[0] + '/' + n]
        elif r.startswith(('pm/', 'nm/')):
            s = r[3:]
            if s == 'E':
                a[:] = M[r[:3] + 'E']
            else:
                for l in range(sh.NL):
                    a[l * self.ROWS[s]:(l + 1) * self.ROWS[s]] = M[f'{r[:3]}{l}.{s}']
        elif r == 'gacc':
            for i, n in enumerate(self.gains):
                a[i] = M['gacc/' + n]
        elif r in ('S2w', 'S2c'):
            tens = self.wide if r == 'S2w' else self.ctens
            for i, n in enumerate(tens):
                src = M['S2/' + n]
                a[i, :src.shape[0]] = src[:self.nsl]
        elif r == 'S2g':
            for i, n in enumerate(self.gains):
                a[i] = M['S2/' + n]
        elif r == 'rope':
            a[:] = sh.table
        elif r in ('judge', 'alog', 'zentry', 'zctok', 'zctgt', 'zcsi'):
            pass
        elif r in ('K', 'Vv'):
            a[:, :sh.N] = M[r]
        else:
            src = np.asarray(M[r])
            if src.size == a.size:
                a[...] = src.reshape(a.shape)
            else:                   # the training rows (the answer rows follow them)
                a[:sh.N] = src.reshape((sh.N,) + a.shape[1:])
        return a


M36 = (1 << 36) - 1


def addr_of(spec, regs):
    """a binding's cell offset from register values (Python twin of the gates' affine form)."""
    return spec['const'] + sum(c * int(regs[r]) for c, r in spec['terms'])


def cond_of(cond, regs):
    k = cond[0]
    if k == 'reg':
        return int(regs[cond[1]]) == 1
    if k == 'not':
        return int(regs[cond[1]]) == 0
    v = int(regs[cond[1]])
    return {'eq': v == cond[2], 'lt': v < cond[2], 'ge': v >= cond[2]}[k]


del HY
