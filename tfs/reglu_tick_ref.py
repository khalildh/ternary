"""The tensor reference of the in-circuit learning tick (docs/reglu_incircuit_learn.md): one step of the integer
hybrid's trainer (tern/intref_hybrid.py Trainer.step, the agent's options: srm, clipping, KVQ, the latent shift after a
block, IGNORE targets) taken as a fixed schedule of identical ticks over an addressed memory.

Every tick runs the same units (forward of one (token, layer), the head of one token, backward of one (token, layer),
the weight gradients of one (token, layer), the rule on a few parameter rows); a counter in the state (tau, the tick
within the step) only decides which addresses each unit reads and writes, and whether its writes are kept. A unit's
reads see the memory as it was at the start of the tick; its writes land after the tick. Every unit here works on one
row of the trainer's tensors, with the spec's own integer operations, and the order of the schedule is what makes the
integers equal the batched step's:

- the forward runs window by window, token by token, layer by layer; the backward of window w runs one window behind,
  in reverse token order, top layer first, so each key's dK and dV sums are complete when its own token is reached;
- lin_dw's per-output-channel scale (k = bitlen of the max over all N tokens, M = the max after the shift) needs the
  whole batch: the backward keeps each channel's running max and min of u = dY a, which give k and M exactly
  (rshr is monotone), and a second sweep quantizes u against them and adds q8 x X8 into the raw G;
- the clipping norm needs every final gradient: a third sweep forms each row's gradient (the shift, the rounding
  division by 127, the embedding's scatter) and adds its squares to per-tensor limb sums; the fourth applies the
  rule row by row with the clip factor of those sums.

Python, not tern: it is the spec the gate tick (tfs/reglu_tick.py) is checked against, and it is checked against
intref_hybrid.Trainer (tests/test_reglu_tick.py); tern can't load intref_hybrid.
"""
import numpy as np

from tern import intref as R
from tern import intref_bwd as B
from tern import intref_hybrid as HY
from tern import intref_params as PR
from tern import intref_train as RT
from tern.intref_trainstep import sched
from tern.intref_update import BETA_SHIFT

I64 = np.int64
I32M = HY.I32MAX
ONE = 1 << 16


class Shape:
    """The step's schedule for a Cfg: latent = the layer after which the shift rows are added (None: none);
    kw / kc: the rule's wide-row (width D) and C-row (width F^2) slots per tick (one gain slot)."""

    def __init__(self, cfg, latent=None, kw=2, kc=1, steps=20, warmup=3, lr=HY.LR, seed=1, t0=0):
        """t0: the schedule counts the run's steps from the state's step t0 (the self-improve driver's rate,
        lr sched(t - t0, steps, warmup)); 0: the Trainer's own, sched(t - 1)."""
        self.cfg, self.latent, self.kw, self.kc, self.t0 = cfg, latent, kw, kc, t0
        self.steps, self.warmup, self.lr, self.seed = steps, warmup, lr, seed
        self.V, self.D, self.NL, self.H, self.F, self.T, self.B = cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.T, cfg.B
        self.N, self.DH, self.D0 = cfg.N, cfg.DH, cfg.D0
        self.mats = HY.mat_names(cfg)
        self.gains = HY.gain_names(cfg)
        self.wide = [(n, r) for n, rows, c in self.mats if not n.endswith('.C') for r in range(rows)]
        self.crow = [(n, r) for n, rows, c in self.mats if n.endswith('.C') for r in range(rows)]
        self.Us = max(-(-len(self.wide) // kw), -(-len(self.crow) // kc), len(self.gains))
        self.FB = (self.B + 1) * self.T * self.NL + 1
        self.DW = self.N * self.NL
        self.ticks = self.FB + self.DW + 2 * self.Us
        self.table = HY.rope_table(self.T, self.DH)
        self.se = seed + (1 << 32)

    def ctr_key(self, t1, j, w):
        """the error quantizers' key of site (j, w) at step t1 (Trainer.backward: CTR_STRIDE t + 2 j + w)."""
        return B.prng_key(self.se, HY.CTR_STRIDE * t1 + 2 * j + w)

    def rule_key(self, n, t1):
        return PR.step_key(self.seed + ((1000 + HY.rule_index(self.cfg, n)) << 32), t1)


# ---------------------------------------------------------------- the schedule (what tau selects)


def decode(sh, tau):
    """The units' tasks at tick tau of a step: dict of unit -> task (absent: the unit reads the benign page and its
    writes are dropped)."""
    T, NL, B_ = sh.T, sh.NL, sh.B
    TL = T * NL
    out = {}
    if tau < sh.FB:
        if tau < B_ * TL:
            b, r = divmod(tau, TL)
            pos, l = divmod(r, NL)
            out['F'] = dict(i=b * T + pos, b=b, pos=pos, l=l)
        if 1 <= tau <= B_ * TL and (tau - 1) % NL == NL - 1:
            b, r = divmod(tau - 1, TL)
            out['H'] = dict(i=b * T + r // NL)
        if tau >= TL + 1:
            b, r = divmod(tau - TL - 1, TL)
            pos, l = T - 1 - r // NL, NL - 1 - r % NL
            out['B'] = dict(i=b * T + pos, b=b, pos=pos, l=l, first=(b == 0 and pos == T - 1))
        return out
    tau -= sh.FB
    if tau < sh.DW:
        i, l = divmod(tau, NL)
        out['DW'] = dict(i=i, l=l)
        return out
    tau -= sh.DW
    sweep, u = divmod(tau, sh.Us)
    out['U'] = dict(sweep=sweep, u=u)
    return out


# ---------------------------------------------------------------- memory


def init_memory(sh, tr):
    """The memory of a Trainer between steps: every parameter, the rule's state, the int8 copies the forward reads,
    the step counter; every scratch region (tape, sums) at zero."""
    N, D, NL, H, T, V, F = sh.N, sh.D, sh.NL, sh.H, sh.T, sh.V, sh.F
    M = dict(t=tr.t)
    for n, r, cc in sh.mats + [(g, 1, D) for g in sh.gains]:
        st = tr.st[n]
        M['P/' + n] = st.P.astype(I64).copy()
        M['m/' + n] = st.m.astype(I64).copy()
        M['r2/' + n] = list(st.norm.r2)
        M['c/' + n] = [st.norm.c, st.norm.c]           # (by the step's parity: read c[t % 2], write c[(t + 1) % 2])
        assert st.t == tr.t
        if n in {m for m, _, _ in sh.mats}:
            M['e/' + n] = st.e.astype(I64).copy()
            M['W8/' + n] = HY.w8(st.P)
    z = lambda *s: np.zeros(s, I64)  # noqa: E731
    M.update({'x': z(N, NL + 1, D), 'h1z': z(N, NL, D), 'h1s': z(N, NL), 'h1r': z(N, NL), 'hq': z(N, NL, D),
              'ha': z(N, NL), 'q': z(N, NL, D), 'K': z(NL, N, D), 'Vv': z(NL, N, D), 'p': z(N, NL, H, T),
              'o8': z(N, NL, D), 'ao': z(N, NL), 'xm': z(N, NL, D), 'h2z': z(N, NL, D), 'h2s': z(N, NL),
              'h2r': z(N, NL), 'mq': z(N, NL, D), 'ma': z(N, NL), 'pc': z(N, NL, 2 * F), 'c8': z(N, NL, 2 * F),
              'ac': z(N, NL, 2), 'nn': z(N, NL, 2), 'xy': z(N, NL, F * F), 'axy': z(N, NL), 'mask': z(N, NL, D),
              'fq': z(N, D), 'uE': z(N, V), 'dxh': z(N, D), 'dxb': z(N, D), 'aK': z(NL, T, D), 'aV': z(NL, T, D),
              'uq': z(N, NL, 3 * D), 'uo': z(N, NL, D), 'ux': z(N, NL, 2 * F), 'uc': z(N, NL, D), 'dE': z(V, D)})
    for n, r, cc in sh.mats:
        M.update({'pm/' + n: z(r), 'nm/' + n: z(r), 'G/' + n: z(r, cc), 'k/' + n: z(r), 'M/' + n: z(r),
                  'S2/' + n: z(max(sh.kw, sh.kc), 3)})
    for g in sh.gains:
        M.update({'gacc/' + g: z(D), 'S2/' + g: z(1, 3)})
    M.update(tok=z(N), tgt=z(N), shift=z(N, D))
    return M


def load_batch(M, tok, tgt, shift):
    """The host's write of the step's batch into the buffer (the in-circuit fuzzer and labeler would write it)."""
    M['tok'], M['tgt'] = np.asarray(tok, I64).copy(), np.asarray(tgt, I64).copy()
    M['shift'] = np.asarray(shift, I64).copy()


# ---------------------------------------------------------------- per-row spec operations


def inorm_fw(x, g, n):
    """RT.inorm on rows with the internals the backward recomputes: (q, a, s, z, r)."""
    q, a, _ = RT.inorm(x, g, n)
    s = np.maximum(R.bitlen(np.abs(x).max(axis=-1)) - RT.NORM_BITS, 0)
    z = R.rshr(x, s[..., None])
    ms = (z * z).sum(axis=-1) // n + (RT.EPS2 >> (2 * s))
    r = R.isqrt(ms << (2 * RT.RSQ_FRAC))
    return q, a, s, z, r


def rope1(x, cs, H, sign=1):
    """HY.rope (sign 1, clamped) / rope_bwd (sign -1, satc) of one row x (D,) with its position's table row cs."""
    DH = x.shape[-1] // H
    hd = DH // 2
    v = np.asarray(x, I64).reshape(H, DH)
    c, s = cs[None, :, 0], cs[None, :, 1]
    x1, x2 = v[:, :hd], v[:, hd:]
    if sign > 0:
        o = np.concatenate([HY.rshr(x1 * c - x2 * s, 14), HY.rshr(x1 * s + x2 * c, 14)], axis=-1)
        return HY.clampc(o, HY.QKV_MAX).reshape(-1)
    o = np.concatenate([HY.rshr(x1 * c + x2 * s, 14), HY.rshr(x2 * c - x1 * s, 14)], axis=-1)
    return HY.satc(o).reshape(-1)


def rows_q8(w, key, off):
    """HY.rows_q8 of one row with its global element index off + j (iqerr8's rnd32 over the batch)."""
    m = np.abs(w).max(axis=-1)
    k = np.maximum(R.bitlen(m) - 30, 0)
    w2 = HY.rshr(w, k[:, None])
    m2 = np.abs(w2).max(axis=-1)
    mm = np.maximum(m2, 1)[:, None]
    v = np.abs(w2) * 127
    q0 = v // mm
    rem = v - q0 * mm
    r = B.rnd32(off + np.arange(w.shape[-1]), key)[None, :]
    return np.sign(w2) * (q0 + (r * mm < (rem << 32))), m2, k


def lin_dx1(dY, e, W8, key, off, cube_sqd=0):
    """HY.lin_dx of one row (1, out) whose errors are elements off .. off + out - 1 of the batch's."""
    w = np.asarray(dY, I64) * np.asarray(e, I64)[None, :]
    q, m2, k = rows_q8(w, key, off)
    c = (m2 * cube_sqd + 127 * 32) // (127 * 64) if cube_sqd else ((m2 << 8) + 63) // 127
    acc = HY.mm(q, W8)
    return HY.satc(HY.rshr(acc * c[:, None], (40 - k)[:, None]))


def attend1(q, Kw, Vw, pos, H):
    """HY.attend's row of one query q (D,) over the window's keys Kw, Vw (T, D), keys 0..pos: (O (D,), p (H, T))."""
    T, D = Kw.shape
    DH = D // H
    qh, kh, vh = q.reshape(H, DH), Kw.reshape(T, H, DH).transpose(1, 0, 2), Vw.reshape(T, H, DH).transpose(1, 0, 2)
    S = HY.rshr((kh * qh[:, None, :]).sum(-1) * HY.isq(DH), 23)            # (H, T)
    keep = np.arange(T)[None, :] <= pos
    S = np.where(keep, S, np.iinfo(I64).min // 4)
    mx = S.max(axis=-1, keepdims=True)
    e = np.where(keep, R.iexp(np.where(keep, S - mx, 0)), 0)
    Ss = e.sum(axis=-1, keepdims=True)
    p = HY.qprobs(e, Ss, 15)
    O = HY.rshr((p[:, :, None] * vh).sum(1), 11)                           # (H, DH)
    return HY.clampc(O.reshape(D), I32M), p


def attn_bwd1(q, Kw, Vw, dO, p, pos, H):
    """HY.attn_bwd's part of one query row: dq (D,), and its terms of every key's raw dK (rshr 12) and dV (rshr 15)
    sums (T, D)."""
    T, D = Kw.shape
    DH = D // H
    qh, dh = q.reshape(H, DH), dO.reshape(H, DH)
    kh, vh = Kw.reshape(T, H, DH).transpose(1, 0, 2), Vw.reshape(T, H, DH).transpose(1, 0, 2)
    keep = np.arange(T)[None, :] <= pos
    dP = HY.satc(np.where(keep, HY.rshr((vh * dh[:, None, :]).sum(-1), 12), 0))   # (H, T)
    rd = HY.rshr((p * dP).sum(-1, keepdims=True), 15)
    dS = HY.rshr(p * (dP - rd), 15)
    dS = HY.rshr(dS * HY.isq(DH), 15)
    dq = HY.satc(HY.rshr((dS[:, :, None] * kh).sum(1), 12)).reshape(D)
    tK = (dS[:, :, None] * qh[:, None, :]).transpose(1, 0, 2).reshape(T, D)
    tV = (p[:, :, None] * dh[:, None, :]).transpose(1, 0, 2).reshape(T, D)
    return dq, tK, tV


def dw_scale(pm, nm):
    """lin_dw's (k, M) per output channel from the running max pm >= 0 and min nm <= 0 of u over the batch:
    k = max(0, bitlen(max |u|) - W_BITS), M = max(1, max |rshr(u, k)|) = max(1, rshr(pm, k), -rshr(nm, k))."""
    k = np.maximum(R.bitlen(np.maximum(pm, -nm)) - HY.W_BITS, 0)
    return k, np.maximum(np.maximum(HY.rshr(pm, k), -HY.rshr(nm, k)), 1)


def dw_q8(u, k, M, key, off):
    """lin_dw's SR int8 of one row of u (out,) against (k, M), elements off .. off + out - 1."""
    u2 = HY.rshr(u, k)
    v = np.abs(u2) * 127
    q0 = v // M
    rem = v - q0 * M
    r = B.rnd32(off + np.arange(u.shape[-1]), key)
    return np.sign(u2) * (q0 + (r * M < (rem << 32)))


def dw_final(G, k, M, A, cube_sqd=0):
    """lin_dw's tail on a raw row sum G = q8^T X8: z = G M', the shift k + F_GW - A - 24, rdivs 127, the clip."""
    Mc = HY.rshr(M * cube_sqd, 14) if cube_sqd else M
    z = G * Mc
    s = k + HY.F_GW - A - 24
    z = np.clip(z, -(1 << 50), 1 << 50) << max(s, 0) if s >= 0 else HY.rshr(z, -s)
    return np.clip(B.rdivs(z, 127), -I32M, I32M)


def sq_limbs(G):
    """sum G^2 as three limb sums over |G|'s 16-bit halves: (sum h^2, sum h l, sum l^2)."""
    a = np.abs(np.asarray(G, I64))
    h, lo = a >> 16, a & 0xFFFF
    return np.array([(h * h).sum(), (h * lo).sum(), (lo * lo).sum()], I64)


def s2_of(limbs, shift):
    """floor(sum G^2 / 2^shift) from the limb sums: A 2^(32 - shift) + floor((Bm 2^17 + C) / 2^shift)."""
    A, Bm, C = (int(v) for v in limbs)
    return (A << (32 - shift)) + (((Bm << 17) + C) >> shift)


def srm_row(P, G, m, e, r2, c, key, off, lr, lrwd, gmul, gain):
    """intref_params.update ("srm", lag off, eta 2^16) of one row: the int16 master row with its scale e (gain: a
    Q16 gain vector, e None), its r2, the tensor's c (before this step), the hash index off + j.
    Returns (P', m', e', r2', c')."""
    G = np.asarray(G, I64)
    if gmul != ONE:
        G = (G * gmul + (1 << 15)) >> 16
    n = G.shape[-1]
    msq = (int((G.astype(object) ** 2).sum()) << 8) // n
    r2 = r2 - (r2 >> BETA_SHIFT) + (msq >> BETA_SHIFT)
    c = c - (c >> BETA_SHIFT) + ((1 << 32) >> BETA_SHIFT)
    nz = PR.Normalizer(1)
    nz.r2, nz.c = [r2], c
    (K, S), = nz.mult(ONE)
    z = PR.sat32((G * K) >> S)
    L = lr if gain else min((lr << (16 + 40 - 32)) // int(e), I32M)
    h = B.rnd32(off + np.arange(n), key)
    zq = np.clip((z + 16) >> 5, -32767, 32767)
    m2 = np.clip(m + ((zq - m + ((h >> 16) & 7)) >> 3), -32767, 32767)
    d = (m2 * L) >> 11
    v = (P << 16) - d - ((P * lrwd) >> 16)
    if gain:
        return np.clip((v + (h & 0xFFFF)) >> 16, -I32M, I32M), m2, None, r2, c
    qmax = HY.QMAX16
    up = np.abs(v).max() > (qmax << 16)
    Pn = (v + (h & 0x1FFFF)) >> 17 if up else (v + (h & 0xFFFF)) >> 16
    e = e << 1 if up else e
    pmax = np.abs(Pn).max()
    if not up and 0 < pmax < qmax // 4 + 1 and e > 1:
        Pn, e = Pn << 1, e >> 1
    return np.clip(Pn, -qmax, qmax), m2, e, r2, c


# ---------------------------------------------------------------- the units


class Writes:
    """The tick's writes, applied after every unit has read; each memory cell is written at most once."""

    def __init__(self):
        self.w, self.seen = [], set()

    def __call__(self, region, idx, value):
        key = (region, repr(idx))
        assert key not in self.seen, f'two writes of {key}'
        self.seen.add(key)
        self.w.append((region, idx, value))

    def apply(self, M):
        for region, idx, value in self.w:
            M[region][idx] = value


def unit_F(sh, M, k, W):
    """the forward of token i at layer l (window b, position pos)."""
    c, D, H, l, i, b, pos = sh.cfg, sh.D, sh.H, k['l'], k['i'], k['b'], k['pos']
    tok = int(M['tok'][i])
    if l == 0:
        x = HY.clampc(HY.rshr(M['W8/E'][tok] * M['e/E'][tok], 16), I32M)[None, :]
        W('x', (i, 0), x[0])
    else:
        x = M['x'][i, l][None, :]
    hq, ha, s1, z1, r1 = inorm_fw(x, M[f'P/{l}.ga'].reshape(-1), sh.D0)
    qkv = HY.lin(hq, ha, M[f'W8/{l}.qkv'], M[f'e/{l}.qkv'], 20, HY.QKV_MAX)[0]
    cs = sh.table[pos]
    q = rope1(qkv[:D], cs, H)
    kk = HY.kv_quant(rope1(qkv[D:2 * D], cs, H)[None, :], c)[0]
    vv = HY.kv_quant(qkv[None, 2 * D:], c)[0]
    Kw, Vw = M['K'][l, b * sh.T:(b + 1) * sh.T].copy(), M['Vv'][l, b * sh.T:(b + 1) * sh.T].copy()
    Kw[pos], Vw[pos] = kk, vv                 # (this token's own key: computed in this tick, not yet in memory)
    O, p = attend1(q, Kw, Vw, pos, H)
    o8, ao = HY.quant(O[None, :])
    xm = HY.lin(o8, ao, M[f'W8/{l}.o'], M[f'e/{l}.o'], 16, I32M, res=x)
    mq, ma, s2, z2, r2 = inorm_fw(xm, M[f'P/{l}.gm'].reshape(-1), sh.D0)
    pc = HY.lin(mq, ma, M[f'W8/{l}.xy'], M[f'e/{l}.xy'], 16, HY.P_MAX)
    c8, ac, nn = HY.codes(pc, c)
    xy, axy = HY.pair(c8, ac, c)
    x2 = HY.cube(xy, axy, M[f'W8/{l}.C'], M[f'e/{l}.C'], xm, c)[0]
    if l == sh.latent:
        raw = x2 + M['shift'][i]
        mask = ((raw > -I32M) & (raw < I32M)).astype(I64)
        x2 = HY.clampc(raw, I32M)
    else:
        mask = np.ones(D, I64)
    for name, v in (('h1z', z1[0]), ('h1s', s1[0]), ('h1r', r1[0]), ('hq', hq[0]), ('ha', ha[0]), ('q', q),
                    ('p', p), ('o8', o8[0]), ('ao', ao[0]), ('xm', xm[0]), ('h2z', z2[0]), ('h2s', s2[0]),
                    ('h2r', r2[0]), ('mq', mq[0]), ('ma', ma[0]), ('pc', pc[0]), ('c8', c8[0]), ('ac', ac[0]),
                    ('nn', nn[0]), ('xy', xy[0]), ('axy', axy[0]), ('mask', mask)):
        W(name, (i, l), v)
    W('K', (l, i), kk)
    W('Vv', (l, i), vv)
    W('x', (i, l + 1), x2)


def unit_H(sh, M, k, W, t1):
    """the head of token i: final norm, logits, the masked loss's gradient, dh, the final norm's backward."""
    i, V = k['i'], sh.V
    xf = M['x'][i, sh.NL][None, :]
    gf = M['P/gf'].reshape(-1)
    fq, fa, _, _, _ = inorm_fw(xf, gf, sh.D0)
    logits = HY.lin(fq, fa, M['W8/E'], M['e/E'], 16, I32M)
    _, dl = HY.masked_loss(logits, M['tgt'][i:i + 1])
    dh = lin_dx1(dl, M['e/E'], M['W8/E'], sh.ctr_key(t1, 4 * sh.NL, 0), i * V)
    dx, dg = B.inorm_bwd(xf, gf, dh, sh.D0)
    u = dl[0] * fa[0]
    first = i == 0
    W('dxh', i, dx[0])
    W('fq', i, fq[0])
    W('uE', i, u)
    W('gacc/gf', slice(None), (0 if first else M['gacc/gf']) + dg)
    W('pm/E', slice(None), np.maximum(0 if first else M['pm/E'], u))
    W('nm/E', slice(None), np.minimum(0 if first else M['nm/E'], u))


def unit_B(sh, M, k, W, t1):
    """the backward of token i at layer l (reverse order: each later query of the window already added its terms
    to aK, aV)."""
    c, D, H, F, T, l, i, b, pos = sh.cfg, sh.D, sh.H, sh.F, sh.T, k['l'], k['i'], k['b'], k['pos']
    j = 4 * l
    key = lambda jj: sh.ctr_key(t1, jj, 0)  # noqa: E731
    dx = (M['dxh'] if l == sh.NL - 1 else M['dxb'])[i][None, :]
    if l == sh.latent:
        dx = dx * M['mask'][i, l][None, :]
    S = HY.sqd(sh.D0)
    dxy = lin_dx1(dx, M[f'e/{l}.C'], M[f'W8/{l}.C'], key(j + 3), i * D, cube_sqd=S)
    uc = dx[0] * M['axy'][i, l]
    dp = HY.codes_bwd(dxy, M['c8'][i, l][None], M['ac'][i, l][None], M['pc'][i, l][None], M['nn'][i, l][None], c)
    dhm = lin_dx1(dp, M[f'e/{l}.xy'], M[f'W8/{l}.xy'], key(j + 2), i * 2 * F)
    ux = dp[0] * M['ma'][i, l]
    dxb, dgm = B.inorm_bwd(M['xm'][i, l][None], M[f'P/{l}.gm'].reshape(-1), dhm, sh.D0)
    dx = HY.satc(dx + dxb)
    dO = lin_dx1(dx, M[f'e/{l}.o'], M[f'W8/{l}.o'], key(j + 1), i * D)
    uo = dx[0] * M['ao'][i, l]
    Kw, Vw = M['K'][l, b * T:(b + 1) * T], M['Vv'][l, b * T:(b + 1) * T]
    dq, tK, tV = attn_bwd1(M['q'][i, l], Kw, Vw, dO[0], M['p'][i, l], pos, H)
    reset = pos == T - 1                       # the window's first query: the sums start from the zero page
    aK = (0 if reset else M['aK'][l]) + tK
    aV = (0 if reset else M['aV'][l]) + tV
    dk, dv = HY.satc(HY.rshr(aK[pos], 12)), HY.satc(HY.rshr(aV[pos], 15))
    cs = sh.table[pos]
    dqkv = np.concatenate([rope1(dq, cs, H, -1), rope1(dk, cs, H, -1), dv])[None, :]
    dha = lin_dx1(dqkv, M[f'e/{l}.qkv'], M[f'W8/{l}.qkv'], key(j), i * 3 * D)
    uq = dqkv[0] * M['ha'][i, l]
    dxb, dga = B.inorm_bwd(M['x'][i, l][None], M[f'P/{l}.ga'].reshape(-1), dha, sh.D0)
    dx = HY.satc(dx + dxb)
    first = k['first']
    W('dxb', i, dx[0])
    W('aK', l, aK)
    W('aV', l, aV)
    for name, u, n in (('uq', uq, f'{l}.qkv'), ('uo', uo, f'{l}.o'), ('ux', ux, f'{l}.xy'), ('uc', uc, f'{l}.C')):
        W(name, (i, l), u)
        W('pm/' + n, slice(None), np.maximum(0 if first else M['pm/' + n], u))
        W('nm/' + n, slice(None), np.minimum(0 if first else M['nm/' + n], u))
    W(f'gacc/{l}.gm', slice(None), (0 if first else M[f'gacc/{l}.gm']) + dgm)
    W(f'gacc/{l}.ga', slice(None), (0 if first else M[f'gacc/{l}.ga']) + dga)
    if l == 0:          # (the whole scatter block, the zero page at the step's first token: its row is data)
        dE = np.zeros_like(M['dE']) if first else M['dE'].copy()
        dE[int(M['tok'][i])] += dx[0]
        W('dE', slice(None), dE)


def unit_DW(sh, M, k, W, t1):
    """the weight gradients' terms of token i at layer l (and the head's when l = 0): q8 of u against the batch's
    (k, M), q8 x X8 added into the raw G."""
    i, l = k['i'], k['l']
    j = 4 * l
    sites = [(f'{l}.qkv', M['uq'][i, l], M['hq'][i, l], j), (f'{l}.o', M['uo'][i, l], M['o8'][i, l], j + 1),
             (f'{l}.xy', M['ux'][i, l], M['mq'][i, l], j + 2), (f'{l}.C', M['uc'][i, l], M['xy'][i, l], j + 3)]
    if l == 0:
        sites.append(('E', M['uE'][i], M['fq'][i], 4 * sh.NL))
    for n, u, X8, jj in sites:
        kk, MM = dw_scale(M['pm/' + n], M['nm/' + n])
        q = dw_q8(u, kk, MM, sh.ctr_key(t1, jj, 1), i * u.shape[0])
        W('G/' + n, slice(None), (0 if i == 0 else M['G/' + n]) + q[:, None] * X8[None, :])
        W('k/' + n, slice(None), kk)
        W('M/' + n, slice(None), MM)


def grad_row(sh, M, n, r):
    """row r of matrix n's gradient as the Trainer hands it to the rule (lin_dw's tail; E: + its scatter)."""
    C = n.endswith('.C')
    g = dw_final(M['G/' + n][r], int(M['k/' + n][r]), int(M['M/' + n][r]), 40 if C else 24, HY.sqd(sh.D0) if C else 0)
    if n == 'E':
        g = HY.satc(g + HY.rshr(M['dE'][r], 4))
    return g


def gmul_of(sh, M):
    """clip_gmul from the per-tensor, per-slot limb sums: the matrices' sum G^2 >> 24, the gains' >> 32."""
    S2 = 0
    for n, _, _ in sh.mats:
        S2 += s2_of(M['S2/' + n].sum(axis=0), 2 * HY.F_GW - 2 * HY.CLIP_F)
    for g in sh.gains:
        S2 += s2_of(M['S2/' + g].sum(axis=0), 2 * HY.F_GG - 2 * HY.CLIP_F)
    return HY.clip_of(S2, sh.N)[0]


def unit_U(sh, M, k, W, t1, lr, lrwd):
    """the rule's slots: sweep 0 forms rows' gradients and adds their squares to the tensor's limb sums (the slot's
    own copy); sweep 1 steps the rows with the clip factor of all the sums."""
    sweep, u = k['sweep'], k['u']
    gmul = gmul_of(sh, M) if sweep == 1 else None
    par = t1 % 2
    slots = [(sh.wide, sh.kw, s) for s in range(sh.kw)] + [(sh.crow, sh.kc, s) for s in range(sh.kc)]
    for rows, kk, s in slots:
        g_ = u * kk + s
        if g_ >= len(rows):
            continue
        n, r = rows[g_]
        g = grad_row(sh, M, n, r)
        if sweep == 0:
            first = g_ - kk < 0 or rows[g_ - kk][0] != n
            W('S2/' + n, s, (0 if first else M['S2/' + n][s]) + sq_limbs(g))
            continue
        cols = g.shape[0]
        Pn, mn, en, r2, c = srm_row(M['P/' + n][r], g, M['m/' + n][r], M['e/' + n][r], M['r2/' + n][r],
                                    M['c/' + n][1 - par], sh.rule_key(n, t1), r * cols, lr, lr // HY.WD_DIV, gmul,
                                    False)
        W('P/' + n, r, Pn)
        W('m/' + n, r, mn)
        W('e/' + n, r, en)
        W('r2/' + n, r, r2)
        W('W8/' + n, r, HY.w8(Pn))
        if r == 0:
            W('c/' + n, par, c)
    if u < len(sh.gains):
        n = sh.gains[u]
        g = HY.satc(M['gacc/' + n])
        if sweep == 0:
            W('S2/' + n, 0, sq_limbs(g))
        else:
            Pn, mn, _, r2, c = srm_row(M['P/' + n][0], g, M['m/' + n][0], None, M['r2/' + n][0], M['c/' + n][1 - par],
                                       sh.rule_key(n, t1), 0, lr, 0, gmul, True)
            W('P/' + n, 0, Pn)
            W('m/' + n, 0, mn)
            W('r2/' + n, 0, r2)
            W('c/' + n, par, c)


def tick(sh, M, tau):
    """one tick: every unit with a task reads the memory as it is, then all writes land."""
    t1 = M['t'] + 1
    lr = (sh.lr * sched(t1 - 1 - sh.t0, sh.steps, sh.warmup)) >> 16
    W = Writes()
    tasks = decode(sh, tau)
    if 'F' in tasks:
        unit_F(sh, M, tasks['F'], W)
    if 'H' in tasks:
        unit_H(sh, M, tasks['H'], W, t1)
    if 'B' in tasks:
        unit_B(sh, M, tasks['B'], W, t1)
    if 'DW' in tasks:
        unit_DW(sh, M, tasks['DW'], W, t1)
    if 'U' in tasks:
        unit_U(sh, M, tasks['U'], W, t1, lr, lr // HY.WD_DIV)
    W.apply(M)
    if tau == sh.ticks - 1:
        M['t'] = t1
    return tasks, W


def run_step(sh, M):
    for tau in range(sh.ticks):
        tick(sh, M, tau)


# ---------------------------------------------------------------- the check against the Trainer


def trainer_step(sh, tr, tok, tgt, shift):
    """Trainer.step with the latent shift after layer sh.latent (as tfs/reglu_selfimprove_ref.py's driver step)."""
    tr.t += 1
    t = tr.t
    lat = None if sh.latent is None else {sh.latent: np.asarray(shift, I64)}
    f = tr.forward(np.asarray(tok, I64), np.asarray(tgt, I64), latent=lat)
    G = tr.backward(f, np.asarray(tok, I64), t)
    if not sh.t0:
        return tr.update(G, t)
    rate = (sh.lr * sched(t - 1 - sh.t0, sh.steps, sh.warmup)) >> 16      # (the driver's explicit rate: the Trainer's
    saved = tr.lr, tr.steps, tr.warmup                                     # schedule set to 1 for this step, as
    tr.lr, tr.steps, tr.warmup = rate, t, t                                # tfs/reglu_selfimprove_ref.step)
    try:
        return tr.update(G, t)
    finally:
        tr.lr, tr.steps, tr.warmup = saved


def differ(sh, M, tr):
    """the memory regions that differ from the Trainer's state."""
    bad = [] if M['t'] == tr.t else ['t']
    for n, _, _ in sh.mats + [(g, 1, sh.D) for g in sh.gains]:
        st = tr.st[n]
        if not np.array_equal(M['P/' + n], st.P):
            bad.append('P/' + n)
        if not np.array_equal(M['m/' + n], st.m.astype(I64)):
            bad.append('m/' + n)
        if list(M['r2/' + n]) != list(st.norm.r2):
            bad.append('r2/' + n)
        if M['c/' + n][tr.t % 2] != st.norm.c:
            bad.append('c/' + n)
        if 'e/' + n in M and not np.array_equal(M['e/' + n], st.e):
            bad.append('e/' + n)
    return bad
