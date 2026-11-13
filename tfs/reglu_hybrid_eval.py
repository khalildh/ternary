"""Measurements for the integer hybrid's training step in gates (docs/reglu_learn.md, "The integer hybrid's training
step"):

    parts   each lowered component against its tern/intref_hybrid.py function on random inputs over several seeds, its
            gate count at a few sizes
    block   the composed step against intref_hybrid.Trainer for k steps over several seeds; gates by stage and kind,
            state size
    export  the composed program and its ticks' states for wire_stark (tfs/reglu_stark_export.py's format)

Python, not tern: it drives the Python lowering and the Python spec.
"""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from tern import intref_bwd as B
from tern import intref_hybrid as HY
from tern import intref_params as PR
from tern import intref_train as RT
from tern import intref_trainstep as TS
from . import reglu_block_parts as P
from . import reglu_hybrid_parts as HP
from .reglu_block import Circuit
from .reglu_learn import gate_kinds

I31 = (1 << 31) - 1
M36 = (1 << 36) - 1
G_MAX = 1 << 20           # the gains' domain: |g| <= 16 real (intref_hybrid.Cfg's proofs: |g| < 2^4)
E_MAX = HY.E_MAX - 1      # row scales (the Trainer raises at 2^29)
SEED = 3
O_MAX = 1 << 27         # the attention output's range at these shapes (|O| <= T 2^15 2^20 / 2^11; quant's input)


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (1 << 20)


def amax_of(n, gmax=G_MAX):
    """a <= sqrt(n) max|g| 2^8 / 127 (m / rms <= sqrt(n) |g|), twice for the roundings."""
    return ((math_isqrt(n) + 1) * gmax << 9) // 127


def math_isqrt(n):
    import math
    return math.isqrt(n)


def hcfg(V=5, D=4, H=2, F=2, T=3):
    return HY.Cfg(V, D, 1, H, F, 1, 1, T)


def rnd_master(rng, shape):
    return rng.integers(-HY.QMAX16, HY.QMAX16 + 1, shape)


def rnd_e(rng, n):
    return rng.integers(1 << int(rng.integers(18, 23)), 1 << int(rng.integers(23, 29)), n)


def rnd_grad(rng, shape, hi=31):
    return rng.integers(-(1 << int(rng.integers(1, hi))), 1 << int(rng.integers(1, hi)), shape)


def unit_a(rng, n):
    return rng.integers(0, 1 << int(rng.integers(8, 23)), n)


# ---------------------------------------------------------------- the parts


def part_embed(N, D, V):
    """the embedding: x0 = rshr(E8[tok] e[tok], 16), and its part of E's gradient."""
    ports = [('tok', (N,), 0, V - 1), ('P', (V, D), -HY.QMAX16, HY.QMAX16), ('e', (V,), 1, E_MAX),
             ('GE', (V, D), -I31, I31), ('dx', (N, D), -I31, I31)]

    def fn(L, i):
        oh = P.onehot_tokens(L, i['tok'], V)
        x0, _ = P.iembed(L, HP.w8(L, i['P']), i['e'], oh)
        return dict(x0=x0, G=HP.embed_grad(L, i['GE'], oh, i['dx']))

    def case(rng):
        tok, Pm, e = rng.integers(0, V, N), rnd_master(rng, (V, D)), rnd_e(rng, V)
        GE, dx = rnd_grad(rng, (V, D)), rnd_grad(rng, (N, D))
        dEin = np.zeros((V, D), np.int64)
        np.add.at(dEin, tok, dx)
        return (dict(tok=tok, P=Pm, e=e, GE=GE, dx=dx),
                dict(x0=HY.embed(HY.w8(Pm), e, tok), G=HY.satc(GE + HY.rshr(dEin, 4))))
    return ports, fn, case


def part_norm(N, D):
    """RMSNorm forward and backward in the hybrid's domain (intref_train.inorm, intref_bwd.inorm_bwd, n = D0 = D)."""
    ports = [('x', (N, D), -I31, I31), ('g', (D,), -G_MAX, G_MAX), ('dy', (N, D), -I31, I31)]

    def fn(L, i):
        h = P.inorm(L, i['x'], i['g'], D, amax=amax_of(D))
        dx, dg = P.inorm_bwd(L, i['x'], i['g'], i['dy'], h, D)
        return dict(q=h['q'], a=h['a'], dx=dx, dg=L.satc(dg))

    def case(rng):
        x = rng.integers(-(1 << int(rng.integers(0, 31))), 1 << int(rng.integers(0, 31)), (N, D))
        g = rng.integers(-G_MAX, G_MAX + 1, D) if rng.random() < .5 else rng.integers(1 << 14, 1 << 17, D)
        dy = rnd_grad(rng, (N, D))
        q, a, _ = RT.inorm(x, g, D)
        dx, dg = B.inorm_bwd(x, g, dy, D)
        return dict(x=x, g=g, dy=dy), dict(q=q, a=a, dx=dx, dg=HY.satc(dg))
    return ports, fn, case


def part_attn(T, D, H):
    """attention: qkv = lin(h, Wqkv) (Q12, clamped), RoPE, ternary k^ / v^, the causal integer softmax, O; backward:
    attn_bwd, rope_bwd (straight through the ternary quantizers), dqkv."""
    cfg = hcfg(5, D, H, 2, T)
    table = HY.rope_table(T, D // H)
    pos = np.arange(T)
    ports = [('hq', (T, D), -127, 127), ('ha', (T,), 0, amax_of(D)), ('P', (3 * D, D), -HY.QMAX16, HY.QMAX16),
             ('e', (3 * D,), 1, E_MAX), ('dO', (T, D), -I31, I31)]

    def fn(L, i):
        qkv = HP.lin(L, i['hq'], i['ha'], HP.w8(L, i['P']), i['e'], 20, HY.QKV_MAX)
        q = P.irope(L, qkv[:, :D], pos, H, table, lim=HY.QKV_MAX)
        k = HP.ternary(L, P.irope(L, qkv[:, D:2 * D], pos, H, table, lim=HY.QKV_MAX), H)
        v = HP.ternary(L, qkv[:, 2 * D:], H)
        O, Pm = P.attend(L, q, k, v, H, fh=12)
        dq, dk, dv = P.iattn_bwd(L, q, k, v, i['dO'], Pm, H, fh=12)
        dq, dk = P.irope(L, dq, pos, H, table, sign=-1), P.irope(L, dk, pos, H, table, sign=-1)
        return dict(O=O, dqkv=cat_([dq, dk, dv]))

    def case(rng):
        hq, ha = rng.integers(-127, 128, (T, D)), unit_a(rng, T)
        Pm, e = rnd_master(rng, (3 * D, D)), rnd_e(rng, 3 * D)
        dO = rnd_grad(rng, (T, D))
        qkv = HY.lin(hq, ha, HY.w8(Pm), e, 20, HY.QKV_MAX)
        q, k = HY.rope(qkv[:, :D], cfg, table), HY.rope(qkv[:, D:2 * D], cfg, table)
        k, v = HY.kv_quant(k, cfg), HY.kv_quant(qkv[:, 2 * D:], cfg)
        O = HY.attend(q, k, v, cfg)
        dq, dk, dv = HY.attn_bwd(q, k, v, dO, cfg)
        dq, dk = HY.rope_bwd(dq, cfg, table), HY.rope_bwd(dk, cfg, table)
        return dict(hq=hq, ha=ha, P=Pm, e=e, dO=dO), dict(O=O, dqkv=np.concatenate([dq, dk, dv], -1))
    return ports, fn, case


def cat_(xs):
    from .reglu_block_ops import cat
    return cat(xs, 1)


def part_lin(N, out, inp):
    """a matrix (o, or any lin of int8 rows): quant of its input, lin with the residual, and its backward lin_dx,
    lin_dw (the error quantizers' streams at a wire step counter)."""
    se = SEED + (1 << 32)
    ports = [('v', (N, inp), -O_MAX, O_MAX), ('P', (out, inp), -HY.QMAX16, HY.QMAX16), ('e', (out,), 1, E_MAX),
             ('res', (N, out), -I31, I31), ('dY', (N, out), -I31, I31), ('t', (), 1, 1 << 20)]

    def fn(L, i):
        q8, a = HP.quant(L, i['v'])
        W8 = HP.w8(L, i['P'])
        ctr = L.addk(L.mulc(i['t'], 256), 2)
        y = HP.lin(L, q8, a, W8, i['e'], 16, I31, res=i['res'])
        dx = HP.lin_dx(L, i['dY'], i['e'], W8, se, ctr)
        G = HP.lin_dw(L, i['dY'], a, q8, 24, se, L.addk(ctr, 1))
        return dict(q8=q8, a=a, y=y, dx=dx, G=G)

    def case(rng):
        v = rnd_grad(rng, (N, inp), 28)
        if rng.random() < .2:
            v[0] = 0
        Pm, e, t = rnd_master(rng, (out, inp)), rnd_e(rng, out), int(rng.integers(1, 1 << 20))
        res, dY = rnd_grad(rng, (N, out)), rnd_grad(rng, (N, out))
        q8, a = HY.quant(v)
        W8 = HY.w8(Pm)
        return (dict(v=v, P=Pm, e=e, res=res, dY=dY, t=t),
                dict(q8=q8, a=a, y=HY.lin(q8, a, W8, e, 16, I31, res=res),
                     dx=HY.lin_dx(dY, e, W8, se, 256 * t + 2), G=HY.lin_dw(dY, a, q8, 24, se, 256 * t + 3)))
    return ports, fn, case


def part_ffn(N, D, F):
    """the triadic FFN: p = lin(hm, Wxy) (Q16, clamped), the codes, the pair code, the cube with the residual;
    backward: dXY = lin_dx through C (sqrt(D)), dC = lin_dw (A = 40), the codes' and the l2 norm's backward, dhm and
    dWxy."""
    cfg = hcfg(5, D, 2, F, N)
    S = HY.sqd(D)
    se = SEED + (1 << 32)
    ports = [('hq', (N, D), -127, 127), ('ha', (N,), 0, amax_of(D)), ('Pxy', (2 * F, D), -HY.QMAX16, HY.QMAX16),
             ('exy', (2 * F,), 1, E_MAX), ('PC', (D, F * F), -HY.QMAX16, HY.QMAX16), ('eC', (D,), 1, E_MAX),
             ('xm', (N, D), -I31, I31), ('dx', (N, D), -I31, I31), ('t', (), 1, 1 << 20)]

    def fn(L, i):
        Wxy, WC = HP.w8(L, i['Pxy']), HP.w8(L, i['PC'])
        p = HP.lin(L, i['hq'], i['ha'], Wxy, i['exy'], 16, HY.P_MAX)
        c8, ac, nn = HP.codes(L, p, F)
        xy, axy = HP.pair(L, c8, ac, F)
        x = HP.cube(L, xy, axy, WC, i['eC'], i['xm'], D)
        ctr = L.addk(L.mulc(i['t'], 256), 6)
        dxy = HP.lin_dx(L, i['dx'], i['eC'], WC, se, ctr, cube_sqd=S)
        GC = HP.lin_dw(L, i['dx'], axy, xy, 40, se, L.addk(ctr, 1), cube_sqd=S)
        dp = HP.codes_bwd(L, dxy, c8, ac, p, nn, F)
        ctr2 = L.addk(L.mulc(i['t'], 256), 4)
        dhm = HP.lin_dx(L, dp, i['exy'], Wxy, se, ctr2)
        Gxy = HP.lin_dw(L, dp, i['ha'], i['hq'], 24, se, L.addk(ctr2, 1))
        return dict(p=p, x=x, dxy=dxy, GC=GC, dp=dp, dhm=dhm, Gxy=Gxy)

    def case(rng):
        hq, ha = rng.integers(-127, 128, (N, D)), unit_a(rng, N)
        Pxy, exy, PC, eC = rnd_master(rng, (2 * F, D)), rnd_e(rng, 2 * F), rnd_master(rng, (D, F * F)), rnd_e(rng, D)
        xm, dx, t = rnd_grad(rng, (N, D)), rnd_grad(rng, (N, D)), int(rng.integers(1, 1 << 20))
        Wxy, WC = HY.w8(Pxy), HY.w8(PC)
        p = HY.lin(hq, ha, Wxy, exy, 16, HY.P_MAX)
        c8, ac, nn = HY.codes(p, cfg)
        xy, axy = HY.pair(c8, ac, cfg)
        x = HY.cube(xy, axy, WC, eC, xm, cfg)
        dxy = HY.lin_dx(dx, eC, WC, se, 256 * t + 6, cube_sqd=S)
        GC = HY.lin_dw(dx, axy, xy, 40, se, 256 * t + 7, cube_sqd=S)
        dp = HY.codes_bwd(dxy, c8, ac, p, nn, cfg)
        return (dict(hq=hq, ha=ha, Pxy=Pxy, exy=exy, PC=PC, eC=eC, xm=xm, dx=dx, t=t),
                dict(p=p, x=x, dxy=dxy, GC=GC, dp=dp, dhm=HY.lin_dx(dp, exy, Wxy, se, 256 * t + 4),
                     Gxy=HY.lin_dw(dp, ha, hq, 24, se, 256 * t + 5)))
    return ports, fn, case


def part_head(N, D, V):
    """the tied head: logits = lin(hf, E) (Q16), the loss gradient (p - onehot, Q24), dh and E's head gradient."""
    se = SEED + (1 << 32)
    ports = [('fq', (N, D), -127, 127), ('fa', (N,), 0, amax_of(D)), ('P', (V, D), -HY.QMAX16, HY.QMAX16),
             ('e', (V,), 1, E_MAX), ('tgt', (N,), 0, V - 1), ('t', (), 1, 1 << 20)]

    def fn(L, i):
        E8 = HP.w8(L, i['P'])
        lg = HP.lin(L, i['fq'], i['fa'], E8, i['e'], 16, I31)
        dl = P.softmax_grad(L, lg, i['tgt'])
        ctr = L.addk(L.mulc(i['t'], 256), 8)
        return dict(lg=lg, dl=dl, dh=HP.lin_dx(L, dl, i['e'], E8, se, ctr),
                    G=HP.lin_dw(L, dl, i['fa'], i['fq'], 24, se, L.addk(ctr, 1)))

    def case(rng):
        fq, fa = rng.integers(-127, 128, (N, D)), unit_a(rng, N)
        Pm, e, tgt, t = rnd_master(rng, (V, D)), rnd_e(rng, V), rng.integers(0, V, N), int(rng.integers(1, 1 << 20))
        E8 = HY.w8(Pm)
        lg = HY.lin(fq, fa, E8, e, 16, I31)
        dl = HY.masked_loss(lg, tgt)[1]
        return (dict(fq=fq, fa=fa, P=Pm, e=e, tgt=tgt, t=t),
                dict(lg=lg, dl=dl, dh=HY.lin_dx(dl, e, E8, se, 256 * t + 8), G=HY.lin_dw(dl, fa, fq, 24, se, 256 * t + 9)))
    return ports, fn, case


def part_clip(shapes):
    """the clipping norm: gmul of the matrices' and the gains' gradients (Trainer.clip_gmul), N = 3 rows."""
    N = 3
    ports = [(f'm{j}', s, -I31, I31) for j, s in enumerate(shapes[:-1])] + [('g', shapes[-1], -I31, I31)]

    def fn(L, i):
        gm, S2 = HP.clip_gmul(L, N, [i[f'm{j}'] for j in range(len(shapes) - 1)], [i['g']])
        return dict(gmul=gm, S2=S2)

    def case(rng):
        vals = {f'm{j}': rnd_grad(rng, s, 32 if rng.random() < .3 else 22) for j, s in enumerate(shapes[:-1])}
        vals['g'] = rnd_grad(rng, shapes[-1], 32 if rng.random() < .3 else 26)
        if rng.random() < .2:
            vals['m0'][0, 0] = I31
        G = {f'x{j}': vals[f'm{j}'] for j in range(len(shapes) - 1)}
        S2 = sum(int((g.astype(object) ** 2).sum()) >> 24 for g in G.values()) + \
            (int((vals['g'].astype(object) ** 2).sum()) >> 32)
        gm, _ = HY.clip_of(S2, N)
        return vals, dict(gmul=gm, S2=S2)
    return ports, fn, case


PARTS = dict(embed=part_embed, norm=part_norm, attn=part_attn, lin=part_lin, ffn=part_ffn, head=part_head,
             clip=part_clip)


def check_part(name, args, trials, seed):
    ports, fn, case = PARTS[name](*args)
    c = Circuit(ports, fn)
    rng = np.random.default_rng(seed)
    bad = 0
    for _ in range(trials):
        vals, ref = case(rng)
        o = c.run(vals)
        miss = [k for k, v in ref.items() if not np.array_equal(o[k], np.asarray(v).reshape(o[k].shape))]
        if o['dom'] or miss:
            bad += 1
            if bad == 1:
                print(name, args, 'mismatch', miss, 'dom', int(o['dom']), flush=True)
    return c, bad


def check_srm(g, n, emb, runs, steps, seed):
    """the srm rule (intref_params.update, lag off) for a matrix (rows with scales e, int16 masters, weight decay) or
    a gain vector (Q16, one group), over several steps with its state carried."""
    sd = 12345 + (1003 << 32)
    lim = HY.QMAX16 if emb else I31
    ports = [('P', (g, n), -lim, lim), ('G', (g, n), -I31, I31), ('m', (g, n), -32767, 32767), ('r2lo', (g,), 0, M36),
             ('r2hi', (g,), 0, M36), ('c', (), 0, 1 << 32), ('lr', (), 0, HY.LR), ('lrwd', (), 0, HY.LR // 10),
             ('gmul', (), 0, 1 << 16), ('t', (), 1, 1 << 20)] + ([('e', (g,), 1, E_MAX)] if emb else [])

    def fn(L, i):
        Pn, mn, e, st, _ = HP.srm_update(L, i['P'], i['G'], dict(r2lo=i['r2lo'], r2hi=i['r2hi'], c=i['c']), i['m'],
                                         i['lr'], i['lrwd'], i['gmul'], sd, i['t'], f=None if emb else 16,
                                         e=i['e'] if emb else None)
        return dict(P=Pn, m=mn, **st, **({'e': e} if emb else {}))
    c = Circuit(ports, fn)
    rng = np.random.default_rng(seed)
    bad = steps_done = ups = downs = 0
    for r in range(runs):
        if emb:
            st = PR.ParamState(rnd_master(rng, (g, n)), sd, 'srm', e=rnd_e(rng, g), qmax=HY.QMAX16, ebits=40)
            if g >= 2 and r % 2:                     # rows that renormalize: one small (its scale halves) and one at
                st.P[0] = rng.integers(-2000, 2001, n)   # the bound pushed out (its scale doubles)
                st.P[1] = HY.QMAX16
                st.e[:2] = rng.integers(1 << 10, 1 << 16, 2)
        else:
            st = PR.ParamState(rng.integers(1 << 14, 1 << 17, (g, n)), sd, 'srm', f=16)
        for step in range(steps):
            G = rng.integers(-(1 << int(rng.integers(0, 32))) + 1, 1 << int(rng.integers(0, 32)), (g, n))
            if emb and g >= 2 and r % 2:
                G[1] = -np.abs(G[1]) - (1 << 20)
            if step == 3:
                G[:] = 0
            if step == 5:
                G[0, 0], G[-1, -1] = I31, -I31
            lr = int(rng.integers(0, HY.LR + 1))
            lrwd = lr // 10 if emb else 0
            gmul = 1 << 16 if step % 2 else int(rng.integers(1, 1 << 16))
            vals = dict(P=st.P, G=G, m=st.m, r2lo=[x & M36 for x in st.norm.r2], r2hi=[x >> 36 for x in st.norm.r2],
                        c=st.norm.c, lr=lr, lrwd=lrwd, gmul=gmul, t=st.t + 1, **({'e': st.e} if emb else {}))
            o = c.run(vals)
            PR.update(st, G, lr, lrwd, lag=False, gmul=gmul)
            steps_done += 1
            ok = np.array_equal(o['P'].ravel(), st.P.ravel()) and np.array_equal(o['m'].ravel(), st.m.ravel()) and \
                o['c'] == st.norm.c and o['dom'] == 0 and \
                all(int(a) + (int(b) << 36) == int(x) for a, b, x in zip(o['r2lo'], o['r2hi'], st.norm.r2)) and \
                (not emb or np.array_equal(o['e'], st.e))
            if not ok and bad == 0:
                print('srm mismatch', (g, n, emb), 'run', r, 'step', step, flush=True)
            bad += not ok
        if emb:
            ups, downs = ups + st.n_up, downs + st.n_down
    return c, bad, steps_done, (ups, downs) if emb else None


def check_sched(total, warm):
    c = Circuit([('s', (), 0, 1 << 20)], lambda L, i: dict(sc=P.sched(L, i['s'], total, warm)))
    ss = list(range(0, total + 30)) + [1 << 19]
    return c, sum(int(c.run(dict(s=s))['sc']) != TS.sched(s, total, warm) for s in ss), len(ss)


SIZES = dict(embed=[(3, 4, 5), (4, 4, 8), (3, 8, 5)], norm=[(3, 4), (4, 4), (3, 8)],
             attn=[(3, 4, 2), (4, 4, 2), (3, 8, 2)], lin=[(3, 4, 4), (4, 4, 4), (3, 8, 4)],
             ffn=[(3, 4, 2), (4, 4, 2), (3, 4, 3)], head=[(3, 4, 5), (4, 4, 5), (3, 4, 8)],
             clip=[([(5, 4), (12, 4), (4, 4), (4, 4), (4, 4), (12,)],), ([(5, 4), (4, 4), (8,)],), ([(3, 3), (4,)],)])


def parts(args):
    out = {}
    for name, szs in SIZES.items():
        if args.only and name not in args.only.split(','):
            continue
        rows = []
        for i, a in enumerate(szs):
            t0 = time.time()
            c, bad = check_part(name, a, args.trials if i == 0 else max(5, args.trials // 4), args.seed + i)
            rows.append(dict(size=str(a), gates=c.gates, bad=bad, kinds=gate_kinds(c.net)))
            print(name, a, 'gates', c.gates, 'bad', bad, f'{time.time() - t0:.1f}s', flush=True)
        out[name] = rows
    if not args.only or 'srm' in args.only:
        rows = []
        for g, n, emb in ((1, 4, False), (1, 12, False), (4, 4, True), (5, 4, True), (12, 4, True)):
            c, bad, k, ud = check_srm(g, n, emb, args.runs, args.steps, args.seed)
            rows.append(dict(size=[g, n], matrix=emb, gates=c.gates, bad=bad, steps=k, renorm=ud))
            print('srm', (g, n, emb), c.gates, 'bad', bad, 'of', k, 'up/down', ud, flush=True)
        out['srm'] = rows
    if not args.only or 'sched' in args.only:
        out['schedule'] = []
        for total, warm in ((20, 3), (1000, 100), (7, 1)):
            c, bad, k = check_sched(total, warm)
            out['schedule'].append(dict(steps=total, warmup=warm, gates=c.gates, bad=bad, checked=k))
            print('sched', total, warm, c.gates, 'bad', bad, 'of', k, flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + '\n')


def state_bytes(cfg):
    from . import reglu_hybrid as RH
    typed = flat = 0
    for name, shape, lo, hi in RH.ports(cfg):
        k = int(np.prod(shape))
        flat += 8 * k
        typed += k * (1 if hi <= 127 and lo >= -128 else 2 if hi <= 32767 and lo >= -32768 else
                      4 if hi < 1 << 31 and lo >= -(1 << 31) else 8)
    return dict(typed=typed, flat_int64=flat, values=flat // 8)


def block(args):
    from . import reglu_hybrid as RH
    cfg = RH.HybridConfig(V=args.V, D=args.D, H=args.H, F=args.F, T=args.T, steps=args.total, warmup=args.warmup)
    t0 = time.time()
    circ = RH.Hybrid(cfg)
    built = time.time() - t0
    res = dict(config=cfg.__dict__, gates=circ.gates, build_s=round(built, 1), build_peak_mb=peak_mb(),
               stages=circ.stage_counts(), kinds=gate_kinds(circ.net), state=state_bytes(cfg), runs=[])
    print('gates', circ.gates, res['stages'], res['state'], flush=True)
    ticks = []
    plan = [(s, args.k) for s in range(args.seeds)] + ([(args.seeds, args.long)] if args.long else [])
    for seed, k in plan:
        cs = None
        for i, (ts, cs, obs, info) in enumerate(RH.run_both(cfg, circ, seed, seed, k)):
            bad = RH.compare(cfg, ts, cs)
            res['runs'].append(dict(seed=seed, step=i + 1, bad=bad, dom=int(cs['dom']), lr=int(obs['lr']),
                                    gmul=int(obs['gmul']), loss=info['loss'], clips=info['clips']))
            print(res['runs'][-1], flush=True)
        t1 = time.time()
        for _ in range(5):
            circ.run(dict(cs))
        ticks.append((time.time() - t1) / 5)
    res['tick_ms'] = round(1000 * float(np.median(ticks)), 2)
    res['exact_steps'] = sum(not r['bad'] and r['dom'] == 0 for r in res['runs'])
    res['total_steps'] = len(res['runs'])
    res['clipped_steps'] = sum(r['gmul'] < 1 << 16 for r in res['runs'])
    Path(args.out).write_text(json.dumps(res, indent=1, default=str) + '\n')


def export(args):
    """The composed program and real ticks' states (the input with the batch in its slot, the raw output)."""
    from . import reglu_hybrid as RH
    from .packed_reglu import PackedNetwork, pack
    from .reglu_stark_export import write_program
    from .reglu_learn_eval import write_states, program_sha
    cfg = RH.HybridConfig()
    circ = RH.Hybrid(cfg)
    net = circ.net
    net.layout = {'state': dict(start=0, stop=len(net.program['fw']), shape=[len(net.program['fw'])], dtype='int64')}
    ns, ny = len(net.program['fw']), len(net.program['yw'])
    net.observer_layout = {'obs': dict(start=ns, stop=ny, shape=[ny - ns], dtype='int64')}
    net.initial = {'state': np.zeros(len(net.program['fw']), np.int64)}
    packed = PackedNetwork(pack(net))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sha = write_program(packed, out.with_suffix('.rprog'))
    files = []
    for seed in range(args.seeds):
        tr = RH.make_trainer(cfg, seed)
        cs = RH.trainer_state(cfg, tr)
        for s, (tok, tgt) in enumerate(RH.batches(cfg, seed, args.k)):
            tr.step(tok, tgt)
            inp = circ.flat(dict(cs, tok=tok, tgt=tgt))
            raw = packed.step(inp)[:len(inp)]
            assert np.array_equal(raw, circ.net.step(inp)[:len(inp)])
            cs = {n: raw[a:b].reshape(shape) for n, (a, b, shape, _, _) in circ.in_layout.items()}
            assert not RH.compare(cfg, RH.trainer_state(cfg, tr), cs) and int(cs['dom']) == 0
            f = out / f's{seed}_tick{s}.states'
            write_states(f, [inp, raw])
            files.append(str(f))
    info = dict(program=str(out.with_suffix('.rprog')), rprog_sha256=sha, program_sha256=program_sha(net),
                gates=gate_kinds(net), state_values=len(net.program['fw']), states=files, config=cfg.__dict__)
    (out / 'export.json').write_text(json.dumps(info, indent=1) + '\n')
    print(json.dumps({k: v for k, v in info.items() if k != 'states'}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('parts')
    p.add_argument('--trials', type=int, default=40)
    p.add_argument('--runs', type=int, default=4)
    p.add_argument('--steps', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--only', default='')
    p.add_argument('--out', default='parts.json')
    p = sub.add_parser('block')
    for k, v in dict(V=5, D=4, H=2, F=2, T=3, total=20, warmup=3, k=6, seeds=3, long=30).items():
        p.add_argument('--' + k, type=int, default=v)
    p.add_argument('--out', default='block.json')
    p = sub.add_parser('export')
    p.add_argument('--k', type=int, default=4)
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--out', default='build/reglu_hybrid/h')
    a = ap.parse_args()
    dict(parts=parts, block=block, export=export)[a.cmd](a)


if __name__ == '__main__':
    main()
