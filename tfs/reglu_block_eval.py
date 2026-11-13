"""Measurements for the block training circuit (docs/reglu_learn.md, "A whole training step"):

    parts   each lowered part against its intref function on random inputs over several seeds, its gate count at a
            few sizes and a least-squares fit (in sample)
    block   the composed step against intref_trainstep.Trainer for k steps over several seeds; gates by stage and
            kind, state size
    export  the composed program and one tick's states for wire_stark (tfs/reglu_stark_export.py's format)

Python, not tern: it drives the Python lowering and the Python spec.
"""
import argparse
import json
import resource
import tempfile
import time
from pathlib import Path

import numpy as np

from tern import intref as R
from tern import intref_bwd as B
from tern import intref_params as PR
from tern import intref_train as RT
from tern import intref_trainstep as TS
from tern import intref_update as IU
from . import reglu_block as RB
from . import reglu_block_parts as P
from .reglu_block import Circuit
from .reglu_learn import gate_kinds

I31 = (1 << 31) - 1
M36 = (1 << 36) - 1


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (1 << 20)


# ---------------------------------------------------------------- the parts: circuit, inputs, reference


def part_norm(N, D):
    ports = [('x', (N, D), -(1 << 31), I31), ('g', (D,), -(1 << 24), 1 << 24), ('dy', (N, D), -I31, I31)]

    def fn(L, i):
        h = P.inorm(L, i['x'], i['g'])
        dx, dg = P.inorm_bwd(L, i['x'], i['g'], i['dy'], h)
        return dict(q=h['q'], a=h['a'], rms=h['rms'], dx=dx, dg=dg)

    def case(rng):
        x = rng.integers(-(1 << int(rng.integers(0, 31))), 1 << int(rng.integers(0, 31)), (N, D))
        g = rng.integers(-(1 << 24), (1 << 24) + 1, D) if rng.random() < .5 else rng.integers(1 << 14, 1 << 17, D)
        dy = rng.integers(-(1 << int(rng.integers(1, 31))), 1 << 30, (N, D))
        q, a, rms = RT.inorm(x, g)
        dx, dg = B.inorm_bwd(x, g, dy)
        return dict(x=x, g=g, dy=dy), dict(q=q, a=a, rms=rms, dx=dx, dg=dg)
    return ports, fn, case


def part_attn(T, D, H):
    rope, _ = R.tables(D // H)
    pos = np.arange(T)
    ports = [('hq', (T, D), -127, 127), ('ha', (T,), 0, I31)] + [(f'W{k}', (D, D), -1, 1) for k in 'qkv'] + \
        [(f's{k}', (), 1, (1 << 24) - 1) for k in 'qkv'] + [('dO', (T, D), -I31, I31)]

    def fn(L, i):
        h = dict(q=i['hq'], a=i['ha'])
        Q = P.irope(L, P.bitlinear(L, i['Wq'], i['sq'], 37, 16, h), pos, H, rope)
        K = P.irope(L, P.bitlinear(L, i['Wk'], i['sk'], 37, 16, h), pos, H, rope)
        V = P.bitlinear(L, i['Wv'], i['sv'], 37, 16, h)
        att, Pm = P.attend(L, Q, K, V, H)
        dQ, dK, dV = P.iattn_bwd(L, Q, K, V, i['dO'], Pm, H)
        return dict(att=att, dQ=P.irope(L, dQ, pos, H, rope, -1), dK=P.irope(L, dK, pos, H, rope, -1), dV=dV)

    def case(rng):
        hq = rng.integers(-127, 128, (T, D))
        ha = rng.integers(0, 1 << int(rng.integers(10, 21)), T)
        W = {k: rng.integers(-1, 2, (D, D)) for k in 'qkv'}
        s = {k: int(rng.integers(1, 1 << 24)) for k in 'qkv'}
        dO = rng.integers(-(1 << int(rng.integers(1, 31))), 1 << 30, (T, D))
        lin = lambda k: R.bitlinear(W[k], s[k], 37, 16, hq, ha, exact=True)  # noqa: E731
        Q, K, V = R.irope(lin('q'), pos, H, rope), R.irope(lin('k'), pos, H, rope), lin('v')
        att = RT.attend(Q[None], K[None], V[None], H, exact=True)[0][0]
        dQ, dK, dV = B.iattn_bwd(Q, K, V, dO, H)
        return (dict(hq=hq, ha=ha, dO=dO, **{f'W{k}': W[k] for k in 'qkv'}, **{f's{k}': s[k] for k in 'qkv'}),
                dict(att=att, dQ=B.irope_bwd(dQ, pos, H, rope), dK=B.irope_bwd(dK, pos, H, rope), dV=dV))
    return ports, fn, case


def part_ffn(N, D, F):
    silu = R.tables(2)[1]
    ports = [('hq', (N, D), -127, 127), ('ha', (N,), 0, I31), ('Wg', (F, D), -1, 1), ('Wu', (F, D), -1, 1),
             ('sg', (), 1, (1 << 24) - 1), ('su', (), 1, (1 << 24) - 1), ('dgg', (N, F), -I31, I31)]

    def fn(L, i):
        h = dict(q=i['hq'], a=i['ha'])
        gate, up = P.bitlinear(L, i['Wg'], i['sg'], 37, 16, h), P.bitlinear(L, i['Wu'], i['su'], 37, 16, h)
        sg = P.isilu(L, gate, silu)
        dsg, dup = P.imul_bwd(L, sg, up, i['dgg'], R.F_H, R.F_H)
        return dict(g=P.imul(L, sg, up, R.MUL_SHIFT), dgate=P.isilu_bwd(L, gate, dsg, B.DSILU), dup=dup)

    def case(rng):
        hq = rng.integers(-127, 128, (N, D))
        ha = rng.integers(0, 1 << int(rng.integers(10, 21)), N)
        Wg, Wu = rng.integers(-1, 2, (F, D)), rng.integers(-1, 2, (F, D))
        sg_, su_ = (int(rng.integers(1, 1 << 24)) for _ in range(2))
        dgg = rng.integers(-(1 << int(rng.integers(1, 31))), 1 << 30, (N, F))
        gate, up = R.bitlinear(Wg, sg_, 37, 16, hq, ha, exact=True), R.bitlinear(Wu, su_, 37, 16, hq, ha, exact=True)
        sgv = R.isilu(gate, silu)
        dsg, dup = B.imul_bwd(sgv, up, dgg, R.F_H, R.F_H)
        return (dict(hq=hq, ha=ha, Wg=Wg, Wu=Wu, sg=sg_, su=su_, dgg=dgg),
                dict(g=R.imul(sgv, up, R.MUL_SHIFT), dgate=B.isilu_bwd(gate, dsg, B.DSILU), dup=dup))
    return ports, fn, case


def part_head(N, D, V):
    ports = [('tok', (N,), 0, V - 1), ('tgt', (N,), 0, V - 1), ('E8', (V, D), -127, 127), ('Es', (V,), 1, (1 << 38) - 1),
             ('xf', (N, D), -(1 << 31), I31), ('g', (D,), -(1 << 24), 1 << 24), ('dx', (N, D), -I31, I31)]

    def fn(L, i):
        oh = P.onehot_tokens(L, i['tok'], V)
        x, _ = P.iembed(L, i['E8'], i['Es'], oh)
        h = P.inorm(L, i['xf'], i['g'])
        lg, a = P.ihead(L, i['E8'], i['Es'], h)
        dl = P.softmax_grad(L, lg, i['tgt'])
        dh, dE = P.ihead_bwd(L, i['E8'], i['Es'], h['q'], a, dl)
        return dict(x=x, lg=lg, dl=dl, dh=dh, dE=P.iembed_bwd(L, dE, oh, i['dx']))

    def case(rng):
        tok, tgt = rng.integers(0, V, N), rng.integers(0, V, N)
        E8 = rng.integers(-127, 128, (V, D))
        Es = rng.integers(1, 1 << int(rng.integers(20, 36)), V)
        xf = rng.integers(-(1 << 20), 1 << 20, (N, D))
        g = rng.integers(1 << 14, 1 << 17, D)
        dx = rng.integers(-(1 << 28), 1 << 28, (N, D))
        q, a, _ = RT.inorm(xf, g)
        lg = R.ihead(E8, Es, q, a, exact=True)
        dl = RT.loss(lg, tgt)[3]
        dh, dE = B.ihead_bwd(E8, Es, q, a, dl)
        return (dict(tok=tok, tgt=tgt, E8=E8, Es=Es, xf=xf, g=g, dx=dx),
                dict(x=R.iembed(E8, Es, tok), lg=lg, dl=dl, dh=dh, dE=B.iembed_bwd(dE, tok, dx)))
    return ports, fn, case


def part_linbwd(N, m, n):
    seed = 5 + (1 << 32)
    ports = [('hq', (N, n), -127, 127), ('ha', (N,), 0, I31), ('W', (m, n), -1, 1), ('s', (), 1, (1 << 24) - 1),
             ('dy', (N, m), -I31, I31), ('t', (), 1, 1 << 20)]

    def fn(L, i):
        dx, G = P.lin_bwd(L, i['W'], i['s'], i['dy'], dict(q=i['hq'], a=i['ha']), seed, L.mulc(i['t'], 256))
        return dict(dx=dx, G=G)

    def case(rng):
        hq, ha = rng.integers(-127, 128, (N, n)), rng.integers(0, 1 << 31, N)
        W, s, t = rng.integers(-1, 2, (m, n)), int(rng.integers(1, 1 << 24)), int(rng.integers(1, 1 << 20))
        dy = rng.integers(-(1 << int(rng.integers(1, 31))), 1 << 30, (N, m))
        qe, mr = B.iqerr8(dy, seed, 256 * t + 1)
        dx = B.ierr_rescale(B._mm(qe, W), mr, s)
        G = B._mm(B.iqerr8w(dy, ha, seed, 256 * t).T, hq)
        return dict(hq=hq, ha=ha, W=W, s=s, dy=dy, t=t), dict(dx=dx, G=G)
    return ports, fn, case


PARTS = dict(norm=part_norm, attn=part_attn, ffn=part_ffn, head=part_head, linbwd=part_linbwd)


def check_part(name, args, trials, seed):
    ports, fn, case = PARTS[name](*args)
    c = Circuit(ports, fn)
    rng = np.random.default_rng(seed)
    bad = 0
    for _ in range(trials):
        vals, ref = case(rng)
        o = c.run(vals)
        if o['dom'] or any(not np.array_equal(o[k], np.asarray(v).reshape(o[k].shape)) for k, v in ref.items()):
            bad += 1
    return c, bad


def check_trit(m, n, Ntok, runs, steps, seed):
    gb = 127 * 127 * Ntok
    sd = 7 + (3 << 32)
    ports = [('W', (m, n), -1, 1), ('A', (m, n), -4, 4), ('G', (m, n), -gb, gb), ('r2', (), 0, gb * gb * 256 + 256),
             ('c', (), 0, 1 << 32), ('eta', (), 0, 7864), ('gamma', (), 0, 197), ('t0', (), 0, 1 << 20)]

    def fn(L, i):
        nt, acc, st = P.trit_update(L, i['W'], i['A'], i['G'], dict(r2=i['r2'], c=i['c']), i['eta'], i['gamma'], sd,
                                    i['t0'], L.addk(i['t0'], 1))
        return dict(W=nt, acc=acc, **st)
    c = Circuit(ports, fn)
    rng = np.random.default_rng(seed)
    bad = steps_done = 0
    for _ in range(runs):
        W = rng.integers(-1, 2, (m, n)).astype(np.int8)
        st = IU.TrainState(m, n, sd)
        for step in range(steps):
            G = rng.integers(-(1 << int(rng.integers(0, 16))), 1 << int(rng.integers(0, 16)), (m, n)).clip(-gb, gb)
            eta, gamma = (int(rng.integers(0, 7865)) if step != 4 else 0), int(rng.integers(0, 198))
            o = c.run(dict(W=W, A=st.acc, G=G, r2=st.r2, c=st.c, eta=eta, gamma=gamma, t0=st.t))
            fl = IU.apply_update(W, st, G, eta, gamma)
            steps_done += 1
            if not (np.array_equal(o['W'].ravel(), W.ravel()) and np.array_equal(o['acc'].ravel(), st.acc.ravel())
                    and (o['r2'], o['c'], o['K'], o['S'], o['rms'], o['flips'], o['dom']) ==
                    (st.r2, st.c, st.K, st.S, st.rms_q, fl, 0)):
                bad += 1
    return c, bad, steps_done


def check_sr(g, n, emb, runs, steps, seed):
    sd = 12345 + (1001 << 32)
    ports = [('P', (g, n), -127 if emb else -I31, 127 if emb else I31), ('G', (g, n), -I31, I31), ('r2lo', (g,), 0, M36),
             ('r2hi', (g,), 0, M36), ('c', (), 0, 1 << 32), ('lr', (), 0, 1 << 23), ('lrwd', (), 0, 1 << 23),
             ('gmul', (), 0, 1 << 16), ('t', (), 1, 1 << 20)] + ([('e', (g,), 1, (1 << 38) - 1)] if emb else [])

    def fn(L, i):
        Pn, e, st = P.sr_update(L, i['P'], i['G'], dict(r2lo=i['r2lo'], r2hi=i['r2hi'], c=i['c']), i['lr'], i['lrwd'],
                                i['gmul'], sd, i['t'], f=None if emb else 24, e=i['e'] if emb else None)
        return dict(P=Pn, **st, **({'e': e} if emb else {}))
    c = Circuit(ports, fn)
    rng = np.random.default_rng(seed)
    bad = steps_done = 0
    for _ in range(runs):
        st = PR.ParamState(rng.integers(-127, 128, (g, n)), sd, 'sr', e=rng.integers(1 << 20, 1 << 33, g)) if emb else \
            PR.ParamState(rng.integers(1, 1 << 24, (g, n)), sd, 'sr', f=24)
        if emb and g >= 2 and _ % 2:                  # rows that renormalize: one small (halved scale, doubled
            st.P[0] = rng.integers(-8, 9, n)           # values) and one at the bound pushed out (doubled scale)
            st.P[1] = 127
            st.e[:2] = rng.integers(1 << 18, 1 << 22, 2)
        for step in range(steps):
            G = rng.integers(-(1 << int(rng.integers(0, 32))) + 1, 1 << int(rng.integers(0, 32)), (g, n))
            if emb and g >= 2 and _ % 2:
                G[1] = -np.abs(G[1]) - (1 << 20)
            if step == 3:
                G[:] = 0
            if step == 5:
                G[0, 0], G[-1, -1] = I31, -I31
            lr = int(rng.integers(0, 6442451))
            lrwd = lr // 10 if emb else 0
            gmul = 1 << 16 if step % 2 else int(rng.integers(1, 1 << 16))
            vals = dict(P=st.P, G=G, r2lo=[x & M36 for x in st.norm.r2], r2hi=[x >> 36 for x in st.norm.r2],
                        c=st.norm.c, lr=lr, lrwd=lrwd, gmul=gmul, t=st.t + 1, **({'e': st.e} if emb else {}))
            o = c.run(vals)
            PR.update(st, G, lr, lrwd, PR.ONE, lag=False, gmul=gmul)
            steps_done += 1
            ok = np.array_equal(o['P'].ravel(), st.P.ravel()) and o['c'] == st.norm.c and o['dom'] == 0 and \
                all(int(a) + (int(b) << 36) == int(x) for a, b, x in zip(o['r2lo'], o['r2hi'], st.norm.r2)) and \
                (not emb or np.array_equal(o['e'], st.e))
            bad += not ok
    return c, bad, steps_done, (st.n_up, st.n_down) if emb else None


def check_sched(total, warm):
    c = Circuit([('s', (), 0, 1 << 20)], lambda L, i: dict(sc=P.sched(L, i['s'], total, warm)))
    ss = list(range(0, total + 30)) + [1 << 19]
    return c, sum(int(c.run(dict(s=s))['sc']) != TS.sched(s, total, warm) for s in ss), len(ss)


def fit(rows, cols):
    """least squares gates ~ sum_j coef_j col_j (in sample); returns coefficients and the worst relative error."""
    A = np.array([[r[c] for c in cols] for r in rows], float)
    y = np.array([r['gates'] for r in rows], float)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    err = np.abs(A @ coef - y) / y
    return dict(zip(cols, np.round(coef, 1).tolist())), float(err.max())


def parts(args):
    out = {}
    sizes = dict(norm=[(2, 4), (3, 4), (3, 8), (4, 8)], attn=[(2, 4, 2), (3, 4, 2), (4, 4, 2), (3, 8, 2)],
                 ffn=[(3, 4, 4), (3, 4, 8), (4, 4, 8)], head=[(3, 4, 5), (3, 4, 8), (4, 8, 8)],
                 linbwd=[(3, 4, 4), (3, 8, 4), (4, 8, 8)])
    feats = dict(norm=lambda a: dict(rows=a[0], elems=a[0] * a[1], one=1),
                 attn=lambda a: dict(scores=a[2] * a[0] * (a[0] + 1) // 2, elems=a[0] * a[1], weights=a[1] * a[1], one=1),
                 ffn=lambda a: dict(hidden=a[0] * a[2], macs=a[0] * a[1] * a[2], one=1),
                 head=lambda a: dict(logits=a[0] * a[2], macs=a[0] * a[1] * a[2], rows=a[0], one=1),
                 linbwd=lambda a: dict(errors=a[0] * a[1], macs=a[0] * a[1] * a[2], one=1))
    for name, szs in sizes.items():
        rows = []
        for i, a in enumerate(szs):
            t0 = time.time()
            c, bad = check_part(name, a, args.trials if i == 1 else max(5, args.trials // 6), args.seed + i)
            rows.append(dict(size=list(a), gates=c.gates, bad=bad, kinds=gate_kinds(c.net), **feats[name](a)))
            print(name, a, 'gates', c.gates, 'bad', bad, f'{time.time() - t0:.1f}s', flush=True)
        coef, err = fit(rows, [k for k in feats[name](szs[0])])
        out[name] = dict(sizes=rows, fit=coef, fit_max_rel_err=err)
    rows = []
    for m, n in ((4, 4), (4, 8), (8, 8)):
        c, bad, k = check_trit(m, n, 3, args.runs, args.steps, args.seed)
        rows.append(dict(size=[m, n], gates=c.gates, bad=bad, steps=k, weights=m * n, one=1))
        print('trit', (m, n), c.gates, 'bad', bad, 'of', k, flush=True)
    out['trit_update'] = dict(sizes=rows, fit=fit(rows, ['weights', 'one'])[0], fit_max_rel_err=fit(rows, ['weights', 'one'])[1])
    rows = []
    for g, n, emb in ((1, 4, False), (1, 7, False), (1, 16, False), (3, 4, True), (5, 4, True), (8, 4, True)):
        c, bad, k, ud = check_sr(g, n, emb, args.runs, args.steps, args.seed)
        rows.append(dict(size=[g, n], embed=emb, gates=c.gates, bad=bad, steps=k, renorm=ud, groups=g, elems=g * n, one=1))
        print('sr', (g, n, emb), c.gates, 'bad', bad, 'of', k, 'up/down', ud, flush=True)
    out['sr_rule'] = dict(sizes=rows, fit=fit(rows, ['groups', 'elems', 'one'])[0],
                          fit_max_rel_err=fit(rows, ['groups', 'elems', 'one'])[1])
    out['schedule'] = []
    for total, warm in ((1000, 100), (50, 0), (7, 3)):
        c, bad, k = check_sched(total, warm)
        out['schedule'].append(dict(steps=total, warmup=warm, gates=c.gates, bad=bad, checked=k))
        print('sched', total, warm, c.gates, 'bad', bad, 'of', k, flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + '\n')


def state_bytes(cfg):
    typed = flat = 0
    for name, shape, lo, hi in RB.ports(cfg):
        k = int(np.prod(shape))
        flat += 8 * k
        typed += k * (1 if hi <= 127 and lo >= -128 else 4 if hi < 1 << 31 and lo >= -(1 << 31) else 8)
    return dict(typed=typed, flat_int64=flat, values=flat // 8)


def block(args):
    cfg = RB.BlockConfig(V=args.V, D=args.D, H=args.H, F=args.F, T=args.T, steps=args.total, warmup=args.warmup)
    t0 = time.time()
    blk = RB.Block(cfg)
    built = time.time() - t0
    res = dict(config=cfg.__dict__, gates=blk.gates, build_s=round(built, 1), build_peak_mb=peak_mb(),
               stages=blk.stage_counts(), kinds=gate_kinds(blk.net), state=state_bytes(cfg), runs=[])
    print('gates', blk.gates, res['stages'], res['state'], flush=True)
    ticks = []
    with tempfile.TemporaryDirectory() as d:
        for seed in range(args.seeds):
            steps = RB.run_both(cfg, blk, seed, seed, args.k, d)
            for i, (ts, cs, obs, info) in enumerate(steps):
                bad = RB.compare(cfg, ts, cs)
                res['runs'].append(dict(seed=seed, step=i + 1, bad=bad, dom=int(cs['dom']), flips=info['flips'],
                                        eta=int(obs['eta']), gamma=int(obs['gamma']), lr=int(obs['lr']),
                                        gmul=int(obs['gmul']), loss_sum=info['loss_sum']))
                print(res['runs'][-1], flush=True)
            t1 = time.time()
            for _ in range(5):
                blk.run(dict(cs))
            ticks.append((time.time() - t1) / 5)
    res['tick_ms'] = round(1000 * float(np.median(ticks)), 2)
    res['exact_steps'] = sum(not r['bad'] and r['dom'] == 0 for r in res['runs'])
    res['total_steps'] = len(res['runs'])
    Path(args.out).write_text(json.dumps(res, indent=1, default=str) + '\n')


def export(args):
    """The composed program and the states of tick s of seed `seed` (input with the batch in its slot, raw output)."""
    from .packed_reglu import PackedNetwork, pack
    from .reglu_stark_export import write_program
    from .reglu_learn_eval import write_states, program_sha
    cfg = RB.BlockConfig(steps=20, warmup=3)
    blk = RB.Block(cfg)
    net = blk.net
    net.layout = {'state': dict(start=0, stop=len(net.program['fw']), shape=[len(net.program['fw'])], dtype='int64')}
    ns, ny = len(net.program['fw']), len(net.program['yw'])
    net.observer_layout = {'obs': dict(start=ns, stop=ny, shape=[ny - ns], dtype='int64')}
    net.initial = {'state': np.zeros(len(net.program['fw']), np.int64)}
    packed = PackedNetwork(pack(net))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sha = write_program(packed, out.with_suffix('.rprog'))
    files = []
    with tempfile.TemporaryDirectory() as d:
        for seed in range(args.seeds):
            tr = RB.make_trainer(cfg, seed, seed, d)
            batches = []
            orig = tr.batch
            tr.batch = lambda: batches.append(orig()) or batches[-1]
            cs = RB.trainer_state(cfg, tr)
            for s in range(args.k):
                tr.step()
                x, y = batches[-1]
                inp = blk.flat(dict(cs, tok=x.reshape(-1), tgt=y.reshape(-1)))
                raw = packed.step(inp)[:len(inp)]
                assert np.array_equal(raw, blk.net.step(inp)[:len(inp)])
                cs = {n: raw[a:b].reshape(shape) for n, (a, b, shape, _, _) in blk.in_layout.items()}
                assert not RB.compare(cfg, RB.trainer_state(cfg, tr), cs) and int(cs['dom']) == 0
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
    p.add_argument('--trials', type=int, default=60)
    p.add_argument('--runs', type=int, default=4)
    p.add_argument('--steps', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='parts.json')
    p = sub.add_parser('block')
    for k, v in dict(V=5, D=4, H=2, F=4, T=3, total=20, warmup=3, k=6, seeds=3).items():
        p.add_argument('--' + k, type=int, default=v)
    p.add_argument('--out', default='block.json')
    p = sub.add_parser('export')
    p.add_argument('--k', type=int, default=4)
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--out', default='build/reglu_block/b')
    a = ap.parse_args()
    dict(parts=parts, block=block, export=export)[a.cmd](a)


if __name__ == '__main__':
    main()
