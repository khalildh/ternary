"""Sizing of the in-circuit learning tick (docs/reglu_incircuit_learn.md, "Sizing"): the whole tick of tfs/reglu_tick.py
built as one program at a shape, its gates by unit, build time and memory, the ports' cells per tick, the memory's
cells, the schedule's ticks per step and the gate evaluations per step (every unit every tick, and with an executor
that skips disabled units).

    uv run python scripts/research_reglu_incircuit/size_tick.py V D NL H F KVQ B T [--kw 4] [--kc 1] [--latent 1]
    uv run python scripts/research_reglu_incircuit/size_tick.py --fit sizes.jsonl     # per-unit fits, extrapolated
    uv run python scripts/research_reglu_incircuit/size_tick.py --plan 85 128 4 4 8 4 16 40 --kw 4   # schedule only
    uv run python scripts/research_reglu_incircuit/size_tick.py --micro          # the per-MAC costs the fits fix
    uv run python scripts/research_reglu_incircuit/size_tick.py 85 128 4 4 8 4 16 40 --dry   # interval-only pass

Python: it drives the Python lowering (tfs/reglu_tick.py)."""
import argparse
import json
import resource
import sys
import time

import numpy as np

AGENT = (85, 128, 4, 4, 8, 4, 16, 40)


def shape_of(a):
    from tern import intref_hybrid as HY
    from tfs import reglu_tick_ref as TR
    V, D, NL, H, F, KVQ, B, T = a.shape
    cfg = HY.Cfg(V, D, NL, H, F, KVQ, B, T)
    lat = None if a.latent < 0 or a.latent >= NL else a.latent
    return TR.Shape(cfg, latent=lat, kw=a.kw, kc=a.kc)


def plan(sh):
    """the schedule: ticks per step by phase, and the ticks each unit is enabled."""
    TL = sh.T * sh.NL
    active = dict(F=sh.B * TL, H=sh.B * sh.T, B=sh.B * TL, DW=sh.DW, U=2 * sh.Us, S=sh.ticks)
    return dict(ticks=sh.ticks, FB=sh.FB, DW=sh.DW, U=2 * sh.Us, active=active)


def memory_cells(sh):
    """cells of the memory (every region of tfs/reglu_tick_ref.init_memory) for a random model of the shape."""
    from tern import intref_hybrid as HY
    from tfs import reglu_tick_ref as TR
    rng = np.random.default_rng(0)
    par = {}
    for n, r, c in HY.mat_names(sh.cfg):
        par[n], par[n + '.e'] = HY.quantize_rows(rng.normal(0, 0.5, (r, c)))
    for n in HY.gain_names(sh.cfg):
        par[n] = np.full(sh.D, 1 << 16)
    M = TR.init_memory(sh, HY.Trainer(sh.cfg, par))
    weights = sum(np.size(v) for k, v in M.items() if k.split('/')[0] in ('P', 'm', 'W8', 'e', 'r2', 'c'))
    return dict(total=int(sum(np.size(v) for v in M.values())), params_and_rule=int(weights))


def build(a):
    from tfs import reglu_tick as TK
    sh = shape_of(a)
    t0 = time.time()
    circ = TK.tick_circuit(sh)
    bs = time.time() - t0
    st = circ.stage_counts()
    pl = plan(sh)
    cin, cout = circ.port_cells()
    unit = {u: st.get(u, 0) for u in ('S', 'F', 'H', 'B', 'DW', 'U')}
    unit['S'] += st.get('dom', 0)
    full = pl['ticks'] * circ.gates
    skip = sum(pl['active'][u] * g for u, g in unit.items())
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    res = dict(shape=list(a.shape), kw=a.kw, kc=a.kc, latent=a.latent, gates=circ.gates, units=unit,
               wires=circ.wires, edges=circ.edges, build_s=round(bs, 1),
               peak_mb=rss >> 20 if sys.platform == 'darwin' else rss >> 10,
               port_cells_in=cin, port_cells_out=cout, plan=pl, evals_per_step=full, evals_per_step_skip=skip,
               memory=memory_cells(sh))
    vals = circ.benign()
    circ.run(vals)
    t1 = time.time()
    circ.run(vals)
    res['tick_ms'] = round(1000 * (time.time() - t1), 1)
    return res


# ---------------------------------------------------------------- the per-unit fits

def feats(r):
    """per-unit features from the construction (each term is a count the unit's ops scale with)."""
    V, D, NL, H, F, KVQ, B, T = r['shape']
    kw, kc = r['kw'], r['kc']
    mac = 3 * D * D + D * D + 2 * F * D + D * F * F           # one layer's out x in
    outs = 3 * D + D + 2 * F + D                              # one layer's outputs (the error quantizers' draws)
    nwide, nC, ng = 1 + 3 * NL, NL, 2 * NL + 1
    return dict(
        F=dict(mac=mac, outs=outs, TD=T * D, TH=T * H, D=D, one=1),
        H=dict(VD=V * D, V=V, D=D, one=1),
        B=dict(mac=mac, outs=outs, TD=T * D, TH=T * H, D=D, one=1),
        DW=dict(mac=mac + V * D, outs=outs + V, one=1),
        U=dict(params=kw * D + kc * F * F + D, rows=kw + kc + 1, sel=kw * nwide + kc * nC + ng,
               tens=nwide + nC + ng, one=1),
        S=dict(keys=2 * (4 * NL + 1) + nwide + nC + ng, slots=kw + kc, tens=nwide + nC + ng, one=1))


# per multiply-accumulate, from `--micro` (one lin, lin_dx, dw_site at four (out, in) each, least squares on out x in,
# out, in, 1): at the tiny shapes the per-output terms swamp the D^2 terms, so the fits below hold these fixed
PER_MAC = dict(F=dict(mac=3.31), B=dict(mac=3.00), DW=dict(mac=4.00), H=dict(VD=3.31 + 3.00))


def micro():
    from tfs.reglu_block import Circuit
    from tfs import reglu_hybrid_parts as HP, reglu_tick as TK
    from tfs.reglu_hybrid import E_MAX
    I32M = (1 << 31) - 1

    def lin(o, i):
        return Circuit([('q', (1, i), -127, 127), ('a', (1,), 0, 1 << 26), ('W', (o, i), -127, 127), ('e', (o,), 1, E_MAX)],
                       lambda L, x: dict(y=HP.lin(L, x['q'], x['a'], x['W'], x['e'], 16, I32M))).gates

    def lin_dx(o, i):
        return Circuit([('d', (1, o), -I32M, I32M), ('W', (o, i), -127, 127), ('e', (o,), 1, E_MAX),
                        ('k', (), 0, (1 << 32) - 1)],
                       lambda L, x: dict(y=HP.lin_dx(L, x['d'], x['e'], x['W'], None, None, key=x['k']))).gates

    def dw_site(o, i):
        B = 1 << 50
        return Circuit([('u', (o,), -B, B), ('X', (i,), -127, 127), ('pm', (o,), 0, B), ('nm', (o,), -B, 0),
                        ('G', (o, i), -(1 << 31), 1 << 31), ('k', (), 0, (1 << 32) - 1)],
                       lambda L, x: dict(zip(('G', 'k', 'M'), TK.dw_site(L, x['u'], x['X'], x['pm'], x['nm'], x['G'],
                                                                         x['k'])))).gates
    for f in (lin, lin_dx, dw_site):
        g = [(o, i, f(o, i)) for o, i in ((16, 16), (32, 16), (32, 32), (64, 32))]
        X = np.array([[o * i, o, i, 1] for o, i, _ in g], float)
        c = np.linalg.lstsq(X, np.array([v for *_, v in g], float), rcond=None)[0]
        print(f.__name__, g, 'per MAC %.2f, per out %.1f, per in %.1f, const %.0f' % tuple(c))


def fit(path):
    rows = [json.loads(x) for x in open(path) if x.strip() and 'error' not in x]
    agent = dict(shape=list(AGENT), kw=rows[0]['kw'] if rows else 4, kc=1)
    print(f'{len(rows)} shapes')
    tot = 0
    for u in ('S', 'F', 'H', 'B', 'DW', 'U'):
        fixed = PER_MAC.get(u, {})
        names = [n for n in feats(rows[0])[u] if n not in fixed]
        X = np.array([[feats(r)[u][n] for n in names] for r in rows], float)
        y0 = np.array([r['units'][u] for r in rows], float)
        y = y0 - np.array([sum(c * feats(r)[u][n] for n, c in fixed.items()) for r in rows])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        err = np.max(np.abs(X @ coef - y) / y0)
        loo = []
        for i in range(len(rows)):
            m = np.arange(len(rows)) != i
            if m.sum() >= len(names):
                c2, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
                loo.append(abs(X[i] @ c2 - y[i]) / y0[i])
        fa = feats(dict(agent))[u]
        xa = np.array([fa[n] for n in names], float)
        pa = float(xa @ coef) + sum(c * fa[n] for n, c in fixed.items())
        coef, names = list(fixed.values()) + list(coef), list(fixed) + names
        tot += pa
        print(f'{u:3s} ' + ' + '.join(f'{c:,.1f} {n}' for c, n in zip(coef, names)) +
              f'   in-sample max err {100 * err:.2f}%, leave-one-out max {100 * max(loo or [0]):.1f}%'
              f'   agent (estimate): {pa / 1e6:.2f} M')
    print(f'tick at the agent shape (estimate from these fits): {tot / 1e6:.2f} M gates')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('shape', nargs='*', type=int)
    ap.add_argument('--kw', type=int, default=4)
    ap.add_argument('--kc', type=int, default=1)
    ap.add_argument('--latent', type=int, default=1)
    ap.add_argument('--fit')
    ap.add_argument('--plan', action='store_true')
    ap.add_argument('--micro', action='store_true')
    ap.add_argument('--dry', action='store_true', help='interval-only pass: list every site past 2^62, build nothing')
    a = ap.parse_args()
    if a.micro:
        return micro()
    if a.fit:
        return fit(a.fit)
    a.shape = tuple(a.shape) if a.shape else AGENT
    assert len(a.shape) == 8, 'V D NL H F KVQ B T'
    if a.dry:
        from tfs import reglu_tick as TK
        t0 = time.time()
        hits = TK.dry_run(shape_of(a))
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(json.dumps(dict(shape=list(a.shape), kw=a.kw, dry=True, sites=[dict(line=h[0], src=h[1], lo=str(h[2]),
              hi=str(h[3])) for h in hits], s=round(time.time() - t0, 1),
              peak_mb=rss >> 20 if sys.platform == 'darwin' else rss >> 10)))
        return
    if a.plan:
        sh = shape_of(a)
        print(json.dumps(dict(shape=list(a.shape), kw=a.kw, kc=a.kc, plan=plan(sh), memory=memory_cells(sh))))
        return
    print(json.dumps(build(a)), flush=True)


if __name__ == '__main__':
    main()
