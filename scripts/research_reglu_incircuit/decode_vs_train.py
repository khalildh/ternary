"""The shared forward (docs/reglu_incircuit_learn.md, "The unified program"): the agent's decode forward under its actor
masks (tfs/actor_mid.Clock: one flat cache, keep = owner-equal and causal, RoPE at the actor-local position, the skill's
shift after block CUT) against intref_hybrid.Trainer.forward on each actor's own token sequence as one causal window
(the training F unit's semantics), with the shift as the latent ledger. Compared per row: the residual after every block
and the logits. And the same forward run by the training tick's F unit
itself (tfs/reglu_tick_ref.unit_F) with the cache addressed by (layer, owner, local position). Also reports each actor's
longest local sequence (the per-actor K/V region a window-addressed cache needs).

    uv run python scripts/research_reglu_incircuit/decode_vs_train.py [--out FILE]

Python: the decoder, the clock and the Trainer are Python specs."""
import argparse
import json
import time

import numpy as np

from tern import intref_hybrid as H
from tern import intref_hybrid_decode as HD
from tfs import actor_mid_data as D
from tfs import reglu_lens as RL
from tfs.actor_mid import Clock, Skill
from tfs.region import Nets

I64 = np.int64


def conversations():
    """the recorded traces (actor_mid_cpu/traces.json), the out-of-range counterexample, and the first two held-out
    tasks of every family (as tfs/reglu_selfimprove_infer.py's bit-exactness gate)."""
    from ternary.paths import ROOT
    res = ROOT / 'docs/results/actor_mid_cpu'
    cases = [tuple(v['case']) for v in json.loads((res / 'traces.json').read_text()).values()]
    ood = json.loads((res / 'ood_counterexample.json').read_text())
    cases.append(tuple(ood['case']) if 'case' in ood else ('nested', 0, 16, 0))
    _, tests = D.cases()
    for fam in ('leaf', 'delegate', 'nested', 'deep', 'chain', 'siblings'):
        cases += [tuple(c) for c in tests[fam][:2]]
    out = []
    for c in cases:
        if c not in out:
            out.append(c)
    return out


def answer_units(cfg, params, toks, owners, local, shifts, skill, blocks=8):
    """the answering forward run by the training tick's F unit itself (tfs/reglu_tick_ref.unit_F): the cache is
    addressed by (layer, owner block, local position), so the window mask [j <= pos] is the actor mask; tokens in
    the clock's order, layers 0..NL-1 each, every write landing before the next call. Returns the residual after each
    layer per flat row and the logits per flat row (the head's forward, as unit_H computes it)."""
    from tern import intref_train as RT
    from tfs import reglu_tick_ref as TR
    hc = H.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, blocks, D.SEQ, cfg.CQ, D0=cfg.D0)
    sh = TR.Shape(hc, latent=D.CUT)
    M = TR.init_memory(sh, H.Trainer(hc, params))
    res, lg = {}, []
    for at, (tok, o, j) in enumerate(zip(toks, owners, local)):
        assert o < blocks and j < sh.T, (o, j)
        i = o * sh.T + j
        M['tok'][i] = tok
        M['shift'][i] = skill.encode({f'y{k}': int(k == shifts[at]) for k in range(31)}) if at in shifts else 0
        for l in range(cfg.NL):
            W = TR.Writes()
            TR.unit_F(sh, M, dict(i=i, b=o, pos=j, l=l), W)
            W.apply(M)
            res[(at, l)] = M['x'][i, l + 1].copy()
        fq, fa, _ = RT.inorm(M['x'][i, cfg.NL][None], M['P/gf'].reshape(-1), cfg.D0)
        lg.append(H.lin(fq, fa, M['W8/E'], M['e/E'], 16, H.I32MAX)[0])
    return res, lg


def check(cfg, params, nets, skill, case, mode, limit=80):
    c = Clock(cfg, params, nets, skill, mode, trace=True, capacity=160)
    logits = []
    orig = c.base.step

    def step(tok):
        lg = orig(tok)
        logits.append(lg[0].copy())
        return lg
    c.base.step = step
    c.run(D.prompt(case), limit=limit)
    toks, owners, local = np.array(c.tokens), np.array(c.owners), np.array(c.positions)
    resid = {(p, l): r[0] for p, l, r in c.blocks}
    shifts = {ev['at']: ev['delivered'] for ev in c.events if ev['after_block'] is not None and mode != 'zero'}
    bad, rows, longest = [], 0, 0
    for o in sorted(set(owners.tolist())):
        idx = np.flatnonzero(owners == o)
        assert np.array_equal(local[idx], np.arange(len(idx))), (case, mode, o)
        n = len(idx)
        longest = max(longest, n)
        sh = np.zeros((n, cfg.D), I64)
        for j, at in enumerate(idx):
            if int(at) in shifts:
                out = {f'y{i}': int(i == shifts[int(at)]) for i in range(31)}
                sh[j] = skill.encode(out)
        hc = H.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, n, cfg.CQ, D0=cfg.D0)
        tr = H.Trainer(hc, params)
        f = tr.forward(toks[idx], np.zeros(n, I64), latent={D.CUT: sh} if shifts else None)
        outs = [f['layers'][l + 1]['x'] for l in range(cfg.NL - 1)] + [f['x']]
        for j, at in enumerate(idx):
            rows += 1
            for l in range(cfg.NL):
                if not np.array_equal(outs[l][j], resid[(int(at), l)]):
                    bad.append((int(at), l))
            if not np.array_equal(f['logits'][j], logits[int(at)]):
                bad.append((int(at), 'logits'))
    ures, ulg = answer_units(cfg, params, toks, owners, local, shifts, skill)
    ubad = [k for k, v in resid.items() if not np.array_equal(ures[k], v)]
    ubad += [at for at in range(len(toks)) if not np.array_equal(ulg[at], logits[at])]
    return dict(case=list(case), mode=mode, tokens=len(toks), unit_F_equal=not ubad, unit_F_mismatches=ubad[:5], actors=len(set(owners.tolist())), rows=rows,
                longest_actor=longest, skill_shifts=len(shifts), mismatches=bad[:5], equal=not bad,
                public_answer=c.public_answer())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out')
    a = ap.parse_args()
    cfg, params = HD.load_params(str(RL.source('checkpoint')))
    nets = Nets(RL.source('data') / 'actors', D.V)
    skill = Skill(RL.source('data'))
    rows = []
    for case in conversations():
        for mode in ('inline', 'token'):
            t0 = time.time()
            r = check(cfg, params, nets, skill, case, mode)
            r['seconds'] = round(time.time() - t0, 1)
            rows.append(r)
            print(json.dumps(r), flush=True)
    res = dict(conversations=len(rows), rows_compared=sum(r['rows'] for r in rows), all_equal=all(r['equal'] for r in rows),
               unit_F_all_equal=all(r['unit_F_equal'] for r in rows),
               longest_actor=max(r['longest_actor'] for r in rows), max_actors=max(r['actors'] for r in rows),
               max_tokens=max(r['tokens'] for r in rows), runs=rows)
    print(json.dumps({k: v for k, v in res.items() if k != 'runs'}))
    if a.out:
        open(a.out, 'w').write(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
