"""One combined run of the unified program (docs/reglu_incircuit_learn.md, "Answer mode"), every phase checked:

1. answer a recorded conversation with the live weights (step_06000), in lockstep with the shipped program;
2. train one step of the candidate (version 2) in the same program, every tick against the reference tick, the step's
   end state against intref_hybrid.Trainer.step, the live versions unchanged;
3. the judge (the host) adopts: copies the candidate into the inactive live slot and flips the pointer;
4. answer the conversation again, the new conversation pinning the new live slot, in lockstep with compile_graph's
   program (the shipped construction) built with the trained weights.

Python: it drives the executor and the Python specs.
"""
import numpy as np

from tern import intref_hybrid as HY
from tern import intref_hybrid_decode as HD
from . import actor_mid_data as D
from . import reglu_mem as RM
from . import reglu_mem_layout as ML
from . import reglu_tick as TK
from . import reglu_tick_ref as TR
from . import reglu_unified as U

CASE = ('nested', 0, 12, 0)


def train_step(u, rng, skip=True):
    """one training step of version traj in the unified program against the reference memory and the Trainer."""
    sh, ex, M, tr = u.sh, u.ex, u.M, u.tr
    N = sh.N
    tok, tgt = rng.integers(0, sh.V, N), rng.integers(0, sh.V, N)
    tgt[rng.random(N) < 0.5] = HY.IGNORE
    shift = rng.integers(-(1 << 20), 1 << 20, (N, sh.D)) * (rng.random((N, 1)) < 0.1)
    info = TR.trainer_step(sh, tr, tok, tgt, shift)
    TR.load_batch(M, tok, tgt, shift)
    for r in ('tok', 'tgt', 'shift'):
        ex.region(r)[:N] = M[r]
    u.set_mode('train')
    assert ex.reg('mode') == 0
    ex.tick(skip)                                           # (idle -> the step's first tick)
    u.set_mode('idle')                                      # (takes effect at the step's end)
    for tau in range(sh.ticks):
        f = ex.tick(skip)
        _, W = TR.tick(sh, M, tau)
        touched = sorted({r for key, _, _ in W.w for r in RM.regions_of_ref_key(u.lay, key)})
        nregs, _ = TK.regs_of(sh, (tau + 1) % sh.ticks)
        rb = [k for k, v in nregs.items() if ex.reg(k) != v] if tau < sh.ticks - 1 else []   # (then idle)
        dr = RM.diff_regions(ex, M, touched)
        if any(f.values()) or ex.reg('dom') or rb or dr:
            raise AssertionError(f'train tick {tau}: faults {f} dom {ex.reg("dom")} registers {rb[:5]} regions {dr[:5]}')
    assert ex.reg('mode') == 0 and ex.reg('tau') == 0
    return dict(t=tr.t, gmul=int(info['gmul']), regions_differ=RM.diff_regions(ex, M), trainer_differ=TR.differ(sh, M, tr))


def graph_of(u, mode):
    """compile_graph's program (the shipped construction) with the Trainer's current weights."""
    from . import reglu_lens as RL
    from .actor_mid import Skill
    from .compiled_clock import Nets
    from .recurrent_actor import compile_graph
    from .region import Nets as Actors
    cfg, par = HD.load_params(str(RL.source('checkpoint')))
    for n, _, _ in HY.mat_names(cfg):
        par[n], par[n + '.e'] = u.tr.st[n].P.copy(), u.tr.st[n].e.copy()
    for n in HY.gain_names(cfg):
        par[n] = u.tr.st[n].P.reshape(-1).copy()
    return compile_graph(cfg, par, Actors(RL.source('data') / 'actors', D.V), Skill(RL.source('data')),
                         Nets(RL.source('clock')), RL.source('phase'), mode)


def run(u, emit, mode='inline', seed=10):
    ex = u.ex
    r = u.lockstep(CASE, mode, U.shipped(mode))
    before = r['logits_sha256']
    emit(dict(phase='1 answer (live slot 0 = step_06000) vs the shipped program', **r))
    live = {k: ex.region(k)[list(ML.LIVE)].copy() for k in u.lay.versioned}
    r = train_step(u, np.random.default_rng(1000 + seed))
    r['live_unchanged'] = all(np.array_equal(ex.region(k)[list(ML.LIVE)], v) for k, v in live.items())
    emit(dict(phase='2 train one step of the candidate (version 2)', **r))
    assert r['live_unchanged'] and not r['regions_differ'] and not r['trainer_differ']
    u.copy_version(ML.CAND, 1)                                 # 3: the judge adopts (host writes, logged by the judge)
    u.flip()
    emit(dict(phase='3 the judge copies the candidate into live slot 1 and flips the pointer',
              pointer=int(ex.region('judge')[1])))
    g = graph_of(u, mode)
    r = u.lockstep(CASE, mode, g)
    r['pinned_version'] = ex.reg('aver')
    r['logits_differ_from_phase_1'] = r['logits_sha256'] != before
    r['live_slots_differ'] = not np.array_equal(ex.region('Pw')[0], ex.region('Pw')[1])
    emit(dict(phase='4 answer again (pinned live slot 1 = the trained weights) vs compile_graph with them', **r))
    assert r['pinned_version'] == 1
