"""The in-circuit learning tick (docs/reglu_incircuit_learn.md): the schedule of identical ticks over an addressed memory
(tfs/reglu_tick_ref.py) against intref_hybrid.Trainer.step, every parameter and rule state after every step; the gate
tick (tfs/reglu_tick.py) against the reference tick by tick (every write, the next tick's registers, dom = 0); and the
pieces the schedule's exactness rests on."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tern import intref as R
from tern import intref_hybrid as HY
from tfs import reglu_tick as TK
from tfs import reglu_tick_ref as TR

ROOT = Path(__file__).resolve().parent.parent


def init_par(cfg, seed):
    rng = np.random.default_rng(seed)
    par = {}
    for n, r, c in HY.mat_names(cfg):
        par[n], par[n + '.e'] = HY.quantize_rows(rng.normal(0, 0.5, (r, c)))
    for n in HY.gain_names(cfg):
        par[n] = (1 << 16) + rng.integers(-4096, 4097, cfg.D)
    return par


def batches(cfg, seed, k):
    """k batches (tok, tgt with a quarter IGNORE, latent shift rows on half the positions)."""
    rng = np.random.default_rng(100 + seed)
    for _ in range(k):
        tok, tgt = rng.integers(0, cfg.V, cfg.N), rng.integers(0, cfg.V, cfg.N)
        tgt[rng.random(cfg.N) < 0.25] = HY.IGNORE
        shift = rng.integers(-(1 << 18), 1 << 18, (cfg.N, cfg.D)) * (rng.random((cfg.N, 1)) < 0.5)
        yield tok, tgt, shift


def setup(shape, latent, kw=2, kc=1, seed=0):
    cfg = HY.Cfg(*shape)
    sh = TR.Shape(cfg, latent=latent, kw=kw, kc=kc, steps=20, warmup=3)
    tr = HY.Trainer(cfg, init_par(cfg, seed), seed=sh.seed, steps=sh.steps, warmup=sh.warmup)
    return sh, tr, TR.init_memory(sh, tr)


@pytest.mark.parametrize('shape,latent,kw,kc', [((5, 8, 2, 2, 2, 4, 2, 3), 0, 2, 1),
                                                ((6, 8, 3, 4, 2, 1, 2, 4), None, 3, 2),
                                                ((7, 16, 3, 4, 4, 4, 3, 5), 1, 2, 1)])
def test_schedule_matches_trainer(shape, latent, kw, kc):
    """three steps of identical ticks equal three Trainer steps in every parameter and rule state (the warmup, a
    clipped step, IGNORE targets, the latent shift's clamp mask, KVQ 1 and 4)."""
    sh, tr, M = setup(shape, latent, kw, kc)
    gm = []
    for tok, tgt, shift in batches(sh.cfg, 0, 3):
        gm.append(TR.trainer_step(sh, tr, tok, tgt, shift)['gmul'])
        TR.load_batch(M, tok, tgt, shift)
        TR.run_step(sh, M)
        assert TR.differ(sh, M, tr) == []
    assert min(gm) < 1 << 16                    # (the clip factor was in play)


def test_schedule_is_sensitive():
    """the comparison is not vacuous: lin_dw's scale taken per token instead of over the batch changes the step."""
    sh, tr, M = setup((5, 8, 2, 2, 2, 4, 2, 3), 0)
    (tok, tgt, shift), = batches(sh.cfg, 0, 1)
    TR.trainer_step(sh, tr, tok, tgt, shift)
    TR.load_batch(M, tok, tgt, shift)
    orig = TR.dw_q8
    try:
        TR.dw_q8 = lambda u, k, M_, key, off: orig(u, *TR.dw_scale(np.maximum(u, 0), np.minimum(u, 0)), key, off)
        TR.run_step(sh, M)
    finally:
        TR.dw_q8 = orig
    assert TR.differ(sh, M, tr)


def test_dw_scale_from_running_extremes():
    """lin_dw's (k, M) over a batch from only its running max and min per channel (rshr is monotone)."""
    rng = np.random.default_rng(3)
    for _ in range(200):
        n = 6
        bits = int(rng.integers(1, 62))
        u = rng.integers(-(1 << bits), 1 << bits, (int(rng.integers(1, 9)), n))
        u[rng.random(u.shape) < 0.2] = 0
        k = np.maximum(R.bitlen(np.abs(u).max(axis=0)) - HY.W_BITS, 0)
        M = np.maximum(np.abs(HY.rshr(u, k[None, :])).max(axis=0), 1)
        k2, M2 = TR.dw_scale(np.maximum(u.max(axis=0), 0), np.minimum(u.min(axis=0), 0))
        assert np.array_equal(k, k2) and np.array_equal(M, M2)


def test_s2_limbs_exact():
    """the clipping norm's (sum G^2) >> sh from per-row limb sums, at the agent's largest tensor's magnitudes."""
    rng = np.random.default_rng(4)
    for sh in (24, 32):
        G = rng.integers(-(1 << 31) + 1, 1 << 31, (384, 128))
        limbs = sum(TR.sq_limbs(row) for row in G)
        assert TR.s2_of(limbs, sh) == int((G.astype(object) ** 2).sum()) >> sh


def test_s2_split_builds_at_agent_bounds():
    """the gate s2_of with Bm split stays inside the lowering's bound where Bm 2^17 alone would pass 2^62 (the
    batched step's sq_shift does, from 2^14 entries on: the agent's qkv tensor has 49,152)."""
    from tfs.reglu_block import Circuit
    n = 384 * 128
    hi = [n << 30, n << 31, n << 32]
    assert hi[1] << 17 > 3 << 61
    c = Circuit([('A', (), 0, hi[0]), ('Bm', (), 0, hi[1]), ('C', (), 0, hi[2])],
                lambda L, i: dict(s=TK.s2_of(L, i['A'], i['Bm'], i['C'], 24)))
    rng = np.random.default_rng(5)
    for _ in range(20):
        a, b, cc = (int(rng.integers(0, h)) for h in hi)
        assert int(c.run(dict(A=a, Bm=b, C=cc))['s']) == ((a << 32) + (b << 17) + cc) >> 24


def test_triadic_ffn_at_F8():
    """the l2 norm's backward builds at F = 8 (xh mu on mu's 12-bit split) and equals the spec."""
    from tfs import reglu_hybrid_eval as E
    _, bad = E.check_part('ffn', (2, 8, 8), 6, 3)
    assert bad == 0


def norm(idx):
    return None if isinstance(idx, slice) else idx


@pytest.mark.parametrize('shape,latent', [((5, 8, 2, 2, 2, 4, 2, 3), 0), ((5, 8, 2, 2, 8, 4, 2, 3), 1)])
def test_gate_tick_lockstep(shape, latent):
    """the gate tick equals the reference tick at every tick of a step: every write, the next tick's registers, and
    dom = 0 (disabled units read the benign page and raise no violation)."""
    sh, tr, M = setup(shape, latent)
    circ = TK.tick_circuit(sh)
    (tok, tgt, shift), = batches(sh.cfg, 1, 1)
    TR.trainer_step(sh, tr, tok, tgt, shift)
    TR.load_batch(M, tok, tgt, shift)
    for tau in range(sh.ticks):
        vals, tasks = TK.gather(sh, M, tau, circ)
        o = circ.run(vals)
        got = TK.writes_of(sh, M, tasks, o)
        _, W = TR.tick(sh, M, tau)
        ref = {(r, norm(i)): v for r, i, v in W.w}
        assert set(ref) == set(got), tau
        for k, v in ref.items():
            assert np.array_equal(np.asarray(v, np.int64).reshape(-1), np.asarray(got[k], np.int64).reshape(-1)), (tau, k)
        nregs, _ = TK.regs_of(sh, (tau + 1) % sh.ticks)
        assert all(int(o['reg.' + k]) == v for k, v in nregs.items()), tau
        assert int(o['reg.dom']) == 0 and all(int(o.get('obs.dom.' + u, 0)) == 0 for u in ('S',) + TK.UNITS), tau
    assert TR.differ(sh, M, tr) == []


def test_sizing_plan_and_fit(tmp_path):
    """the sizing script's schedule at the agent's shape, and its fit on the committed tiny-shape sizes."""
    env = dict(PYTHONPATH=str(ROOT), TERN_NO_GPU='1', PATH='/usr/bin:/bin')
    out = subprocess.run([sys.executable, 'scripts/research_reglu_incircuit/size_tick.py', '--plan', '--kw', '4'],
                         cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout
    p = json.loads(out)['plan']
    assert p['ticks'] == p['FB'] + p['DW'] + p['U'] == 6381 and p['FB'] == 17 * 160 + 1
    sizes = ROOT / 'docs/results/reglu_incircuit/sizing_tiny.jsonl'
    if sizes.exists():
        fit = subprocess.run([sys.executable, 'scripts/research_reglu_incircuit/size_tick.py', '--fit', str(sizes)],
                             cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout
        assert 'agent shape' in fit


def test_shared_forward_on_agent():
    """the agent's decode forward (actor masks over one flat cache) equals Trainer.forward on each actor's own window,
    and the training tick's F unit with the cache addressed by (owner, local position) reproduces it: every block's
    residual and the logits, on two recorded conversations in both delivery modes (skips without the agent's
    checkpoint and nets)."""
    from tfs import reglu_lens as RL
    if not all(RL.source(k).exists() for k in ('checkpoint', 'data')):
        pytest.skip('the agent checkpoint / data are not here')
    sys.path.insert(0, str(ROOT / 'scripts/research_reglu_incircuit'))
    import decode_vs_train as DV
    from tern import intref_hybrid_decode as HD
    from tfs import actor_mid_data as D
    from tfs.actor_mid import Skill
    from tfs.region import Nets
    cfg, params = HD.load_params(str(RL.source('checkpoint')))
    nets, skill = Nets(RL.source('data') / 'actors', D.V), Skill(RL.source('data'))
    for case in (('nested', 0, 12, 0), ('siblings', 0, 12, 1, 2, 15)):
        for mode in ('inline', 'token'):
            r = DV.check(cfg, params, nets, skill, case, mode)
            assert r['equal'] and r['unit_F_equal'] and r['rows'] == r['tokens'], r


def test_pick_row():
    """the one-hot pick: exact against numpy, its interval one row's (not T times it), and the checked form's
    behaviour on bits that are not one-hot (0 and a violation in dom)."""
    from tfs.reglu_block import Circuit
    T, D, B = 6, 3, (1 << 60)

    def fn(L, i):
        oh = TK.stack(TK.onehot_list(L, i['pos'], T))
        p = TK.pick_row(L, i['A'], oh)
        assert (p.lo, p.hi) == (-B, B)
        return dict(p=p, c=TK.pick_row(L, i['A'], i['bits'], checked=True))
    c = Circuit([('A', (T, D), -B, B), ('pos', (), 0, T - 1), ('bits', (T,), 0, 1)], fn)
    rng = np.random.default_rng(6)
    for _ in range(10):
        A = rng.integers(-B, B, (T, D))
        pos = int(rng.integers(0, T))
        oh = np.eye(T, dtype=np.int64)[pos]
        o = c.run(dict(A=A, pos=pos, bits=oh))
        assert np.array_equal(o['p'], A[pos]) and np.array_equal(o['c'], A[pos]) and o['dom'] == 0
    for bits in (np.zeros(T, np.int64), np.array([1, 0, 1, 0, 0, 0])):
        o = c.run(dict(A=A, pos=0, bits=bits))
        assert np.array_equal(o['c'], np.zeros(D)) and o['dom'] == 1


def test_d128_intervals():
    """the interval-only pass at the agent's shape finds no interval past the lowering's bound (no gates kept)."""
    sh = TR.Shape(HY.Cfg(85, 128, 4, 4, 8, 4, 16, 40), latent=1, kw=4)
    assert TK.dry_run(sh) == []
