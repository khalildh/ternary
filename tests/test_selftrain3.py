"""The verified self-training loop, step 2c (tfs/selftrain3*.py, docs/verified_selftrain.md "Step 2c: a loop that
learns"): the split, fuzzer v3, tool and the digit formats against calc's spec and the tern reference; the clocked
circuit with a persistent candidate (fuzz -> tool -> serialize -> the integer hybrid's training step with the loss on
the answer positions) against the reference loop composed from intref_hybrid's Trainer, tick by tick, through
replicates and adoption writes; the judge's paired selection and its confirmation over fresh replicates."""
import subprocess
import sys

import numpy as np
import pytest

from tern import intref_hybrid as HY
from ternary.paths import ROOT
from tfs import calc as C
from tfs import reglu_hybrid as RH
from tfs import selftrain3 as L3
from tfs import selftrain3_eval as E
from tfs import selftrain3_judge as J
from tfs import selftrain3_spec as S3


@pytest.mark.parametrize('N', [12, 100])
def test_split_tool_and_fuzzer(N):
    sp = S3.split(N)
    allt = S3.all_tasks(N)
    keys = [set((a, op, b) for a, op, b, _ in sp[s]) for s in ('train', 'dev', 'sealed')]
    assert sum(map(len, keys)) == len(allt) and set().union(*keys) == set(allt)
    assert len(sp['dev']) == len(sp['sealed']) == round(0.15 * len(allt))
    lay = C.Layout(0)
    for a, op, b, r in (sp['train'] + sp['dev'] + sp['sealed'])[::7]:
        call = lay.call(a, 'sub' if op else 'add', b)
        assert C.respond(lay, [0] + call, len(call)) == lay.number(r) + [lay.DONE]
    drawn = {S3.fuzz(N, n, i, sp['train']) for n in range(3000) for i in (0, 1, 1024)}
    assert drawn <= keys[0]                                  # never a dev or sealed task
    assert len(drawn) > min(0.5 * len(keys[0]), 0.9 * 9000 * (1 - 1 / np.e) / 2)


@pytest.mark.parametrize('kind', ['col', 'colc', 'colx', 'colr'])
def test_formats_read_back(kind):
    fmt = S3.Fmt(N=100, kind=kind)
    for a, op, b in [(57, 0, 68), (99, 0, 99), (90, 1, 9), (40, 1, 40), (0, 0, 0), (10, 1, 1)]:
        r = S3.tool(a, op, b)
        s = fmt.seq(a, op, b, r)
        ans = [s[1 + j] for j in fmt.answer_pos()]
        assert fmt.value(ans) == r and s[0] == (fmt.SUB if op else fmt.ADD)
        tok, tgt = fmt.window(a, op, b, r)
        assert (tgt >= 0).sum() == len(fmt.answer_pos()) and (tgt[fmt.answer_pos()] == ans).all()


def test_baselines():
    fmt = S3.Fmt(N=100, kind='colc')
    sp = S3.split(100)
    b = S3.baselines(fmt, sp['train'], sp['dev'])
    assert b['nocarry']['correct'] == sum(1 for a, op, b_, r in sp['dev']
                                          if (a % 10 + (b_ % 10) * (1 - 2 * op)) in range(10)
                                          and (a // 10 + (b_ // 10) * (1 - 2 * op)) in range(10))
    assert S3.best_baseline(b) == b['nocarry']['correct']


def test_tern_reference_matches_spec():
    for N, kind, inst in ((12, 'colc', 0), (12, 'col', 7), (12, 'colr', 3)):
        r = subprocess.run([sys.executable, '-m', 'tern', str(ROOT / 'examples/selftrain3_fuzz.tern'), str(N), kind,
                            str(inst), '24'], capture_output=True, text=True, cwd=ROOT, timeout=300)
        assert r.returncode == 0, r.stderr
        lines = r.stdout.strip().splitlines()
        assert len(lines) == 24
        fmt = S3.Fmt(N=N, kind=kind)
        for n, line in enumerate(lines):
            (a, op, b, rr), _ = S3.example(fmt, n, inst)
            s = fmt.seq(a, op, b, rr)
            assert line == f"{n} {a} {op} {b} {rr} | {' '.join(map(str, s[:-1]))} | {' '.join(map(str, s[1:]))}"


def test_masked_step_matches_trainer():
    """reglu_hybrid's loss_pos (an additive option) against intref_hybrid's IGNORE targets, a few steps."""
    cfg = RH.HybridConfig(V=7, D=4, H=2, F=2, T=4, steps=6, warmup=2, loss_pos=(1, 3), lr=2 * HY.LR)
    circ = RH.Hybrid(cfg)
    tr = HY.Trainer(cfg.hcfg(), RH.init_par(cfg, 0), seed=cfg.seed, steps=cfg.steps, warmup=cfg.warmup, lr=cfg.lr)
    cs = RH.trainer_state(cfg, tr)
    rng = np.random.default_rng(0)
    for _ in range(4):
        tok, tgt = rng.integers(0, 7, 4), rng.integers(0, 7, 4)
        tr.step(tok, np.where(np.isin(np.arange(4), cfg.loss_pos), tgt, HY.IGNORE))
        cs, _ = circ.tick(dict(cs, tok=tok, tgt=tgt))
        assert not RH.compare(cfg, RH.trainer_state(cfg, tr), cs)
    assert int(cs['dom']) == 0


@pytest.fixture(scope='module', params=['colr'])
def loop(request):
    lc = L3.LoopConfig(N=12, kind=request.param, R=3, D=4, F=2, steps=12, warmup=2)
    return lc, L3.Loop(lc)


def test_lockstep_with_replicates_and_writes(loop):
    lc, lp = loop
    res = E.lockstep(lc, lp, 3, 1, log=lambda *a, **k: None)
    assert res['ticks'] == res['exact'] and not res['mismatches']
    assert res['writes'] >= 1 and res['replicate_ticks'] >= 3 * (lc.R + 1) and res['dom_max'] == 0


def test_candidate_is_persistent_and_buffer_written(loop):
    lc, lp = loop
    s = L3.initial_state(lc, L3.new_trainer(lc, 0), 3)
    for n in range(2 * lc.R + 1):
        s, obs = lp.tick(s)
        (a, op, b, r), _ = S3.example(lc.fmt, n, 3)
        seq = lc.fmt.seq(a, op, b, r)
        assert list(s['tok']) == seq[:-1] and list(s['tgt']) == seq[1:] and int(s['full']) == 1
        assert [int(v) for v in obs['task']] == [a, op, b, r]
    assert int(s['cand.t']) == 2 * lc.R and int(s['cur.t']) == 0     # no reset at the round boundary


def test_adoption_touches_only_cur(loop):
    lc, lp = loop
    s = L3.initial_state(lc, L3.new_trainer(lc, 0), 0)
    for _ in range(lc.R):
        s, _ = lp.tick(s)
    s2 = L3.adopt(s)
    changed = [n for n in s if not np.array_equal(s[n], s2[n])]
    assert changed and all(n.startswith('cur.') for n in changed) and int(s2['cur.t']) == int(s2['cand.t'])


def test_domain_counter_counts_the_loop_counter(loop):
    lc, lp = loop
    s = L3.initial_state(lc, L3.new_trainer(lc, 0), 0)
    s['n'] = np.array(S3.N_MAX, np.int64)
    s2, _ = lp.tick(s)
    assert int(s2['dom']) == 1


def test_gains_past_2_20_stay_exact(loop):
    """step 2c run 1's divergence: the final norm's gain passed reglu_hybrid's default domain |g| <= 2^20 (16 real) near
    step 51k-63k and the circuit clamped it (dom > 0). The loop's domain is 2^24: the circuit stays bit-exact with the
    spec with every gain far past 2^20, dom = 0; the reference backend's check flags a gain past the loop's domain."""
    lc, lp = loop
    assert lc.hybrid.g_max == 1 << 24 > RH.G_MAX
    ref = L3.RefInstance(lc, L3.new_trainer(lc, 0), 0)
    ref.tick()                                            # (a full buffer: the next tick trains)
    rng = np.random.default_rng(5)
    for n in lc.hybrid.gains():                           # gains of 20..200 real, both signs
        P = ref.cand.st[n].P
        P[...] = (rng.integers(20 << 16, 200 << 16, P.shape) * rng.choice([-1, 1], P.shape)).reshape(P.shape)
    x = lp.flat(ref.state())
    for _ in range(6):
        ref.tick()
        x, _ = lp.tick_flat(x)
        s = lp.unflat(x)
        assert not L3.compare(ref.state(), s) and int(s['dom']) == 0
    assert int(np.abs(s['cand.gf.P']).max()) > RH.G_MAX
    over = dict(s, **{'cand.gf.P': np.full_like(s['cand.gf.P'], lc.g_max + 1)})
    assert L3.domain_exits(lc, over) == ['cand.gf.P'] and not L3.domain_exits(lc, s)


def _sc(ok):
    ok = np.array(ok, np.int64)
    return dict(ok=ok, correct=int(ok.sum()))


def test_judge_rules_and_ledger():
    n = 400
    cur = _sc([1] * 100 + [0] * 300)
    assert J.select(cur, _sc([1] * 140 + [0] * 260))[0]                   # 40 fixed, none broken
    assert not J.select(cur, _sc([0] * 20 + [1] * 100 + [0] * 280))[0]    # +20 -20: no net gain
    assert not J.select(cur, _sc([0] * 30 + [1] * 105 + [0] * 265))[0]    # +35 -30: within the dev set's noise
    cand = _sc([1] * 140 + [0] * 260)
    assert J.confirm(cur, cand, [_sc([1] * 130 + [0] * 270), _sc([1] * 135 + [0] * 265)])[0]
    assert not J.confirm(cur, cand, [_sc([1] * 130 + [0] * 270), _sc([1] * 100 + [0] * 300)])[0]  # a replicate: 0
    assert not J.confirm(cur, cand, [_sc([1] * 101 + [0] * 299), _sc([1] * 102 + [0] * 298)])[0]  # seed noise
    assert len(cur['ok']) == n
    assert not set(J.confirm_streams(0) + J.confirm_streams(500)) & {0}
    lc = L3.LoopConfig(N=100, D=4, F=2)
    p = J.pins(lc)
    J.check_pins(lc, p)
    assert p['split_sha256'] == S3.split_hash(100) and len(S3.split(100)['dev']) == 2258
    led = J.Ledger()
    for r in range(3):
        led.add(round=r, adopt=r == 1)
    assert J.Ledger.check(led.entries)
    led.entries[1]['adopt'] = False
    assert not J.Ledger.check(led.entries)


def test_run_loop_backends_agree(loop, monkeypatch):
    """The whole loop with the judge, on the circuit and on the reference: the same state hashes every round, the
    same decisions; replicates start on a pass and are caught up to the candidate's steps since cur."""
    lc, lp = loop
    monkeypatch.setattr(J, 'select', lambda cur, cand: (True, dict(gain=0, fixed=0, broke=0, mean=0.0, sem=0.0,
                                                                   bar=0.0)))
    q = lambda *a, **k: None  # noqa: E731
    runs = [E.run_loop(lc, b, 4, 2, lp=lp, report_every=2, log=q) for b in ('ref', 'circuit')]
    for x in runs:
        assert x['ledger_ok'] and x['dom_max'] == 0 and x['replicate_ticks'] > 0
        assert all('replicate_hashes' in e for e in x['rounds'])
    for ex, ey in zip(*(x['rounds'] for x in runs)):
        for k in ('state_hash', 'replicate_hashes', 'adopt', 'cur_hash', 'confirm_gains'):
            assert ex.get(k) == ey.get(k), k
    assert runs[0]['ledger_head'] == runs[1]['ledger_head']
    f = runs[1]['final']
    assert f['cand_t'] == 4 * lc.R - 1 and 'sealed' in f['cand'] and 'sealed' in f['cur']
