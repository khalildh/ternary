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


def executor(shape, latent, kw=2, kc=1, threads=1):
    from tfs import reglu_mem as RM
    sh, tr, M = setup(shape, latent, kw, kc)
    ex = RM.MemExec(sh, threads=threads, min_width=8)
    ex.load_ref(M)
    return sh, tr, M, ex


def run_lockstep(sh, tr, M, exs, steps=1, seed=1):
    """steps of the executors (with and without skipping) against the reference, every tick: every region of the
    memory, the registers the decode gives, dom = 0 and no fault; the end states against the Trainer."""
    from tfs import reglu_mem as RM
    for ex in exs:
        assert not any(ex.start(skip=ex.skip).values())
    for tok, tgt, shift in batches(sh.cfg, seed, steps):
        TR.trainer_step(sh, tr, tok, tgt, shift)
        TR.load_batch(M, tok, tgt, shift)
        for ex in exs:
            for r in ('tok', 'tgt', 'shift'):
                ex.region(r)[...] = M[r]
        for tau in range(sh.ticks):
            fs = [ex.tick(skip=ex.skip) for ex in exs]
            TR.tick(sh, M, tau)
            nregs, _ = TK.regs_of(sh, (tau + 1) % sh.ticks)
            for ex, f in zip(exs, fs):
                assert not any(f.values()) and ex.reg('dom') == 0, (tau, f)
                assert RM.diff_regions(ex, M) == [], tau
                assert all(ex.reg(k) == v for k, v in nregs.items()), tau
            if len(exs) == 2:
                assert np.array_equal(exs[0].regs, exs[1].regs) and np.array_equal(exs[0].mem, exs[1].mem), tau
        assert TR.differ(sh, M, tr) == []


@pytest.mark.parametrize('shape,latent,kw,kc', [((5, 8, 2, 2, 2, 4, 2, 3), 0, 2, 1), ((5, 8, 2, 2, 8, 4, 2, 3), 1, 2, 1),
                                                ((6, 8, 3, 4, 2, 1, 2, 4), None, 3, 2)])
def test_executor_lockstep(shape, latent, kw, kc):
    """the executor with addressed memory, with and without skipping disabled units, equals the reference memory at
    every tick of two steps, and the two runs are bit-identical (registers and memory)."""
    from tfs import reglu_mem as RM
    sh, tr, M, ex0 = executor(shape, latent, kw, kc)
    ex1 = RM.MemExec(sh, circ=ex0.circ)
    ex1.load_ref(M)
    ex0.skip, ex1.skip = False, True
    run_lockstep(sh, tr, M, [ex0, ex1], steps=2)


def at_tick(ex, sh, M, unit, cond=lambda k: True):
    """run the executor and the reference to the first tick whose `unit` task satisfies cond (registers set for it)."""
    ex.start()
    (tok, tgt, shift), = batches(sh.cfg, 2, 1)
    TR.load_batch(M, tok, tgt, shift)
    for r in ('tok', 'tgt', 'shift'):
        ex.region(r)[...] = M[r]
    for tau in range(sh.ticks):
        k = TR.decode(sh, tau).get(unit)
        if k is not None and cond(k):
            return tau
        ex.tick()
        TR.tick(sh, M, tau)
    raise AssertionError('no such tick')


@pytest.mark.parametrize('threads', [1, 4])
def test_executor_faults(threads):
    """faults count into dom and never wrap: a read or write outside its region, a write into a protected range (a live
    version), a written value outside its region's range, overlapping writes; a register outside its domain stops.
    The same at four threads."""
    shape = (5, 8, 2, 2, 2, 4, 2, 3)
    sh, tr, M, ex = executor(shape, 0, threads=threads)
    at_tick(ex, sh, M, 'F', lambda k: k['l'] == 0)
    snap = ex.mem.copy(), ex.regs.copy()

    def again():
        ex.mem[...], ex.regs[...] = snap[0], snap[1]
    ex.set_regs(**{'addr.F.x': 10 ** 9})
    f = ex.tick()
    assert f['read_oob'] == 1 and ex.reg('dom') == 1
    again()
    x0 = ex.region('x').copy()
    ex.tick()
    good = ex.mem.copy()
    again()
    target = ex.reg('waddr.F.x')
    ex.set_regs(**{'waddr.F.x': ex.lay.size('x')})
    f = ex.tick()
    assert f['write_oob'] == 1 and ex.reg('dom') == 1
    changed = np.flatnonzero(ex.mem != good)          # only the dropped block differs from a good tick: no wrap
    base = ex.roff['x'] + target
    assert changed.size and changed.min() >= base and changed.max() < base + sh.D
    again()
    ex.set_regs(**{'waddr.F.x0': ex.reg('waddr.F.x')})
    f = ex.tick()
    assert f['overlap'] == 1 and ex.reg('dom') == 1
    again()
    ex.set_range('x', -5, 5)
    f = ex.tick()
    assert f['range'] == 2 and ex.reg('dom') == 2 and np.array_equal(ex.region('x'), x0)
    ex.set_range('x', *ex.rrange['x'])
    again()
    ex.set_regs(traj=7)
    with pytest.raises(ArithmeticError):
        ex.tick()
    # a rule write aimed at a live version (0): refused, the live copy unchanged
    sh, tr, M, ex = executor(shape, 0, threads=threads)
    at_tick(ex, sh, M, 'U', lambda k: k['sweep'] == 1)
    live = ex.region('Pw')[0].copy()
    ex.set_regs(**{'waddr.U.w0.P': ex.reg('waddr.U.w0.P') - ML_size(ex, 'Pw') * 2})
    f = ex.tick()
    assert f['protected'] == 1 and ex.reg('dom') == 1 and np.array_equal(ex.region('Pw')[0], live)


def ML_size(ex, r):
    return ex.lay.size(r) // 5


def test_mode_switches_at_step_boundaries():
    """the judge's mode request (a protected region the program only reads) takes effect at the step's end: a step in
    progress finishes, then the ticks are idle (tau held at 0, every unit disabled, t unchanged)."""
    sh, tr, M, ex = executor((5, 8, 2, 2, 2, 4, 2, 3), 0)
    tau = at_tick(ex, sh, M, 'B')
    ex.region('judge')[0] = 0
    for k in range(tau, sh.ticks):
        assert ex.reg('mode') == 1 and ex.reg('tau') == k
        ex.tick()
        TR.tick(sh, M, k)
    assert ex.reg('mode') == 0 and ex.reg('tau') == 0 and ex.reg('t') == M['t']
    for _ in range(3):
        ex.tick()
        assert ex.reg('tau') == 0 and ex.reg('t') == M['t'] and not any(ex.reg('en.' + u) for u in TK.UNITS)
    from tfs import reglu_mem as RM
    assert RM.diff_regions(ex, M) == []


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


def test_unified_answers_like_the_shipped_agent():
    """the unified program (the agent and its trainer, one program at d128) answers a recorded conversation in
    lockstep with the shipped program at every microtick, in inline and token delivery (one register), dom = 0, the
    forward always on the actor's own key block (skips without the checkpoint, the nets or the shipped programs;
    builds the 8 M-gate program: about 15 s and 2.7 GB)."""
    from tfs import reglu_lens as RL
    from tfs import reglu_unified as U
    ck = U.SELFIMPROVE / 'build/reglu_selfimprove/agent_step06000'
    if not ck.exists() or not all(RL.source(k).exists() for k in ('data', 'clock', 'phase')):
        pytest.skip('the agent checkpoint / nets are not here')
    try:
        progs = {m: U.shipped(m) for m in ('inline', 'token')}
    except FileNotFoundError:
        pytest.skip('the shipped programs are not here')
    u = U.Unified(ck)
    for mode, prog in progs.items():
        r = u.lockstep(('nested', 0, 12, 0), mode, prog)
        assert r['ok'] and r['dom'] == 0 and r['forbidden_shipped'] == 0, r


def test_zunit_circuits_reproduce_the_loop():
    """the tern-built Z units (tfs/tbuild/z.tern) on their own: two steps of seeds 10 and 12 give the self-improve
    loop's batches (every token, target and shift row), and their repair rows hash as the loop's buffer did (skips
    without the agent's data and the loop's buffers)."""
    import json as _json
    from tfs import reglu_zunit as Z
    native = Z.SI / 'seed10' / 'cand_r1' / 'buffer' / 'examples.jsonl'
    if not Z.AGENT_DATA.exists() or not native.exists():
        pytest.skip('the agent data / the loop buffers are not here')
    from tfs.reglu_selfimprove_loop import example_sha
    zs, ref = Z.Standalone(), Z.Reference()
    for seed in (10, 12):
        lines = [_json.loads(x) for x in open(Z.SI / f'seed{seed}' / 'cand_r1' / 'buffer' / 'examples.jsonl')]
        k = 0
        for s in range(2):
            tok, tgt, sh = zs.batch(seed + 131, s)
            rt, rg, rs, ex = ref.batch(seed + 131, s)
            assert np.array_equal(tok, rt) and np.array_equal(tgt, rg) and np.array_equal(sh, rs)
            for r in range(8):
                assert example_sha(tok[r], tgt[r], sh[r].astype(np.int32)) == lines[k]['sha256']
                k += 1


def test_threads_bit_identical():
    """the threaded executor (1, 2, 4 threads; levels down to 8 ops split, or every level in chunks of one op),
    skipping on and off, is bit-identical to the single-threaded one at every tick of a step: registers, the whole
    memory, dom and faults; and equals the reference (tiny shape)."""
    from tfs import reglu_mem as RM
    sh, tr, M, ex = executor((5, 8, 2, 2, 2, 4, 2, 3), 0)
    exs = []
    for th, mw in ((1, 0), (2, 8), (4, 8), (4, 1)):     # (min_width 1: every level across the threads)
        for skip in (False, True):
            e = ex if (th, skip) == (1, False) else RM.MemExec(sh, circ=ex.circ, threads=th, min_width=mw,
                                                                 min_chunk=1 if mw == 1 else 64)
            e.load_ref(M)
            e.skip = skip
            exs.append(e)
    assert exs[2].levels() is not None and exs[2].levels()[0][:, 3].sum() > 0     # (wide levels are split)
    run_lockstep(sh, tr, M, exs[:2], steps=1)          # (the reference, at one and four threads below too)
    sh, tr, M, ex = executor((5, 8, 2, 2, 2, 4, 2, 3), 0)
    for e in exs:
        e.mem[...] = ex.mem
        e.regs[...] = ex.regs
    for e in exs:
        assert not any(e.start(skip=e.skip).values())
    (tok, tgt, shift), = batches(sh.cfg, 1, 1)
    TR.load_batch(M, tok, tgt, shift)
    for e in exs:
        for r in ('tok', 'tgt', 'shift'):
            e.region(r)[...] = M[r]
    for tau in range(sh.ticks):
        fs = [e.tick(skip=e.skip) for e in exs]
        for e, f in zip(exs[1:], fs[1:]):
            assert f == fs[0] and np.array_equal(e.regs, exs[0].regs) and np.array_equal(e.mem, exs[0].mem), tau


def test_threads_faults_and_overflow():
    """the fault tests' faults at four threads (the same counts), and an int64 overflow reported as the
    single-threaded executor reports it: the same code and op, the first in program order (several overflow)."""
    from tfs import reglu_mem as RM
    shape = (5, 8, 2, 2, 2, 4, 2, 3)
    res = []
    for th, mw in ((1, 8), (4, 8), (4, 1)):
        sh, tr, M, ex1 = executor(shape, 0)
        ex = RM.MemExec(sh, circ=ex1.circ, threads=th, min_width=mw, min_chunk=mw)
        ex.load_ref(M)
        at_tick(ex, sh, M, 'F', lambda k: k['l'] == 0)
        snap = ex.mem.copy(), ex.regs.copy()
        out = []
        for regs in ({'addr.F.x': 10 ** 9}, {'waddr.F.x': ex.lay.size('x')}, {'waddr.F.x0': ex.reg('waddr.F.x')}):
            ex.mem[...], ex.regs[...] = snap
            ex.set_regs(**regs)
            out.append((ex.tick(), ex.reg('dom'), ex.mem.copy()))
        # overflow: weights far outside their domain make many gates overflow; the first in program order is reported
        ex.mem[...], ex.regs[...] = snap
        ex.region('Pw')[...] = 0
        ex.region('W8w')[...] = 1 << 40
        ex.set_range('W8w', -(1 << 50), 1 << 50)
        prog = ex._arr[13].reshape(-1, 11)                 # (the read ports' domains: let the huge weights through)
        prog[:, 9] = np.minimum(prog[:, 9], -(1 << 50))
        prog[:, 10] = np.maximum(prog[:, 10], 1 << 50)
        with pytest.raises(ArithmeticError) as e:
            ex.tick()
        out.append((str(e.value), ex.err_op()))
        res.append(out)
    for r in res[1:]:
        for a, b in zip(res[0][:3], r[:3]):
            assert a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2])
        assert r[3] == res[0][3] and res[0][3][1] >= 0, res
