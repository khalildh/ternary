"""The in-circuit loop with the Z units (docs/reglu_incircuit_learn.md, "The Z units"): the unified program generates its
own training batches (the tern-built generator and labeler, tfs/tbuild/z.tern) and trains on them, checked against the
self-improve loop's native run of the same seed and stream.

    step0(ckpt)          fill the first batch in-circuit, train one step: two executors (skipping on and off) and the
                         reference tick at every tick, the batches against the loop's, the step against Trainer.step
    trajectory(ckpt, n)  n steps of the in-circuit loop; each step's batch against the loop's, each step's state hash
                         against the self-improve ledger's

Python: it drives the executor and the Python specs.
"""
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np

from . import reglu_mem as RM
from . import reglu_mem_layout as ML
from . import reglu_tick as TK
from . import reglu_tick_ref as TR
from . import reglu_unified as U
from . import reglu_zunit as ZS

LEDGERS = Path(__file__).resolve().parents[1] / 'docs' / 'results' / 'reglu_selfimprove'


def buffer(ex, half):
    """the buffer half's 16 rows: (tokens, targets, shifts)."""
    N = ex.sh.N
    rows = slice(half * N, (half + 1) * N)
    return (ex.region('tok')[rows].reshape(16, -1), ex.region('tgt')[rows].reshape(16, -1),
            ex.region('shift')[rows].reshape(16, -1, ex.sh.D))


def same_batch(ex, half, ref):
    got = buffer(ex, half)
    return all(np.array_equal(a, b) for a, b in zip(got, ref[:3]))


def exec_state(ex, traj=ML.CAND):
    """the executor's candidate as the native checkpoint's files name it (tfs/reglu_selfimprove_ref.state)."""
    lay, sh = ex.lay, ex.sh
    mats = {n: r for n, r, _ in sh.mats}
    t = ex.reg('t')
    out = {}

    def r2(lo, hi):
        v = [(int(h) << 36) + int(l_) for h, l_ in zip(hi, lo)]
        return np.array([x >> 62 for x in v], np.int64), np.array([x - ((x >> 62) << 62) for x in v], np.int64)
    for kind, tens in (('w', lay.wide), ('c', lay.ctens)):
        base = lay.ws if kind == 'w' else {n: i * sh.D for i, n in enumerate(lay.ctens)}
        for n in tens:
            rows = slice(base[n], base[n] + mats[n])
            out[n] = ex.region('P' + kind)[traj][rows].reshape(-1)
            out[n + '.e'] = ex.region('e' + kind)[traj][rows]
            out[n + '.m'] = ex.region('m' + kind)[traj][rows].reshape(-1)
            out[n + '.r2hi'], out[n + '.r2lo'] = r2(ex.region('r2lo/' + kind)[traj][rows],
                                                  ex.region('r2hi/' + kind)[traj][rows])
            out[n + '.ct'] = np.array([ex.region('c')[traj][lay.tidx[n]][t % 2], t], np.int64)
    for i, n in enumerate(lay.gains):
        out[n] = ex.region('Pg')[traj][i].reshape(-1)
        out[n + '.m'] = ex.region('mg')[traj][i].reshape(-1)
        out[n + '.r2hi'], out[n + '.r2lo'] = r2(ex.region('r2lo/g')[traj][i:i + 1], ex.region('r2hi/g')[traj][i:i + 1])
        out[n + '.ct'] = np.array([ex.region('c')[traj][lay.tidx[n]][t % 2], t], np.int64)
    return out


def state_sha(ex, native_dir):
    """the loop's checkpoint hash (tfs/reglu_selfimprove_loop.state_sha) of the executor's candidate, written in the
    native checkpoint's file formats (every .npy's dtype and shape, sorted by name)."""
    st = exec_state(ex)
    h = hashlib.sha256()
    for p in sorted(Path(native_dir).glob('*.npy')):
        ref = np.load(p)
        stem = p.name[:-4]
        buf = io.BytesIO()
        np.save(buf, np.asarray(st[stem]).astype(ref.dtype).reshape(ref.shape))
        h.update(p.name.encode() + buf.getvalue())
    return h.hexdigest()


def ledger_steps(seed):
    led = [json.loads(x) for x in open(LEDGERS / f'seed{seed}_ledger.jsonl')]
    return {int(k): v for k, v in led[1]['step_states'].items()}


def fill(u, exs, skip):
    """the fill pass: from idle, the Z unit writes this step's batch (640 ticks), then training starts."""
    for ex in exs:
        ex.region('judge')[0] = 3
        assert ex.reg('mode') == 0
        ex.tick(skip[id(ex)])
        ex.region('judge')[0] = 1
    for _ in range(16 * u.sh.T):
        fs = [ex.tick(skip[id(ex)]) for ex in exs]
        assert not any(any(f.values()) for f in fs) and not any(ex.reg('dom') for ex in exs), fs
    assert all(ex.reg('mode') == 1 and ex.reg('tau') == 0 for ex in exs)


def step0(ckpt, emit, seed=10, configs=((1, True),)):
    """fill and one training step from ckpt: the single-threaded executor without skipping, one executor per
    (threads, skip) of configs, and the reference at every tick (every executor's state equal to the first's)."""
    sh = U.shape(seed=seed, z=True)
    u = U.Unified(ckpt, sh)
    ex0 = u.ex
    exs, skip = [ex0], {id(ex0): False}
    for th, sk in configs:
        ex = RM.MemExec(sh, circ=u.circ, threads=th)
        ex.mem[...] = ex0.mem
        ex.regs[...] = ex0.regs
        exs.append(ex)
        skip[id(ex)] = sk
    R = ZS.Reference()
    F = seed + 131
    emit(dict(gates=u.circ.gates))
    t0 = time.time()
    fill(u, exs, skip)
    s = ex0.reg('t') - sh.t0
    b0 = R.batch(F, s)
    emit(dict(phase='fill', step=s, batch_equal=[same_batch(ex, ex.reg('t') % 2, b0) for ex in exs],
              bit_identical=all(np.array_equal(ex0.mem, ex.mem) and np.array_equal(ex0.regs, ex.regs) for ex in exs),
              s=round(time.time() - t0, 1)))
    flat = (b0[0].reshape(-1), b0[1].reshape(-1), b0[2].reshape(sh.N, sh.D))
    info = TR.trainer_step(sh, u.tr, *flat)
    TR.load_batch(u.M, *flat)
    secs = [0.0] * len(exs)
    for tau in range(sh.ticks):
        fs = []
        for j, ex in enumerate(exs):
            t1 = time.perf_counter()
            fs.append(ex.tick(skip[id(ex)]))
            secs[j] += time.perf_counter() - t1
        _, W = TR.tick(sh, u.M, tau)
        touched = sorted({r for key, _, _ in W.w for r in RM.regions_of_ref_key(u.lay, key)})
        nregs, _ = TK.regs_of(sh, (tau + 1) % sh.ticks)
        msg = []
        if any(any(f.values()) for f in fs) or any(ex.reg('dom') for ex in exs):
            msg.append(f'faults {fs} dom {[ex.reg("dom") for ex in exs]}')
        if any(f != fs[0] for f in fs) or not all(np.array_equal(ex0.regs, ex.regs) and np.array_equal(ex0.mem, ex.mem)
                                                  for ex in exs[1:]):
            msg.append('skipping or threads changed the state')
        rb = [k for k, v in nregs.items() if ex0.reg(k) != v]
        dr = RM.diff_regions(ex0, u.M, touched)
        if rb or dr:
            msg.append(f'registers {rb[:5]} regions {dr[:5]}')
        if msg:
            raise AssertionError(f'tick {tau}: {msg}')
    b1 = R.batch(F, s + 1)
    native = ZS.SI / f'seed{seed}' / 'cand_r1' / 'ck' / f'step_{sh.t0 + s + 1:05d}'
    row = dict(phase='train', step=s, t=u.tr.t, gmul=int(info['gmul']), ticks=sh.ticks,
               trainer_differ=TR.differ(sh, u.M, u.tr), regions_differ=RM.diff_regions(ex0, u.M),
               next_batch_equal=same_batch(ex0, (ex0.reg('t')) % 2, b1),
               state_sha=state_sha(ex0, native), ledger_sha=ledger_steps(seed)[s + 1],
               configs=[[1, False]] + [list(c) for c in configs], executor_s=[round(x, 1) for x in secs])
    row['state_equals_ledger'] = row['state_sha'] == row['ledger_sha']
    emit(row)
    return row


def timed_step(ckpt, emit, seed=10, threads=1, skip=True, min_width=1024):
    """fill and one training step on one executor (threads, skip), no reference beside it: the step's time and its
    state hash against the ledger's."""
    sh = U.shape(seed=seed, z=True)
    u = U.Unified(ckpt, sh)
    ex = RM.MemExec(sh, circ=u.circ, threads=threads, min_width=min_width)
    ex.mem[...] = u.ex.mem
    ex.regs[...] = u.ex.regs
    u.ex = None
    sk = {id(ex): skip}
    t0 = time.perf_counter()
    fill(u, [ex], sk)
    fill_s = time.perf_counter() - t0
    s = ex.reg('t') - sh.t0
    st0 = ex.stats()
    t0 = time.perf_counter()
    for _ in range(sh.ticks):
        f = ex.tick(skip)
        assert not any(f.values()) and not ex.reg('dom'), f
    step_s = time.perf_counter() - t0
    st = {k: round(v - st0[k], 2) if isinstance(v, float) else v - st0[k] for k, v in ex.stats().items()}
    native = ZS.SI / f'seed{seed}' / 'cand_r1' / 'ck' / f'step_{sh.t0 + s + 1:05d}'
    row = dict(threads=threads, skip=skip, min_width=min_width, step=s, ticks=sh.ticks, fill_s=round(fill_s, 1),
               step_s=round(step_s, 1),
               state_sha=state_sha(ex, native), ledger_sha=ledger_steps(seed)[s + 1], **st)
    row['state_equals_ledger'] = row['state_sha'] == row['ledger_sha']
    emit(row)
    return row


def trajectory(ckpt, emit, seed=10, n=5, skip=True):
    """n steps of the in-circuit loop (one executor): the batches against the loop's, the state hashes against the
    ledger's."""
    sh = U.shape(seed=seed, z=True)
    u = U.Unified(ckpt, sh)
    ex = u.ex
    R = ZS.Reference()
    F = seed + 131
    led = ledger_steps(seed)
    fill(u, [ex], {id(ex): skip})
    rows = []
    for k in range(n):
        s = ex.reg('t') - sh.t0
        t0 = time.time()
        ok_batch = same_batch(ex, ex.reg('t') % 2, R.batch(F, s))
        if k == n - 1:
            ex.region('judge')[0] = 0                  # (idle after this step)
        for _ in range(sh.ticks):
            f = ex.tick(skip)
            if any(f.values()) or ex.reg('dom'):
                raise AssertionError(f'step {s}: faults {f} dom {ex.reg("dom")}')
        native = ZS.SI / f'seed{seed}' / 'cand_r1' / 'ck' / f'step_{sh.t0 + s + 1:05d}'
        sha = state_sha(ex, native)
        rows.append(dict(step=s + 1, batch_equal=ok_batch, state_sha=sha, ledger_sha=led[s + 1],
                         state_equals_ledger=sha == led[s + 1], s=round(time.time() - t0, 1)))
        emit(rows[-1])
    return rows
