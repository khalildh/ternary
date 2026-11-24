"""The tick at the agent's shape run by the executor with addressed memory (tfs/reglu_mem.c), against the reference
(docs/reglu_incircuit_learn.md, "The executor"): `--steps` training steps from a checkpoint (--ckpt, as ref_agent.py)
or random weights, two executors from the same state, one evaluating every gate and one skipping disabled units. At
every tick: the two executors' registers and memory are bit-identical, their registers equal the reference decode,
dom = 0 and no fault, and every memory region the reference wrote equals the reference; at the step's end every region
equals the reference and the reference equals Trainer.step. Reports each executor's time per step. Stops at the first
mismatch.

    uv run python scripts/research_reglu_incircuit/lockstep_agent.py [--ckpt DIR] [--steps 1]

Python: the lowering, the binding and the reference are Python."""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ref_agent as RA  # noqa: E402
from tern import intref_hybrid as H  # noqa: E402
from tfs import reglu_mem as RM  # noqa: E402
from tfs import reglu_tick as TK  # noqa: E402
from tfs import reglu_tick_ref as TR  # noqa: E402

I64 = np.int64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt')
    ap.add_argument('--steps', type=int, default=1)
    ap.add_argument('--seed', type=int, default=10)
    ap.add_argument('--unified', action='store_true', help='the unified program (answer mode compiled in, idle)')
    a = ap.parse_args()
    cfg = H.Cfg(85, 128, 4, 4, 8, 4, 16, 40)
    sh = TR.Shape(cfg, latent=1, kw=4, steps=6200, warmup=20, lr=4294967, seed=a.seed)
    sh.answer = a.unified
    if a.ckpt:
        tr = RA.load(cfg, Path(a.ckpt), sh)
    else:
        rng = np.random.default_rng(a.seed)
        par = {}
        for n, r, c in H.mat_names(cfg):
            par[n], par[n + '.e'] = H.quantize_rows(rng.normal(0, 0.5, (r, c)))
        for n in H.gain_names(cfg):
            par[n] = (1 << 16) + rng.integers(-4096, 4097, cfg.D)
        tr = H.Trainer(cfg, par, seed=sh.seed, steps=sh.steps, warmup=sh.warmup, lr=sh.lr)
    t0 = time.time()
    circ = TK.tick_circuit(sh)
    build = time.time() - t0
    M = TR.init_memory(sh, tr)
    exs = [RM.MemExec(sh, circ=circ), RM.MemExec(sh, circ=circ)]
    for ex, skip in zip(exs, (False, True)):
        ex.skip = skip
        ex.load_ref(M)
        assert not any(ex.start(skip).values())
    rng = np.random.default_rng(1000 + a.seed)
    out = dict(gates=circ.gates, build_s=round(build, 1), ckpt=bool(a.ckpt), unified=a.unified, steps=[])
    for _ in range(a.steps):
        tok, tgt = rng.integers(0, 85, cfg.N), rng.integers(0, 85, cfg.N)
        tgt[rng.random(cfg.N) < 0.5] = H.IGNORE
        shift = rng.integers(-(1 << 20), 1 << 20, (cfg.N, 128)) * (rng.random((cfg.N, 1)) < 0.1)
        info = TR.trainer_step(sh, tr, tok, tgt, shift)
        TR.load_batch(M, tok, tgt, shift)
        for ex in exs:
            for r in ('tok', 'tgt', 'shift'):
                ex.region(r)[:cfg.N] = M[r]
        secs, bad, t1 = [0.0, 0.0], None, time.time()
        for tau in range(sh.ticks):
            fs = []
            for j, ex in enumerate(exs):
                t2 = time.time()
                fs.append(ex.tick(ex.skip))
                secs[j] += time.time() - t2
            _, W = TR.tick(sh, M, tau)
            touched = sorted({r for key, _, _ in W.w for r in RM.regions_of_ref_key(exs[0].lay, key)})
            nregs, _ = TK.regs_of(sh, (tau + 1) % sh.ticks)
            msg = []
            if any(any(f.values()) for f in fs) or any(ex.reg('dom') for ex in exs):
                msg.append(f'faults {fs}')
            if not (np.array_equal(exs[0].regs, exs[1].regs) and np.array_equal(exs[0].mem, exs[1].mem)):
                msg.append('skipping changed the state')
            rb = [k for k, v in nregs.items() if exs[0].reg(k) != v]
            if rb:
                msg.append(f'registers {rb[:6]}')
            dr = RM.diff_regions(exs[0], M, touched)
            if dr:
                msg.append(f'regions {dr[:6]}')
            if msg:
                bad = dict(tau=tau, tasks={k: str(v) for k, v in TR.decode(sh, tau).items()}, msg=msg)
                break
        row = dict(t=tr.t, gmul=int(info['gmul']), ticks_checked=tau + 1, first_mismatch=bad,
                   regions_differ=RM.diff_regions(exs[0], M) if bad is None else None,
                   trainer_differ=TR.differ(sh, M, tr) if bad is None else None,
                   executor_s=round(secs[0], 1), executor_skip_s=round(secs[1], 1),
                   wall_s=round(time.time() - t1, 1))
        out['steps'].append(row)
        print(json.dumps(row), flush=True)
        if bad:
            break
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out['peak_mb'] = rss >> 20 if sys.platform == 'darwin' else rss >> 10
    print(json.dumps(out))


if __name__ == '__main__':
    main()
