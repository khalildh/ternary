"""The gate tick at the agent's shape against the reference tick, tick by tick (docs/reglu_incircuit_learn.md,
"Sizing"): the whole d128 tick built once (tfs/reglu_tick.py), then every tick of `--steps` training steps from a
checkpoint (--ckpt, as ref_agent.py) or random weights: each tick's ports gathered from the reference memory, the
program run, every write and next register compared with tfs/reglu_tick_ref.py, dom = 0; the steps' end states
compared with intref_hybrid.Trainer. Stops at the first mismatch.

    uv run python scripts/research_reglu_incircuit/lockstep_agent.py [--ckpt DIR] [--steps 1]

Python: the lowering, the reference and the Trainer are Python."""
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
from tfs import reglu_tick as TK  # noqa: E402
from tfs import reglu_tick_ref as TR  # noqa: E402

I64 = np.int64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt')
    ap.add_argument('--steps', type=int, default=1)
    ap.add_argument('--seed', type=int, default=10)
    a = ap.parse_args()
    cfg = H.Cfg(85, 128, 4, 4, 8, 4, 16, 40)
    sh = TR.Shape(cfg, latent=1, kw=4, steps=6200, warmup=20, lr=4294967, seed=a.seed)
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
    rng = np.random.default_rng(1000 + a.seed)
    out = dict(gates=circ.gates, build_s=round(build, 1), ckpt=bool(a.ckpt), steps=[])
    for _ in range(a.steps):
        tok, tgt = rng.integers(0, 85, cfg.N), rng.integers(0, 85, cfg.N)
        tgt[rng.random(cfg.N) < 0.5] = H.IGNORE
        shift = rng.integers(-(1 << 20), 1 << 20, (cfg.N, 128)) * (rng.random((cfg.N, 1)) < 0.1)
        info = TR.trainer_step(sh, tr, tok, tgt, shift)
        TR.load_batch(M, tok, tgt, shift)
        t1, run_s, bad = time.time(), 0.0, None
        for tau in range(sh.ticks):
            vals, tasks = TK.gather(sh, M, tau, circ)
            t2 = time.time()
            o = circ.run(vals)
            run_s += time.time() - t2
            got = TK.writes_of(sh, M, tasks, o)
            _, W = TR.tick(sh, M, tau)
            ref = {(r, None if isinstance(i, slice) else i): v for r, i, v in W.w}
            miss = [k for k in set(ref) | set(got) if k not in ref or k not in got or not np.array_equal(
                np.asarray(ref[k], I64).reshape(-1), np.asarray(got[k], I64).reshape(-1))]
            nregs, _ = TK.regs_of(sh, (tau + 1) % sh.ticks)
            rbad = [k for k, v in nregs.items() if int(o['reg.' + k]) != v]
            if miss or rbad or int(o['reg.dom']):
                bad = dict(tau=tau, tasks={k: str(v) for k, v in tasks.items()}, miss=[str(m) for m in miss[:6]],
                           regs=rbad[:6], dom=int(o['reg.dom']))
                break
        row = dict(t=tr.t, gmul=int(info['gmul']), ticks_checked=tau + 1, first_mismatch=bad,
                   differ=TR.differ(sh, M, tr) if bad is None else None, seconds=round(time.time() - t1, 1),
                   program_s=round(run_s, 1))
        out['steps'].append(row)
        print(json.dumps(row), flush=True)
        if bad:
            break
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out['peak_mb'] = rss >> 20 if sys.platform == 'darwin' else rss >> 10
    print(json.dumps(out))


if __name__ == '__main__':
    main()
