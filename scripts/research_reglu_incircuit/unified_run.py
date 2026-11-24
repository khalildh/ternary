"""The unified program at the agent's shape (docs/reglu_incircuit_learn.md, "Answer mode"): replays against the shipped
agent, and the combined run (answer, train a step of the candidate, the judge adopts it, answer again).

    uv run python scripts/research_reglu_incircuit/unified_run.py replay --cases recorded --modes inline,token,zero
    uv run python scripts/research_reglu_incircuit/unified_run.py replay --cases inrange,sealed --modes inline,token
    uv run python scripts/research_reglu_incircuit/unified_run.py combined
    uv run python scripts/research_reglu_incircuit/unified_run.py zstep [--seed 10]        # the Z units: fill + a step
    uv run python scripts/research_reglu_incircuit/unified_run.py ztraj --steps 5          # the in-circuit loop
    uv run python scripts/research_reglu_incircuit/unified_run.py zstep --configs 4:0,4:1  # threaded executors beside
    uv run python scripts/research_reglu_incircuit/unified_run.py ztime --threads 4        # one executor, timed
    (--threads N: the executor's threads, replay / ztime; --configs THREADS:SKIP,...: zstep's executors beside the
    single-threaded one without skipping)
    (--ckpt DIR: step_06000 by default, from the reglu-selfimprove worktree; --out FILE: JSON lines)

Every replayed conversation runs in lockstep with the shipped program of its delivery mode at every microtick
(tfs/reglu_unified.py's definition of the same); a mismatch stops the run.

Python: it drives the executor, the shipped executor and the Python specs.
"""
import argparse
import json
import time
from pathlib import Path


from tfs import reglu_unified as U


def emit(f, row):
    print(json.dumps(row), flush=True)
    if f:
        f.write(json.dumps(row) + '\n')
        f.flush()


def replay(a, u, f):
    sets = {'recorded': U.recorded, 'inrange': U.inrange, 'sealed': U.sealed}
    summary = {}
    for name in a.cases.split(','):
        for mode in a.modes.split(','):
            sp = U.shipped(mode)
            ok = n = ticks = toks = 0
            secs = 0.0
            for case in sets[name]():
                r = u.lockstep(case, mode, sp, skip=not a.no_skip)
                r['set'] = name
                emit(f, r)
                ok += r['ok']
                n += 1
                ticks += r['microticks']
                toks += r['tokens']
                secs += r['unified_s']
            summary[f'{name}/{mode}'] = dict(conversations=n, ok=ok, microticks=ticks, tokens=toks,
                                              unified_s=round(secs, 1), ms_per_token=round(1000 * secs / max(toks, 1), 2))
            emit(f, dict(summary={f'{name}/{mode}': summary[f'{name}/{mode}']}))
    emit(f, dict(summary=summary, all_lockstep_equal=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['replay', 'combined', 'zstep', 'ztraj', 'ztime'])
    ap.add_argument('--seed', type=int, default=10)
    ap.add_argument('--steps', type=int, default=5)
    ap.add_argument('--cases', default='recorded')
    ap.add_argument('--modes', default='inline,token')
    ap.add_argument('--ckpt', default=str(U.SELFIMPROVE / 'build/reglu_selfimprove/agent_step06000'))
    ap.add_argument('--no-skip', action='store_true')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--configs', default='1:1')
    ap.add_argument('--min-width', type=int, default=2048)
    ap.add_argument('--out')
    a = ap.parse_args()
    f = open(a.out, 'a') if a.out else None
    if a.cmd in ('zstep', 'ztraj', 'ztime'):
        from tfs import reglu_unified_z as UZ
        if a.cmd == 'zstep':
            configs = [(int(c.split(':')[0]), bool(int(c.split(':')[1]))) for c in a.configs.split(',')]
            UZ.step0(Path(a.ckpt), lambda r: emit(f, r), seed=a.seed, configs=configs)
        elif a.cmd == 'ztime':
            UZ.timed_step(Path(a.ckpt), lambda r: emit(f, r), seed=a.seed, threads=a.threads, skip=not a.no_skip,
                          min_width=a.min_width)
        else:
            UZ.trajectory(Path(a.ckpt), lambda r: emit(f, r), seed=a.seed, n=a.steps)
        return
    t0 = time.time()
    u = U.Unified(Path(a.ckpt), threads=a.threads)
    emit(f, dict(gates=u.circ.gates, build_s=round(time.time() - t0, 1), threads=a.threads))
    if a.cmd == 'replay':
        replay(a, u, f)
    else:
        from tfs import reglu_unified_combined as C
        C.run(u, emit=lambda r: emit(f, r))


if __name__ == '__main__':
    main()
