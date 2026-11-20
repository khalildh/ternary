"""The frozen judge of the self-improvement loop (docs/reglu_selfimprove.md, pre-registration and amendment 1). It
lives outside the circuit and the loop cannot write it: the loop records this file's SHA-256 at its start and checks it
every round.

Every evaluation runs in the agent's inference circuit (tfs/reglu_selfimprove_infer.py: the lowered program with the
weights as state), with the weights under test written into its w_* ports, in lockstep with the tensor reference
(the same graph before lowering, evaluated by tfs/tensor_recurrence.py): every state value and observer is equal at
every microtick and dom = 0, or the evaluation raises. A run is correct when its public answer is the teacher's and it
halted without a fault.

Python: it drives the executors.
"""
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ternary.paths import ROOT as REPO

INFER = REPO / 'build' / 'reglu_selfimprove' / 'infer63'
MODES = ('inline', 'token')
_P = {}


def _programs(mode):
    if mode not in _P:
        from .packed_reglu import PackedNetwork
        from .tensor_recurrence import Graph
        _P[mode] = (PackedNetwork.load(INFER / f'{mode}.npz'), Graph.load(INFER / f'graph-{mode}'))
    return _P[mode]


def _run(job):
    from . import actor_mid_data as D
    from . import reglu_selfimprove_infer as I
    case, mode, weights = job
    new, ref = _programs(mode)
    ticks, tokens, run = I.lockstep(new, ref, tuple(case), weights=weights)
    ok = (run.public_answer() == D.teacher(tuple(case), mode)[3] and bool(run.regs['halt'])
          and int(run.state['fault'][0]) == 0)
    return dict(ok=bool(ok), ticks=ticks, forbidden=int(run.forbidden_nonzero), dom=int(run.state['dom'][0]),
                answer=run.public_answer())


def evaluate(weights, cases, workers=3):
    """{(case, mode): result} for every case in both delivery modes."""
    jobs = [(tuple(c), m, weights) for c in cases for m in MODES]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_run, jobs, chunksize=4))
    for r in res:
        assert r['dom'] == 0 and r['forbidden'] == 0, r
    return {(j[0], j[1]): r for j, r in zip(jobs, res)}


def okvec(results, cases):
    return np.array([results[(tuple(c), m)]['ok'] for c in cases for m in MODES], np.int64)


def mean_sem(x):
    x = np.asarray(x, float)
    return float(x.mean()), (float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0)


def select(cand_dev, cur_dev, cand_inr, cur_inr):
    """selection: DEV mean(d) - 2 sem(d) > 0, and the in-range guard mean(e) + 2 sem(e) >= 0."""
    m, s = mean_sem(cand_dev - cur_dev)
    me, se = mean_sem(cand_inr - cur_inr)
    return dict(dev_mean=m, dev_sem=s, inrange_mean=me, inrange_sem=se,
                passed=bool(m - 2 * s > 0 and me + 2 * se >= 0))


def confirm(gains):
    """confirmation: gains = (cand, replicate 1, replicate 2) in DEV exact matches over cur: adopt if both
    replicates gain > 0 and the three trajectories' mean - 2 sem > 0."""
    m, s = mean_sem(gains)
    return dict(gains=[int(g) for g in gains], mean=m, sem=s,
                adopt=bool(gains[1] > 0 and gains[2] > 0 and m - 2 * s > 0))
