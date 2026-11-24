"""Paired full-conversation timing: the packed CPU executor (packed_reglu.c) against the incremental one
(packed_reglu_fast.c), and the incremental one on several threads; the same archives, every conversation checked equal
(docs/tfs_packed_reglu_fast.md)."""
import argparse
import json
import os
from pathlib import Path
import platform
import time
import numpy as np
from ternary.paths import ROOT
from .packed_reglu import PackedNetwork
from .packed_reglu_fast import IncrementalPackedNetwork, run_parallel
from .recurrent_actor import Run
from .lower_arithmetic import compare_runs
from . import actor_mid_data as D

WEIGHTS = ROOT / 'examples/weights/recurrent_reglu'
from tfs.reglu_weights import ensure as _ensure_weights; _ensure_weights(WEIGHTS)   # fetched from Hugging Face when missing


def timed(f):
    t = time.perf_counter()
    r = f()
    return r, time.perf_counter() - t


def evaluate(weights, out, repeats, threads):
    out.mkdir(parents=True, exist_ok=True)
    _, catalog = D.cases()
    cases = [cs[-1] for cs in catalog.values()]  # the last held-out case of each family, as packed_reglu_gpu_eval
    rows, summary = [], {}
    for mode in ('inline', 'token'):
        base = PackedNetwork.load(weights / (mode + '.npz'))
        inc = IncrementalPackedNetwork(base.packed)
        N = base.meta['capacity']
        totals = {'packed': 0., 'incremental': 0., 'parallel': 0.}
        evaluated = []
        for repeat in range(repeats):
            order = list(np.random.default_rng(384 + repeat).permutation(len(cases)))
            singles = {}
            for k in order:
                c = cases[k]
                runs = {}
                for kind in (('packed', 'incremental') if (k + repeat) % 2 == 0 else ('incremental', 'packed')):
                    net = base if kind == 'packed' else inc
                    r = Run(net)
                    _, s = timed(lambda: r.run(D.prompt(c), N))
                    runs[kind] = (r, s)
                    totals[kind] += s
                compare_runs(runs['packed'][0], runs['incremental'][0])
                singles[k] = runs['packed'][0]
                rows.append(dict(mode=mode, repeat=repeat, case=c, microticks=runs['packed'][0].ticks,
                                 packed_seconds=runs['packed'][1], incremental_seconds=runs['incremental'][1],
                                 answer=runs['packed'][0].public_answer(),
                                 correct=runs['packed'][0].public_answer() == D.teacher(c, mode)[3]))
            batch, s = timed(lambda: run_parallel(base, [D.prompt(c) for c in cases], N, threads=threads))
            totals['parallel'] += s
            for k, b in enumerate(batch):
                compare_runs(singles[k], b)
            print(mode, repeat, {k: round(v, 1) for k, v in totals.items()}, flush=True)
        # gates evaluated per microtick by the incremental executor, on one conversation
        r = Run(inc)
        orig = inc.step

        def counting(flat):
            y = orig(flat)
            evaluated.append(inc.evaluated)
            return y
        inc.step = counting
        r.run(D.prompt(cases[0]), N)
        inc.step = orig
        gates = len(base.packed['ow'])
        summary[mode] = dict(conversations=repeats * len(cases), **{k + '_seconds': v for k, v in totals.items()},
                             incremental_speedup=totals['packed'] / totals['incremental'],
                             parallel_speedup=totals['packed'] / totals['parallel'],
                             incremental_state_bytes=inc.state_bytes,
                             gates=gates, mean_gates_evaluated_per_tick=float(np.mean(evaluated[1:])) / gates,
                             correct=sum(r['correct'] for r in rows if r['mode'] == mode))
        inc.close()
    report = dict(summary=summary, cases=cases, repeats=repeats, threads=threads, system=platform.platform(),
                  cpus=os.cpu_count(), load=os.getloadavg(),
                  method='Warm full conversations to the capacity limit (the GPU evaluator\'s cases and limit). packed and '
                         'incremental alternate order per case; parallel runs all cases on `threads` threads, one '
                         'incremental executor each (its time is wall-clock for all of them). Every '
                         'conversation is compared record for record and state for state (compare_runs). Load excluded.')
    (out / 'pairs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path, default=WEIGHTS)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    evaluate(a.weights, a.out, a.repeats, a.threads)
