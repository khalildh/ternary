"""Score checkpoints of plain fine-tuning (examples/reglu_selfimprove_train.tern) on DEV (out-of-range nested tasks of
the DEV pairs) and on the agent's in-range held-out tasks (tfs/actor_mid_data.py cases()'s tests, every family).
Never SEALED. Python: the reference decoder is Python (tfs/actor_mid.py).

    uv run python scripts/research_reglu_selfimprove/probe_score.py AGENT_DATA STEP_DIR... [--inrange]
"""
import argparse
import json
import time

from tfs import actor_mid_data as D
from tfs import reglu_selfimprove_spec as S

p = argparse.ArgumentParser()
p.add_argument('data')
p.add_argument('steps', nargs='+')
p.add_argument('--inrange', action='store_true')
p.add_argument('--modes', default='inline,token')
a = p.parse_args()
dev = S.tasks('dev')
inr = []
if a.inrange:
    _, tests = D.cases()
    inr = [tuple(c) for fam in ('leaf', 'delegate', 'nested', 'deep', 'chain', 'siblings') for c in tests[fam]]
for step in a.steps:
    t0 = time.time()
    r = dict(step=step, dev=S.score(step, a.data, dev, a.modes.split(',')))
    if inr:
        r['inrange'] = S.score(step, a.data, inr, a.modes.split(','))
    print(json.dumps(dict(step=step, seconds=round(time.time() - t0),
                          **{f'{k}_{m}': sum(r[k][m]) for k in ('dev', 'inrange') if k in r for m in r[k]},
                          n_dev=len(dev), n_inrange=len(inr))), flush=True)
