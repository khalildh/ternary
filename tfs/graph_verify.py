"""Verify clean graph teachers through the actual C circuits and independent specs.

This is data validation, never model-policy evaluation. The executor deliberately
rejects controls outside its six supported components rather than claiming full
tool coverage. Each document starts with a private reset history.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

from . import tooleval as TE
from .graph_rl import Circuits, dump


def verify_case(circuit, case):
    circuit.reset()
    nxt = -1
    for token in case['prompt']:
        if nxt >= 0:
            raise ValueError('prompt would consume a compiled forced token')
        nxt = circuit.feed(token)
    if len(case['teacher']) != len(case['teacher_mask']):
        raise ValueError('teacher/provenance length differs')
    forced = 0
    for position, (token, written) in enumerate(zip(case['teacher'], case['teacher_mask'])):
        if written not in (0, 1) or bool(written) != (nxt < 0):
            raise ValueError(f'teacher provenance differs at {position}')
        if nxt >= 0:
            if token != nxt:
                raise ValueError(f'teacher forced output differs at {position}')
            forced += 1
        elif token >= circuit.ts.v0 and token not in circuit.supported:
            raise ValueError(f'teacher invokes unsupported component at {position}')
        nxt = circuit.feed(token)  # also checks compiled/spec agreement
    if nxt >= 0 or not case['teacher'] or case['teacher'][-1] != case['prompt'][-2]:
        raise ValueError('teacher does not finish cleanly')
    actual = [(kind, list(ids)) for kind, ids in TE.calls_of(circuit.ts, case['teacher'], case['teacher_mask'])]
    wanted = [(kind, list(ids)) for kind, ids in case['calls']]
    if actual != wanted:
        raise ValueError('teacher calls differ from case oracle')
    return forced


def verify(step, data, splits, *, worker=0, workers=1):
    if not 0 <= worker < workers:
        raise ValueError('invalid worker partition')
    data = Path(data)
    out = data / f'verification_{worker:02d}'
    c = Circuits(step, out, 2048)
    result = dict(complete=False, worker=worker, workers=workers,
                  executor='CPU C compiled networks with independent Python specifications',
                  components=[t.kind for t in c.spec_tools], model_evaluation=False, splits={})
    start = time.monotonic()
    try:
        for split in splits:
            path = data / (split + '.json')
            payload = path.read_bytes()
            cases = json.loads(payload)
            count = forced = longest = 0
            for index in range(worker, len(cases), workers):
                case = cases[index]
                try:
                    forced += verify_case(c, case)
                except Exception as exc:
                    raise ValueError(f'{split}[{index}] {case["id"]}: {exc}') from exc
                longest = max(longest, len(case['teacher']))
                count += 1
                if count % 256 == 0:
                    print(split, worker, count, flush=True)
            result['splits'][split] = dict(documents=count, forced_tokens=forced,
                                           max_teacher=longest, sha256=hashlib.sha256(payload).hexdigest())
            dump(out / 'result.json', result)
        result.update(complete=True, seconds=time.monotonic()-start)
        dump(out / 'result.json', result)
        return result
    finally:
        c.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--step', required=True); p.add_argument('--data', required=True)
    p.add_argument('--splits', nargs='+', default=['train', 'test', 'monitor', 'id_final'])
    p.add_argument('--worker', type=int, default=0); p.add_argument('--workers', type=int, default=1)
    a = p.parse_args()
    print(json.dumps(verify(a.step, a.data, a.splits, worker=a.worker, workers=a.workers)), flush=True)
