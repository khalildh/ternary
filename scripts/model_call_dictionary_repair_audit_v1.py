"""Read-only diagnostic of the repair; never changes frozen scoring or gates."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import model_call_chain_data_v1 as D
from scripts import model_call_dictionary_repair_v1 as F
from scripts import model_call_seed_pilot as P
from tfs.native_capability import file_hash


def first_reply(folder, prefix_length):
    path = folder / 'actual.npy'
    trace = np.load(path)[:int((folder / 'actual.npy.progress').read_text())]
    starts = np.flatnonzero((trace[:, 0] == F.DEFINE) & (trace[:, 1] == 0)
                           & (np.arange(len(trace)) >= prefix_length))
    evidence = dict(trace_sha256=file_hash(path), found_call=False, found_reply=False,
                    next_policy_token=None, first_call_span=None)
    if not len(starts): return evidence
    start = int(starts[0]); evidence['found_call'] = True
    ends = [i for i in range(start, len(trace)) if trace[i, 0] in (F.DONE, F.DONE + 1) and trace[i, 1] == 1]
    if not ends: return evidence
    end = ends[0]
    evidence.update(found_reply=True, first_call_span=trace[start:end + 1, :2].tolist(),
                    terminal_token=int(trace[end, 0]), admission=trace[start, 6:9].tolist(),
                    completion=trace[end, 9:12].tolist())
    if end + 1 < len(trace) and trace[end + 1, 1] == 0:
        evidence['next_policy_token'] = int(trace[end + 1, 0])
    return evidence


def audit(out):
    plan = P.verify(out); repair = D.read(out / 'repair.json')
    new = D.read(out / 'gates/tools/paired_100.json')
    old = D.read(F.OLD / 'gates/tools/paired_100.json')
    eval_plan = D.read(out / 'gates/tools/plan.json')
    lengths = np.load(eval_plan['assets']['lengths']['path'])
    assert eval_plan['checkpoints']['seed2'] == plan['candidate']
    arms = {'raw': new['checkpoints']['start'], 'joint': old['checkpoints']['seed2'],
            'repair': new['checkpoints']['seed2']}
    sources = {'raw': out / 'gates/tools/start', 'joint': F.OLD / 'gates/tools/seed2',
               'repair': out / 'gates/tools/seed2'}
    successful = set(repair['source']['valid_success_cases']); cases = []
    for row in eval_plan['selected']:
        if not row['family'].startswith('dictionary.'): continue
        index = row['case']; traces = {}
        for arm, source in sources.items():
            traces[arm] = first_reply(source / f'case{index:03d}', int(lengths[index]))
            score = next(r for r in arms[arm]['cases'] if r['case'] == index)
            assert traces[arm]['trace_sha256'] == score['trace_sha256']
        spans = [traces[a]['first_call_span'] for a in ('raw', 'joint', 'repair')]
        cases.append(dict(case=index, expected_success=index in successful, traces=traces,
                          identical_first_call_and_reply=spans[0] is not None and spans[0] == spans[1] == spans[2]))
    assert len(cases) == 23
    metrics = {}; transitions = {}
    for arm, scores in arms.items():
        metrics[arm] = {}
        for name, predicate in [('successful_dictionary', lambda i: i in successful),
                                ('remaining_79', lambda i: i not in successful), ('all_100', lambda i: True)]:
            selected = [r for r in scores['cases'] if predicate(r['case'])]
            metrics[arm][name] = dict(cases=len(selected), answers=sum(r['answer_correct'] for r in selected),
                exact_calls=sum(r['call_sequence_exact'] for r in selected),
                both=sum(r['answer_correct'] and r['call_sequence_exact'] for r in selected))
        transitions[arm] = {name: dict(Counter(str(r['traces'][arm]['next_policy_token']) for r in cases
                            if r['expected_success'] == success)) for name, success in [('successful', True), ('missing', False)]}
    return dict(format='dictionary-repair-transition-audit-v1', candidate=plan['candidate'],
        checkpoint_sha256=D.read(out / 'candidate_descriptor.json')['pins']['checkpoint_sha256'],
        preregister_sha256=file_hash(out / 'preregister.json'), repair_sha256=file_hash(out / 'repair.json'),
        source_report_sha256={str(p): file_hash(p) for p in [out / 'gates/tools/paired_100.json', F.OLD / 'gates/tools/paired_100.json']},
        metrics=metrics, post_reply_tokens=transitions, cases=cases,
        scope='Post-run diagnosis using unchanged exact-match metrics. No whitespace normalization, rescoring, promotion or further training. Matched global budget does not isolate example-boundary effects.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--out', required=True, type=Path); p.add_argument('--portable', required=True, type=Path)
    args = p.parse_args(); result = audit(args.out)
    D.save(args.out / 'dictionary_repair_audit.json', result); D.save(args.portable, result)
    print(__import__('json').dumps(dict(metrics=result['metrics'], post_reply_tokens=result['post_reply_tokens'])), flush=True)
