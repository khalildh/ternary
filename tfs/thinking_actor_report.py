"""Archive every internal-refinement condition and paired feedback result."""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np


def archive(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    runs=[];summary=[];seen=set();cases={};checks=Counter();details=defaultdict(Counter)
    initial=set()
    with gzip.open(out/'episodes.jsonl.gz','wt') as stream:
        for k in (1,2,4):
            train=Path(f'build/thinking-actor-k{k}-s0');evaluation=Path(f'build/thinking-actor-eval-k{k}-s0')
            t=json.loads((train/'training.json').read_text());r=json.loads((evaluation/'report.json').read_text())
            assert t['steps']==1000 and t['iterations']==k and r['checkpoint_unchanged']
            assert t['checkpoint_sha256']==r['checkpoint_sha256']
            initial.add(t['initial_checkpoint_sha256'])
            for name,src in [('training',train/'training.json'),('evaluation',evaluation/'report.json')]:
                shutil.copyfile(src,out/f'k{k}-{name}.json')
            for phase in ('before','after'):
                shutil.copyfile(f'build/thinking-actor-{phase}-k{k}.json',out/f'k{k}-{phase}.json')
            if k>1:
                shutil.copyfile(f'build/thinking-actor-k{k}-truncated-to1.json',out/f'k{k}-truncated-to1.json')
            with np.load(train/'model.npz') as params:
                parameters=sum(a.size for n,a in params.items() if not n.endswith('.e'))
            runs.append(dict(iterations=k,parameters=parameters,training_seconds=t['history'][-1]['seconds'],
                training_matmuls=t['integer_operations']['matmuls'],checkpoint_sha256=r['checkpoint_sha256']))
            summary.extend(r['summary'])
            assert r['block_iterations']==k*r['state_preservation_checks']
            checks['block_iterations']+=r['block_iterations']
            checks['state_preservation']+=r['state_preservation_checks']
            checks['cross_owner_visible_rows']+=r['cross_owner_visible_rows']
            for line in (evaluation/'episodes.jsonl').read_text().splitlines():
                row=json.loads(line);identity=(row['requested_calls'],row['index'])
                key=(k,row['interval'],*identity);assert key not in seen;seen.add(key)
                signature=json.dumps([row['case'],row['expected_pcs']],sort_keys=True)
                assert cases.setdefault(identity,signature)==signature
                assert len(row['refinement_hashes'])==row['state_preservation_checks']
                assert all(len(h)==k for h in row['refinement_hashes'])
                if k>1:
                    checks['multi_iteration_calls']+=len(row['refinement_hashes'])
                    checks['calls_with_changing_internal_state']+=sum(len(set(h))>1 for h in row['refinement_hashes'])
                detail=details[f"k{k}-interval{row['interval']}"]
                detail['examples']+=1
                for field in ('complete_chain','correct_ordered_requests','answer_correct','filesystem_correct','halted'):
                    detail[field]+=bool(row[field])
                detail['answer_only_failure']+=bool(row['correct_ordered_requests'] and row['filesystem_correct']
                    and row['halted'] and not row['answer_correct'] and row['error'] is None)
                detail['compiled_tool_events']+=len(row['events'])
                stream.write(json.dumps(row)+'\n')
    assert len(initial)==1 and len(seen)==3*2*7*64
    prior_path=Path('docs/results/joint_actor_block/normalized-s0-evaluation.json')
    prior=json.loads(prior_path.read_text())
    assert prior['checkpoint_sha256']==next(iter(initial))
    shutil.copyfile(prior_path,out/'initial-checkpoint-evaluation.json')
    shutil.copyfile('build/thinking-actor-regression-tests.log',out/'tests.log')
    sources=['tfs/thinking_actor.py','tfs/thinking_actor_eval.py','tfs/thinking_actor_probe.py',
             'tfs/thinking_actor_report.py','tfs/joint_actor_block.py','tfs/joint_actor_eval.py','tests/test_thinking_actor.py']
    result=dict(runs=runs,summary=summary,details=dict(details),checks=dict(checks),
        initialization_sha256=next(iter(initial)),
        initial_checkpoint_summary=prior['summary'],
        source_sha256={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in sources},
        data_sha256={n:hashlib.sha256(Path('build/actor-graph-curriculum-v2',n).read_bytes()).hexdigest()
                     for n in ('manifest.json','train.graphs.json')})
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Internal refinement before actor requests','',
        '| Iterations | Discrete complete | Hybrid complete | Discrete requests | Hybrid requests |',
        '|---|---:|---:|---:|---:|']
    for k in (1,2,4):
        a=details[f'k{k}-interval1'];b=details[f'k{k}-interval2']
        lines.append(f"| {k} | {a['complete_chain']}/448 | {b['complete_chain']}/448 | "
                     f"{a['correct_ordered_requests']}/448 | {b['correct_ordered_requests']}/448 |")
    lines += ['', 'One common initialization, three 1,000-update continuations. Each condition uses',
        '64 programs at seven lengths. This is not a multi-seed or compute-matched comparison.',
        '', 'See [architecture, training and limitations](../../thinking_actor_block.md).',
        'The archive contains all 2,688 episodes and internal-state hashes, three training histories,',
        'before/after and truncated-loop probes, source/checkpoint hashes, and CPU test results.']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True)
    archive(p.parse_args().out)
