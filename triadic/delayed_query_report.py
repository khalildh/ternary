"""Validate and archive the delayed-query comparison without dropping seeds."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    combined=[];manifest={};names=[]
    for seed in range(3):
        files=[a.runs/f'{prefix}s{seed}.json' for prefix in ('','qbi-','sr-')]
        base,qbi,sr=[json.loads(p.read_text()) for p in files]
        for r in (base,qbi,sr):
            assert r['seed']==seed and r['arithmetic']=='integer CPU'
            hashes=r['source_sha256']
            if isinstance(hashes,str):hashes={'triadic/delayed_query_reset.py':hashes}
            for name,sha in hashes.items():assert digest(name)==sha,(name,seed)
        assert base['steps']==3000 and sr['steps']==2000
        assert qbi['teacher_checkpoint_sha256']==sr['teacher_checkpoint_sha256']==digest(a.runs/f's{seed}.npz')
        results=dict(base['results'])
        results.update({f'qbi_mlp/{k}':v for k,v in qbi['results'].items()})
        results.update({f'sr_{k}':v for k,v in sr['results'].items()})
        for row in results.values():
            for split in ('seen_nuisance','heldout_nuisance'):
                r=row[split];assert r['examples']==384 and r['answers']==1152
                assert 0<=r['complete']<=384 and 0<=r['answers_correct']<=1152
        combined.append(results)
        for path in files:
            names.append(path);manifest[path.name]=digest(path)
        for path in [a.runs/f's{seed}.npz',a.runs/f'sr-s{seed}.npz']:manifest[path.name]=digest(path)
    a.out.mkdir(parents=True,exist_ok=True)
    for path in names:shutil.copyfile(path,a.out/path.name)
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    lines=['# Delayed-query comparison','',
           'Complete 12-step trajectories on 384 odd-parity nuisance cases per seed. This split is held out from frozen-codec fitting, not from teacher or SR joint training. All six orders of three later read commands are included.','',
           '| Method / reset interval | Seed 0 | Seed 1 | Seed 2 | Pooled complete | Pooled read answers |',
           '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name in combined[0]:
        r=[c[name]['heldout_nuisance'] for c in combined]
        vals=[v['complete'] for v in r];answers=sum(v['answers_correct'] for v in r)
        lines.append('| '+name+' | '+' | '.join(f'{v}/384' for v in vals)+f' | {sum(vals)}/1152 | {answers}/3456 |')
    lines+=['','The QBI variants are integer binary adaptations without optional distillation. `centroids` is an unsupervised control, not SR-RNN. `sr_soft` and `sr_hard` use the same jointly fine-tuned weights and centroids; soft mixtures have more than eight possible memory values. SR receives 2,000 extra task updates. These are not compute-matched reproductions of published benchmarks.','',
            '[Full protocol and limitations](../../delayed_query_reset.md). Raw records retain every seed, training histories, code occupancy, both evaluation splits and hashes. Checkpoint binaries stay local.','']
    (a.out/'README.md').write_text('\n'.join(lines));print('\n'.join(lines))

if __name__=='__main__':main()
