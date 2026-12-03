"""Archive all three seeds of the shared-codec experiment, including failures."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); records=[]; manifest={}
    source=hashlib.sha256(Path('triadic/multitask_reset.py').read_bytes()).hexdigest()
    for seed in range(3):
        path=a.runs/f's{seed}.json'; r=json.loads(path.read_text())
        assert r['seed']==seed and r['steps']==3000 and r['source_sha256']==source
        train=set(map(tuple,r['training_rows'])); heldout=set(map(tuple,r['heldout_rows']))
        assert len(train)==240 and len(heldout)==80 and not train & heldout
        for mode,result in r['results'].items():
            for split,count in [('train',144),('heldout',48)]:
                x=result[split]; assert x['examples']==count and 0<=x['correct']<=count
                assert sum(t['correct'] for t in x['tasks'].values())==x['correct']
                assert sum(t['examples'] for t in x['tasks'].values())==count
        records.append(r)
        manifest[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        manifest[path.with_suffix('.npz').name]=hashlib.sha256(path.with_suffix('.npz').read_bytes()).hexdigest()
    a.out.mkdir(parents=True,exist_ok=True)
    for seed in range(3): shutil.copyfile(a.runs/f's{seed}.json',a.out/f's{seed}.json')
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    lines=['# Shared codec: three-seed results','',
           'Complete eight-step trajectories on 48 held-out corridor combinations per seed. The teacher saw all combinations; only codec fitting held these initial combinations out.','',
           '| Mode | Seed 0 | Seed 1 | Seed 2 | Pooled |','| --- | ---: | ---: | ---: | ---: |']
    for mode in records[0]['results']:
        vals=[r['results'][mode]['heldout']['correct'] for r in records]
        lines.append('| '+mode+' | '+' | '.join(f'{v}/48' for v in vals)+f' | {sum(vals)}/144 |')
    lines+=['','## Held-out task breakdown, pooled across seeds','',
            '| Mode | Color | Shape | XOR | Joint |','| --- | ---: | ---: | ---: | ---: |']
    for mode in records[0]['results']:
        vals=[sum(r['results'][mode]['heldout']['tasks'][str(t)]['correct'] for r in records) for t in range(4)]
        lines.append('| '+mode+' | '+' | '.join(f'{v}/36' for v in vals)+' |')
    lines+=['','## Encoder fitting','']
    for r in records:
        lines.append(f"- Seed {r['seed']}: classes per node {r['classes']}; attempts `{json.dumps(r['encoder_attempts'])}`.")
    lines+=['','[Protocol and limitations](../../multitask_reset.md). Raw JSON includes training histories, both split scores, task breakdowns, split membership and source/state hashes. Manifest records local checkpoint hashes; checkpoint binaries are not committed.','']
    (a.out/'README.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__=='__main__': main()
