"""Validate and archive the controlled geometry stress and encoder control."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rs=[];ps=[];manifest={}
    for seed in range(3):
        pair=[]
        for prefix in ('','perceptron-'):
            path=a.runs/f'{prefix}s{seed}.json';r=json.loads(path.read_text());assert r['seed']==seed
            for name,sha in r['sources'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha
            manifest[path.name]=hashlib.sha256(path.read_bytes()).hexdigest();pair.append(r)
        r,c=pair;assert r['checkpoint_sha256']==c['checkpoint_sha256']
        assert r['internal']['correct']==384
        for block in r['records']:
            assert len(block['trials'])==48
            for row in block['trials']:assert row['validation']['examples']==192
            for result in block['results'].values():
                for score in result.values():assert score['examples']==384 and 0<=score['correct']<=384
        rs.append(r);ps.append(c)
    a.out.mkdir(parents=True,exist_ok=True)
    for seed in range(3):
        for prefix in ('','perceptron-'):shutil.copyfile(a.runs/f'{prefix}s{seed}.json',a.out/f'{prefix}s{seed}.json')
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    lines=['# Controlled small-signal / large-distractor results','',
        'Complete 12-step trajectories pooled over three seeds, 384 odd-parity nuisance cases each. Each codec has eight codes. This is engineered codec-input geometry, not a newly trained natural representation.','',
        '| Amplitude | Method | Reset 1 | Reset 2 | Reset 4 |','| ---: | --- | ---: | ---: | ---: |']
    for index,amplitude in enumerate((0,256,16384)):
        for method in ['behavior_perceptron']+list(rs[0]['records'][index]['results']):
            vals=[]
            for interval in (1,2,4):
                if method=='behavior_perceptron':count=sum(p['records'][index]['results'][str(interval)]['correct'] for p in ps)
                else:count=sum(r['records'][index]['results'][method][str(interval)]['correct'] for r in rs)
                vals.append(f'{count}/1152')
            lines.append(f'| {amplitude} | {method} | '+' | '.join(vals)+' |')
    lines+=['','`behavior` uses an exact behavior-group mean classifier; `behavior_perceptron` uses the previous-style linear integer perceptron with a 500-epoch budget. `*_sse` selects the unsupervised fitting-error winner; `*_validation` uses even-parity task validation before odd-parity evaluation.','',
        '## Encoder fitting and measured distance contrast','',
        '| Seed | Perceptron epochs at amplitudes 0 / 256 / 16384 | Signal-flip squared distance | Large nuisance-flip squared distance |',
        '| ---: | --- | ---: | ---: |']
    for r,c in zip(rs,ps):
        last=r['records'][-1]
        lines.append(f"| {r['seed']} | {' / '.join(str(q['fit']['epochs']) for q in c['records'])} | {last['signal_flip_squared_distance']} | {last['nuisance_flip_squared_distance']} |")
    lines+=['','[Protocol and limitations](../../tiny_signal_reset.md). All records retain failures, all restarts, validation scores, encoder fitting errors, source hashes and frozen checkpoint hashes.','']
    (a.out/'README.md').write_text('\n'.join(lines));print('\n'.join(lines))

if __name__=='__main__':main()
