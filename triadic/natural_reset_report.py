"""Archive natural-representation reset results and descriptive hidden geometry."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from triadic import natural_reset as N
from triadic.step_loops import integer_matmuls


def geometry(seed,checkpoint):
    tr=N.Trainer(seed);tr.trace=False
    with np.load(checkpoint) as data:
        for name,st in tr.st.items():
            st.P[:]=data[name].reshape(st.P.shape)
            if name+'.e' in data:st.e[:]=data[name+'.e']
    x,q,s,_,_=N.episodes(seed,'fit');rows=[]
    with integer_matmuls():
        _,f=N.execute(tr,x,q,s)
        for i in (1,3,5,7,9):
            z=N.features(f['heads'][i]['x']).reshape(8,16,17)
            means=N.H.B.rdivs(z.sum(1),16)
            overall=N.H.B.rdivs(means.sum(0),8)
            within=int(((z-means[:,None,:])**2).sum())
            between=int(((means-overall)**2).sum()*16)
            memory=((z-z[np.arange(8)^1])**2).sum(-1).ravel()
            history=((z-np.roll(z,1,axis=1))**2).sum(-1).ravel()
            # Lower medians use only integer arithmetic; all distributions retained.
            rows.append(dict(step=i+1,within_history_squared=within,between_memory_squared=between,
                memory_flip_squared_median=int(np.sort(memory)[(len(memory)-1)//2]),history_change_squared_median=int(np.sort(history)[(len(history)-1)//2]),
                memory_flip_squared=memory.tolist(),history_change_squared=history.tolist()))
    return dict(seed=seed,rows=rows,scope='Descriptive distances on fitting states; initial memory labels used only for reporting, never for codec fitting or selection',checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    records=[];geometries=[];manifest={};a.out.mkdir(parents=True,exist_ok=True)
    for seed in range(3):
        path=a.runs/f's{seed}.json';r=json.loads(path.read_text())
        assert r['seed']==seed and r['steps']==3000 and len(r['trials'])==48
        for name,sha in r['sources'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha
        for v in r['results'].values():
            for score in v.values():assert score['examples']==384 and score['memory_total']==1152 and score['stream_total']==3456
        k=r['behavior']['classes'];assert all(t['classes']==k for t in r['trials'])
        records.append(r);shutil.copyfile(path,a.out/path.name)
        g=geometry(seed,a.runs/f's{seed}.npz');geometries.append(g)
        dest=a.out/f'geometry-s{seed}.json';dest.write_text(json.dumps(g,indent=2)+'\n')
        manifest[path.name]=hashlib.sha256(path.read_bytes()).hexdigest();manifest[dest.name]=hashlib.sha256(dest.read_bytes()).hexdigest()
        manifest[f's{seed}.npz']=g['checkpoint_sha256']
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    lines=['# Learned-representation comparison','',
        '384 fresh stream histories/memory combinations per seed; 12 outputs must all be correct. No hidden-state noise, rotations or selective scaling. Clustering capacity equals the number of discovered behavior classes within each seed.','',
        '| Method | Reset | Seed 0 | Seed 1 | Seed 2 | Pooled complete | Pooled memory answers | Pooled stream answers |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    internal=[r['internal'] for r in records]
    lines.append('| Internal | — | '+' | '.join(f"{v['complete']}/384" for v in internal)+f" | {sum(v['complete'] for v in internal)}/1152 | {sum(v['memory_correct'] for v in internal)}/3456 | {sum(v['stream_correct'] for v in internal)}/10368 |")
    for name in records[0]['results']:
        for interval in (1,2,4):
            vs=[r['results'][name][str(interval)] for r in records]
            lines.append(f'| {name} | {interval} | '+' | '.join(f"{v['complete']}/384" for v in vs)+f" | {sum(v['complete'] for v in vs)}/1152 | {sum(v['memory_correct'] for v in vs)}/3456 | {sum(v['stream_correct'] for v in vs)}/10368 |")
    lines+=['','## Fitting','']
    for r in records:lines.append(f"- Seed {r['seed']}: {r['behavior']['classes']} behavior classes; encoder attempts `{json.dumps(r['behavior']['attempts'])}`.")
    lines+=['','## Learned geometry at step 2','',
        '| Seed | Median memory-flip squared distance | Median stream-history-change squared distance | Within-history squared variation | Between-memory squared variation |',
        '| ---: | ---: | ---: | ---: | ---: |']
    for g in geometries:
        v=g['rows'][0];lines.append(f"| {g['seed']} | {v['memory_flip_squared_median']} | {v['history_change_squared_median']} | {v['within_history_squared']} | {v['between_memory_squared']} |")
    lines+=['','Geometry measurements are descriptive, not causal attribution. All five sampled phases and paired-distance distributions are retained. [Protocol and interpretation](../../natural_reset.md).','']
    (a.out/'README.md').write_text('\n'.join(lines));print('\n'.join(lines))

if __name__=='__main__':main()
