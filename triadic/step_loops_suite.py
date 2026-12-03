"""Serial, resumable predeclared six-condition integer CPU experiment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from triadic.step_loops_run import VARIANTS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1]
    source={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in
            ('triadic/step_loops.py','triadic/step_loops_run.py','tern/intref_hybrid.py')}
    protocol=dict(steps=a.steps,seeds=a.seeds,variants=VARIANTS,source_sha256=source,
                  evaluation_seed=712345,evaluation_batches=64,training_seed_offset=10000,
                  device='cpu',matrix_arithmetic='int64',baseline_pr=485)
    protocol=json.loads(json.dumps(protocol))
    manifest=a.out/'protocol.json'
    if manifest.exists():assert json.loads(manifest.read_text())==protocol,'protocol changed'
    else:manifest.write_text(json.dumps(protocol,indent=2)+'\n')
    env={**os.environ,'TERN_NO_GPU':'1','TERN_DEVICE':'cpu','OMP_NUM_THREADS':'1',
         'OPENBLAS_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1'}
    variants=list(VARIANTS)
    for seed in a.seeds:
        order=variants[seed:]+variants[:seed]
        for name in order:
            out=a.out/f'{name}-s{seed}.json'
            if out.exists():print('retaining',out,flush=True);continue
            print('running',out,flush=True)
            with out.with_suffix('.log').open('w') as log:
                subprocess.run([sys.executable,'-m','triadic.step_loops_run','--variant',name,
                                '--seed',str(seed),'--steps',str(a.steps),'--out',str(out)],
                               env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
            r=json.loads(out.read_text())
            print(json.dumps(dict(run=out.name,accuracy={d:q['accuracy'] for d,q in r['final'].items()})),flush=True)
    for seed in a.seeds:
        rows=[json.loads((a.out/f'{v}-s{seed}.json').read_text()) for v in variants]
        assert len({r['input_batch_sha256'] for r in rows})==1
        assert len({r['evaluation_sha256'] for r in rows})==1
        assert all(r['overlap']==0 for r in rows)
    print('Complete: all conditions; identical input streams and evaluation sets; no train/test overlap.',flush=True)


if __name__=='__main__':main()
