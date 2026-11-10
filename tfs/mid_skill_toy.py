"""Train and evaluate the matched CPU mid-layer skill experiment.

python -m tfs.mid_skill_toy --out build/mid_skill_repro
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ternary.paths import ROOT
from . import mid_skill_data as D
from .mid_skill_eval import score


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'build/mid_skill')
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--seed',type=int,default=0)
    a=p.parse_args();out=a.out.resolve()
    if out.exists():p.error('choose a fresh output directory; existing artifacts are preserved')
    if a.steps<=0:p.error('--steps must be positive')
    os.environ.update(TERN_DEVICE='cpu',TERN_NO_GPU='1',TERN_THREADS='2',OMP_NUM_THREADS='2',
                      OPENBLAS_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2')
    manifest=D.build(out/'data')
    binary=out/'train'
    subprocess.run([sys.executable,'-m','tern.compiler','examples/mid_skill_train.tern','-o',str(binary)],
                   cwd=ROOT,check=True)
    command=[str(binary),'mid-train',str(out/'data'),str(out/'trained'),str(a.steps),f'seed={a.seed}']
    start=time.monotonic()
    with (out/'train.log').open('w') as log:
        subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    training_seconds=time.monotonic()-start
    step=out/'trained'/f'step_{a.steps:05d}'
    result=score(step,out/'data')
    result['training']=dict(command=command,steps=a.steps,seed=a.seed,cpu_threads=2,
        input_positions=a.steps*32*D.SEQ,supervised_targets=a.steps*64,
        seconds=training_seconds,corpus=manifest['stats'],
        binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
    (out/'evaluation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['summary'],indent=2),flush=True)


if __name__=='__main__':main()
