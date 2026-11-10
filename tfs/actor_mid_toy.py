"""Reproduce the combined compiled actors/mid-layer skill experiment on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from ternary.paths import ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'build/actor_mid_repro')
    p.add_argument('--steps',type=int,default=6000);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--warmup-steps',type=int,default=0)
    p.add_argument('--leaf-slots',type=int,choices=range(9),default=2)
    p.add_argument('--inline-stage',choices=['publish','eq'],default='publish')
    p.add_argument('--balance',type=int,choices=[0,1],default=1)
    a=p.parse_args();out=a.out.resolve()
    if out.exists():p.error('choose a fresh output directory; existing artifacts are preserved')
    if a.steps<=0:p.error('--steps must be positive')
    if a.warmup_steps<0:p.error('--warmup-steps must be nonnegative')
    os.environ.update(TERN_DEVICE='cpu',TERN_NO_GPU='1',TERN_THREADS='2',OMP_NUM_THREADS='2',
        OPENBLAS_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2')
    # Configure CPU libraries before importing NumPy through the data/decoder.
    from . import actor_mid_data as D
    from .actor_mid_eval import score
    manifest=D.build(out/'data',a.inline_stage);binary=out/'train'
    subprocess.run([sys.executable,'-m','tern.compiler','examples/actor_mid_train.tern','-o',str(binary)],cwd=ROOT,check=True)
    command=[str(binary),'actor-mid-train',str(out/'data'),str(out/'trained'),str(a.steps),f'seed={a.seed}',
        f'warm_steps={a.warmup_steps}',f'balance={a.balance}',f'leaf_slots={a.leaf_slots}']
    start=time.monotonic()
    with (out/'train.log').open('w') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    seconds=time.monotonic()-start
    training=dict(command=command,joint_steps=a.steps,warmup_steps=a.warmup_steps,balance=a.balance,leaf_slots=a.leaf_slots,inline_stage=a.inline_stage,seed=a.seed,cpu_threads=2,seconds=seconds,
        input_positions=a.steps*16*D.SEQ+a.warmup_steps*32*10,train_tasks=manifest['train_tasks'],rows=manifest['rows'],
        binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
    (out/'training.json').write_text(json.dumps(training,indent=2)+'\n')
    score(out/'trained'/f'step_{a.steps+a.warmup_steps:05d}',out/'data',out/'evaluation')


if __name__=='__main__':main()
