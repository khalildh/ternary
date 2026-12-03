"""Depth curriculum and capability retention for the full recurrent actor toy."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from triadic.sparse_integer import sparse_integer_matmuls
from . import recurrent_actor_model as M,recurrent_actor_data as A,joint_actor_block as J


def curriculum(rng,step,steps):
    fraction=step*100//steps
    choices=(1,) if fraction<20 else (1,2) if fraction<50 else (1,2,4)
    depth=int(rng.choice(choices))
    references=1 if depth==1 else int(rng.integers(1,min(depth,3)+1))
    return depth,references


def train(out,seed=0,steps=4000,control=False,initial=None):
    if initial is not None and control:raise ValueError('Continuation is for the recurrent model only')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    source=Path(f'build/joint-actor-normalized-s{seed}/model.npz')
    with np.load(source) as p:base={n:p[n] for n in p.files}
    teacher=J.Joint(seed,batch=4,normalize=True,params=base)
    params=None;parent_steps=0
    if initial is not None:
        initial=Path(initial)
        meta=json.loads((initial.parent/'training.json').read_text())
        if meta['control'] or meta['seed']!=seed:raise ValueError('Expected matching recurrent checkpoint')
        parent_steps=meta.get('total_updates',meta['steps'])
        with np.load(initial) as p:params={n:p[n] for n in p.files}
    model=M.RecurrentActor(base,seed,batch=4,steps=steps,params=params)
    cases=json.loads(Path('build/actor-graph-curriculum-v2/train.graphs.json').read_text())
    # Reserve a spread of programs for development; the original base model has
    # seen this source corpus, so these are adaptation validation, not held-out
    # pretraining examples. Final program tests are a separate existing split.
    cases=[case for i,case in enumerate(cases) if i%11]
    rng=np.random.default_rng(508190+seed+parent_steps);history=[];start=time.perf_counter();seen={}
    with sparse_integer_matmuls() as ops:
        for step in range(steps):
            scheduled,refs=curriculum(rng,step,steps) if initial is None else curriculum(rng,3,4)
            sample=A.batch(rng,cases,4,refs);depth=1 if control else scheduled
            info=model.train_batch(sample,depth,teacher=teacher if refs==1 else None)
            key=f'{depth}:{refs}';seen[key]=seen.get(key,0)+1
            if step==0 or (step+1)%100==0:
                row=dict(step=step+1,depth=depth,references=refs,
                    loss=info['loss']/max(1,info['targets'])/65536,
                    gate_loss=info['gate_loss']/max(1,info['examples'])/65536,
                    proposal_correct=info['ready'],proposals=info['examples'],seconds=time.perf_counter()-start)
                history.append(row);print(json.dumps(row),flush=True)
            if (step+1)%500==0:
                np.savez(out/f'step_{step+1:05}.npz',**model.params())
                np.savez(out/'optimizer_latest.npz',**model.state())
                (out/'resume_latest.json').write_text(json.dumps(dict(step=step+1,rng=rng.bit_generator.state)))
        np.savez(out/'model.npz',**model.params())
        result=dict(seed=seed,steps=steps,total_updates=parent_steps+steps,control=control,history=history,curriculum_counts=seen,
            continuation_from=str(initial) if initial is not None else None,
            continuation_sha256=hashlib.sha256(initial.read_bytes()).hexdigest() if initial is not None else None,
            optimizer_reinitialized=True,
            checkpoint_sha256=hashlib.sha256((out/'model.npz').read_bytes()).hexdigest(),
            initial_checkpoint_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            integer_operations=dict(ops),parameters=sum(a.size for n,a in model.params().items() if not n.endswith('.e')))
    (out/'training.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--control',action='store_true');p.add_argument('--initial');a=p.parse_args()
    train(a.out,a.seed,a.steps,a.control,a.initial)
