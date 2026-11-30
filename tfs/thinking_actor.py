"""Shared transformer refinement iterations before a compiled actor request."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from tern import intref_hybrid as H
from triadic.sparse_integer import sparse_integer_matmuls
from . import joint_actor_block as J


class Thinking(J.Joint):
    def __init__(self,*args,iterations=1,**kwargs):
        if iterations not in (1,2,4):raise ValueError('iterations must be 1, 2, or 4')
        super().__init__(*args,**kwargs);self.iterations=iterations

    def forward_call(self,memory,state,values,books,modes,targets=None):
        if self.iterations==1:return super().forward_call(memory,state,values,books,modes,targets)
        tok=np.full(self.cfg.N,J.EMPTY,np.int64)
        blank=np.full((self.cfg.B,J.T),-1,np.int64)
        anchor=J.inputs(memory,state,values,books,modes,self.normalize)
        tape=[];previous=None
        for i in range(self.iterations):
            x=anchor.copy().reshape(self.cfg.B,J.T,J.DIM)
            if previous is not None:
                x[:,J.NAMES:]+=J.carry(previous.reshape(-1,J.DIM),True).reshape(self.cfg.B,J.QUERIES,J.DIM)
            labels=targets if i==self.iterations-1 and targets is not None else blank
            f=self.forward(tok,np.asarray(labels).reshape(-1),x_in=x.reshape(self.cfg.N,J.DIM))
            f['refinement_input']=previous
            tape.append(f)
            previous=f['x'].reshape(self.cfg.B,J.T,J.DIM)[:,J.NAMES:].copy()
        result=dict(tape[-1]);result['inner_tape']=tape
        return result

    def backward(self,f,tok,t):
        if self.iterations==1:return super().backward(f,tok,t)
        tape=f['inner_tape'];total={};future=None;anchor_grad=np.zeros_like(f['x'])
        # The outer unroll has weighted the final loss and may attach a future
        # call's residual gradient. Intermediate iterations have no labels.
        tape[-1]['dlogits']=f['dlogits']
        for i in reversed(range(self.iterations)):
            step=tape[i]
            if i==self.iterations-1 and 'dxin' in f:step['dxin']=f['dxin']
            elif future is not None:
                extra=np.zeros_like(f['x']).reshape(self.cfg.B,J.T,J.DIM)
                extra[:,J.NAMES:]=future
                step['dxin']=extra.reshape(self.cfg.N,J.DIM)
            gradients=H.Trainer.backward(self,step,tok,t*self.iterations+i)
            for name,g in gradients.items():total[name]=total.get(name,0)+g
            anchor_grad+=step['dx0']
            if i:
                dx=step['dx0'].reshape(self.cfg.B,J.T,J.DIM)[:,J.NAMES:].reshape(-1,J.DIM)
                previous=step['refinement_input'].reshape(-1,J.DIM)
                future=H.B.inorm_bwd(previous*J.CARRY,np.full(J.DIM,4096,np.int64),dx*J.CARRY,J.DIM)[0]*J.CARRY
                future=future.reshape(self.cfg.B,J.QUERIES,J.DIM)
        f['dx0']=H.satc(anchor_grad)
        return {n:H.satc(g) for n,g in total.items()}


def train(out,iterations,steps=1000,seed=0):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    source=Path(f'build/joint-actor-normalized-s{seed}/model.npz')
    with np.load(source) as p:tr=Thinking(seed,batch=4,steps=steps,normalize=True,
        iterations=iterations,params={n:p[n] for n in p.files})
    cases=json.loads(Path('build/actor-graph-curriculum-v2/train.graphs.json').read_text())
    rng=np.random.default_rng(712300+seed);history=[];start=time.perf_counter()
    with sparse_integer_matmuls() as ops:
        for step in range(steps):
            info=tr.train_joint(J.batch(rng,cases,4))
            if step==0 or (step+1)%100==0:
                row=dict(step=step+1,loss=info['loss']/max(1,info['targets'])/65536,
                         seconds=time.perf_counter()-start)
                history.append(row);print(json.dumps(row),flush=True)
        np.savez(out/'model.npz',**tr.params())
        result=dict(seed=seed,steps=steps,iterations=iterations,width=16,normalize=True,
            initial_checkpoint_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            checkpoint_sha256=hashlib.sha256((out/'model.npz').read_bytes()).hexdigest(),
            integer_operations=dict(ops),history=history)
    (out/'training.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True)
    p.add_argument('--iterations',type=int,required=True);p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--seed',type=int,default=0)
    a=p.parse_args();train(a.out,a.iterations,a.steps,a.seed)
