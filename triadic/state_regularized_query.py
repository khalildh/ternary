"""Integer SR-style centroid mixture, jointly task-fine-tuned on delayed queries.

Implements dot-product probabilities and weighted centroids (Wang & Niepert,
2019 equations 3 and 5) between recurrent cells. Uses integer fixed point,
triadic cells, deterministic mixture training, and hard/soft evaluation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from triadic.delayed_query_reset import Trainer,observations,targets,execute,evalset,Centroids
from triadic.step_loops import H,integer_matmuls,state_hash


def project(x,s):
    z=x.copy();z[:,:7]=0
    scores=H.B.rdivs(z@s.T,65536*17//4)
    e=H.R.iexp(scores-scores.max(-1,keepdims=True)); total=e.sum(-1,keepdims=True)
    p=((e<<24)+(total>>1))//total
    return H.B.rdivs(p@s,1<<24), (z,p)


def project_backward(dy,s,tape):
    z,p=tape
    dp=H.B.rdivs(dy@s.T,65536)
    ds=H.B.rdivs(p*(dp-H.B.rdivs((p*dp).sum(-1,keepdims=True),1<<24)),1<<24)
    dx=H.B.rdivs(ds@s,65536*17//4);dx[:,:7]=0
    gs=H.B.rdivs(p.T@dy,1<<24)+H.B.rdivs(ds.T@z,65536*17//4)
    gs[:,:7]=0
    return dx,gs


class SRTrainer(Trainer):
    sr_interval=2
    hard=False
    def _ffn_forward(self,L,l,x):
        state=super()._ffn_forward(L,l,x)
        if (l+1)%self.sr_interval or l+1==self.iterations:return state
        out,tape=project(state,self.centroids)
        if self.hard:out=self.centroids[tape[1].argmax(-1)]
        L['sr_tape']=tape
        return out
    def _ffn_backward(self,G,L,l,dx,*rest):
        if 'sr_tape' in L:
            dx,gs=project_backward(dx,self.centroids,L['sr_tape']);self.centroid_grad+=gs
        return super()._ffn_backward(G,L,l,dx,*rest)
    def train_trace(self,*a,**kw):
        if self.hard:raise ValueError('hard assignment evaluation only')
        self.centroid_grad=np.zeros_like(self.centroids)
        info=super().train_trace(*a,**kw)
        # Q24 loss derivative -> Q16 parameters, LR 1/64, mean batch.
        delta=H.B.rdivs(self.centroid_grad,self.cfg.B*(1<<14))
        self.centroids=np.clip(self.centroids-delta,-(1<<20),1<<20)
        self.centroids[:,:7]=0
        return info


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    tr=SRTrainer(a.seed,a.steps);rng=np.random.default_rng(22000+a.seed)
    with np.load(a.checkpoint) as d:
        for n,st in tr.st.items():
            st.P[:]=d[n].reshape(st.P.shape)
            if n+'.e' in d:st.e[:]=d[n+'.e']
    history=[]
    with integer_matmuls():
        # Initialize eight centers from teacher states, then update with task loss.
        tr.sr_interval=100;tr.trace=False
        bits=rng.integers(0,2,(128,3),dtype=np.int64);noise=rng.integers(0,2,(128,4),dtype=np.int64)
        _,f=execute(tr,observations(bits,noise),np.full((12,128),3,np.int64))
        tr.centroids=Centroids(np.concatenate([h['x'] for h in f['heads'][:8]]),8,a.seed).prototypes.copy()
        tr.centroids[:,:7]=0;tr.sr_interval=2;tr.trace=True;tr.cfg.B=tr.cfg.N=32
        for step in range(a.steps):
            bits=rng.integers(0,2,(32,3),dtype=np.int64);noise=rng.integers(0,2,(32,4),dtype=np.int64)
            q=rng.integers(0,4,(12,32),dtype=np.int64);tr.queries=q
            info=tr.train_trace(np.zeros(32,np.int64),targets(bits,q),observations(bits,noise))
            if step==0 or (step+1)%250==0:
                r=dict(step=step+1,loss=info['loss']/info['targets']/65536,centroid_update_l1=int(np.abs(tr.centroid_grad).sum()));history.append(r);print(json.dumps(r),flush=True)
        before=state_hash(tr);s=tr.centroids.copy();tr.trace=False
        rows,x,q,t=evalset();heldout=(((rows[:,1,None]>>np.arange(4))&1).sum(-1)%2==1)
        results={}
        for hard in (False,True):
            tr.hard=hard
            for interval in (1,2,4):
                tr.sr_interval=interval;pred,_=execute(tr,x,q)
                results[f'{"hard" if hard else "soft"}/{interval}']={}
                for name,m in [('seen_nuisance',~heldout),('heldout_nuisance',heldout)]:
                    results[f'{"hard" if hard else "soft"}/{interval}'][name]=dict(complete=int((pred[:,m]==t[:,m]).all(0).sum()),examples=int(m.sum()),answers_correct=int((pred[[3,7,11]][:,m]==t[[3,7,11]][:,m]).sum()),answers=int(m.sum()*3))
        assert state_hash(tr)==before;np.testing.assert_array_equal(s,tr.centroids)
    a.out.parent.mkdir(parents=True,exist_ok=True);np.savez(a.out.with_suffix('.npz'),**tr.params(),centroids=tr.centroids)
    record=dict(seed=a.seed,steps=a.steps,history=history,results=results,centroids=tr.centroids.tolist(),arithmetic='integer CPU',
        source_sha256={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in ['triadic/state_regularized_query.py','triadic/delayed_query_reset.py']},teacher_checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        scope='SR equations 3/5 integer adaptation; eight centroids; frozen teacher initialization then 2000 extra joint task updates; trained interval2; soft mixtures are not an eight-discrete-state bottleneck; hard evaluation is')
    a.out.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(results),flush=True)

if __name__=='__main__':main()
