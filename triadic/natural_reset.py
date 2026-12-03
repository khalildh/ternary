"""Unmodified learned memory during a concurrent stream-decoding/read task."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import time
import numpy as np
from htm.core import rshr
from triadic.step_loops import StepTrainer,H,integer_matmuls,state_hash
from triadic.looped_ffn import integer_init
from triadic.cluster_reset_compare import distances


class Trainer(StepTrainer):
    codec=None
    interval=0
    def __init__(self,seed,steps=3000,batch=32):
        cfg=H.Cfg(8,32,1,2,24,4,batch,1,CQ=45)
        par=integer_init(cfg,seed);par['E'][:]=0
        par['E'][np.arange(8),np.arange(8)]=16384;par['E.e'][:]=1<<26
        par['0.qkv'][:]=0;par['0.o'][:]=0
        super().__init__(cfg,par,iterations=12,attention=True,trace=True,seed=seed,steps=steps,warmup=20)
        self.alpha=65536;self.shared={'E','gf','0.ga','0.qkv','0.o'}
    def _ffn_forward(self,L,l,x):
        x=x.copy();x[:,:15]=0
        x[np.arange(len(x)),8+self.queries[l]]=8192
        x[:,12:15]=(2*((self.stream[l,:,None]>>np.arange(3))&1)-1)*8192
        state=super()._ffn_forward(L,l,x)
        if self.codec is not None and (l+1)%self.interval==0 and l+1<self.iterations:state=self.codec.apply(state)
        return state
    def _ffn_backward(self,*args):
        dx=super()._ffn_backward(*args);dx[:,:15]=0;return dx
    def train_trace(self,*args,**kw):
        if self.codec is not None:raise ValueError('codec is inference-only')
        return super().train_trace(*args,**kw)


def initial(bits):
    x=np.zeros((len(bits),32),np.int64);x[:,16:19]=(2*bits-1)*8192;return x


def target(bits,q,stream):return np.where(q==3,stream,np.take_along_axis(bits.T,np.minimum(q,2),axis=0))


def execute(tr,x,q,stream):
    tr.cfg.B=tr.cfg.N=len(x);tr.iterations=len(q);tr.queries=q;tr.stream=stream
    f=tr.forward_trace(np.zeros(len(x),np.int64),np.zeros_like(q),x)
    return np.stack([h['logits'].argmax(-1) for h in f['heads']]),f


def features(x):
    # Fixed Q8 conversion only; no added noise, rotation, or amplitude manipulation.
    return H.B.rdivs(x[:,15:],256)


def episodes(seed,split):
    count={'fit':16,'validation':16,'test':48}[split]
    rng=np.random.default_rng(27000+seed*10+{'fit':0,'validation':1,'test':2}[split])
    histories=rng.integers(0,8,(12,count),dtype=np.int64)
    stream=np.tile(histories,(1,8));bits=np.repeat((np.arange(8)[:,None]>>np.arange(3))&1,count,axis=0)
    q=np.full_like(stream,3)
    if split!='fit':
        orders=np.array(list(itertools.permutations(range(3))))[np.arange(count)%6]
        positions=[2,5,8] if split=='validation' else [3,7,11]
        q[positions]=np.tile(orders.T,(1,8))
    return initial(bits),q,stream,target(bits,q,stream),histories


class Behavior:
    def __init__(self,tr,x,seed):
        signatures=[]
        for q in range(3):
            p,_=execute(tr,x,np.full((1,len(x)),q,np.int64),np.zeros((1,len(x)),np.int64));signatures.append(p[0])
        sig=np.stack(signatures,1);unique,y=np.unique(sig,axis=0,return_inverse=True)
        self.prototypes=np.stack([x[np.flatnonzero(y==j)[0]] for j in range(len(unique))])
        f0=features(x);rng=np.random.default_rng(28000+seed);attempts=[]
        for quad in (False,True):
            f=self.expand(f0,quad);w=np.zeros((f.shape[1],len(unique)),np.int64)
            for epoch in range(1000):
                for i in rng.permutation(len(f)):
                    pred=int((f[i]@w).argmax())
                    if pred!=y[i]:w[:,y[i]]+=f[i];w[:,pred]-=f[i]
                wrong=int(((f@w).argmax(-1)!=y).sum())
                if not wrong:break
            attempts.append(dict(quadratic=quad,epochs=epoch+1,wrong=wrong))
            if not wrong:break
        self.weights=w;self.quadratic=quad;self.info=dict(classes=len(unique),signatures=unique.tolist(),attempts=attempts)
    @staticmethod
    def expand(f,quad):
        if quad:
            i,j=np.triu_indices(f.shape[1]);f=np.concatenate([f,H.B.rdivs(f[:,i]*f[:,j],128)],axis=1)
        return np.concatenate([f,np.full((len(f),1),128,np.int64)],axis=1)
    def apply(self,x):return self.prototypes[(self.expand(features(x),self.quadratic)@self.weights).argmax(-1)]


class Preprocess:
    def __init__(self,f,mode):
        self.mode=mode;self.mean=H.B.rdivs(f.sum(0),len(f));z=f-self.mean
        n,d=z.shape;cov=z.T@z
        if mode=='standard':self.scale=np.array([max(1,math.isqrt(int(v)//n)) for v in np.diag(cov)],np.int64)
        if mode=='whiten':
            l=np.zeros((d,d),np.int64)
            for i in range(d):
                for j in range(i+1):
                    r=(int(cov[i,j])+(n if i==j else 0))*(1<<32)-sum(int(l[i,k])*int(l[j,k]) for k in range(j))
                    if i==j:
                        assert r>0;l[i,j]=math.isqrt(r)
                    else:l[i,j]=r//int(l[j,j])
            self.lower=l;self.root_n=math.isqrt(n)
    def apply(self,f):
        z=f-self.mean
        if self.mode=='raw':return z
        if self.mode=='standard':return H.B.rdivs(z*(1<<16),self.scale)
        w=np.zeros_like(z);factor=256*self.root_n*(1<<32)
        for i in range(z.shape[1]):
            bound=sum(int(v)*abs(int(l)) for v,l in zip(np.abs(w[:,:i]).max(0),self.lower[i,:i])) if i else 0
            rhs_bound=int(np.abs(z[:,i]).max())*factor
            if rhs_bound+bound<(1<<63):
                w[:,i]=H.B.rdivs(z[:,i]*factor-(w[:,:i]*self.lower[i,:i]).sum(-1),self.lower[i,i])
            else:
                denominator=int(self.lower[i,i])
                for row in range(len(z)):
                    num=int(z[row,i])*factor-sum(int(w[row,j])*int(self.lower[i,j]) for j in range(i))
                    w[row,i]=(1 if num>=0 else -1)*((abs(num)+denominator//2)//denominator)
        return H.B.rdivs(w,1<<16)


class EMeans:
    def __init__(self,x,k,mode,seed):
        self.pre=Preprocess(features(x),mode);f=self.pre.apply(features(x));rng=np.random.default_rng(seed)
        centers=[f[int(rng.integers(len(f)))].copy()]
        for _ in range(k-1):
            d=distances(f,np.stack(centers)).min(-1);total=int(d.sum())
            i=int(np.searchsorted(np.cumsum(d),rng.integers(total),side='right')) if total else int(rng.integers(len(f)))
            centers.append(f[i].copy())
        c=np.stack(centers);one=1<<20;count=np.full(k,max(1,32*one//k),np.int64);s=c*count[:,None]
        for _ in range(24):
            for ix in np.array_split(rng.permutation(len(f)),len(f)//32):
                y=distances(f[ix],c).argmin(-1);n=np.bincount(y,minlength=k).astype(np.int64);sums=np.zeros_like(c)
                np.add.at(sums,y,f[ix]);s=s-rshr(s,2)+rshr(sums*one,2);count=count-rshr(count,2)+rshr(n*one,2)
                c=H.B.rdivs(s,np.maximum(1,count[:,None]))
        d=distances(f,c);y=d.argmin(-1);indices=[]
        for j in range(k):
            m=np.flatnonzero(y==j);indices.append(int(m[d[m,j].argmin()]) if len(m) else int(d[:,j].argmin()))
        self.centers=c;self.norms=(c*c).sum(-1);self.prototypes=x[indices].copy()
        self.info=dict(mode=mode,seed=seed,classes=k,occupied=len(np.unique(y)),sse=int(d[np.arange(len(f)),y].sum()))
    def apply(self,x):return self.prototypes[(2*(self.pre.apply(features(x))@self.centers.T)-self.norms).argmax(-1)]


def score(tr,codec,data,interval):
    x,q,s,t,_=data;tr.codec=codec;tr.interval=interval;pred,_=execute(tr,x,q,s)
    memory=q<3;stream=~memory
    return dict(complete=int((pred==t).all(0).sum()),examples=len(x),memory_correct=int((pred[memory]==t[memory]).sum()),memory_total=int(memory.sum()),stream_correct=int((pred[stream]==t[stream]).sum()),stream_total=int(stream.sum()))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=0);p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    tr=Trainer(a.seed,a.steps);rng=np.random.default_rng(29000+a.seed);history=[];start=time.perf_counter()
    with integer_matmuls():
        if a.checkpoint:
            with np.load(a.checkpoint) as d:
                for n,st in tr.st.items():
                    st.P[:]=d[n].reshape(st.P.shape)
                    if n+'.e' in d:st.e[:]=d[n+'.e']
        else:
            for step in range(a.steps):
                bits=rng.integers(0,2,(32,3),dtype=np.int64);stream=rng.integers(0,8,(12,32),dtype=np.int64)
                q=np.where(rng.integers(0,4,(12,32))==0,rng.integers(0,3,(12,32)),3).astype(np.int64)
                q[-1]=rng.integers(0,3,32,dtype=np.int64);tr.queries=q;tr.stream=stream
                info=tr.train_trace(np.zeros(32,np.int64),target(bits,q,stream),initial(bits))
                if step==0 or (step+1)%250==0:
                    row=dict(step=step+1,loss=info['loss']/info['targets']/65536,seconds=time.perf_counter()-start);history.append(row);print(json.dumps(row),flush=True)
        a.out.parent.mkdir(parents=True,exist_ok=True);np.savez(a.out.with_suffix('.npz'),**tr.params());tr.trace=False;before=state_hash(tr)
        fitdata,valid,test=[episodes(a.seed,s) for s in ('fit','validation','test')]
        sets=[set(map(tuple,d[-1].T)) for d in (fitdata,valid,test)]
        assert not sets[0]&sets[1] and not sets[0]&sets[2] and not sets[1]&sets[2]
        baseline=score(tr,None,test,0);print(json.dumps(dict(internal=baseline)),flush=True)
        x,q,s,_,_=fitdata;_,f=execute(tr,x,q,s);states=np.concatenate([f['heads'][i]['x'] for i in (1,3,5,7,9)])
        behavior=Behavior(tr,states,a.seed);k=behavior.info['classes'];selected={'behavior':behavior};trials=[]
        for mode in ('raw','standard','whiten'):
            candidates=[]
            for restart in range(16):
                c=EMeans(states,k,mode,30000+a.seed*100+restart)
                v=score(tr,c,valid,2);row=dict(**c.info,validation=v);trials.append(row);candidates.append((c,row))
            selected[mode+'_sse']=min(candidates,key=lambda z:z[1]['sse'])[0]
            selected[mode+'_validation']=min(candidates,key=lambda z:(-z[1]['validation']['complete'],z[1]['sse']))[0]
        results={n:{str(i):score(tr,c,test,i) for i in (1,2,4)} for n,c in selected.items()}
        assert state_hash(tr)==before
    record=dict(seed=a.seed,steps=a.steps,history=history,internal=baseline,behavior=behavior.info,results=results,trials=trials,
        selected={n:c.info for n,c in selected.items()},arithmetic='integer CPU',teacher_state_sha256=before,
        episode_hashes={s:hashlib.sha256(d[-1].tobytes()).hexdigest() for s,d in zip(('fit','validation','test'),(fitdata,valid,test))},
        sources={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in ['triadic/natural_reset.py','triadic/step_loops.py','htm/core.py']},
        protocol='Fresh teacher trained on concurrent stream decoding and delayed memory reads; equal-amplitude input bits; unmodified persistent hidden coordinates; no latent noise/mixing; independent fitting/validation/test stream histories; 16 restarts per e-means preprocessing family')
    a.out.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(results),flush=True)

if __name__=='__main__':main()
