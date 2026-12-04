"""Controlled integer codec-boundary geometry stress test; frozen learned teacher."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np
from htm.core import rshr
from triadic.cluster_reset_compare import load,distances,initialize
from triadic.delayed_query_reset import observations,execute,evalset,feats,targets
from triadic.step_loops import H,integer_matmuls,state_hash


class View:
    def __init__(self,seed,amplitude):
        h=np.ones((1,1),np.int64)
        for _ in range(5):h=np.block([[h,h],[h,-h]])
        rng=np.random.default_rng(24000+seed)
        self.rotation=h[:,rng.permutation(32)]*rng.choice(np.array([-1,1],np.int64),32)
        self.amplitude=amplitude
    def encode(self,x,noise):
        z=np.zeros((len(x),32),np.int64);z[:,:17]=feats(x)
        z[:,17:21]=(2*noise-1)*self.amplitude
        return z@self.rotation


class Preprocess:
    def __init__(self,y,mode):
        self.mode=mode;self.mean=H.B.rdivs(y.sum(0),len(y))
        z=y-self.mean;n=len(z);cov=z.T@z
        if mode=='standard':
            self.scale=np.array([max(1,math.isqrt(int(v)//n)) for v in np.diag(cov)],np.int64)
        elif mode=='whiten':
            # Q16 integer Cholesky of unnormalized covariance plus N*I.
            # Python integers avoid overflow in the Q32 intermediate products.
            l=np.zeros((32,32),np.int64)
            for i in range(32):
                for j in range(i+1):
                    residual=(int(cov[i,j])+(n if i==j else 0))*(1<<32)-sum(int(l[i,k])*int(l[j,k]) for k in range(j))
                    if i==j:
                        assert residual>0,'covariance lost positive definiteness'
                        l[i,j]=math.isqrt(residual)
                    else:l[i,j]=residual//int(l[j,j])
            self.lower=l;self.root_n=math.isqrt(n)
    def apply(self,y):
        z=y-self.mean
        if self.mode=='raw':return z
        if self.mode=='standard':
            # Q20 avoids rounding the small signal away during normalization.
            return H.B.rdivs(z*(1<<20),self.scale)
        # Keep 16 guard bits through the triangular solve; rounding each solved
        # coordinate directly to Q8 amplifies errors in ill-conditioned systems.
        w=np.zeros_like(z)
        factor=256*self.root_n*(1<<32)
        for i in range(32):
            bound=sum(int(v)*abs(int(l)) for v,l in zip(np.abs(w[:,:i]).max(0),self.lower[i,:i])) if i else 0
            rhs_bound=int(np.abs(z[:,i]).max())*factor
            if rhs_bound+bound < (1<<63):
                rhs=z[:,i]*factor-(w[:,:i]*self.lower[i,:i]).sum(-1)
                w[:,i]=H.B.rdivs(rhs,self.lower[i,i])
            else:
                # Exact Python integers protect the rare wide cancellation.
                denominator=int(self.lower[i,i])
                for row in range(len(z)):
                    numerator=int(z[row,i])*factor-sum(int(w[row,k])*int(self.lower[i,k]) for k in range(i))
                    w[row,i]=(1 if numerator>=0 else -1)*((abs(numerator)+denominator//2)//denominator)
        return H.B.rdivs(w,1<<16)


class Codec:
    def __init__(self,view,prototypes):self.view=view;self.prototypes=prototypes
    def apply(self,x):return self.prototypes[self.choose(self.view.encode(x,self.noise))]


class Behavior(Codec):
    def __init__(self,view,x,y,signatures):
        unique,labels=np.unique(signatures,axis=0,return_inverse=True)
        counts=np.bincount(labels);assert (counts==counts[0]).all()
        super().__init__(view,np.stack([x[np.flatnonzero(labels==i)[0]] for i in range(len(unique))]))
        # Exact equal-count behavior-group means, without rounded mean leakage.
        self.sums=np.stack([y[labels==i].sum(0) for i in range(len(unique))])
        self.count=int(counts[0]);self.norms=(self.sums*self.sums).sum(-1)
        self.info=dict(classes=len(unique),count_per_class=self.count,encoder='nearest behavior-group mean, exact integer sums',fit_errors=int((self.choose(y)!=labels).sum()))
    def choose(self,y):return (2*(y@self.sums.T)*self.count-self.norms).argmax(-1)


class EMeans(Codec):
    def __init__(self,view,x,y,mode,seed):
        self.pre=Preprocess(y,mode);f=self.pre.apply(y)
        rng=np.random.default_rng(seed);c=initialize(f,rng)
        one=1<<20;count=np.full(8,4*one,np.int64);s=c*count[:,None]
        for _ in range(24):
            for ix in np.array_split(rng.permutation(len(f)),len(f)//32):
                labels=distances(f[ix],c).argmin(-1)
                n=np.bincount(labels,minlength=8).astype(np.int64);sums=np.zeros_like(c)
                np.add.at(sums,labels,f[ix]);s=s-rshr(s,2)+rshr(sums*one,2)
                count=count-rshr(count,2)+rshr(n*one,2)
                c=H.B.rdivs(s,np.maximum(1,count[:,None]))
        d=distances(f,c);labels=d.argmin(-1)
        # Observed nearest-member representatives avoid averaging incompatible states.
        indices=[]
        for j in range(8):
            members=np.flatnonzero(labels==j)
            indices.append(int(members[d[members,j].argmin()]) if len(members) else int(d[:,j].argmin()))
        super().__init__(view,x[indices].copy());self.centers=c;self.norms=(c*c).sum(-1)
        self.info=dict(mode=mode,seed=seed,sse=int(d[np.arange(len(f)),labels].sum()),occupied=len(np.unique(labels)))
    def choose(self,y):return (2*(self.pre.apply(y)@self.centers.T)-self.norms).argmax(-1)


def fitting(tr):
    bits=np.array(list(itertools.product(range(2),repeat=3)),np.int64)
    original=observations(bits,np.zeros((8,4),np.int64))
    _,f=execute(tr,original,np.full((12,8),3,np.int64))
    base=np.concatenate([f['heads'][i]['x'] for i in (1,3,5,7)])
    noise=np.array([n for n in itertools.product(range(2),repeat=4) if sum(n)%2==0],np.int64)
    x=np.repeat(base,8,axis=0);noise=np.tile(noise,(len(base),1))
    signatures=[]
    for q in range(3):
        pred,_=execute(tr,x,np.full((1,len(x)),q,np.int64));signatures.append(pred[0])
    return x,noise,np.stack(signatures,axis=1)


def cases(validation=False):
    rows,_,q,t=evalset();bits=(rows[:,0,None]>>np.arange(3))&1
    noise=(rows[:,1,None]>>np.arange(4))&1
    mask=(noise.sum(-1)%2==(0 if validation else 1))
    if validation:mask&=(rows[:,2]%2==0)
    x=observations(bits,np.zeros_like(noise))
    if validation:
        q=np.full_like(q,3);q[[2,5,8]]=np.array(list(itertools.permutations(range(3))))[rows[:,2]].T
        t=targets(bits,q)
    return x[mask],noise[mask],q[:,mask],t[:,mask]


def score(tr,codec,data,interval):
    x,noise,q,t=data;tr.codec=codec;tr.interval=interval
    if codec is not None:codec.noise=noise
    pred,_=execute(tr,x,q)
    return dict(correct=int((pred==t).all(0).sum()),examples=len(x),outputs_correct=int((pred==t).sum()),outputs=t.size)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    tr=load(a.seed,a.checkpoint);before=state_hash(tr);records=[]
    with integer_matmuls():
        x,noise,signatures=fitting(tr);valid=cases(True);test=cases(False)
        baseline=score(tr,None,test,0)
        for amplitude in (0,256,16384):
            view=View(a.seed,amplitude);y=view.encode(x,noise)
            behavior=Behavior(view,x,y,signatures);selected={'behavior':behavior};trials=[]
            for mode in ('raw','standard','whiten'):
                candidates=[]
                for restart in range(16):
                    codec=EMeans(view,x,y,mode,25000+a.seed*100+restart)
                    v=score(tr,codec,valid,2);row=dict(**codec.info,validation=v)
                    candidates.append((codec,row));trials.append(row)
                selected[mode+'_sse']=min(candidates,key=lambda z:z[1]['sse'])[0]
                selected[mode+'_validation']=min(candidates,key=lambda z:(-z[1]['validation']['correct'],z[1]['sse']))[0]
            # Selection is complete before the held-out nuisance split is evaluated.
            results={name:{str(i):score(tr,c,test,i) for i in (1,2,4)} for name,c in selected.items()}
            # Exact feature-space distances: flip one behavior bit vs one nuisance bit.
            same_noise=np.zeros((2,4),np.int64)
            pair=view.encode(x[[0,32]],same_noise)
            n0=np.zeros((2,4),np.int64);n0[1,0]=1
            noisy=view.encode(np.repeat(x[:1],2,axis=0),n0)
            record=dict(amplitude=amplitude,behavior=behavior.info,results=results,trials=trials,
                selected={n:c.info for n,c in selected.items()},signal_flip_squared_distance=int(((pair[0]-pair[1])**2).sum()),nuisance_flip_squared_distance=int(((noisy[0]-noisy[1])**2).sum()))
            records.append(record);print(json.dumps(dict(amplitude=amplitude,accuracy={n:v['2']['correct'] for n,v in results.items()})),flush=True)
        assert state_hash(tr)==before
    a.out.parent.mkdir(parents=True,exist_ok=True)
    record=dict(seed=a.seed,arithmetic='integer CPU',internal=baseline,records=records,
        checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),sources={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in ['triadic/tiny_signal_reset.py','triadic/cluster_reset_compare.py','triadic/delayed_query_reset.py','htm/core.py']},
        scope='Engineered codec boundary; independent distractors appended and mixed with frozen learned hidden features. No claim of naturally learned geometry. Behavior-group mean classifier replaces earlier perceptron. Teacher unchanged. Fixed three-amplitude, three-preprocessor, sixteen-restart search; no held-out selection.')
    a.out.write_text(json.dumps(record,indent=2)+'\n')

if __name__=='__main__':main()
