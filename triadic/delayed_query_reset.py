"""Integer delayed-query memory and explicit baseline adaptations."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time
import numpy as np
from triadic.step_loops import StepTrainer,H,integer_matmuls,state_hash
from triadic.looped_ffn import integer_init


class Trainer(StepTrainer):
    codec=None
    interval=0
    def __init__(self,seed,steps=3000,batch=32):
        cfg=H.Cfg(3,24,1,2,16,4,batch,1,CQ=45)
        par=integer_init(cfg,seed); par['E'][:]=0
        par['E'][np.arange(3),np.arange(3)]=16384
        par['E.e'][:]=1<<26; par['0.qkv'][:]=0; par['0.o'][:]=0
        super().__init__(cfg,par,iterations=12,attention=True,trace=True,seed=seed,steps=steps,warmup=20)
        self.alpha=65536; self.shared={'E','gf','0.ga','0.qkv','0.o'}
    def _ffn_forward(self,L,l,x):
        x=x.copy(); x[:,:7]=0
        x[np.arange(len(x)),3+self.queries[l]]=16384
        state=super()._ffn_forward(L,l,x)
        if self.codec is not None and (l+1)%self.interval==0 and l+1<self.iterations:
            state=self.codec.apply(state)
        return state
    def _ffn_backward(self,*args):
        dx=super()._ffn_backward(*args); dx[:,:7]=0; return dx
    def train_trace(self,*args,**kwargs):
        if self.codec is not None: raise ValueError('post-training codec evaluation only')
        return super().train_trace(*args,**kwargs)


def observations(bits,nuisance):
    x=np.zeros((len(bits),24),np.int64)
    x[:,8:11]=(bits*2-1)*8192
    x[:,11:15]=(nuisance*2-1)*16384
    return x


def targets(bits,queries):
    return np.where(queries==3,2,np.take_along_axis(bits.T,np.minimum(queries,2),axis=0))


def execute(tr,x,queries):
    tr.cfg.B=tr.cfg.N=len(x); tr.iterations=len(queries); tr.queries=queries
    f=tr.forward_trace(np.zeros(len(x),np.int64),np.zeros_like(queries),x)
    return np.stack([h['logits'].argmax(-1) for h in f['heads']]),f


def feats(x):
    # Fixed Q8 coordinate scale; output/query fields are overwritten next step.
    return np.clip(H.B.rdivs(x[:,7:],256),-2048,2048)


def linear_features(x,quadratic=False):
    x=feats(x)
    if quadratic:
        i,j=np.triu_indices(x.shape[1]); x=np.concatenate([x,H.B.rdivs(x[:,i]*x[:,j],128)],axis=1)
    return np.concatenate([x,np.full((len(x),1),128,np.int64)],axis=1)


def fit_classifier(x,y,k,seed):
    rng=np.random.default_rng(seed); attempts=[]
    for quadratic in (False,True):
        f=linear_features(x,quadratic); w=np.zeros((f.shape[1],k),np.int64)
        for epoch in range(500):
            for i in rng.permutation(len(f)):
                p=int((f[i]@w).argmax())
                if p!=y[i]: w[:,y[i]]+=f[i]; w[:,p]-=f[i]
            wrong=int(((f@w).argmax(-1)!=y).sum())
            if not wrong: break
        attempts.append(dict(quadratic=quadratic,epochs=epoch+1,wrong=wrong))
        if not wrong:break
    return w,quadratic,attempts


class Behavioral:
    def __init__(self,tr,x,seed):
        # Probe all possible later read commands; neither cue labels nor answers enter.
        signatures=[]
        for query in range(3):
            p,_=execute(tr,x,np.full((1,len(x)),query,np.int64)); signatures.append(p[0])
        signatures=np.stack(signatures,axis=1)
        unique,y=np.unique(signatures,axis=0,return_inverse=True)
        self.prototypes=np.stack([x[np.flatnonzero(y==i)[0]] for i in range(len(unique))])
        self.w,self.quadratic,self.attempts=fit_classifier(x,y,len(unique),seed)
        self.info=dict(classes=len(unique),signatures=unique.tolist(),attempts=self.attempts)
    def apply(self,x):return self.prototypes[(linear_features(x,self.quadratic)@self.w).argmax(-1)]


class Centroids:
    """Hard prototype restriction inspired by SR-RNN; NOT its stochastic joint training."""
    def __init__(self,x,k,seed):
        rng=np.random.default_rng(seed); f=feats(x)
        centers=f[rng.choice(len(f),k,replace=False)].copy()
        for step in range(100):
            y=((f[:,None,:]-centers[None,:,:])**2).sum(-1).argmin(-1)
            updated=np.stack([H.B.rdivs(f[y==j].sum(0),int((y==j).sum())) if (y==j).any() else centers[j] for j in range(k)])
            if np.array_equal(updated,centers):break
            centers=updated
        self.centers=centers
        self.prototypes=np.stack([H.B.rdivs(x[y==j].sum(0),int((y==j).sum())) if (y==j).any() else x[0] for j in range(k)])
        self.info=dict(classes=k,iterations=step+1,occupied=len(np.unique(y)))
    def apply(self,x):
        y=((feats(x)[:,None,:]-self.centers[None,:,:])**2).sum(-1).argmin(-1)
        return self.prototypes[y]


class QBI:
    """Binary linear quantized autoencoder; integer SGD and identity sign STE."""
    def __init__(self,x,seed,bits=3,steps=3000):
        rng=np.random.default_rng(seed); f=feats(x); d=f.shape[1]
        # Q8 weights; Q8 input; sign code +/-128. Bias included in encoder.
        inp=np.concatenate([f,np.full((len(f),1),128,np.int64)],axis=1)
        self.w=rng.integers(-16,17,(d+1,bits),dtype=np.int64)
        self.v=rng.integers(-16,17,(bits,d),dtype=np.int64)
        history=[]
        for step in range(steps):
            a=inp[rng.choice(len(f),min(64,len(f)),replace=False)]
            z=np.where(a@self.w>=0,128,-128)
            out=H.B.rdivs(z@self.v,256); error=out-a[:,:d]
            gv=H.B.rdivs(z.T@error,len(a)*256)
            dz=H.B.rdivs(error@self.v.T,256)
            gw=H.B.rdivs(a.T@dz,len(a)*256)
            self.v=np.clip(self.v-H.B.rdivs(gv,16),-4096,4096)
            self.w=np.clip(self.w-H.B.rdivs(gw,16),-4096,4096)
            if step in (0,steps-1):history.append(dict(step=step+1,sse=int((error**2).sum()),values=error.size))
        self.info=dict(classes=1<<bits,bits=bits,steps=steps,history=history)
    def apply(self,x):
        f=feats(x); a=np.concatenate([f,np.full((len(f),1),128,np.int64)],axis=1)
        z=np.where(a@self.w>=0,128,-128)
        out=np.zeros_like(x); out[:,7:]=H.B.rdivs(z@self.v,256)*256
        return out


def evalset():
    rows=np.array([(b,n,p) for b in range(8) for n in range(16) for p in range(6)],np.int64)
    bits=(rows[:,0,None]>>np.arange(3))&1; noise=(rows[:,1,None]>>np.arange(4))&1
    perms=np.array(list(itertools.permutations(range(3))),np.int64)
    q=np.full((12,len(rows)),3,np.int64)
    q[[3,7,11]]=perms[rows[:,2]].T
    return rows,observations(bits,noise),q,targets(bits,q)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--steps',type=int,default=3000);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    tr=Trainer(a.seed,a.steps);rng=np.random.default_rng(21000+a.seed);history=[];start=time.perf_counter()
    with integer_matmuls():
        if a.checkpoint:
            with np.load(a.checkpoint) as d:
                for n,st in tr.st.items():
                    st.P[:]=d[n].reshape(st.P.shape)
                    if n+'.e' in d:st.e[:]=d[n+'.e']
        else:
            for step in range(a.steps):
                bits=rng.integers(0,2,(32,3),dtype=np.int64);noise=rng.integers(0,2,(32,4),dtype=np.int64)
                q=rng.integers(0,4,(12,32),dtype=np.int64); tr.queries=q
                info=tr.train_trace(np.zeros(32,np.int64),targets(bits,q),observations(bits,noise))
                if step==0 or (step+1)%250==0:
                    r=dict(step=step+1,loss=info['loss']/info['targets']/65536,seconds=time.perf_counter()-start);history.append(r);print(json.dumps(r),flush=True)
        a.out.parent.mkdir(parents=True,exist_ok=True);np.savez(a.out.with_suffix('.npz'),**tr.params())
        tr.trace=False;before=state_hash(tr)
        # Codec train: all cue patterns, even nuisance parity, no read commands yet.
        bits=np.array(list(itertools.product(range(2),repeat=3)),np.int64)
        noise=np.array([n for n in itertools.product(range(2),repeat=4) if sum(n)%2==0],np.int64)
        x=observations(np.repeat(bits,len(noise),axis=0),np.tile(noise,(len(bits),1)))
        _,f=execute(tr,x,np.full((12,len(x)),3,np.int64))
        states=np.concatenate([h['x'] for h in f['heads'][:8]],axis=0)
        codecs={'behavior':Behavioral(tr,states,a.seed),'qbi_binary':QBI(states,a.seed),'centroids':Centroids(states,8,a.seed)}
        # An independently larger-capacity baseline makes capacity effects visible.
        codecs['centroids32']=Centroids(states,32,a.seed)
        rows,x,q,t=evalset();heldout=(((rows[:,1,None]>>np.arange(4))&1).sum(-1)%2==1)
        results={}; teacher=None
        for name,codec in [('internal',None)]+list(codecs.items()):
            for interval in ([0] if codec is None else [1,2,4]):
                tr.codec=codec;tr.interval=interval
                pred,_=execute(tr,x,q)
                if codec is None:teacher=pred.copy()
                r={}
                for split,mask in [('seen_nuisance',~heldout),('heldout_nuisance',heldout)]:
                    r[split]=dict(complete=int((pred[:,mask]==t[:,mask]).all(0).sum()),examples=int(mask.sum()),answers_correct=int((pred[[3,7,11]][:,mask]==t[[3,7,11]][:,mask]).sum()),answers=int(mask.sum()*3),teacher_agreement=int((pred[:,mask]==teacher[:,mask]).all(0).sum()))
                results[f'{name}/{interval}']=r
        assert state_hash(tr)==before
    record=dict(seed=a.seed,steps=a.steps,history=history,results=results,codecs={n:c.info for n,c in codecs.items()},arithmetic='integer CPU',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),teacher_state_sha256=before,
        scope='Frozen teacher; QBI binary linear reconstruction/STE adaptation; centroids hard unsupervised prototype baseline inspired by SR-RNN, not published stochastic joint training; no claim of faithful paper reproduction')
    a.out.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record['results']),flush=True)

if __name__=='__main__':main()
