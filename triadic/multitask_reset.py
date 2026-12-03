"""Integer CPU codec transfer across cue-selection tasks and held-out combinations."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from triadic.step_loops import StepTrainer, H, integer_matmuls, state_hash
from triadic.looped_ffn import integer_init


def dataset():
    rows = np.array([(n,t,c,s,z) for n in range(10) for t in range(4)
                     for c in range(2) for s in range(2) for z in range(2)], np.int64)
    n,t,c,s,z = rows.T
    obs = np.zeros((len(rows),24), np.int64)
    obs[np.arange(len(rows)),10+t] = 16384
    obs[:,14:17] = (rows[:,2:]*2-1)*8192
    # color, shape, XOR, and joint color/shape: one or two bits needed.
    branch = np.choose(t, [c,s,c^s,2*c+s])
    target=[]; q=n.copy()
    for _ in range(8):
        q=np.where(q<5,q+1,np.where(q==5,6+branch,q)); target.append(q.copy())
    heldout=(2*c+s)==((n+t)%4)
    return rows,obs,np.stack(target),heldout


class Trainer(StepTrainer):
    interval=0
    constant=False
    def __init__(self,seed,steps=3000,batch=32):
        cfg=H.Cfg(10,24,1,2,16,4,batch,1,CQ=45)
        par=integer_init(cfg,seed)
        par['E'][:]=0; par['E'][np.arange(10),np.arange(10)]=16384
        par['E.e'][:]=1<<26; par['0.qkv'][:]=0; par['0.o'][:]=0
        super().__init__(cfg,par,iterations=8,attention=True,trace=True,seed=seed,steps=steps,warmup=20)
        self.alpha=65536; self.shared={'E','gf','0.ga','0.qkv','0.o'}
    def _ffn_forward(self,L,l,x):
        state=super()._ffn_forward(L,l,x)
        if self.interval and (l+1)%self.interval==0 and l+1<8:
            node=self.heads[-1]['logits'].argmax(-1)
            if self.interval<0: return H.embed(self.W8('E'),self.e('E'),node)
            scores=features(self,state,self.quadratic)@self.encoder
            scores=np.where(np.arange(scores.shape[1])[None,:]<self.counts[node,None],scores,-(1<<60))
            code=scores.argmax(-1)
            if self.constant: code[:]=0
            state=self.prototypes[node,code]
        return state
    def train_trace(self,*a,**kw):
        if self.interval: raise ValueError('codec is fitted offline')
        return super().train_trace(*a,**kw)


def forward(tr,node,state):
    tr.cfg.B=len(node); tr.cfg.N=len(node)
    base=H.embed(tr.W8('E'),tr.e('E'),node)
    f=tr.forward_trace(node,np.zeros((8,len(node)),np.int64),state-base)
    return np.stack([h['logits'].argmax(-1) for h in f['heads']]), f


def features(tr,state,quadratic):
    q,_,_=H.RT.inorm(state,tr.g('gf'),tr.cfg.D0)
    if quadratic:
        i,j=np.triu_indices(24); q=np.concatenate([q,H.B.rdivs(q[:,i]*q[:,j],127)],axis=1)
    return np.concatenate([q,np.full((len(q),1),127,np.int64)],axis=1)


def fit(x,y,classes,seed):
    w=np.zeros((x.shape[1],classes),np.int64); rng=np.random.default_rng(19000+seed)
    for epoch in range(2000):
        for i in rng.permutation(len(x)):
            pred=int((x[i]@w).argmax())
            if pred!=y[i]: w[:,y[i]]+=x[i]; w[:,pred]-=x[i]
        wrong=int(((x@w).argmax(-1)!=y).sum())
        if not wrong: break
    return w,dict(epochs=epoch+1,wrong=wrong,examples=len(x))


def discover(tr,node,initial,seed):
    pred,f=forward(tr,node,initial)
    snapshots=[(node,initial)]+[(h['logits'].argmax(-1),h['x']) for h in f['heads']]
    # No task IDs, cue labels, targets, or held-out observations enter this API.
    groups={n:{} for n in range(10)}; samples=[]
    for ns,states in snapshots:
        futures,_=forward(tr,ns,states)
        for i,n in enumerate(ns):
            signature=tuple(futures[:,i].tolist())
            groups[int(n)].setdefault(signature,states[i].copy())
            samples.append((int(n),signature,states[i].copy()))
    keys={n:sorted(g) for n,g in groups.items()}; counts=np.array([len(keys[n]) for n in range(10)],np.int64)
    k=int(counts.max()); prototypes=np.zeros((10,k,24),np.int64)
    for n in range(10):
        for j,key in enumerate(keys[n]): prototypes[n,j]=groups[n][key]
    states=np.stack([s for n,key,s in samples]); labels=np.array([keys[n].index(key) for n,key,s in samples],np.int64)
    # Each node has a separate mask at inference, but one shared encoder.
    attempts=[]
    for quadratic in (False,True):
        w,info=fit(features(tr,states,quadratic),labels,k,seed)
        attempts.append(dict(quadratic=quadratic,**info))
        if not info['wrong']: break
    return prototypes,counts,w,quadratic,attempts


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--seed',type=int,default=0)
    p.add_argument('--steps',type=int,default=3000); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path); a=p.parse_args()
    if a.out.exists(): raise FileExistsError(a.out)
    rows,obs,target,heldout=dataset(); node=rows[:,0]
    tr=Trainer(a.seed,a.steps); rng=np.random.default_rng(18000+a.seed); history=[]; start=time.perf_counter()
    with integer_matmuls():
        if a.checkpoint:
            with np.load(a.checkpoint) as d:
                for n,st in tr.st.items():
                    st.P[:]=d[n].reshape(st.P.shape)
                    if n+'.e' in d: st.e[:]=d[n+'.e']
        else:
            # Task acquisition is not held out: this experiment isolates codec transfer.
            for step in range(a.steps):
                ix=rng.choice(len(rows),32,replace=False)
                info=tr.train_trace(node[ix],target[:,ix],obs[ix])
                if step==0 or (step+1)%250==0:
                    row=dict(step=step+1,loss=info['loss']/info['targets']/65536,seconds=time.perf_counter()-start)
                    history.append(row); print(json.dumps(row),flush=True)
        a.out.parent.mkdir(parents=True,exist_ok=True); np.savez(a.out.with_suffix('.npz'),**tr.params())
        tr.trace=False; initial=H.satc(H.embed(tr.W8('E'),tr.e('E'),node)+obs)
        teacher,_=forward(tr,node,initial); before=state_hash(tr)
        tr.prototypes,tr.counts,tr.encoder,tr.quadratic,attempts=discover(tr,node[~heldout],initial[~heldout],a.seed)
        print(json.dumps(dict(classes=tr.counts.tolist(),attempts=attempts)),flush=True)
        results={}
        for name,interval,constant in [('internal',0,False),('reset1',1,False),('reset2',2,False),('reset4',4,False),('constant',2,True),('node_only',-1,False)]:
            tr.interval,tr.constant=interval,constant; pred,_=forward(tr,node,initial)
            r={}
            for split,mask in [('train',~heldout),('heldout',heldout)]:
                active=mask&(node<6); r[split]=dict(correct=int((pred[:,active]==target[:,active]).all(0).sum()),examples=int(active.sum()),teacher_agreement=int((pred[:,active]==teacher[:,active]).all(0).sum()),tasks={})
                for t in range(4):
                    m=active&(rows[:,1]==t); r[split]['tasks'][str(t)]=dict(correct=int((pred[:,m]==target[:,m]).all(0).sum()),examples=int(m.sum()))
            results[name]=r
        assert state_hash(tr)==before
    record=dict(seed=a.seed,steps=a.steps,history=history,results=results,classes=tr.counts.tolist(),encoder_attempts=attempts,
        protocol='teacher trained on all combinations; codec trained on 75% of initial combinations and their latent trajectories; remaining combinations held out from codec only',
        tasks=['color','shape','xor','joint'],arithmetic='integer CPU',heldout_rows=rows[heldout].tolist(),training_rows=rows[~heldout].tolist(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),teacher_state_sha256=before)
    a.out.write_text(json.dumps(record,indent=2)+'\n'); print(json.dumps(results),flush=True)

if __name__=='__main__': main()
