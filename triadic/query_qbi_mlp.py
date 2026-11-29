"""Integer multilayer quantized-autoencoder adaptation of QBI (binary 3-bit)."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from triadic.delayed_query_reset import Trainer,observations,execute,evalset,feats
from triadic.step_loops import H,integer_matmuls


def bias(x):return np.concatenate([x,np.full((len(x),1),256,np.int64)],axis=1)


class MLP:
    def __init__(self,x,seed,steps=5000):
        rng=np.random.default_rng(seed);self.w=[rng.integers(-32,33,(i+1,o),dtype=np.int64) for i,o in [(17,32),(32,3),(3,32),(32,17)]]

        for w in self.w: w[-1]=0
        residual=[np.zeros_like(w) for w in self.w];f=feats(x);history=[]
        for step in range(steps):
            a=f[rng.choice(len(f),64,replace=False)];pred,t=self.forward(a)
            d=(pred-a)<<14;gs=[]
            for l in reversed(range(4)):
                inp,pre=t[l]
                if l in (0,2):d=d*((pre>0)&(pre<512))
                # Identity STE at the binary bottleneck, as in the linear control.
                gs.append(H.B.rdivs(bias(inp).T@d,len(a)*256))
                d=H.B.rdivs(d@self.w[l][:-1].T,256)
            for l,g in enumerate(reversed(gs)):
                residual[l]+=g;delta=H.B.rdivs(residual[l],16*(1<<14));residual[l]-=delta*16*(1<<14)
                self.w[l]=np.clip(self.w[l]-delta,-4096,4096)
            if step in (0,steps-1):
                out,_=self.forward(f);history.append(dict(step=step+1,sse=int(((out-f)**2).sum()),values=f.size))
        _,t=self.forward(f)
        z=np.where(t[1][1]>=0,128,-128)
        self.info=dict(bits=3,classes=8,occupied=len(np.unique(z,axis=0)),history=history,steps=steps,architecture='17-32-3(binary)-32-17',optimizer='integer SGD with Q14 gradients and remainder accumulation; lr 1/16')
    def forward(self,a):
        tape=[]
        for l,w in enumerate(self.w):
            pre=H.B.rdivs(bias(a)@w,256);tape.append((a,pre))
            a=np.where(pre>=0,128,-128) if l==1 else np.clip(pre,0,512) if l in (0,2) else pre
        return a,tape
    def apply(self,x):
        out=np.zeros_like(x);out[:,7:]=self.forward(feats(x))[0]*256;return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    tr=Trainer(a.seed)
    with np.load(a.checkpoint) as d:
        for n,st in tr.st.items():
            st.P[:]=d[n].reshape(st.P.shape)
            if n+'.e' in d:st.e[:]=d[n+'.e']
    tr.trace=False
    with integer_matmuls():
        bits=np.array(list(__import__('itertools').product(range(2),repeat=3)),np.int64)
        noise=np.array([n for n in __import__('itertools').product(range(2),repeat=4) if sum(n)%2==0],np.int64)
        x=observations(np.repeat(bits,len(noise),axis=0),np.tile(noise,(len(bits),1)))
        _,f=execute(tr,x,np.full((12,len(x)),3,np.int64));states=np.concatenate([h['x'] for h in f['heads'][:8]])
        codec=MLP(states,a.seed);tr.codec=codec
        rows,x,q,t=evalset();heldout=(((rows[:,1,None]>>np.arange(4))&1).sum(-1)%2==1);results={}
        for interval in (1,2,4):
            tr.interval=interval;pred,_=execute(tr,x,q);r={}
            for name,m in [('seen_nuisance',~heldout),('heldout_nuisance',heldout)]:
                r[name]=dict(complete=int((pred[:,m]==t[:,m]).all(0).sum()),examples=int(m.sum()),answers_correct=int((pred[[3,7,11]][:,m]==t[[3,7,11]][:,m]).sum()),answers=int(m.sum()*3))
            results[str(interval)]=r
    a.out.parent.mkdir(parents=True,exist_ok=True)
    record=dict(seed=a.seed,codec=codec.info,results=results,arithmetic='integer CPU',teacher_checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),source_sha256={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in ['triadic/query_qbi_mlp.py','triadic/delayed_query_reset.py']},scope='QBI multilayer reconstruction/STE adaptation; binary 8-state code instead of published ternary activation; no distillation fine-tuning')
    a.out.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record),flush=True)

if __name__=='__main__':main()
