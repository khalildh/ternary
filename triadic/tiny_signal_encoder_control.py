"""Previous-style integer perceptron control for the engineered geometry test."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from triadic.tiny_signal_reset import View,Codec,fitting,cases,score
from triadic.cluster_reset_compare import load
from triadic.step_loops import integer_matmuls,state_hash


class Perceptron(Codec):
    def __init__(self,view,x,y,signatures,seed):
        unique,labels=np.unique(signatures,axis=0,return_inverse=True)
        super().__init__(view,np.stack([x[np.flatnonzero(labels==i)[0]] for i in range(len(unique))]))
        f=np.concatenate([y,np.full((len(y),1),128,np.int64)],axis=1)
        self.weights=np.zeros((33,len(unique)),np.int64);rng=np.random.default_rng(26000+seed)
        for epoch in range(500):
            for i in rng.permutation(len(f)):
                chosen=int((f[i]@self.weights).argmax())
                if chosen!=labels[i]:self.weights[:,labels[i]]+=f[i];self.weights[:,chosen]-=f[i]
            wrong=int(((f@self.weights).argmax(-1)!=labels).sum())
            if not wrong:break
        self.info=dict(epochs=epoch+1,fit_errors=wrong,classes=len(unique),budget_epochs=500)
    def choose(self,y):
        f=np.concatenate([y,np.full((len(y),1),128,np.int64)],axis=1)
        return (f@self.weights).argmax(-1)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    tr=load(a.seed,a.checkpoint);before=state_hash(tr);records=[]
    with integer_matmuls():
        x,noise,signatures=fitting(tr);data=cases(False)
        for amplitude in (0,256,16384):
            view=View(a.seed,amplitude);y=view.encode(x,noise)
            codec=Perceptron(view,x,y,signatures,a.seed)
            results={str(i):score(tr,codec,data,i) for i in (1,2,4)}
            records.append(dict(amplitude=amplitude,fit=codec.info,results=results))
        assert state_hash(tr)==before
    a.out.parent.mkdir(parents=True,exist_ok=True)
    r=dict(seed=a.seed,records=records,arithmetic='integer CPU',sources={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in ['triadic/tiny_signal_encoder_control.py','triadic/tiny_signal_reset.py']},checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest())
    a.out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(records),flush=True)

if __name__=='__main__':main()
