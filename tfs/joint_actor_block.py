"""One jointly trained integer attention/triadic block for actor programs.

One PC query and eight output-slot queries share one block and readout. All
request/publication tokens are predicted. The PC query's full latent output
feeds the next call, with optional own-prediction resets. No frozen reader or
separate learned request/child decoder is used.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from tern import intref_hybrid as H
from triadic.looped_ffn import integer_init
from triadic.sparse_integer import sparse_integer_matmuls
from . import actor_mid_data as D
from .actor_graph_curriculum import leaf

NAMES=32; DIM=256; V=128; NODE=94; EMPTY=127; QUERIES=9; T=NAMES+QUERIES
KEY=32; OP=64; ARG=158; VALUE=189; BOOK=220; ROLE=223; MODE=232
UNIT=65536
CARRY=np.ones(DIM,np.int64);CARRY[KEY:OP]=0;CARRY[VALUE:MODE+2]=0


def node_state(nodes):
    nodes=np.asarray(nodes,np.int64).reshape(-1)
    if np.any((nodes<0)|(nodes>=NAMES)):raise ValueError('predicted PC outside node vocabulary')
    x=np.zeros((len(nodes),DIM),np.int64);x[np.arange(len(nodes)),nodes]=UNIT
    return x


def encode_program(case,seed):
    order=np.random.default_rng(seed).permutation(NAMES)
    if case['length']>=NAMES:raise ValueError('program exceeds memory')
    memory=np.zeros((NAMES,DIM),np.int64)
    memory[np.arange(NAMES),KEY+np.arange(NAMES)]=UNIT
    memory[order,np.roll(order,-1)]=UNIT
    memory[:,OP+D.UNKNOWN]=UNIT;memory[:,ARG]=UNIT
    for i,s in enumerate(case['steps']):
        node=order[i];memory[node,OP:ARG]=0;memory[node,ARG:VALUE]=0
        memory[node,OP+s['token']]=UNIT;memory[node,ARG+s['right']]=UNIT
    terminal=order[case['length']]
    memory[terminal,OP:ARG]=0;memory[terminal,OP+D.RET]=UNIT
    return memory,order


def carry(state,normalize=False):
    x=state*CARRY
    if normalize:
        gain=np.full(DIM,4096,np.int64)
        _,_,rms=H.RT.inorm(x,gain,DIM)
        x=H.B.rdivs(x*4096*128,rms[:,None])
    return x


def inputs(memory,state,values,books,modes,normalize=False):
    """Fixed input ports; no instruction selection or request formatting."""
    b=len(state);query=np.repeat(carry(state,normalize)[:,None,:],QUERIES,axis=1)
    for j in range(b):
        query[j,:,VALUE+int(values[j])]=UNIT
        query[j,:,BOOK+int(books[j])]=UNIT
        query[j,np.arange(QUERIES),ROLE+np.arange(QUERIES)]=UNIT
        query[j,:,MODE+int(modes[j])]=UNIT
    return np.concatenate([memory,query],axis=1).reshape(b*T,DIM)


def frame(value,op,right,book,child=False):
    """Supervision/judging only; never used by the learned executor."""
    if child or op==D.RET:return [D.PUBLISH,D.encoded(value,book),D.RET]
    return [D.ASK,*leaf(value,op,right,2),D.GO]


class Joint(H.Trainer):
    def __init__(self,seed=0,batch=4,steps=2000,params=None,width=16,normalize=False):
        cfg=H.Cfg(V,DIM,1,4,width,4,batch,T,CQ=45)
        par=integer_init(cfg,seed)
        # Structured typed routing initialization, not a correct key lookup:
        # queries read the value/PC band; keys start random in the source band.
        qkv=par['0.qkv'];qkv[:DIM]=0;qkv[2*DIM:]=0
        key=qkv[DIM:2*DIM].copy();qkv[DIM:2*DIM]=0
        for head in range(4):
            for i in range(NAMES):
                qkv[head*64+i,i]=16384
            qkv[DIM+head*64:DIM+head*64+NAMES,KEY:KEY+NAMES]=key[head*64:head*64+NAMES,KEY:KEY+NAMES]
        qkv[2*DIM+np.arange(DIM),np.arange(DIM)]=16384
        par['0.qkv.e'][:]=1<<26
        par['0.o'][:]=0;par['0.o'][np.arange(DIM),np.arange(DIM)]=16384
        par['0.o'][KEY:OP]=0;par['0.o.e'][:]=1<<26
        par['E'][NODE:NODE+NAMES]=0
        par['E'][NODE+np.arange(NAMES),np.arange(NAMES)]=16384
        par['E.e'][NODE:NODE+NAMES]=1<<26
        par['E'][EMPTY]=0
        super().__init__(cfg,par if params is None else params,seed=seed,steps=steps,
                         warmup=min(100,max(1,steps//10)),lr=12884902)
        self.table[:]=0;self.table[...,0]=1<<14
        self.normalize=normalize

    def forward_call(self,memory,state,values,books,modes,targets=None):
        tok=np.full(self.cfg.N,EMPTY,np.int64)
        if targets is None:targets=np.full((self.cfg.B,T),-1,np.int64)
        f=self.forward(tok,np.asarray(targets).reshape(-1),x_in=inputs(memory,state,values,books,modes,self.normalize))
        return f

    def train_joint(self,batch):
        memory,state,values,books,modes,targets=batch
        tape=[];k=len(targets);tok=np.full(self.cfg.N,EMPTY,np.int64)
        for r in range(k):
            f=self.forward_call(memory,state,values[r],books,modes,targets[r])
            f['carry_input']=state.copy()
            dl=f['dlogits'].reshape(self.cfg.B,T,V)
            dl[:,NAMES]*=4 # balance next-PC learning against eight token slots
            f['dlogits']=H.B.rdivs(dl.reshape(self.cfg.N,V),k)
            tape.append(f);state=f['x'].reshape(self.cfg.B,T,DIM)[:,NAMES].copy()
        total={};future=None;self.t+=1;links=[]
        for r in reversed(range(k)):
            f=tape[r]
            if future is not None:
                extra=np.zeros((self.cfg.B,T,DIM),np.int64);extra[:,NAMES]=future
                f['dxin']=extra.reshape(self.cfg.N,DIM)
            grads=self.backward(f,tok,self.t*k+r)
            for name,g in grads.items():total[name]=total.get(name,0)+g
            future=H.satc(f['dx0'].reshape(self.cfg.B,T,DIM)[:,NAMES:].sum(axis=1))*CARRY
            if self.normalize:
                future=H.B.inorm_bwd(f['carry_input']*CARRY,np.full(DIM,4096,np.int64),future,DIM)[0]*CARRY
            links.append(int(np.count_nonzero(future)))
        total={n:H.satc(g) for n,g in total.items()};total['E'][EMPTY]=0
        info=self.update(total,self.t)
        assert not self.st['E'].P[EMPTY].any()
        info.update(loss=sum(int(f['loss'].sum()) for f in tape),
                    targets=int(np.count_nonzero(targets>=0)),recurrent_gradient_nonzero=links)
        self.last=dict(tape=tape,grads=total)
        return info


def batch(rng,cases,size=4):
    memory=[];starts=[];books=[];modes=[]
    values=np.zeros((2,size),np.int64);targets=np.full((2,size,T),-1,np.int64)
    for b in range(size):
        child=int(rng.integers(4)==0);modes.append(child)
        book=int(rng.integers(3 if child else 2));books.append(book)
        if child:
            memory.append(np.zeros((NAMES,DIM),np.int64));starts.append(0)
            values[:,b]=int(rng.integers(31))
            answer=frame(int(values[0,b]),D.RET,0,book,True)
            targets[0,b,NAMES+1:NAMES+1+len(answer)]=answer
            continue
        case=cases[int(rng.integers(len(cases)))];mem,order=encode_program(case,int(rng.integers(1<<30)))
        start=int(rng.integers(case['length']+1));memory.append(mem);starts.append(order[start])
        for r in range(2):
            i=start+r
            if i>case['length']:continue
            value=case['start'] if i==0 else case['steps'][i-1]['value'];values[r,b]=value
            if i==case['length']:answer=frame(value,D.RET,0,book)
            else:
                s=case['steps'][i];answer=frame(value,s['token'],s['right'],book)
                targets[r,b,NAMES]=NODE+order[i+1]
            targets[r,b,NAMES+1:NAMES+1+len(answer)]=answer
    return np.array(memory),node_state(starts),values,np.array(books),np.array(modes),targets


def train(out,steps=2000,seed=0,batch_size=4,width=16,normalize=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    cases=json.loads(Path('build/actor-graph-curriculum-v2/train.graphs.json').read_text())
    tr=Joint(seed,batch_size,steps,width=width,normalize=normalize);rng=np.random.default_rng(91600+seed)
    initial={n:v.copy() for n,v in tr.params().items()};history=[];start=time.perf_counter()
    with sparse_integer_matmuls() as counts:
        for step in range(steps):
            info=tr.train_joint(batch(rng,cases,batch_size))
            if step==0 or (step+1)%100==0 or step+1==steps:
                row=dict(step=step+1,loss=info['loss']/max(1,info['targets'])/65536,
                         targets=info['targets'],recurrent_gradient_nonzero=info['recurrent_gradient_nonzero'],
                         seconds=time.perf_counter()-start)
                history.append(row);print(json.dumps(row),flush=True)
            if (step+1)%1000==0:np.savez(out/f'step_{step+1:05}.npz',**tr.params())
        params=tr.params();np.savez(out/'model.npz',**params)
        result=dict(seed=seed,steps=steps,width=width,batch=batch_size,normalize=normalize,history=history,
            arithmetic='integer CPU',integer_operations=dict(counts),
            changed_parameters={n:int(np.count_nonzero(v!=initial[n])) for n,v in params.items()},
            checkpoint_sha256=hashlib.sha256((out/'model.npz').read_bytes()).hexdigest())
    (out/'training.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True)
    p.add_argument('--steps',type=int,default=2000);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--batch',type=int,default=4);p.add_argument('--width',type=int,default=16)
    p.add_argument('--normalize',action='store_true')
    a=p.parse_args();train(a.out,a.steps,a.seed,a.batch,a.width,a.normalize)
