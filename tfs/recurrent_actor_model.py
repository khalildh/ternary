"""Integer encoder / shared recurrent core / readout with learned loop-history attention.

The canonical parameter bank has three layers regardless of execution depth.
Only the middle layer repeats. Task-memory rows are encoded once, then injected
unchanged into every core iteration. Depth attention reuses the repository's
integer forward/backward and reads earlier core states (never other actors).
"""
from contextlib import contextmanager
import numpy as np
from tern import intref_hybrid as H
from triadic.looped_ffn import integer_init
from . import joint_actor_block as J,actor_mid_data as D

T=J.T+1
GATE=J.T
GATE_TAG=234
READY=D.GO
THINK=D.UNKNOWN
MASK=J.CARRY.copy();MASK[GATE_TAG]=0


def inputs(memory,state,values,books,modes):
    state=state*MASK
    base=J.inputs(memory,state,values,books,modes,True).reshape(len(state),J.T,J.DIM)
    gate=base[:,J.NAMES:J.NAMES+1].copy()
    gate[:,:,J.ROLE:J.ROLE+J.QUERIES]=0
    gate[:,:,GATE_TAG]=J.UNIT
    return np.concatenate([base,gate],axis=1).reshape(len(state)*T,J.DIM)


class RecurrentActor(H.Trainer):
    def __init__(self,base,seed=0,batch=4,steps=4000,params=None,history=True,lr=1288490):
        self.active_depth=None;self.history=history
        cfg=H.Cfg(J.V,J.DIM,3,4,16,4,batch,T,CQ=45)
        par=integer_init(cfg,seed)
        for name,value in base.items():
            target='1.'+name[2:] if name.startswith('0.') else name
            par[target]=value.copy()
        # Identity encoder/readout initialization preserves the original one-pass
        # prediction exactly; their output projections receive gradients first.
        for layer in (0,2):
            par[f'{layer}.o'][:]=0;par[f'{layer}.C'][:]=0
        H.Trainer.__init__(self,cfg,par if params is None else params,seed=seed,
            steps=steps,warmup=min(200,max(1,steps//10)),lr=lr,dattn=1,dmix='softmax')
        self.table[:]=0;self.table[...,0]=1<<14

    def canonical(self,name):
        if self.active_depth is None or not name.split('.')[0].isdigit():return name
        l,s=name.split('.',1);l=int(l)
        return f"{0 if l==0 else 2 if l==self.active_depth+1 else 1}.{s}"

    def W8(self,name):return H.Trainer.W8(self,self.canonical(name))
    def e(self,name):return H.Trainer.e(self,self.canonical(name))
    def g(self,name):return H.Trainer.g(self,self.canonical(name))

    def depth_sources(self,l):
        # Current core's own value is always included by depth_mix. Prior core
        # iterations are additional learned sources. No depth mixing in encoder
        # or readout, and no loop-index-specific parameter banks.
        if not self.history or self.active_depth is None or not 1<l<=self.active_depth:return []
        return list(range(l-1,0,-1))

    @contextmanager
    def unroll(self,depth):
        if not 1<=depth<=8:raise ValueError('depth must be in [1,8]')
        if self.active_depth is not None:raise RuntimeError('nested model unroll')
        old=self.cfg;self.active_depth=depth
        self.cfg=H.Cfg(J.V,J.DIM,depth+2,4,16,4,old.B,T,CQ=45)
        try:yield
        finally:self.cfg=old;self.active_depth=None

    def _ffn_forward(self,L,l,xm):
        x=H.Trainer._ffn_forward(self,L,l,xm)
        view=x.reshape(self.cfg.B,T,J.DIM)
        if l==0:
            self.memory_anchor=view[:,:J.NAMES].copy()
        else:
            x=x.copy();x.reshape(self.cfg.B,T,J.DIM)[:,:J.NAMES]=self.memory_anchor
        return x

    def _ffn_backward(self,G,L,l,dx,se,ctr,tr,sl,t,S):
        dx=dx.copy();view=dx.reshape(self.cfg.B,T,J.DIM)
        if l:
            self.memory_gradient+=view[:,:J.NAMES]
            view[:,:J.NAMES]=0
        else:
            view[:,:J.NAMES]=H.satc(view[:,:J.NAMES]+self.memory_gradient)
        return H.Trainer._ffn_backward(self,G,L,l,dx,se,ctr,tr,sl,t,S)

    def forward_call(self,memory,state,values,books,modes,depth=1,targets=None):
        tok=np.full(self.cfg.B*T,J.EMPTY,np.int64)
        labels=np.full((self.cfg.B,T),-1,np.int64) if targets is None else targets
        with self.unroll(depth):
            f=H.Trainer.forward(self,tok,np.asarray(labels).reshape(-1),
                                x_in=inputs(memory,state,values,books,modes))
        f['depth']=depth;f['carry_input']=state.copy()
        return f

    def backward_call(self,f,t):
        tok=np.full(self.cfg.B*T,J.EMPTY,np.int64)
        self.memory_gradient=np.zeros((self.cfg.B,J.NAMES,J.DIM),np.int64)
        with self.unroll(f['depth']):
            expanded=H.Trainer.backward(self,f,tok,t)
            result={}
            for name,g in expanded.items():
                name=self.canonical(name);result[name]=result.get(name,0)+g
        return {n:H.satc(g) for n,g in result.items()}

    def train_batch(self,sample,depth,teacher=None,retention=6554):
        memory,state,values,books,modes,targets=sample
        tape=[];stats=[];b=self.cfg.B;self.t+=1
        for r in range(2):
            f=self.forward_call(memory,state,values[r],books,modes,depth,targets[r])
            logits=f['logits'].reshape(b,T,J.V)
            predicted=logits.argmax(-1);want=targets[r]
            active=want>=0;ok=np.all((predicted==want)|~active,axis=1)
            gate_labels=np.full((b,T),-1,np.int64)
            valid=np.any(active,axis=1)
            gate_labels[valid,GATE]=np.where(ok[valid],READY,THINK)
            gate_loss,gate_dl=H.masked_loss(f['logits'],gate_labels.reshape(-1))
            dl=f['dlogits'].reshape(b,T,J.V);dl[:,J.NAMES]*=4
            if teacher is not None and retention:
                tf=teacher.forward_call(memory,f['carry_input']*MASK,values[r],books,modes)
                tl=tf['logits'].reshape(b,J.T,J.V)
                sl=logits[:,:J.T]
                te=H.R.iexp(tl-tl.max(-1,keepdims=True));se=H.R.iexp(sl-sl.max(-1,keepdims=True))
                tp=H.B.rdivs(te<<24,te.sum(-1,keepdims=True));sp=H.B.rdivs(se<<24,se.sum(-1,keepdims=True))
                # Retain known direct-program behavior only where teacher agrees
                # with the verified target; do not preserve its known mistakes.
                keep=(want[:,:J.T]>=0)&(tl.argmax(-1)==want[:,:J.T])
                dl[:,:J.T]+=H.R.rshr((sp-tp)*retention,16)*keep[:,:,None]
            f['dlogits']=H.B.rdivs(dl.reshape(b*T,J.V)+gate_dl,2)
            tape.append(f);stats.append(dict(ready=int(ok[valid].sum()),examples=int(valid.sum()),
                                           loss=int(f['loss'].sum()),gate_loss=int(gate_loss.sum())))
            state=f['x'].reshape(b,T,J.DIM)[:,J.NAMES].copy()
        grads={};future=None
        for r in (1,0):
            if future is not None:
                tape[r]['dxin']=np.zeros((b,T,J.DIM),np.int64)
                tape[r]['dxin'][:,J.NAMES]=future
                tape[r]['dxin']=tape[r]['dxin'].reshape(b*T,J.DIM)
            g=self.backward_call(tape[r],self.t*2+r)
            for name,x in g.items():grads[name]=grads.get(name,0)+x
            query_grad=tape[r]['dx0'].reshape(b,T,J.DIM)[:,J.NAMES:].sum(axis=1)
            future=H.B.inorm_bwd(tape[r]['carry_input']*MASK,np.full(J.DIM,4096,np.int64),
                                H.satc(query_grad)*MASK,J.DIM)[0]*MASK
        grads={n:H.satc(g) for n,g in grads.items()};grads['E'][J.EMPTY]=0
        result=self.update(grads,self.t)
        result.update(loss=sum(s['loss'] for s in stats),gate_loss=sum(s['gate_loss'] for s in stats),
            ready=sum(s['ready'] for s in stats),examples=sum(s['examples'] for s in stats),
            targets=int(np.count_nonzero(targets>=0)))
        self.last=dict(tape=tape,grads=grads)
        return result
