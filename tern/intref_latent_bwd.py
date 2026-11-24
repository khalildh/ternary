"""Reference/test specification for integer unrolled latent re-encoding.

Production execution/training lives in Tern. Quantization uses the repository's
STE backward operators; this is not the literal derivative of rounding. Prefix
steering is an immutable committed ledger. Gradients stop across earlier commits;
inside the current K-step recurrence both z identity and h re-encoding paths run.
Only O(K*D) recurrence tape is kept; model contexts are recomputed one at a time.
"""
from dataclasses import dataclass, replace
import copy

import numpy as np

from . import intref_hybrid as H
from . import intref_train as RT
from . import intref_bwd as B
from . import intref_update as U
from . import intref_params as P
from . import intref_latent as LT

I64=np.int64
STREAM=7000
STRIDE=65


@dataclass
class Tape:
    tokens: np.ndarray
    targets: np.ndarray
    ledger: np.ndarray
    z: list
    h: list
    q: list
    a: list
    zmask: list
    umask: list
    losses: list


class Unroll:
    def __init__(self,cfg,par,lp,seed=0):
        self.cfg,self.par,self.lp,self.seed=cfg,par,lp,int(seed)
        self.base=None

    def _base(self,n):
        c=self.cfg.with_mask('causal',B=1,T=n)
        kw=H.ckpt_kw(self.cfg,n)
        kw['codegate']=getattr(self.cfg,'codegate',None)
        self.base=H.Trainer(c,self.par,seed=self.seed,**kw)
        # Constructor freeze currently denotes projector-only training. This
        # reference uses its supported frozen backward after construction.
        self.base.freeze=True

    def _targets(self,targets,n):
        targets=np.asarray(targets,I64)
        if targets.ndim==1:
            rows=np.full((len(targets),n),-1,I64)
            rows[:,-1]=targets
            return rows
        if targets.ndim!=2 or targets.shape[1]!=n:
            raise ValueError('phase targets must be K+1 scalars or (K+1,N)')
        return targets.copy()

    def forward(self,tokens,targets,ledger=None,z0=None):
        tokens=np.asarray(tokens,I64).reshape(-1)
        if not len(tokens): raise ValueError('latent training needs a committed token')
        targets=self._targets(targets,len(tokens))
        k=len(targets)-1
        if not 0<=k<=self.lp.kmax: raise ValueError('latent unroll budget')
        self._base(len(tokens))
        committed=np.zeros((len(tokens),self.cfg.D),I64) if ledger is None else np.asarray(ledger,I64).copy()
        if committed.shape!=(len(tokens),self.cfg.D): raise ValueError('committed steering ledger shape')
        z=committed[-1].copy() if z0 is None else np.asarray(z0,I64).copy()
        if z.shape!=(self.cfg.D,): raise ValueError('initial z shape')
        t=Tape(tokens,targets,committed,[z],[],[],[],[],[],[])
        for phase in range(k+1):
            if phase:
                q,a,_=RT.inorm(t.h[-1][None,:],self.lp.g,self.cfg.D0)
                u=H.lin(q,a,self.lp.W8,self.lp.e,16,H.I32MAX)[0]
                raw=t.z[-1]+u
                t.q.append(q.copy());t.a.append(a.copy())
                t.umask.append((u>-H.I32MAX)&(u<H.I32MAX))
                t.zmask.append((raw>-H.I32MAX)&(raw<H.I32MAX))
                t.z.append(H.clampc(raw,H.I32MAX))
            shift=committed.copy()
            shift[-1]=t.z[phase]  # initial_z owns current row, including phase0
            f=self.base.forward(tokens,targets[phase],latent={self.lp.layer:shift})
            t.h.append(f['x'][-1].copy())
            t.losses.append(f['loss'].copy())
        return t

    def backward(self,t,step=1):
        if self.base is None or self.base.cfg.N!=len(t.tokens): self._base(len(t.tokens))
        dw=np.zeros_like(self.lp.P,dtype=I64)
        dg=np.zeros_like(self.lp.g,dtype=I64)
        dh=np.zeros(self.cfg.D,I64)
        carry=np.zeros(self.cfg.D,I64)
        dzs=[]
        for phase in range(len(t.z)-1,-1,-1):
            shift=t.ledger.copy()
            shift[-1]=t.z[phase]
            f=self.base.forward(t.tokens,t.targets[phase],latent={self.lp.layer:shift})
            if not np.array_equal(f['x'][-1],t.h[phase]):
                raise RuntimeError('latent checkpoint recomputation changed integers')
            f['dxin']=np.zeros_like(f['x'])
            f['dxin'][-1]=dh
            counter=int(step)*STRIDE+phase
            self.base.backward(f,t.tokens,counter)
            if not phase: break  # earlier committed steering is a constant boundary
            incoming=H.satc(f['latent_grad'][self.lp.layer][-1]+carry)
            dz=incoming*t.zmask[phase-1]
            carry=dz.copy()  # identity path is independent of the u clamp
            du=dz*t.umask[phase-1]
            seed=self.seed+(STREAM<<32)
            # Preserve the logical query-row index in the existing stochastic
            # backward quantizer. Compacting row N-1 to row0 changes its PRNG
            # stream once W is nonzero, despite the same forward integers.
            padded_du=np.zeros((len(t.tokens),self.cfg.D),I64)
            padded_h=np.zeros_like(padded_du)
            padded_du[-1]=du
            padded_h[-1]=t.h[phase-1]
            pq,pa,_=RT.inorm(padded_h,self.lp.g,self.cfg.D0)
            dw=H.satc(dw+H.lin_dw(padded_du,pa,pq,24,seed,256*counter+1))
            dy=H.lin_dx(padded_du,self.lp.e,self.lp.W8,seed,256*counter)
            dh_,dg_=B.inorm_bwd(padded_h,self.lp.g,dy,self.cfg.D0)
            dh=dh_[-1]
            dg=H.satc(dg+dg_)
            dzs.append(dz.copy())
        return dict(weight=dw,gain=dg,initial_z=carry,initial_h=dh,
                    dz=list(reversed(dzs)),loss=sum(int(x.sum()) for x in t.losses))


class TritTrainer(Unroll):
    """Reference for existing U trit rule plus existing integer gain rule.

    Row scales are explicitly frozen in this first training profile. No new
    optimizer or floating master is introduced. All state needed for exact
    resume is exported as integer arrays.
    """
    def __init__(self,cfg,par,lp,seed=0,eta=65536,gamma=0,frac=5,gain_lr=1<<20):
        if lp.quantization!='trit': raise ValueError('this trainer requires version2 trit-native parameters')
        lp=replace(lp,P=lp.P.copy(),e=lp.e.copy(),g=lp.g.copy())
        super().__init__(cfg,par,lp,seed)
        self.eta,self.gamma,self.gain_lr=int(eta),int(gamma),int(gain_lr)
        self.ts=U.TrainState(cfg.D,cfg.D,seed,frac)
        self.gs=P.ParamState(lp.g.reshape(1,-1),seed+(STREAM<<32),'srm',f=16)
        self.steps=0

    def step(self,tokens,targets,ledger=None,z0=None):
        tape=self.forward(tokens,targets,ledger,z0)
        g=self.backward(tape,self.steps+1)
        old=self.lp.W8.copy()
        trits=old.astype(np.int8)
        U.apply_update(trits,self.ts,g['weight'],self.eta,self.gamma)
        if self.gain_lr:
            P.update(self.gs,g['gain'][None,:],self.gain_lr)
        self.lp.P=(trits.astype(np.int16)<<8)
        self.lp.g=self.gs.P.reshape(-1).copy()
        self.steps+=1
        changes=int(np.count_nonzero(self.lp.W8!=old))
        self.lp.training_steps=self.steps
        self.lp.effective_updates=self.ts.flips
        self.lp.trained=bool(self.steps and self.ts.flips and self.lp.W8.any())
        return dict(**g,changes=changes,tape=tape)

    def state(self):
        ts,gs=self.ts,self.gs
        return {'lat':self.lp.P.copy(),'lat.e':self.lp.e.copy(),'lat.g':self.lp.g.copy(),
                'trit.acc':ts.acc.copy(),
                'trit.meta':np.array([ts.t,ts.flips,ts.rms_q,ts.K,ts.S,ts.c,ts.frac,ts.seed,
                                      ts.r2>>62,ts.r2%2**62],I64),
                'gain.m':gs.m.copy(),'gain.r2hi':np.array([x>>62 for x in gs.norm.r2],I64),
                'gain.r2lo':np.array([x%2**62 for x in gs.norm.r2],I64),
                'gain.ct':np.array([gs.norm.c,gs.t],I64),
                'train.meta':np.array([2,self.steps,self.seed,self.eta,self.gamma,self.gain_lr],I64)}

    def restore(self,state):
        version,steps,seed,eta,gamma,gain_lr=map(int,state['train.meta'])
        if version!=2 or (seed,eta,gamma,gain_lr)!=(self.seed,self.eta,self.gamma,self.gain_lr):
            raise ValueError('latent optimizer metadata mismatch')
        self.lp.P=np.asarray(state['lat'],np.int16).copy()
        self.lp.e=np.asarray(state['lat.e'],I64).copy()
        self.lp.g=np.asarray(state['lat.g'],I64).copy()
        self.ts.acc=np.asarray(state['trit.acc'],np.int8).copy()
        values=list(map(int,state['trit.meta']))
        self.ts.t,self.ts.flips,self.ts.rms_q,self.ts.K,self.ts.S,self.ts.c,self.ts.frac,self.ts.seed=values[:8]
        self.ts.r2=(values[8]<<62)+values[9]
        self.gs.P=self.lp.g.reshape(1,-1).copy()
        self.gs.m=np.asarray(state['gain.m'],I64).copy()
        self.gs.norm.r2=[(int(h)<<62)+int(l) for h,l in zip(state['gain.r2hi'],state['gain.r2lo'])]
        self.gs.norm.c,self.gs.t=map(int,state['gain.ct'])
        self.steps=steps
        self.lp.training_steps=steps
        self.lp.effective_updates=self.ts.flips
        self.lp.trained=bool(steps and self.ts.flips and self.lp.W8.any())
