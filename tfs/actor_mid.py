"""Compiled bounded actors using an exact skill inside each actor's forward.

One decoder, flat private K/V regions, compiled control/masks/skill permission.
Host code clocks tokens and applies a fixed result port; it does not recurse or
choose child questions. ``token`` is the same system with post-forward delivery.
"""
from pathlib import Path
import json
import numpy as np
from tern import intref_hybrid as H
from . import region
from . import actor_mid_data as D


class Skill:
    def __init__(self, directory):
        metadata=json.loads((Path(directory)/'manifest.json').read_text())
        self.net=region.NumericCircuit(Path(directory)/'skill',metadata.get('vocabulary',D.V))
        self.net.fast=metadata.get('fast_skill',False)
        self.state_names=tuple(n for n in self.net.inputs if n.startswith('fs_'))
        self.projection=np.load(Path(directory)/'projection.npy').astype(np.int64)
        self.inline_stage=metadata.get('inline_stage','publish')
        if self.inline_stage not in ('eq','publish'):raise ValueError('inline stage')

    def __call__(self, visible, live, mode="inline", state=None):
        tail=([D.PAD]*7+list(visible))[-7:]
        at_eq=mode=='token' or self.inline_stage=='eq'
        state=np.zeros(len(self.state_names),np.int64) if state is None else state
        return {k:int(v) for k,v in self.net(live=live,token_mode=int(at_eq),
            **dict(zip(self.state_names,state)),**{f't{i}':t for i,t in enumerate(tail)}).items()}

    def encode(self, result):
        return np.array([result[f'y{i}'] for i in range(31)],np.int64)@self.projection


class Clock(region.Clock):
    def __init__(self,cfg,params,nets,skill,mode='inline',*,trace=False,override=None,**kwargs):
        if mode not in ('inline','token','zero'):raise ValueError('delivery mode')
        super().__init__(cfg,params,nets,**kwargs)
        self.skill,self.mode,self.override=skill,mode,override
        self.skill_state=np.zeros(len(skill.state_names),np.int64)
        self.pending=None;self.events=[];self.blocks=[];self.skill_calls=0
        self.trace=trace
        self.base.block_transform=self.transform
        self.base.block_observer=self.observe_block if trace else None

    def readout(self):
        actor=super().readout()
        return actor if actor is not None else self.pending

    def evaluate(self, live):
        at=len(self.tokens)-1
        _,mask=self.view(at,1)
        out=self.skill(np.asarray(self.tokens)[mask[0]],live,self.mode,state=self.skill_state)
        self.skill_state=np.array([out['next_'+n] for n in self.skill.state_names],np.int64)
        self.skill_calls+=1
        if out['valid']:
            value=out['sum']
            if self.override is not None:
                replacement=self.override(self.owners[-1],value)
                if replacement is not None:
                    if not 0<=replacement<=30:raise ValueError('override outside result port')
                    value=int(replacement)
                    out={**out,'token':D.NUM+value,**{f'y{i}':int(i==value) for i in range(31)}}
            self.events.append(dict(at=at,owner=self.owners[-1],depth=self.before['depth'],
                result=out['sum'],delivered=value,after_block=D.CUT+1 if self.mode!='token' else None,
                delivery=self.mode))
        return out

    def transform(self,layer,residual,positions):
        if layer!=D.CUT or self.mode=='token':return residual
        if residual.shape[0]!=1:raise ValueError('actor clock requires one fresh row')
        out=self.evaluate(self.live)
        if not out['valid'] or self.mode=='zero':return residual
        return H.clampc(residual+self.skill.encode(out),H.I32MAX)

    def observe_block(self,layer,residual):
        self.blocks.append((self.base.pos,layer,residual.copy()))

    def append(self,token):
        self.before=self.state.copy()
        permission=self.nets.tick(self.before,int(token),len(self.tokens))
        at_eq=self.mode=='token' or self.skill.inline_stage=='eq'
        self.live=permission['skill_live' if at_eq else 'skill_publish']
        actor_forced=super().readout()
        skill_forced=actor_forced is None and self.pending is not None
        result=super().append(token)
        # Evaluate the baseline only after the complete transformer forward.
        if self.mode=='token':
            out=self.evaluate(self.live)
            self.pending=out['token'] if out['valid'] else None
        self.records[-1].update(skill_forced=skill_forced,skill_live=self.live,
                                depth=self.before['depth'])
        return result


def names(tokens):
    control=['BOS','ASK','GO','PUBLISH','RET','RESULT','DONE','ERROR','QUOTE','QEND','PAD','UNKNOWN',
             'BOOK_A','BOOK_B','BOOK_RAW','+','=','DELEGATE','NEST','SIBLINGS','CHAIN','THEN','DEEP']
    return [control[t] if t<D.NUM else str(t-D.NUM) if t<D.LABEL else f'label{t-D.LABEL}' for t in tokens]
