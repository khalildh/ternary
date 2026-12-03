"""Bounded clock decisions in exported ReGLUs; a generic CPU executor drives ticks.

The transformer operator remains the same integer decoder. Its enable/address,
input token, actor-local position, attention mask and skill-input ports are
produced by weights. The executor implements gated operators and feedback; it
never computes argmax, copy priority, ownership counts, or stopping policy.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from tern import intref_hybrid as H
from tern import intref_hybrid_decode as HD
from ternary.paths import ROOT
from . import actor_mid_data as D
from . import region

SCALARS=('at','halt','fault','owner','budget','prompt_length','forced','copy','source','literal','pending_valid','pending_token')
SIGNALS=('argmax','active','fault','bad_copy','bad_prompt','token','address','owner','local','next_at','forced','skill_forced','from_prompt','from_model')


def export(directory,capacity=160,vocabulary=D.V):
    d=Path(directory);d.mkdir(parents=True,exist_ok=True)
    if not 1<=capacity<=512:raise ValueError('capacity must be in 1..512')
    for name,source,args in [('decision','clock_net.tern',[str(vocabulary),str(capacity)]),
                             ('commit','clock_commit_net.tern',[])]:
        target=d/name;target.mkdir(exist_ok=True)
        subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire'/source),*args,str(target)],
            cwd=ROOT,check=True,capture_output=True,timeout=120)
    (d/'clock.json').write_text(json.dumps(dict(capacity=capacity,vocabulary=vocabulary),indent=2)+'\n')
    return d


class Ports:
    """Static tensor bindings for a head-free graph; no data-dependent policy."""
    def __init__(self,directory,vocabulary,inputs,outputs):
        net=region.NumericCircuit(directory,vocabulary)
        self.net=net.net
        self.inputs={k:np.array([net.inputs[n] for n in names]) for k,names in inputs.items()}
        self.outputs={k:np.array([self.net.names[n] for n in names]) for k,names in outputs.items()}

    def __call__(self,values):
        vals=self.net.inputs(np.zeros(1,np.int64))
        for name,wires in self.inputs.items():vals[wires,0]=np.asarray(values[name],np.int64).reshape(-1)
        for depth in range(1,self.net.depth+1):self.net.ops(depth,vals)
        return {name:vals[wires,0] for name,wires in self.outputs.items()}


class Nets:
    def __init__(self,directory):
        d=Path(directory);meta=json.loads((d/'clock.json').read_text())
        self.capacity=meta['capacity'];self.vocabulary=meta['vocabulary']
        N,V=self.capacity,self.vocabulary
        inputs={k:[k] for k in SCALARS}
        inputs.update({p:[f'{p}{i}' for i in range(N)] for p in ('p','t','o','j','c')})
        inputs['l']=[f'l{i}' for i in range(V)]
        outputs={k:[k] for k in SIGNALS}
        outputs.update({p:[f'{p}{i}' for i in range(N)] for p in ('t','o','j','c','k')})
        outputs['tail']=[f'tail{i}' for i in range(7)]
        self.decision=Ports(d/'decision',V,inputs,outputs)
        self.commit=region.NumericCircuit(d/'commit',2)

    def blend(self,old,candidate,enable):
        return self.commit(old=old,candidate=candidate,enable=enable)['value']


class Clock:
    def __init__(self,cfg,params,actors,skill,nets,mode='inline',*,registry=True,trace=False,override=None):
        if mode not in ('inline','token','zero'):raise ValueError('delivery mode')
        if cfg.V!=nets.vocabulary:raise ValueError('clock vocabulary mismatch')
        self.actors,self.skill,self.nets,self.mode=actors,skill,nets,mode
        self.skill_state=np.zeros(len(skill.state_names),np.int64)
        self.permission_name='skill_live' if mode=='token' or skill.inline_stage=='eq' else 'skill_publish'
        self.registry,self.trace,self.override=registry,trace,override
        self.base=HD.Decoder(cfg,params,tmax=nets.capacity)
        self.base.attention_view=self.view;self.base.attention_observer=self.observe
        self.base.block_transform=self.transform
        self.base.block_observer=self.observe_block if trace else None
        self.state=dict.fromkeys(region.REGS,0)
        self.at=0;self.fault=0;self.budget=nets.capacity;self.prompt_length=0
        self.memory={p:np.zeros(nets.capacity,np.int64) for p in ('p','t','o','j','c')}
        self.logits=np.zeros(cfg.V,np.int64);self.pending=np.zeros(2,np.int64)
        self.records=[];self.events=[];self.blocks=[];self.clock_records=[]
        self.registry_tokens=[];self.registry_events=[]
        self.forbidden_nonzero=0;self.layer_checks=0;self.skill_calls=0;self.model_calls=0

    @property
    def tokens(self):return self.memory['t'][:self.at].tolist()
    @property
    def owners(self):return self.memory['o'][:self.at].tolist()
    @property
    def positions(self):return self.memory['j'][:self.at].tolist()

    def view(self,start,count):
        if count!=1 or start!=int(self.current['address'][0]):raise ValueError('clock port expects one addressed row')
        return self.current['local'],self.current['k'][:start+1].astype(bool)[None,:]

    def observe(self,layer,probabilities,mask):
        self.layer_checks+=1
        self.forbidden_nonzero+=int(np.count_nonzero(np.where(mask,0,probabilities)))

    def observe_block(self,layer,residual):self.blocks.append((self.base.pos,layer,residual.copy()))

    def evaluate_skill(self):
        result=self.skill(self.current['tail'],self.live,self.mode,state=self.skill_state)
        self.skill_state=np.array([result['next_'+n] for n in self.skill.state_names],np.int64)
        self.skill_calls+=1
        if result['valid']:
            value=result['sum'];owner=int(self.current['owner'][0])
            if self.override is not None:
                replacement=self.override(owner,value)
                if replacement is not None:
                    if not 0<=replacement<=30:raise ValueError('override outside result port')
                    value=int(replacement)
                    result={**result,'token':D.NUM+value,**{f'y{i}':int(i==value) for i in range(31)}}
            self.events.append(dict(at=int(self.current['address'][0]),owner=owner,depth=self.before['depth'],
                result=result['sum'],delivered=value,after_block=D.CUT+1 if self.mode!='token' else None,delivery=self.mode))
        return result

    def transform(self,layer,residual,positions):
        if layer!=D.CUT or self.mode=='token':return residual
        result=self.evaluate_skill()
        delta=self.skill.encode(result)  # Invalid requests encode exactly zero.
        if self.mode=='zero':delta=np.zeros_like(delta)
        return H.clampc(residual+delta,H.I32MAX)

    def backend(self,token,address,enable):
        """Generic gated transformer operator. Disabled operators have no writes.

        Reading an enable port is an executor primitive; the exported clock
        computes that port. It never interprets actor tokens, modes, or halt.
        """
        if not enable:return self.logits,self.pending
        self.base.pos=address
        logits=self.base.step([token])[0];self.model_calls+=1
        pending=np.zeros(2,np.int64)
        if self.mode=='token':
            result=self.evaluate_skill();pending[:]=[result['valid'],result['token']]
        return logits,pending

    def tick(self):
        self.before=self.state.copy()
        readout=self.actors.tick(self.state,0,self.at)
        values={**self.memory,'l':self.logits,'at':self.at,'owner':self.state['owner'],
            'halt':self.state['halt'],'fault':self.fault,'budget':self.budget,'prompt_length':self.prompt_length,
            'pending_valid':self.pending[0],'pending_token':self.pending[1],
            **{k:readout[k] for k in ('forced','copy','source','literal')}}
        self.current=self.nets.decision(values)
        signals={k:int(self.current[k][0]) for k in SIGNALS}
        token,address,active=signals['token'],signals['address'],signals['active']
        candidate=self.actors.tick(self.state,token,address)
        self.live=candidate[self.permission_name]
        for p in ('t','o','j','c'):self.memory[p]=self.current[p]
        logits,pending=self.backend(token,address,active)
        old=np.concatenate([np.array([self.state[k] for k in region.REGS]),self.logits,self.pending])
        new=np.concatenate([np.array([candidate[k] for k in region.REGS]),logits,pending])
        committed=self.nets.blend(old,new,active)
        R=len(region.REGS);self.state={k:int(v) for k,v in zip(region.REGS,committed[:R])}
        self.logits=committed[R:R+self.base.cfg.V];self.pending=committed[-2:]
        self.at=signals['next_at'];self.fault=signals['fault']
        self.clock_records.append(signals)
        # Observers below do not influence the model or recurrent clock state.
        if active:
            assert self.base.pos==self.at
            self.records.append(dict(at=address,token=token,owner=signals['owner'],local=signals['local'],
                forced=bool(signals['forced']),state=self.state.copy(),
                logit_sha256=hashlib.sha256(self.logits.tobytes()).hexdigest(),
                skill_forced=bool(signals['skill_forced']),skill_live=self.live,depth=self.before['depth']))
            self.registry_tokens.append(candidate['registry_token'])
            if self.registry and candidate['registry_eval']:
                fo=self.actors.front.forward(np.asarray(self.registry_tokens)[self.current['k'][:self.at].astype(bool)])
                out={n:int(fo['vals'][w,-1]) for n,w in self.actors.front.names.items()}
                if candidate['registry_close']:
                    self.registry_events.append(dict(at=address,owner=signals['owner'],
                        indices=[j for j in range(8) if out[f'ridx{j}']],quoted=out['qres'],closed=out['closed']))
        return signals

    def run(self,prompt,limit=None,*,fixed_ticks=False):
        if self.clock_records:raise ValueError('run requires a fresh clock')
        limit=self.nets.capacity if limit is None else limit
        prompt=np.asarray(prompt,np.int64)
        if not 0<=len(prompt)<=limit<=self.nets.capacity:raise ValueError('prompt/budget outside clock capacity')
        if np.any((prompt<0)|(prompt>=self.base.cfg.V)):raise ValueError('token outside vocabulary')
        self.memory['p'][:len(prompt)]=prompt;self.prompt_length=len(prompt);self.budget=limit
        # A fixed tick budget is sufficient. The optional generic stop handshake
        # skips inactive invocations; it does not inspect any actor state.
        for _ in range(limit+1):
            signals=self.tick()
            if not fixed_ticks and not signals['active']:break
        if self.fault:raise ValueError('compiled clock rejected an invalid copy or forced input')
        return self.tokens

    def public_answer(self,owner=0):return region.Clock.public_answer(self,owner)
