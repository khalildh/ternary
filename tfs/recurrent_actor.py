"""Compile the bounded actor toy into one explicit state-to-state tensor graph.

Compilation may inspect decoder parameters/tables. The exported graph contains
no decoder object or callbacks and loads without the source checkpoint/circuits.
Six microticks execute one token: begin, blocks 0..3, finish. The ReGLU phase
net selects the cache bank and, by default, the layer parameter bank. Optional
shared_layer uses one fixed attention/FFN bank for all four iterations.
"""
from pathlib import Path
import subprocess
import sys
import numpy as np
from tern import intref_hybrid as H
from tern import intref_hybrid_decode as HD
from ternary.paths import ROOT
from . import actor_mid_data as D, region
from .compiled_clock import Ports, SIGNALS
from .tensor_recurrence import Graph


def compile_graph(cfg,params,actors,skill,clock,phase_directory,mode='inline',toy_only=True,weights_as_state=False,shared_layer=None):
    """Compile the bounded actor transition; arbitrary shapes require qualification.

    toy_only=False lifts the d128 / L4 / V85 shape check for sizing experiments.
    The V94 combined-skill toy is separately qualified by actor_graph_eval.
    shared_layer reuses one checkpoint block for attention and FFN while keeping
    iteration-specific caches, actor registers and the mid-pass skill boundary.
    This conversion alone does not train a shared-weight policy.

    weights_as_state exposes learned matrices, scales, gains and embedding
    values as recurrent state ports passed through unchanged on each tick.
    It also supports a single shared parameter bank when shared_layer is set.
    Defaults retain per-layer constant weights.
    """
    if mode not in ('inline','token','zero'):raise ValueError('mode')
    if toy_only and (cfg.NL!=4 or cfg.V!=D.V or cfg.D!=D.WIDTH):raise ValueError('bounded four-block actor toy only')
    if skill.projection.shape[1]!=cfg.D:raise ValueError('skill projection width differs from the model')
    if any(getattr(cfg,k,0) for k in ('GATE','FK','NG')) or getattr(cfg,'codegate',None) is not None:
        raise ValueError('gated/grouped/alternate blocks are not supported')
    if skill.inline_stage!='publish':raise ValueError('publish-stage toy required')
    N,V,L,W=clock.capacity,cfg.V,cfg.NL,cfg.D
    if shared_layer is not None and (type(shared_layer) is not int or not 0<=shared_layer<L):
        raise ValueError('shared_layer must name an existing block')
    result_port=region.NumericCircuit(Path(phase_directory)/'result',2)
    phase=Ports(phase_directory,2,
        {k:[k] for k in ('phase','active','address','local','token','fault')},
        {**{k:[k] for k in ('begin','finish','ready','step','stopped','next_phase')},
         **{k:[f'{k}{i}' for i in range(n)] for k,n in [('block',L),('layer',L),('slot',N),('position',N),('embedding',V)]}})
    g=Graph();op=g.op;c=g.const
    zero=c(np.zeros(1,np.int64));one=c(np.ones(1,np.int64))
    def reshape(x,*shape):return op('reshape',x,shape=list(shape))
    def cast(x,dtype='int64'):return op('cast',x,dtype=dtype)
    def take(x,index):return op('take',x,c(np.array(index,ndmin=1,dtype=np.int64)))
    def pack(*x):return op('pack',*x)
    def mux(old,new,enable):return op('add',old,op('mul',enable,op('sub',new,old)))
    def clip(x,limit=H.I32MAX):return op('clip',x,limit=limit)
    def state(k,shape=(),dtype='int64'):
        return g.state(k,np.zeros(shape or (1,),dtype))
    def circuit(net,bindings,outs):
        # Circuit topology is flattened into the enclosing tensor DAG. There is
        # no 'call actor', 'call clock', 'call skill', or circuit-loader opcode.
        values=pack(*(x for wires,x in bindings))
        wires=c(np.concatenate([np.asarray(w).reshape(-1) for w,x in bindings]))
        v=op('reglu_init',c(net.inputs(np.zeros(1,np.int64))[:,0]),values,wires)
        for depth in range(1,net.depth+1):
            w,(lr,lw,lc),(gr,gw,gc),_=net.by_depth[depth]
            v=op('reglu_level',v,*(c(a) for a in (w,lr,lw,lc,gr,gw,gc)))
        return {k:op('take',v,c(np.array(w,ndmin=1,dtype=np.int64))) for k,w in outs.items()}
    def ports(p,features):return circuit(p.net,[(w,features[k]) for k,w in p.inputs.items()],p.outputs)
    def numeric(p,features):
        if getattr(p,'fast',False):
            result=op('reglu_network',*(c(a) for a in p.program(tuple(features))),*features.values())
            return {name:op('tuple_item',result,index=i) for i,name in enumerate(p.net.names)}
        return circuit(p.net,[(np.array([p.inputs[k]]),v) for k,v in features.items()],p.net.names)
    s={k:state(k) for k in ('phase','at','fault','budget','prompt_length')}
    s.update({k:state(k,(N,)) for k in ('p','t','o','j','c')})
    s['regs']=state('regs',(len(region.REGS),));s['logits']=state('logits',(V,));s['pending']=state('pending',(2,))
    regs={k:take(s['regs'],i) for i,k in enumerate(region.REGS)}
    read=numeric(actors.control,{**regs,'token':zero,'at':s['at']})
    dec=ports(clock.decision,{**{k:s[k] for k in ('p','t','o','j','c')},'l':s['logits'],
        'at':s['at'],'halt':regs['halt'],'fault':s['fault'],'owner':regs['owner'],
        'budget':s['budget'],'prompt_length':s['prompt_length'],
        'pending_valid':take(s['pending'],0),'pending_token':take(s['pending'],1),
        **{k:read[k] for k in ('forced','copy','source','literal')}})
    ctx_shapes={**{k:(1,) for k in SIGNALS},'k':(N,),'tail':(7,),'candidate':(len(region.REGS),),
                'before':(len(region.REGS),),'live':(1,),'skill':(35,)}
    ctx={k:state('ctx_'+k,shape) for k,shape in ctx_shapes.items()}
    ph=ports(phase,dict(phase=s['phase'],fault=s['fault'],active=dec['active'],address=ctx['address'],local=ctx['local'],token=dec['token']))
    begin,finish=ph['begin'],ph['finish'];block_enable=op('sum',ph['block'],axis=0,keepdims=True)
    candidate=numeric(actors.control,{**regs,'token':dec['token'],'at':s['at']})
    live=candidate['skill_live' if mode=='token' else 'skill_publish']
    newctx={**{k:dec[k] for k in SIGNALS},'k':dec['k'],'tail':dec['tail'],
            'candidate':pack(*(candidate[k] for k in region.REGS)),
            'before':s['regs'],'live':live}
    skill_state=state('skill_state',(len(skill.state_names),)) if skill.state_names else None
    skillout=numeric(skill.net,dict(live=ctx['live'],token_mode=c(np.array([int(mode=='token')])),
        **{name:take(skill_state,i) for i,name in enumerate(skill.state_names)},
        **{f't{i}':take(ctx['tail'],i) for i in range(7)}))
    # The counterfactual is an explicit input, implemented in circuit weights.
    # Zero delta leaves the ordinary skill output untouched.
    target=g.state('intervention_target',np.ones(1,np.int64))
    amount=state('intervention_delta')
    g.outputs['intervention_target']=target;g.outputs['intervention_delta']=amount
    delivered=numeric(result_port,dict(valid=skillout['valid'],value=skillout['sum'],
        owner=ctx['owner'],target=target,delta=amount))
    delta=op('matmul',pack(*(delivered[f'y{i}'] for i in range(31))),c(skill.projection))
    if mode=='zero':delta=op('mul',delta,zero)
    skillvec=pack(delivered['valid'],skillout['sum'],delivered['delivered'],delivered['token'],*(delivered[f'y{i}'] for i in range(31)))
    skillphase=finish if mode=='token' else take(ph['block'],D.CUT)
    if skill.state_names:
        g.outputs['skill_state']=mux(skill_state,pack(*(skillout['next_'+n] for n in skill.state_names)),skillphase)
    newctx['skill']=skillvec
    for k in ctx:
        g.outputs['ctx_'+k]=mux(ctx[k],newctx[k],skillphase if k=='skill' else begin)
    for k in ('p','budget','prompt_length'):g.outputs[k]=s[k]
    for k in ('t','o','j','c'):g.outputs[k]=mux(s[k],dec[k],begin)
    g.outputs['phase']=ph['next_phase']
    g.outputs['fault']=op('maximum',mux(s['fault'],dec['fault'],ph['ready']),op('mul',skillphase,delivered['rejected']))
    g.outputs['at']=mux(s['at'],ctx['next_at'],finish)
    g.outputs['regs']=mux(s['regs'],ctx['candidate'],finish)
    # The only decoder object is used at compile time to obtain fixed weights
    # and exact position tables. It is absent from the exported graph/runtime.
    reference=HD.Decoder(cfg,params,tmax=N)
    if reference.gate or reference.gtab is not None:raise ValueError('special head gates/RoPE not supported')
    def learned(name,value):
        if not weights_as_state:return c(value)
        x=g.state('w_'+name,np.asarray(value,np.int64));g.outputs['w_'+name]=x;return x
    def selected(items,name):
        if shared_layer is not None:return learned(name,items[shared_layer])
        shape=items[0].shape
        return reshape(op('matmul',ph['layer'],learned(name,np.stack(items).reshape(L,-1))),*shape)
    weight={k:selected([reference.W8[f'{i}.{k}'] for i in range(L)],k) for k in ('qkv','o','xy','C')}
    scale={k:selected([reference.e[f'{i}.{k}'] for i in range(L)],k+'.e') for k in weight}
    gain={k:selected([reference.g[f'{i}.{k}'] for i in range(L)],k) for k in ('ga','gm')}
    E=learned('E',reference.W8['E']);Ee=learned('E.e',reference.e['E'])
    embedded=op('matmul',ph['embedding'],learned('E.table',H.embed(reference.W8['E'],reference.e['E'],np.arange(V))))
    x=state('x',(1,W));xlast=state('xlast',(1,W));tlast=state('tlast')
    h=op('norm',x,gain['ga'],d0=cfg.D0)
    qkv=op('linear',op('tuple_item',h,index=0),op('tuple_item',h,index=1),weight['qkv'],scale['qkv'],s2=20,limit=H.QKV_MAX)
    def rope(z,table):
        tb=reshape(op('matmul',ph['position'],c(table.reshape(N,-1))),cfg.DH//2,2)
        co=reshape(op('take',tb,c(np.array([0])),axis=1),1,1,cfg.DH//2)
        si=reshape(op('take',tb,c(np.array([1])),axis=1),1,1,cfg.DH//2)
        z=reshape(z,cfg.H,cfg.DH)
        a=reshape(op('slice',z,start=0,stop=cfg.DH//2),1,cfg.H,cfg.DH//2)
        b=reshape(op('slice',z,start=cfg.DH//2,stop=cfg.DH),1,cfg.H,cfg.DH//2)
        return reshape(clip(op('concat',op('rshr',op('sub',op('mul',a,co),op('mul',b,si)),shift=14),
            op('rshr',op('add',op('mul',a,si),op('mul',b,co)),shift=14),axis=-1),H.QKV_MAX),1,W)
    q=rope(op('slice',qkv,start=0,stop=W),reference.tableq)
    k=rope(op('slice',qkv,start=W,stop=2*W),reference.table)
    v=op('slice',qkv,start=2*W,stop=3*W)
    writegate=reshape(op('einsum',ph['block'],ph['slot'],equation='l,n->ln'),L,N,1,1)
    caches={}
    for prefix,z in (('K',k),('V',v)):
        z=reshape(op('levels',z,h=cfg.H,dh=cfg.DH,kvq=cfg.KVQ),1,cfg.H,cfg.DH)
        unit=op('div',op('max',op('abs',z),axis=-1),c(cfg.KVQ))
        levels=op('div',z,reshape(op('maximum',unit,one),1,cfg.H,1))
        for suffix,value,shape,dtype,gate in [('T',levels,(L,N,cfg.H,cfg.DH),'int8',writegate),
            ('S',unit,(L,N,cfg.H),'int32',reshape(writegate,L,N,1))]:
            key=prefix+suffix;old=state(key,shape,dtype)
            new=cast(mux(cast(old),reshape(value,1,1,*shape[2:]),gate),dtype)
            g.outputs[key]=new
            caches[key]=op('einsum',ph['layer'],cast(new),equation='l,lnhd->nhd' if suffix=='T' else 'l,lnh->nh')
    dots=op('mul',op('einsum',reshape(q,cfg.H,cfg.DH),caches['KT'],equation='hd,nhd->hn'),
        op('transpose',caches['KS'],axes=[1,0]))
    scores=op('rshr',op('mul',dots,c(H.isq(cfg.DH))),shift=23)
    mask=cast(ctx['k'],'bool')
    scores=op('where',mask,scores,c(np.iinfo(np.int64).min//4))
    mx=op('max',scores,axis=-1,keepdims=True)
    exp=op('where',mask,op('iexp',op('where',mask,op('sub',scores,mx),zero)),zero)
    probs=op('probabilities',exp,op('maximum',op('sum',exp,axis=-1,keepdims=True),one),c(H.PBITS))
    pw=op('mul',probs,op('transpose',caches['VS'],axes=[1,0]))
    attended=clip(reshape(op('rshr',op('einsum',pw,caches['VT'],equation='hn,nhd->hd'),shift=H.PBITS-4),1,W))
    quant=op('quant',attended)
    projected=op('linear',op('tuple_item',quant,index=0),op('tuple_item',quant,index=1),weight['o'],scale['o'],s2=16,limit=H.I32MAX)
    xm=clip(op('add',x,projected));norm=op('norm',xm,gain['gm'],d0=cfg.D0)
    pp=op('linear',op('tuple_item',norm,index=0),op('tuple_item',norm,index=1),weight['xy'],scale['xy'],s2=16,limit=H.P_MAX)
    codes=op('codes',pp,f=cfg.F,cq=cfg.CQ,gate=None)
    pair=op('pair',op('tuple_item',codes,index=0),op('tuple_item',codes,index=1),f=cfg.F)
    block=op('cube',op('tuple_item',pair,index=0),op('tuple_item',pair,index=1),weight['C'],scale['C'],xm,d0=cfg.D0)
    if mode!='token':block=clip(op('add',block,op('mul',take(ph['block'],D.CUT),reshape(delta,1,W))))
    g.outputs['x']=mux(mux(x,reshape(embedded,1,W),begin),block,block_enable)
    final=op('norm',x,learned('gf',reference.g['gf']),d0=cfg.D0)
    logits=reshape(op('linear',op('tuple_item',final,index=0),op('tuple_item',final,index=1),E,Ee,s2=16,limit=H.I32MAX),V)
    g.outputs['logits']=mux(s['logits'],logits,finish)
    pending=pack(delivered['valid'],delivered['token']) if mode=='token' else c(np.zeros(2,np.int64))
    g.outputs['pending']=mux(s['pending'],pending,finish)
    g.outputs['xlast']=mux(xlast,x,finish);g.outputs['tlast']=mux(tlast,ctx['token'],finish)
    g.observers={**ph,'block_residual':block,'probabilities':probs,'mask':ctx['k'],'skill':skillvec}
    g.meta=dict(capacity=N,vocabulary=V,width=W,layers=L,heads=cfg.H,mode=mode,ticks_per_token=L+2,
        inline_stage=skill.inline_stage,format='integer-tensor-recurrence-v1')
    if shared_layer is not None:
        g.meta.update(shared_layer=shared_layer,transition_parameter_banks=1,
            cache_banks=L,transition='shared-attention-triadic')
    assert set(g.initial)==set(g.outputs)
    return g


def export_phase(directory,capacity=160,vocabulary=D.V,layers=4):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/recurrent_phase_net.tern'),
        str(capacity),str(vocabulary),str(layers),str(directory)],check=True,cwd=ROOT)
    out=directory/'result';out.mkdir(exist_ok=True)
    subprocess.run([sys.executable,'-m','tern',str(ROOT/'examples/wire/recurrent_result_net.tern'),str(out)],check=True,cwd=ROOT)
    return directory


class Run:
    """Optional observability shell. Only Graph(state) changes recurrent state.

    The predicates below select diagnostic records or accept a stop handshake;
    none decides which operator runs or supplies inputs to a later graph tick.
    Fixed-tick execution can omit this shell entirely.
    """
    def __init__(self,graph,trace=False):
        self.graph=graph;self.state=graph.fresh();self.trace=trace
        self.records=[];self.events=[];self.blocks=[];self.phases=[]
        self.skill_calls=0;self.layer_checks=0;self.forbidden_nonzero=0;self.ticks=0

    @property
    def at(self):return int(self.state['at'][0])
    @property
    def tokens(self):return self.state['t'][:self.at].tolist()
    @property
    def owners(self):return self.state['o'][:self.at].tolist()
    @property
    def positions(self):return self.state['j'][:self.at].tolist()
    @property
    def regs(self):return dict(zip(region.REGS,self.state['regs'].tolist()))

    def tick(self):
        import hashlib
        self.state,obs=self.graph(self.state);self.ticks+=1
        s=self.state;mode=self.graph.meta['mode']
        if self.trace:self.phases.append(dict(tick=self.ticks,phase=int(s['phase'][0]),at=self.at,
            begin=int(obs['begin'][0]),block=obs['block'].tolist(),finish=int(obs['finish'][0]),stopped=int(obs['stopped'][0])))
        if obs['block'].sum():
            self.layer_checks+=1
            self.forbidden_nonzero+=int(np.count_nonzero(np.where(obs['mask'],0,obs['probabilities'])))
            if self.trace:self.blocks.append((int(s['ctx_address'][0]),int(np.flatnonzero(obs['block'])[0]),obs['block_residual'].copy()))
        skill_phase=obs['finish'][0] if mode=='token' else obs['block'][D.CUT]
        if skill_phase:
            self.skill_calls+=1
            if obs['skill'][0]:
                self.events.append(dict(at=int(s['ctx_address'][0]),owner=int(s['ctx_owner'][0]),
                    depth=int(s['ctx_before'][0]),result=int(obs['skill'][1]),delivered=int(obs['skill'][2]),
                    after_block=None if mode=='token' else D.CUT+1,delivery=mode))
        if obs['finish'][0]:
            self.records.append(dict(at=int(s['ctx_address'][0]),token=int(s['ctx_token'][0]),
                owner=int(s['ctx_owner'][0]),local=int(s['ctx_local'][0]),forced=bool(s['ctx_forced'][0]),
                state=self.regs,logit_sha256=hashlib.sha256(s['logits'].tobytes()).hexdigest(),
                skill_forced=bool(s['ctx_skill_forced'][0]),skill_live=int(s['ctx_live'][0]),depth=int(s['ctx_before'][0])))
        return obs

    def run(self,prompt,limit=None,fixed_ticks=False):
        N=self.graph.meta['capacity'];limit=N if limit is None else limit
        prompt=np.asarray(prompt,np.int64)
        if self.ticks:raise ValueError('fresh run required')
        if prompt.ndim!=1 or not 0<=len(prompt)<=limit<=N:raise ValueError('prompt/budget outside capacity')
        if np.any((prompt<0)|(prompt>=self.graph.meta['vocabulary'])):raise ValueError('token outside vocabulary')
        self.state['p'][:len(prompt)]=prompt;self.state['prompt_length'][:]=len(prompt);self.state['budget'][:]=limit
        for _ in range(limit*self.graph.meta['ticks_per_token']+1):
            obs=self.tick()
            if not fixed_ticks and obs['stopped'][0]:break
        if self.state['fault'][0]:raise ValueError('compiled recurrent graph rejected input')
        return self.tokens

    def public_answer(self,owner=0):return region.Clock.public_answer(self,owner)


def compare(reference,recurrent):
    """Compare every token's numeric control/logit record and all final caches."""
    s=recurrent.state
    if 'skill_state' in s:assert np.array_equal(reference.skill_state,s['skill_state'])
    assert reference.tokens==recurrent.tokens
    assert reference.owners==recurrent.owners and reference.positions==recurrent.positions
    assert reference.state==recurrent.regs and reference.records==recurrent.records
    assert reference.events==recurrent.events
    assert reference.skill_calls==recurrent.skill_calls
    assert reference.layer_checks==recurrent.layer_checks
    assert reference.forbidden_nonzero==recurrent.forbidden_nonzero==0
    assert reference.at==recurrent.at and reference.base.pos==recurrent.at
    for k in ('t','o','j','c','p'):assert np.array_equal(reference.memory[k],s[k]),k
    for k in ('logits','pending'):assert np.array_equal(getattr(reference,k),s[k]),k
    for k in ('KT','KS','VT','VS'):
        assert np.array_equal(getattr(reference.base,k)[:,:,0],s[k]),k
    if recurrent.at:
        for k in ('xlast','tlast'):assert np.array_equal(getattr(reference.base,k),s[k]),k
    if reference.trace and recurrent.trace:
        assert len(reference.blocks)==len(recurrent.blocks)
        for a,b in zip(reference.blocks,recurrent.blocks):
            assert a[:2]==b[:2] and np.array_equal(a[2],b[2]),a[:2]
